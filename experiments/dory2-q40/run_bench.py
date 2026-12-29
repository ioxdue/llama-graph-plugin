import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

DEFAULT_EXP_DIR = Path(__file__).resolve().parent
ROOT = DEFAULT_EXP_DIR.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_agentic_energy as bae

DEFAULT_BIN_DIR = Path.home() / "llama-cpp" / "llama-bin-plugin-arm64"
DEFAULT_PORT = 18122

# Exact T1_lru_bugfix_tool prompt from bench_agentic_energy.py (baseline 32.66 t/s task)
BENCH_PROMPT = bae.PROMPTS[0]["prompt"]


def send_chat(port, prompt, max_tokens, temperature=0.0, seed=42):
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    e0 = bae.read_energy_raw()
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read().decode("utf-8"))
    wall_s = time.time() - t0
    e1 = bae.read_energy_raw()
    return resp, wall_s, e0, e1


def stats(vals):
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    mean = statistics.mean(s)
    sd = statistics.stdev(s) if n > 1 else 0.0
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    return {
        "n": n,
        "median": round(med, 4),
        "mean": round(mean, 4),
        "stdev": round(sd, 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "iqr": round(q3 - q1, 4),
    }


def run_bench(
    model_path,
    label,
    reps=5,
    max_tokens=512,
    warmup_tokens=32,
    bin_dir=None,
    out_dir=None,
    port=DEFAULT_PORT,
    num_loops=1,
    ctx=4096,
    threads=4,
    opbatch=512,
    vtcm_size="8M",
):
    bin_dir = str(Path(bin_dir) if bin_dir else DEFAULT_BIN_DIR)
    exp_dir = Path(out_dir) if out_dir else DEFAULT_EXP_DIR
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = str(exp_dir / f"bench_{label}.log")
    json_path = str(exp_dir / f"bench_{label}.json")

    model_bytes = os.path.getsize(model_path)
    idle = bae.measure_idle_baseline(5.0)
    idle_w = idle["avg_power_w"]

    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = bin_dir
    env["GGML_HEXAGON_OPBATCH"] = str(opbatch)
    env["GGML_HEXAGON_VTCM_SIZE"] = str(vtcm_size)
    # Explicitly ensure profiler and verbose are disabled
    env.pop("GGML_HEXAGON_VERBOSE", None)
    env.pop("GGML_HEXAGON_PROFILE", None)

    cmd = [
        os.path.join(bin_dir, "llama-server.exe"),
        "-m", str(model_path),
        "--port", str(port),
        "--host", "127.0.0.1",
        "-c", str(ctx),
        "-np", "1",
        "-lv", "3",
        "-dev", "HTP0",
        "-ngl", "999",
        "-fa", "on",
        "-ctk", "f16",
        "-ctv", "f16",
        "-t", str(threads),
        "-tb", str(threads),
        "--poll", "0",
        "--override-kv", f"dory2.num_loops=int:{num_loops}",
    ]

    print(f"=== BENCH {label} (reps={reps}, max_tokens={max_tokens}) ===", flush=True)
    peak_gb = 0.0
    stop_poll = threading.Event()
    runs = []
    load_s = 0.0
    thermal_start = {}
    thermal_end = {}

    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        t_load0 = time.time()
        proc = subprocess.Popen(cmd, cwd=bin_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)

        def poll_mem():
            nonlocal peak_gb
            while not stop_poll.is_set():
                v = bae.get_peak_ws_gb(proc.pid)
                if v > peak_gb:
                    peak_gb = v
                time.sleep(0.25)

        t_mem = threading.Thread(target=poll_mem, daemon=True)
        t_mem.start()
        try:
            if not bae.wait_health(port, timeout_s=180):
                raise RuntimeError("Server did not become healthy")
            load_s = time.time() - t_load0
            thermal_start = bae.read_thermal_c()
            print(f"  loaded in {load_s:.2f}s (model={model_bytes/1024**2:.2f} MiB)", flush=True)

            # Warm-up (discarded)
            _wresp, _wwall, _, _ = send_chat(port, "Warm up briefly.", warmup_tokens)
            wt = _wresp.get("timings", {})
            print(f"  warmup: pp={wt.get('prompt_per_second', 0):.1f} tg={wt.get('predicted_per_second', 0):.2f} wall={_wwall:.2f}s", flush=True)
            time.sleep(1.5)

            for i in range(reps):
                resp, wall_s, e0, e1 = send_chat(port, BENCH_PROMPT, max_tokens)
                ed = bae.energy_delta(e0, e1, idle_w)
                t = resp.get("timings", {})
                pp_tps = float(t.get("prompt_per_second", 0.0))
                tg_tps = float(t.get("predicted_per_second", 0.0))
                ms_tok = float(t.get("predicted_per_token_ms", 0.0))
                pred_n = int(t.get("predicted_n", 0))
                prompt_n = int(t.get("prompt_n", 0))
                prompt_ms = float(t.get("prompt_ms", 0.0))
                pred_ms = float(t.get("predicted_ms", 0.0))
                tot_ms = prompt_ms + pred_ms
                npu_w = ed.get("NPU", {}).get("avg_power_w", 0.0)
                cpu_w = ed.get("CPU_TOTAL", {}).get("avg_power_w", 0.0)
                mem_w = ed.get("MEMORY", {}).get("avg_power_w", 0.0)
                soc_w = ed.get("SOC", {}).get("avg_power_w", 0.0)
                sys_w = ed.get("SYSTEM", {}).get("avg_power_w", 0.0)
                rec = {
                    "rep": i + 1,
                    "prompt_n": prompt_n,
                    "prompt_ms": round(prompt_ms, 2),
                    "pp_tps": round(pp_tps, 2),
                    "predicted_n": pred_n,
                    "predicted_ms": round(pred_ms, 2),
                    "tg_tps": round(tg_tps, 3),
                    "per_token_ms": round(ms_tok, 3),
                    "total_gen_ms": round(tot_ms, 2),
                    "wall_s": round(wall_s, 3),
                    "finish_reason": resp["choices"][0].get("finish_reason"),
                    "npu_w": round(npu_w, 3),
                    "cpu_w": round(cpu_w, 3),
                    "mem_w": round(mem_w, 3),
                    "soc_w": round(soc_w, 3),
                    "sys_w": round(sys_w, 3),
                    "npu_j": round(ed.get("NPU", {}).get("energy_j", 0.0), 2),
                    "sys_j": round(ed.get("SYSTEM", {}).get("energy_j", 0.0), 2),
                }
                runs.append(rec)
                print(
                    f"  rep {i+1}/{reps}: pp={pp_tps:.1f} t/s ({prompt_n} tok) | tg={tg_tps:.2f} t/s "
                    f"({ms_tok:.2f} ms/tok, {pred_n} tok) | tot={tot_ms/1000:.2f}s | "
                    f"NPU={npu_w:.2f}W CPU={cpu_w:.2f}W MEM={mem_w:.2f}W SYS={sys_w:.2f}W",
                    flush=True,
                )
                time.sleep(1.0)
            thermal_end = bae.read_thermal_c()
        finally:
            stop_poll.set()
            t_mem.join(timeout=2)
            v_end = bae.get_peak_ws_gb(proc.pid)
            if v_end > peak_gb:
                peak_gb = v_end
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
                proc.wait(timeout=10)

    realloc_lines = []
    warnings = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            ls = line.strip()
            if "graph reallocs" in ls.lower():
                realloc_lines.append(ls)
            if any(k in ls.lower() for k in ["dspqueue", "fastrpc", "mmap failed", "remap failed", "error"]):
                warnings.append(ls)

    summary = {
        "pp_tps": stats([r["pp_tps"] for r in runs]),
        "tg_tps": stats([r["tg_tps"] for r in runs]),
        "per_token_ms": stats([r["per_token_ms"] for r in runs]),
        "total_gen_ms": stats([r["total_gen_ms"] for r in runs]),
        "npu_w": stats([r["npu_w"] for r in runs]),
        "cpu_w": stats([r["cpu_w"] for r in runs]),
        "mem_w": stats([r["mem_w"] for r in runs]),
        "soc_w": stats([r["soc_w"] for r in runs]),
        "sys_w": stats([r["sys_w"] for r in runs]),
    }

    out = {
        "label": label,
        "model_path": str(model_path),
        "model_bytes": model_bytes,
        "model_mib": round(model_bytes / 1024**2, 2),
        "cmd": " ".join(cmd),
        "env": {k: env[k] for k in ["ADSP_LIBRARY_PATH", "GGML_HEXAGON_OPBATCH", "GGML_HEXAGON_VTCM_SIZE"]},
        "load_s": round(load_s, 3),
        "peak_ram_gb": round(peak_gb, 3),
        "idle_baseline_w": idle_w,
        "thermal_start_c": thermal_start,
        "thermal_end_c": thermal_end,
        "runs": runs,
        "summary": summary,
        "realloc_lines": realloc_lines,
        "warnings": warnings[:20],
        "log_path": log_path,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"  SUMMARY tg_tps: median={summary['tg_tps']['median']:.2f} (min={summary['tg_tps']['min']:.2f}, max={summary['tg_tps']['max']:.2f}, stdev={summary['tg_tps']['stdev']:.3f})")
    print(f"  SUMMARY ms/tok: median={summary['per_token_ms']['median']:.2f}, NPU={summary['npu_w']['median']:.2f}W, CPU={summary['cpu_w']['median']:.2f}W, RAM={peak_gb:.2f}GB")
    print(f"  saved: {json_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--warmup-tokens", type=int, default=32)
    ap.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_EXP_DIR))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--num-loops", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--opbatch", type=int, default=512)
    ap.add_argument("--vtcm-size", default="8M")
    args = ap.parse_args()
    run_bench(
        args.model,
        args.label,
        reps=args.reps,
        max_tokens=args.max_tokens,
        warmup_tokens=args.warmup_tokens,
        bin_dir=args.bin_dir,
        out_dir=args.out_dir,
        port=args.port,
        num_loops=args.num_loops,
        ctx=args.ctx,
        threads=args.threads,
        opbatch=args.opbatch,
        vtcm_size=args.vtcm_size,
    )
