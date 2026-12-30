import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

DEFAULT_OUT_DIR = Path(__file__).resolve().parent
ROOT = DEFAULT_OUT_DIR.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_agentic_energy as bae

DEFAULT_BIN_DIR = Path.home() / "llama-cpp" / "llama-bin-plugin-arm64"
DEFAULT_PORT = 18126

NEEDLES = [
    ("start", 0.10, "svc-edge-alpha", "eu-central-1", "team-orion", 412, "E_ALPHA_813"),
    ("mid", 0.50, "svc-billing-mid", "ap-south-2", "team-delta", 587, "E_MID_472"),
    ("end", 0.90, "svc-auth-tail", "us-east-1", "team-sigma", 694, "E_TAIL_925"),
]


def tokenize(port, text):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=json.dumps({"content": text, "add_special": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return len(json.loads(r.read().decode("utf-8")).get("tokens", []))


def build_haystack_prompt(port, target_tokens):
    sample_line = (
        "Record 0001: service=svc-0001, region=eu-west-1, owner=team-1, "
        "latency_ms=42, cpu_pct=31, mem_mb=512, status=healthy.\n"
    )
    toks_per_line = max(1, tokenize(port, sample_line * 20) / 20.0)
    header = "Below is a chronological log of service health records.\n\n"
    footer = (
        "\n\nFind ALL records where status=degraded. Return ONLY a JSON array of objects "
        "sorted by order of appearance, each with keys `service`, `region`, `owner`, "
        "`latency_ms` (int), and `error_code`. No prose, no markdown explanation."
    )
    overhead = tokenize(port, header + footer) + 120
    n_lines = max(50, int((target_tokens - overhead) / toks_per_line))

    needle_pos = {max(1, int(n_lines * frac)): (tag, svc, reg, own, lat, err) for tag, frac, svc, reg, own, lat, err in NEEDLES}
    lines = []
    for i in range(1, n_lines + 1):
        if i in needle_pos:
            _tag, svc, reg, own, lat, err = needle_pos[i]
            lines.append(
                f"Record {i:04d}: service={svc}, region={reg}, owner={own}, "
                f"latency_ms={lat}, cpu_pct=94, mem_mb=1840, status=degraded, error_code={err}."
            )
        else:
            lines.append(
                f"Record {i:04d}: service=svc-{i:04d}, region=eu-west-{(i % 3) + 1}, "
                f"owner=team-{(i % 5) + 1}, latency_ms={10 + (i * 7) % 90}, "
                f"cpu_pct={15 + (i * 3) % 50}, mem_mb={256 + (i * 11) % 640}, status=healthy."
            )
    prompt = header + "\n".join(lines) + footer
    actual_toks = tokenize(port, prompt)
    # Trim lines gently if over target_tokens + 200
    while actual_toks > target_tokens + 200 and n_lines > 50:
        drop = max(1, int((actual_toks - target_tokens) / toks_per_line))
        n_lines = max(50, n_lines - drop)
        needle_pos = {max(1, int(n_lines * frac)): (tag, svc, reg, own, lat, err) for tag, frac, svc, reg, own, lat, err in NEEDLES}
        lines = []
        for i in range(1, n_lines + 1):
            if i in needle_pos:
                _tag, svc, reg, own, lat, err = needle_pos[i]
                lines.append(
                    f"Record {i:04d}: service={svc}, region={reg}, owner={own}, "
                    f"latency_ms={lat}, cpu_pct=94, mem_mb=1840, status=degraded, error_code={err}."
                )
            else:
                lines.append(
                    f"Record {i:04d}: service=svc-{i:04d}, region=eu-west-{(i % 3) + 1}, "
                    f"owner=team-{(i % 5) + 1}, latency_ms={10 + (i * 7) % 90}, "
                    f"cpu_pct={15 + (i * 3) % 50}, mem_mb={256 + (i * 11) % 640}, status=healthy."
                )
        prompt = header + "\n".join(lines) + footer
        actual_toks = tokenize(port, prompt)
    return prompt, n_lines, actual_toks, {tag: max(1, int(n_lines * frac)) for tag, frac, *_ in NEEDLES}


def grade_needles(content):
    c = (content or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", c)
    raw = m.group(1).strip() if m else c
    try:
        arr = json.loads(raw)
    except Exception as e:
        return {"valid_json": False, "error": str(e), "start_ok": False, "mid_ok": False, "end_ok": False, "all_3_ok": False, "found_count": 0}
    if not isinstance(arr, list):
        return {"valid_json": False, "error": "not a list", "start_ok": False, "mid_ok": False, "end_ok": False, "all_3_ok": False, "found_count": 0}
    by_svc = {x.get("service"): x for x in arr if isinstance(x, dict)}
    res = {"valid_json": True, "returned_len": len(arr)}
    ok_cnt = 0
    for tag, _frac, svc, reg, own, lat, err in NEEDLES:
        o = by_svc.get(svc, {})
        ok = (
            o.get("region") == reg
            and o.get("owner") == own
            and o.get("latency_ms") == lat
            and o.get("error_code") == err
        )
        res[f"{tag}_ok"] = ok
        if ok:
            ok_cnt += 1
    res["found_count"] = ok_cnt
    res["all_3_ok"] = ok_cnt == 3 and len(arr) == 3
    return res


def parse_server_log(log_path):
    txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
    buf_sizes = {}
    kv_lines = []
    mem_breakdown = []
    realloc_lines = []
    warnings = []
    oom_hit = False
    for line in txt.splitlines():
        ls = line.strip()
        m = re.search(r"load_tensors:\s+(CPU|HTP0|HTP0-HOST)\s+model buffer size =\s+([\d.]+)\s+MiB", ls)
        if m:
            buf_sizes[m.group(1)] = float(m.group(2))
        if any(k in ls for k in ["llama_kv_cache:", "llama_memory_recurrent:", "KV buffer size", "RS buffer size", "n_ctx_seq", "graph_reserve", "attn"]):
            if any(x in ls for x in ["buffer size", "KV", "RS", "layers", "size ="]):
                kv_lines.append(ls)
        if "memory breakdown" in ls or "|   - HTP0" in ls or "|   - Host" in ls or "|   - CPU" in ls:
            mem_breakdown.append(ls)
        if "graph reallocs" in ls.lower():
            realloc_lines.append(ls)
        low = ls.lower()
        if any(k in low for k in ["out of memory", "failed to allocate", "alloc failed", "oom", "bad_alloc"]):
            oom_hit = True
            warnings.append(ls)
        elif any(k in low for k in ["dspqueue", "fastrpc", "mmap failed", "remap failed", "error:"]):
            warnings.append(ls)

    htp_self = htp_model = htp_ctx = htp_comp = host_total = None
    for l in mem_breakdown:
        m = re.search(r"HTP0.*?\(\s*(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)\s*\)", l)
        if m:
            htp_self, htp_model, htp_ctx, htp_comp = map(int, m.groups())
        m2 = re.search(r"-\s*Host\s*\|\s*(\d+)\s*=", l)
        if m2:
            host_total = int(m2.group(1))

    return {
        "model_buffers_mib": buf_sizes,
        "kv_lines": kv_lines[:20],
        "mem_breakdown": mem_breakdown,
        "htp_self_mib": htp_self,
        "htp_model_mib": htp_model,
        "htp_ctx_mib": htp_ctx,
        "htp_compute_mib": htp_comp,
        "host_total_mib": host_total,
        "realloc_lines": realloc_lines,
        "oom_hit": oom_hit,
        "warnings": warnings[:20],
    }


def run_one(model_path, ctx, mode, target_tokens, out_dir, bin_dir, port, ub=512, num_loops=2, threads=4, max_tokens=512):
    label = f"p5_k{num_loops}_{ctx//1024}k_{mode}_ub{ub}"
    log_path = out_dir / f"{label}.log"
    json_path = out_dir / f"{label}.json"

    idle = bae.measure_idle_baseline(5.0)
    idle_w = idle["avg_power_w"]

    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = str(bin_dir)
    env["GGML_HEXAGON_OPBATCH"] = "512"
    env["GGML_HEXAGON_VTCM_SIZE"] = "8M"
    env.pop("GGML_HEXAGON_VERBOSE", None)
    env.pop("GGML_HEXAGON_PROFILE", None)

    cmd = [
        str(bin_dir / "llama-server.exe"),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--jinja", "--slots", "--metrics",
        "-np", "1", "-lm", "none", "-fit", "off",
        "--device", "HTP0", "-ngl", "999", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
        "-t", str(threads), "-tb", str(threads),
        "-Cr", "6-9", "-Crb", "6-9", "--cpu-strict", "1", "--cpu-strict-batch", "1", "--poll", "0",
        "--ctx-size", str(ctx),
        "--ubatch-size", str(ub),
        "--batch-size", "2048",
        "-lv", "3",
        "--override-kv", f"dory2.num_loops=int:{num_loops},dory2.recurrent_kv_cache_mode=str:{mode}",
    ]

    print(f"\n=== {label} (target_tok={target_tokens}) ===", flush=True)
    peak_gb = 0.0
    stop_poll = threading.Event()
    load_s = 0.0
    thermal_start = {}
    thermal_end = {}
    rec = {}
    err_msg = None

    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        t0_load = time.time()
        proc = subprocess.Popen(cmd, cwd=str(bin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)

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
            if not bae.wait_health(port, timeout_s=240):
                raise RuntimeError(f"Server did not become healthy (possible OOM/crash) for {label}")
            load_s = time.time() - t0_load
            thermal_start = bae.read_thermal_c()
            print(f"  loaded in {load_s:.2f}s", flush=True)

            prompt, n_lines, actual_toks, pos_map = build_haystack_prompt(port, target_tokens)
            print(f"  haystack built: {n_lines} records, {actual_toks} tokens, needle_lines={pos_map}", flush=True)

            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": max_tokens,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            e0 = bae.read_energy_raw()
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=900) as r:
                resp = json.loads(r.read().decode("utf-8"))
            wall_s = time.time() - t0
            e1 = bae.read_energy_raw()
            thermal_end = bae.read_thermal_c()

            ed = bae.energy_delta(e0, e1, idle_w)
            tm = resp.get("timings", {})
            choice = resp["choices"][0]
            ct = choice["message"].get("content") or ""
            g = grade_needles(ct)
            rec = {
                "n_lines": n_lines,
                "needle_lines": pos_map,
                "prompt_tokens_tokenized": actual_toks,
                "prompt_n": tm.get("prompt_n", 0),
                "prompt_ms": round(float(tm.get("prompt_ms", 0.0)), 2),
                "pp_tps": round(float(tm.get("prompt_per_second", 0.0)), 2),
                "predicted_n": tm.get("predicted_n", 0),
                "predicted_ms": round(float(tm.get("predicted_ms", 0.0)), 2),
                "tg_tps": round(float(tm.get("predicted_per_second", 0.0)), 3),
                "per_token_ms": round(float(tm.get("predicted_per_token_ms", 0.0)), 3),
                "wall_s": round(wall_s, 2),
                "finish_reason": choice.get("finish_reason"),
                "grade": g,
                "content": ct,
                "npu_w": round(ed.get("NPU", {}).get("avg_power_w", 0.0), 3),
                "cpu_w": round(ed.get("CPU_TOTAL", {}).get("avg_power_w", 0.0), 3),
                "mem_w": round(ed.get("MEMORY", {}).get("avg_power_w", 0.0), 3),
                "soc_w": round(ed.get("SOC", {}).get("avg_power_w", 0.0), 3),
                "sys_w": round(ed.get("SYSTEM", {}).get("avg_power_w", 0.0), 3),
                "npu_j": round(ed.get("NPU", {}).get("energy_j", 0.0), 2),
                "sys_j": round(ed.get("SYSTEM", {}).get("energy_j", 0.0), 2),
            }
            print(
                f"  prompt={rec['prompt_n']} tok | pp={rec['pp_tps']:.1f} t/s ({rec['prompt_ms']/1000:.2f}s) | "
                f"tg={rec['tg_tps']:.2f} t/s ({rec['per_token_ms']:.2f} ms/tok, {rec['predicted_n']} tok) | "
                f"needles={g['found_count']}/3 (S={g['start_ok']} M={g['mid_ok']} E={g['end_ok']}) | "
                f"NPU={rec['npu_w']:.2f}W CPU={rec['cpu_w']:.2f}W MEM={rec['mem_w']:.2f}W SYS={rec['sys_w']:.2f}W",
                flush=True,
            )
        except Exception as e:
            err_msg = str(e)
            print(f"  ERROR: {err_msg}", flush=True)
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

    log_info = parse_server_log(log_path)
    ts = {k: v for k, v in (thermal_start or {}).items() if "37" not in k}
    te = {k: v for k, v in (thermal_end or {}).items() if "37" not in k}
    print(
        f"  MEM: HTP0_self={log_info['htp_self_mib']} MiB (model={log_info['htp_model_mib']}, ctx={log_info['htp_ctx_mib']}, comp={log_info['htp_compute_mib']}) "
        f"| Host={log_info['host_total_mib']} MiB | PeakRAM={peak_gb:.3f} GB | CPU_buf={log_info['model_buffers_mib'].get('CPU', 0.0)} MiB "
        f"| tmax={max(ts.values()) if ts else None}->{max(te.values()) if te else None}C | oom={log_info['oom_hit']} | warns={len(log_info['warnings'])}",
        flush=True,
    )
    out = {
        "label": label,
        "model_path": str(model_path),
        "ctx": ctx,
        "mode": mode,
        "ub": ub,
        "num_loops": num_loops,
        "load_s": round(load_s, 3),
        "peak_ram_gb": round(peak_gb, 3),
        "idle_baseline_w": idle_w,
        "thermal_start_max_c": max(ts.values()) if ts else None,
        "thermal_end_max_c": max(te.values()) if te else None,
        "error": err_msg,
        "result": rec,
        "log_info": log_info,
        "cmd": " ".join(cmd),
    }
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--num-loops", type=int, default=2)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--contexts", default="16384:14500,32768:29500,65536:59500")
    ap.add_argument("--modes", default="per_loop,last_loop")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for item in args.contexts.split(","):
        c_s, t_s = item.split(":")
        pairs.append((int(c_s), int(t_s)))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    all_res = []
    for ctx, target_tok in pairs:
        per_res = None
        for mode in modes:
            r = run_one(args.model, ctx, mode, target_tok, out_dir, Path(args.bin_dir), args.port, ub=args.ub, num_loops=args.num_loops)
            all_res.append(r)
            if mode == "per_loop":
                per_res = r
            time.sleep(5.0)
        # Print comparison at this ctx
        if len(modes) == 2 and per_res and all_res[-1]["mode"] == "last_loop":
            last_res = all_res[-1]
            p_ctx = per_res["log_info"]["htp_ctx_mib"]
            l_ctx = last_res["log_info"]["htp_ctx_mib"]
            p_tot = per_res["log_info"]["htp_self_mib"]
            l_tot = last_res["log_info"]["htp_self_mib"]
            if p_ctx and l_ctx and p_tot and l_tot:
                print(
                    f"  --> [{ctx//1024}K] ctx_mib: {p_ctx}->{l_ctx} ({(l_ctx-p_ctx)/p_ctx*100:+.1f}%) | "
                    f"HTP0_self: {p_tot}->{l_tot} ({(l_tot-p_tot)/p_tot*100:+.1f}%) | "
                    f"PeakRAM: {per_res['peak_ram_gb']:.3f}->{last_res['peak_ram_gb']:.3f} GB "
                    f"({(last_res['peak_ram_gb']-per_res['peak_ram_gb'])/per_res['peak_ram_gb']*100:+.1f}%)",
                    flush=True,
                )

    summary_p = out_dir / f"phase5_sweep_summary_k{args.num_loops}.json"
    summary_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {summary_p}", flush=True)


if __name__ == "__main__":
    main()
