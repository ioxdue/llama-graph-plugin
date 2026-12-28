import ctypes
import ctypes.wintypes as wt
from datetime import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

# Reuse prompts, rails, calibration, and helpers from bench_agentic_energy.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_agentic_energy as bae

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.environ.get("LLAMA_STAGING_DIR", os.path.join(ROOT, "staging-unified"))
MODEL = os.environ.get("DORY2_MODEL", os.path.join(ROOT, "models", "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"))
REPORTS = os.path.join(ROOT, "reports")
COMMIT = "223a76a1f31bb95728a96ea5278a11c5f469a9c3"
PORT = 18122


def run_dory_config(cfg, idle_w, on_progress=None):
    label = cfg["label"]
    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = DST
    if cfg.get("htp_env"):
        env["GGML_HEXAGON_OPBATCH"] = "512"
        env["GGML_HEXAGON_VTCM_SIZE"] = "8M"
    log_p = os.path.join(REPORTS, f"dory2_t4_{label}.log")
    cmd = [
        os.path.join(DST, "llama-server.exe"),
        "-m", MODEL,
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "-c", str(bae.CTX_SIZE),
        "-np", "1",
        "-lv", "3",
    ] + cfg["args"]
    print(f"\n=== Running {label}: {' '.join(cfg['args'])} ===", flush=True)
    log_f = open(log_p, "w", encoding="utf-8", errors="replace")
    load_e0 = bae.read_energy_raw()
    t_load0 = time.time()
    proc = subprocess.Popen(cmd, cwd=DST, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    peak_gb = 0.0
    stop_poll = threading.Event()

    def poll_mem():
        nonlocal peak_gb
        while not stop_poll.is_set():
            v = bae.get_peak_ws_gb(proc.pid)
            if v > peak_gb:
                peak_gb = v
            time.sleep(0.5)

    t_mem = threading.Thread(target=poll_mem, daemon=True)
    t_mem.start()
    out_cfg = {
        "label": label,
        "cmd": " ".join(cmd),
        "backend_profile": cfg["backend_profile"],
        "num_loops": cfg["num_loops"],
        "ok": False,
        "error": None,
        "load_wall_s": 0.0,
        "load_energy": {},
        "thermal_start_c": {},
        "thermal_end_c": {},
        "prompts": {},
    }
    try:
        if not bae.wait_health(PORT, timeout_s=180):
            raise RuntimeError("Server did not become healthy within 180s")
        out_cfg["load_wall_s"] = round(time.time() - t_load0, 2)
        load_e1 = bae.read_energy_raw()
        out_cfg["load_energy"] = bae.energy_delta(load_e0, load_e1, idle_w)
        out_cfg["thermal_start_c"] = bae.read_thermal_c()
        time.sleep(1.5)

        for pinfo in bae.PROMPTS:
            pname = pinfo["id"]
            ptxt = pinfo["prompt"]
            e0 = bae.read_energy_raw()
            t0 = time.time()
            body = json.dumps({
                "messages": [{"role": "user", "content": ptxt}],
                "temperature": 1.0,
                "top_p": 0.95,
                "seed": bae.SEED,
                "max_tokens": bae.MAX_TOKENS,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.loads(r.read().decode("utf-8"))
            wall = time.time() - t0
            e1 = bae.read_energy_raw()
            ed = bae.energy_delta(e0, e1, idle_w)

            msg = resp["choices"][0]["message"]
            rc = msg.get("reasoning_content") or ""
            ct = msg.get("content") or ""
            timings = resp.get("timings", {})
            finish_reason = resp["choices"][0].get("finish_reason")
            think_toks = bae.count_tokens(PORT, rc)
            content_toks = bae.count_tokens(PORT, ct)
            gen_toks = timings.get("predicted_n", 0)
            qual = bae.check_output_quality(ct, pinfo["checks"])

            soc_j = ed.get("SOC", {}).get("energy_j", 0.0)
            sys_j = ed.get("SYSTEM", {}).get("energy_j", 0.0)
            psu_j = ed.get("PSU_USB", {}).get("energy_j", 0.0)
            cpu_j = ed.get("CPU_TOTAL", {}).get("energy_j", 0.0)
            gpu_j = ed.get("GPU", {}).get("energy_j", 0.0)
            npu_j = ed.get("NPU", {}).get("energy_j", 0.0)

            out_cfg["prompts"][pname] = {
                "category": pinfo["category"],
                "prompt_eval_tps": round(timings.get("prompt_per_second", 0.0), 2),
                "generation_tps": round(timings.get("predicted_per_second", 0.0), 2),
                "prompt_tokens": timings.get("prompt_n", 0),
                "completion_tokens": gen_toks,
                "thinking_tokens_count": think_toks,
                "content_tokens_count": content_toks,
                "total_wall_time_sec": round(wall, 2),
                "finish_reason": finish_reason,
                "completed_within_budget": finish_reason == "stop",
                "quality_check": qual,
                "energy": ed,
                "tokens_per_joule_soc": round(gen_toks / soc_j, 3) if soc_j > 0 else 0.0,
                "tokens_per_joule_sys": round(gen_toks / sys_j, 3) if sys_j > 0 else 0.0,
                "tokens_per_joule_psu": round(gen_toks / psu_j, 3) if psu_j > 0 else 0.0,
                "reasoning_preview": rc[:240],
                "content": ct,
            }
            print(
                f"  [{pname}] {finish_reason} pp={timings.get('prompt_per_second', 0):.1f} "
                f"tg={timings.get('predicted_per_second', 0):.2f} think={think_toks} cont={content_toks} "
                f"gen={gen_toks} wall={wall:.2f}s | SOC={soc_j:.1f}J ({ed['SOC']['avg_power_w']:.1f}W) "
                f"SYS={sys_j:.1f}J ({ed['SYSTEM']['avg_power_w']:.1f}W) "
                f"CPU={cpu_j:.1f}J GPU={gpu_j:.1f}J NPU={npu_j:.1f}J | pass={qual['passed']}",
                flush=True,
            )
            if on_progress:
                out_cfg["peak_ram_gb"] = round(peak_gb, 2)
                on_progress(out_cfg)
        out_cfg["thermal_end_c"] = bae.read_thermal_c()
        out_cfg["ok"] = True
    except Exception as e:
        out_cfg["error"] = str(e)
        print(f"  ERROR: {e}", flush=True)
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
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
        log_f.close()
        time.sleep(3.0)

    out_cfg["peak_ram_gb"] = round(peak_gb, 2)
    reallocs = []
    errors = []
    if os.path.exists(log_p):
        with open(log_p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                ll = line.lower()
                if "graph reallocs" in ll:
                    reallocs.append(line.strip())
                if any(k in ll for k in ["dspqueue", "remap", "fastrpc", "mmap failed"]):
                    errors.append(line.strip())
    out_cfg["graph_realloc_lines"] = reallocs
    out_cfg["htp_warnings"] = errors[:20]
    return out_cfg


def write_md(data, path):
    idle = data["idle_baseline"]["avg_power_w"]
    lines = [
        "# Snapdragon X2 Elite Extreme — Dory 2.0 4B (`Q4_K_M`) Agentic Energy Benchmark (`max_tokens=2048`)",
        "",
        f"- **Date**: {data['date']}",
        f"- **Host Commit**: `{data['commit']}` (`wt-dory2`, `0` changes in `ggml/`, square-padded GDN `64×32 -> 64×64`)",
        f"- **Model**: `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` (`ctx={data['ctx_size']}`, `max_tokens={data['max_tokens']}`, `temp=1.0`, `top_p=0.95`, `seed={data['seed']}`, `per_loop` KV)",
        f"- **HTP Env**: `GGML_HEXAGON_OPBATCH=512`, `GGML_HEXAGON_VTCM_SIZE=8M`, `-t 4 -tb 4 --poll 0` (cuts CPU from `21.0 W` to `9.2 W` and boosts `k=1` from `24.1` to `33.5 t/s`)",
        f"- **Idle Baseline**: `SOC={idle.get('SOC', 0):.2f} W`, `SYSTEM={idle.get('SYSTEM', 0):.2f} W`, `CPU={idle.get('CPU_TOTAL', 0):.2f} W`, `GPU={idle.get('GPU', 0):.2f} W`, `NPU={idle.get('NPU', 0):.2f} W`, `MEM={idle.get('MEMORY', 0):.2f} W`",
        "",
        "## Aggregate Summary (5 Agentic Tasks)",
        "",
        "| Config | Backend | k | Done | Qual | Avg PP | Avg TG | Tot Think | Tot Cont | Tot Gen | Wall (s) | Avg SOC (W) | Avg SYS (W) | Tot SOC (J) | Tot SYS (J) | J/tok SOC | J/tok SYS | Peak RAM (GB) |",
        "| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["runs"]:
        s = r.get("summary")
        if not s:
            lines.append(f"| {r['label']} | {r['backend_profile']} | {r['num_loops']} | FAIL | - | - | - | - | - | - | - | - | - | - | - | - | - | {r.get('peak_ram_gb', 0):.2f} |")
            continue
        gen = max(s["total_gen_tokens"], 1)
        lines.append(
            f"| {r['label']} | {r['backend_profile']} | {r['num_loops']} | "
            f"{s['tasks_stopped']}/{s['tasks_total']} | {s['tasks_quality_pass']}/{s['tasks_total']} | "
            f"{s['avg_pp_tps']:.1f} | {s['avg_tg_tps']:.2f} | "
            f"{s['total_think_tokens']} | {s['total_content_tokens']} | {s['total_gen_tokens']} | {s['total_wall_s']:.1f} | "
            f"{s['avg_power_w']['SOC']:.2f} | {s['avg_power_w']['SYSTEM']:.2f} | "
            f"{s['total_energy_j']['SOC']:.1f} | {s['total_energy_j']['SYSTEM']:.1f} | "
            f"{s['total_energy_j']['SOC']/gen:.3f} | {s['total_energy_j']['SYSTEM']/gen:.3f} | "
            f"{s['peak_ram_gb']:.2f} |"
        )
    lines += [
        "",
        "## Per-Rail Average Power (W) & Total Energy (J)",
        "",
        "| Config | CPU_TOT (W/J) | GPU (W/J) | NPU (W/J) | MEMORY (W/J) | INFRA (W/J) | SOC (W/J) | SYSTEM (W/J) | Wh (5 tasks, SYS) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["runs"]:
        s = r.get("summary")
        if not s:
            continue
        pw, ej = s["avg_power_w"], s["total_energy_j"]
        lines.append(
            f"| {r['label']} | {pw['CPU_TOTAL']:.2f}/{ej['CPU_TOTAL']:.0f} | "
            f"{pw['GPU']:.2f}/{ej['GPU']:.0f} | {pw['NPU']:.2f}/{ej['NPU']:.0f} | "
            f"{pw['MEMORY']:.2f}/{ej['MEMORY']:.0f} | {pw['INFRA']:.2f}/{ej['INFRA']:.0f} | "
            f"{pw['SOC']:.2f}/{ej['SOC']:.0f} | {pw['SYSTEM']:.2f}/{ej['SYSTEM']:.0f} | "
            f"{s['wh_per_5_tasks_sys']:.4f} |"
        )
    lines += [
        "",
        "## Per-Task Breakdown",
        "",
        "| Config | Task | Finish | Qual | PP | TG | Think | Cont | Gen | Wall (s) | SOC (J) | SYS (J) | NPU (J) | Avg SYS (W) |",
        "| --- | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["runs"]:
        for pn, pm in r.get("prompts", {}).items():
            ed = pm["energy"]
            lines.append(
                f"| {r['label']} | {pn} | {pm['finish_reason']} | {'OK' if pm['quality_check']['passed'] else 'FAIL'} | "
                f"{pm['prompt_eval_tps']:.1f} | {pm['generation_tps']:.2f} | {pm['thinking_tokens_count']} | "
                f"{pm['content_tokens_count']} | {pm['completion_tokens']} | {pm['total_wall_time_sec']:.2f} | "
                f"{ed['SOC']['energy_j']:.1f} | {ed['SYSTEM']['energy_j']:.1f} | {ed['NPU']['energy_j']:.1f} | "
                f"{ed['SYSTEM']['avg_power_w']:.2f} |"
            )
    lines += ["", "## Load Time, Reallocs & HTP Warnings", ""]
    for r in data["runs"]:
        le = r.get("load_energy", {})
        lines.append(
            f"- **{r['label']}**: load=`{r.get('load_wall_s', 0):.1f}s` / `{le.get('SYSTEM', {}).get('energy_j', 0):.1f} J` (SYS), "
            f"realloc_lines={len(r.get('graph_realloc_lines', []))}, htp_warnings={len(r.get('htp_warnings', []))}"
        )
        if r.get("graph_realloc_lines"):
            lines.append(f"  - last: `{r['graph_realloc_lines'][-1]}`")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    htp_base = ["-dev", "HTP0", "-ngl", "999", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-t", "4", "-tb", "4", "--poll", "0"]
    cpu_base = ["-dev", "none", "-ngl", "0"]
    configs = [
        {"label": "dory2_k1_htp", "backend_profile": "HTP0 (-t 4 --poll 0)", "num_loops": 1, "htp_env": True, "args": htp_base + ["--override-kv", "dory2.num_loops=int:1"]},
        {"label": "dory2_k2_htp", "backend_profile": "HTP0 (-t 4 --poll 0)", "num_loops": 2, "htp_env": True, "args": htp_base + ["--override-kv", "dory2.num_loops=int:2"]},
        {"label": "dory2_k3_htp", "backend_profile": "HTP0 (-t 4 --poll 0)", "num_loops": 3, "htp_env": True, "args": htp_base + ["--override-kv", "dory2.num_loops=int:3"]},
        {"label": "dory2_k4_htp", "backend_profile": "HTP0 (-t 4 --poll 0)", "num_loops": 4, "htp_env": True, "args": htp_base + ["--override-kv", "dory2.num_loops=int:4"]},
        {"label": "dory2_k1_cpu", "backend_profile": "CPU", "num_loops": 1, "htp_env": False, "args": cpu_base + ["--override-kv", "dory2.num_loops=int:1"]},
        {"label": "dory2_k4_cpu", "backend_profile": "CPU", "num_loops": 4, "htp_env": False, "args": cpu_base + ["--override-kv", "dory2.num_loops=int:4"]},
    ]
    json_p = os.path.join(REPORTS, "dory2_agentic_2048_energy_t4.json")
    md_p = os.path.join(REPORTS, "dory2_agentic_2048_energy_t4.md")

    wanted = {a for a in sys.argv[1:] if not a.startswith("--")}
    if wanted:
        configs = [c for c in configs if c["label"] in wanted]

    idle_baseline = bae.measure_idle_baseline(8.0)
    idle_w = idle_baseline["avg_power_w"]

    def save_snapshot(runs_list):
        data = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "commit": COMMIT,
            "model": MODEL,
            "ctx_size": bae.CTX_SIZE,
            "max_tokens": bae.MAX_TOKENS,
            "seed": bae.SEED,
            "idle_baseline": idle_baseline,
            "runs": runs_list,
        }
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        write_md(data, md_p)

    all_runs = []
    for c in configs:
        def _prog(partial):
            save_snapshot(all_runs + [partial])
        r = run_dory_config(c, idle_w, on_progress=_prog)
        r["summary"] = bae.summarize_config(r)
        all_runs.append(r)
        if r["summary"]:
            s = r["summary"]
            print(
                f"  >> SUMMARY {c['label']}: done={s['tasks_stopped']}/{s['tasks_total']} "
                f"qual={s['tasks_quality_pass']}/{s['tasks_total']} tg={s['avg_tg_tps']:.2f} "
                f"think={s['total_think_tokens']} gen={s['total_gen_tokens']} wall={s['total_wall_s']:.1f}s "
                f"SOC={s['total_energy_j']['SOC']:.1f}J SYS={s['total_energy_j']['SYSTEM']:.1f}J avgSYS={s['avg_power_w']['SYSTEM']:.1f}W",
                flush=True,
            )
        save_snapshot(all_runs)
        time.sleep(2.0)

    print(f"\nDONE! Saved {json_p} and {md_p}", flush=True)


if __name__ == "__main__":
    main()
