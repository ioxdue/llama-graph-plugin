import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser("~")
DST = os.environ.get("LLAMA_STAGING_DIR", os.path.join(ROOT, "staging-bin"))
PT_DLL = os.path.join(ROOT, "plugins", "passthrough_qwen4", "build", "passthrough_qwen4.dll")
LQ_DLL = os.path.join(ROOT, "plugins", "looped_qwen4", "build", "looped_qwen4.dll")
MODEL = os.environ.get("QWEN4_MODEL", os.path.join(HOME, ".cache", "geniex", "models", "bartowski", "Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_0.gguf"))
ADAPTER = os.path.join(ROOT, "adapters", "looped-qwen4-loop.gguf")
REPORTS = os.path.join(ROOT, "reports")
COMMIT = "223a76a1f31bb95728a96ea5278a11c5f469a9c3"

PROMPTS = {
    "A_agentic_bugfix_tool": (
        "You are a coding agent with tools `read_file(path)` and `edit_file(path, old, new)`. "
        "A Python LRU cache fails tests when `capacity == 0` because `put()` inserts before checking capacity "
        "and `popitem()` raises `KeyError`. Also `get()` mutates order during iteration in a helper. "
        "Briefly diagnose both bugs, show the exact minimal fix for `put()` and `get()`, and emit one JSON tool call "
        "to apply the fix to `lru.py`."
    ),
    "B_open_algorithm": (
        "Design an O(N log N) algorithm to find the length and one concrete sequence of the Longest Increasing "
        "Subsequence (LIS) where ties break toward the lexicographically smallest sequence. Prove correctness briefly "
        "and provide clean Python code."
    ),
}

MAX_TOKENS = 512
CTX_SIZE = 4096
SEED = 42


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_psapi = ctypes.windll.psapi
_k32 = ctypes.windll.kernel32


def get_peak_ws_gb(pid):
    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_VM_READ = 0x0010
    h = _k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        return 0.0
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if _psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 ** 3)
        return 0.0
    finally:
        _k32.CloseHandle(h)


def wait_health(port, timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def count_tokens(port, text):
    if not text:
        return 0
    body = json.dumps({"content": text}).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return len(json.loads(r.read().decode("utf-8")).get("tokens", []))
    except Exception:
        return -1


def run_config(cfg):
    label = cfg["label"]
    port = 18120
    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = DST
    if cfg.get("sched_debug"):
        env["GGML_SCHED_DEBUG"] = "1"
    log_p = os.path.join(REPORTS, f"bench_{label}.log")
    cmd = [
        os.path.join(DST, "llama-server.exe"),
        "-m", MODEL,
        "--port", str(port),
        "--host", "127.0.0.1",
        "-c", str(CTX_SIZE),
        "-lv", "3",
    ] + cfg["args"]
    print(f"\n=== Running {label}: {' '.join(cfg['args'])} ===", flush=True)
    log_f = open(log_p, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=DST, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    peak_gb = 0.0
    stop_poll = threading.Event()

    def poll_mem():
        nonlocal peak_gb
        while not stop_poll.is_set():
            v = get_peak_ws_gb(proc.pid)
            if v > peak_gb:
                peak_gb = v
            time.sleep(0.25)

    t_mem = threading.Thread(target=poll_mem, daemon=True)
    t_mem.start()
    out_cfg = {
        "label": label,
        "cmd": " ".join(cmd),
        "backend_profile": cfg["backend_profile"],
        "bridge_device": cfg.get("bridge_device", "none"),
        "ok": False,
        "error": None,
        "prompts": {},
    }
    try:
        if not wait_health(port, timeout_s=180):
            raise RuntimeError("Server did not become healthy within 180s")
        for pname, ptxt in PROMPTS.items():
            t0 = time.time()
            body = json.dumps({
                "messages": [{"role": "user", "content": ptxt}],
                "temperature": 0,
                "seed": SEED,
                "max_tokens": MAX_TOKENS,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read().decode("utf-8"))
            wall = time.time() - t0
            msg = resp["choices"][0]["message"]
            rc = msg.get("reasoning_content") or ""
            ct = msg.get("content") or ""
            timings = resp.get("timings", {})
            think_toks = count_tokens(port, rc)
            out_cfg["prompts"][pname] = {
                "prompt_eval_tps": round(timings.get("prompt_per_second", 0.0), 2),
                "generation_tps": round(timings.get("predicted_per_second", 0.0), 2),
                "prompt_tokens": timings.get("prompt_n", 0),
                "completion_tokens": timings.get("predicted_n", 0),
                "thinking_tokens_count": think_toks,
                "total_wall_time_sec": round(wall, 2),
                "finish_reason": resp["choices"][0].get("finish_reason"),
                "reasoning_preview": rc[:240],
                "content_preview": ct[:240],
            }
            print(
                f"  [{pname}] pp={out_cfg['prompts'][pname]['prompt_eval_tps']} t/s "
                f"tg={out_cfg['prompts'][pname]['generation_tps']} t/s "
                f"think={think_toks} total_gen={timings.get('predicted_n', 0)} wall={wall:.2f}s",
                flush=True,
            )
        out_cfg["ok"] = True
    except Exception as e:
        out_cfg["error"] = str(e)
        print(f"  ERROR: {e}", flush=True)
    finally:
        stop_poll.set()
        t_mem.join(timeout=2)
        v_end = get_peak_ws_gb(proc.pid)
        if v_end > peak_gb:
            peak_gb = v_end
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()

    out_cfg["peak_ram_gb"] = round(peak_gb, 2)
    remap_warnings = []
    bridge_buf_line = None
    bridge_ops = []
    if os.path.exists(log_p):
        with open(log_p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                ll = line.lower()
                if any(k in ll for k in ["remap", "htp_session", "buffer size exceed", "window", "fastrpc", "mmap failed"]):
                    remap_warnings.append(line.strip())
                if "allocated" in ll and "bridge buffer" in ll:
                    bridge_buf_line = line.strip()
                if cfg.get("sched_debug") and any(k in line for k in ["loop3.entry", "loop3_mix", "loop_entry", "loop_mix"]):
                    bridge_ops.append(line.strip())
    out_cfg["htp_session_buffer_remap_warnings"] = remap_warnings[:30]
    out_cfg["bridge_buffer_log"] = bridge_buf_line
    if cfg.get("sched_debug"):
        out_cfg["bridge_ops_backend_assignment"] = bridge_ops[:60]
    return out_cfg


def write_markdown(data, path):
    lines = [
        "# Snapdragon X2 Elite Extreme — llama-graph-plugin Benchmark Results",
        "",
        f"- **Date**: {data['date']}",
        f"- **Host Commit**: `{data['commit']}`",
        f"- **Model**: `Qwen4-35B-A3B-Q4_0.gguf` (`ctx={data['ctx_size']}`, `max_tokens={data['max_tokens']}`, `temp=0`, `seed={data['seed']}`)",
        f"- **Adapter**: `looped-qwen4-loop.gguf` (v2.2, core `[12, 28)`, mixers `[15, 19, 23, 27]`, LoopCD=0.0)",
        "",
        "| Config | Backend | Bridge | Prompt | PP t/s | TG t/s | Think tok | Gen tok | Wall (s) | Peak RAM (GB) | Status |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in data["runs"]:
        if not r["ok"]:
            lines.append(f"| {r['label']} | {r['backend_profile']} | {r['bridge_device']} | - | - | - | - | - | - | {r['peak_ram_gb']} | FAIL: {r['error']} |")
            continue
        for pn, pm in r["prompts"].items():
            lines.append(
                f"| {r['label']} | {r['backend_profile']} | {r['bridge_device']} | {pn} | "
                f"{pm['prompt_eval_tps']:.2f} | {pm['generation_tps']:.2f} | {pm['thinking_tokens_count']} | "
                f"{pm['completion_tokens']} | {pm['total_wall_time_sec']:.2f} | {r['peak_ram_gb']:.2f} | OK |"
            )
    lines.append("")
    lines.append("## Overhead Check (stock vs passthrough, HTP0,GPUOpenCL 95,5)")
    if data.get("overhead_check"):
        lines.append(f"```json\n{json.dumps(data['overhead_check'], indent=2)}\n```")
    lines.append("")
    lines.append("## Bridge Buffer & HTP Remap Notes")
    for r in data["runs"]:
        lines.append(f"- **{r['label']}**: buffer=`{r.get('bridge_buffer_log')}`, warnings={len(r.get('htp_session_buffer_remap_warnings', []))}")
        if r.get("bridge_ops_backend_assignment"):
            lines.append(f"  - Sample `GGML_SCHED_DEBUG=1` bridge assignments ({len(r['bridge_ops_backend_assignment'])} captured):")
            for op_l in r["bridge_ops_backend_assignment"][:12]:
                lines.append(f"    - `{op_l}`")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    hyb = ["-dev", "HTP0,GPUOpenCL", "-ts", "95,5", "-ngl", "99"]
    cpu = ["-dev", "none", "-ngl", "0"]
    configs = [
        {"label": "stock_hyb", "backend_profile": "HTP0,GPUOpenCL 95,5", "args": hyb},
        {"label": "passthrough_hyb", "backend_profile": "HTP0,GPUOpenCL 95,5", "args": hyb + ["--graph-plugin", PT_DLL]},
        {"label": "loop_T1_hyb", "backend_profile": "HTP0,GPUOpenCL 95,5", "args": hyb + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=1"]},
        {"label": "loop_T2_hyb_gpu", "backend_profile": "HTP0,GPUOpenCL 95,5", "bridge_device": "gpu", "args": hyb + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=2,bridge_device=gpu"]},
        {"label": "loop_T3_hyb_htp", "backend_profile": "HTP0,GPUOpenCL 95,5", "bridge_device": "htp", "sched_debug": True, "args": hyb + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=3,bridge_device=htp"]},
        {"label": "loop_T3_hyb_gpu", "backend_profile": "HTP0,GPUOpenCL 95,5", "bridge_device": "gpu", "sched_debug": True, "args": hyb + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=3,bridge_device=gpu"]},
        {"label": "loop_T3_hyb_cpu", "backend_profile": "HTP0,GPUOpenCL 95,5", "bridge_device": "cpu", "sched_debug": True, "args": hyb + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=3,bridge_device=cpu"]},
        {"label": "stock_cpu_ref", "backend_profile": "CPU", "args": cpu},
        {"label": "loop_T3_cpu_ref", "backend_profile": "CPU", "bridge_device": "cpu", "args": cpu + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=3,bridge_device=cpu"]},
    ]
    if len(sys.argv) > 1:
        wanted = set(sys.argv[1:])
        configs = [c for c in configs if c["label"] in wanted]

    runs = [run_config(c) for c in configs]
    by_label = {r["label"]: r for r in runs}
    overhead = {}
    if "stock_hyb" in by_label and "passthrough_hyb" in by_label and by_label["stock_hyb"]["ok"] and by_label["passthrough_hyb"]["ok"]:
        for pn in PROMPTS:
            s_tps = by_label["stock_hyb"]["prompts"][pn]["generation_tps"]
            p_tps = by_label["passthrough_hyb"]["prompts"][pn]["generation_tps"]
            pct = ((p_tps - s_tps) / s_tps * 100.0) if s_tps else 0.0
            overhead[pn] = {"stock_tps": s_tps, "passthrough_tps": p_tps, "delta_pct": round(pct, 2)}

    data = {
        "date": "2026-12-22",
        "commit": COMMIT,
        "model": MODEL,
        "adapter": ADAPTER,
        "ctx_size": CTX_SIZE,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "overhead_check": overhead,
        "runs": runs,
    }
    json_p = os.path.join(REPORTS, "snapdragon_benchmark_results.json")
    md_p = os.path.join(REPORTS, "snapdragon_benchmark_results.md")
    with open(json_p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    write_markdown(data, md_p)
    print(f"\nSaved {json_p} and {md_p}")


if __name__ == "__main__":
    main()
