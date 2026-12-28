import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser("~")
DST = os.environ.get("LLAMA_STAGING_DIR", os.path.join(ROOT, "staging-bin"))
BLD_DL = os.path.join(ROOT, "wt-plugin-abi", "build-dl", "bin")
ORACLE = os.path.join(ROOT, "wt-ref-oracle", "build-cpu", "bin")
PT_DLL = os.path.join(ROOT, "plugins", "passthrough_qwen4", "build", "passthrough_qwen4.dll")
LQ_DLL = os.path.join(ROOT, "plugins", "looped_qwen4", "build", "looped_qwen4.dll")
MODEL = os.environ.get("QWEN4_MODEL", os.path.join(HOME, ".cache", "geniex", "models", "bartowski", "Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_0.gguf"))
ADAPTER = os.path.join(ROOT, "adapters", "looped-qwen4-loop.gguf")
REPORTS = os.path.join(ROOT, "reports")

FIVE_PROMPTS = [
    ("coding", "Write a concise Python function to check whether a binary tree is height-balanced."),
    ("bugfix", "This Python code raises IndexError on empty list: `def last(xs): return xs[len(xs)-1]`. Fix it cleanly."),
    ("tool_calling", "You have a tool `get_weather(city: str)`. Explain in one sentence which argument to pass for Rome, Italy, then emit JSON {\"tool\":\"get_weather\",\"args\":{\"city\":\"Rome\"}}."),
    ("multistep_reasoning", "A train leaves A at 08:00 at 60 km/h. Another leaves B (300 km away) at 09:00 at 90 km/h toward A. When do they meet?"),
    ("algorithm", "Give the time and space complexity of merge sort and explain why it is stable."),
]


def wait_health(port, timeout_s=120):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def chat(port, messages, max_tokens=64, temperature=0, seed=42):
    body = json.dumps({
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read().decode("utf-8"))


def run_server(bin_dir, extra_args, fn, port=18091, log_path=None):
    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = bin_dir
    cmd = [os.path.join(bin_dir, "llama-server.exe"), "-m", MODEL, "--port", str(port), "--host", "127.0.0.1"] + extra_args
    log_f = open(log_path, "w", encoding="utf-8", errors="replace") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, cwd=bin_dir, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        if not wait_health(port, timeout_s=180):
            raise RuntimeError(f"Server failed to become healthy: {' '.join(cmd)}")
        return fn(port)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        if log_path:
            log_f.close()


def extract_text(resp):
    msg = resp["choices"][0]["message"]
    rc = msg.get("reasoning_content") or ""
    ct = msg.get("content") or ""
    return rc + "|||" + ct


def phase3_multiturn():
    def multiturn(port):
        msgs = [{"role": "user", "content": "Define a 2-field dataclass Point(x, y) in Python."}]
        outs = []
        r1 = chat(port, msgs, max_tokens=48)
        outs.append(extract_text(r1))
        msgs.append({"role": "assistant", "content": r1["choices"][0]["message"].get("content") or "ok"})
        msgs.append({"role": "user", "content": "Now add a method distance_to_origin returning float."})
        r2 = chat(port, msgs, max_tokens=48)
        outs.append(extract_text(r2))
        return outs

    base = run_server(DST, ["-dev", "none", "-ngl", "0", "-c", "2048"], multiturn, port=18091)
    pt = run_server(DST, ["-dev", "none", "-ngl", "0", "-c", "2048", "--graph-plugin", PT_DLL], multiturn, port=18092)
    res = {
        "turn1_exact": base[0] == pt[0],
        "turn2_exact": base[1] == pt[1],
        "base": base,
        "passthrough": pt,
    }
    print(json.dumps({"phase3_multiturn": {"turn1_exact": res["turn1_exact"], "turn2_exact": res["turn2_exact"]}}, indent=2))
    out_p = os.path.join(REPORTS, "phase3_gate.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    if not (res["turn1_exact"] and res["turn2_exact"]):
        print("MISMATCH:", json.dumps(res, indent=2))
        sys.exit(1)


def phase4_cpu_parity():
    def eval_prompts(port):
        out = {}
        for name, p in FIVE_PROMPTS:
            r = chat(port, [{"role": "user", "content": p}], max_tokens=64)
            out[name] = extract_text(r)
        return out

    # 1. Stock vs looped T=1 on staging-bin (GenieX Clang 22.1.3 ggml-cpu.dll)
    stock_staging = run_server(DST, ["-dev", "none", "-ngl", "0", "-c", "2048"], eval_prompts, port=18101)
    t1_args = ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=1"]
    loop1_staging = run_server(DST, ["-dev", "none", "-ngl", "0", "-c", "2048"] + t1_args, eval_prompts, port=18102,
                               log_path=os.path.join(REPORTS, "p4_cpu_t1.log"))
    t1_matches = {k: (stock_staging[k] == loop1_staging[k]) for k in stock_staging}

    # 2. Oracle (4066b9d40 --loop 3) vs looped T=3 on build-dl (same Clang 19.1.5 ggml-cpu.dll) AND staging-bin
    oracle_t3 = run_server(ORACLE, ["-dev", "none", "-ngl", "0", "-c", "2048", "--loop-file", ADAPTER, "--loop", "3"],
                           eval_prompts, port=18103, log_path=os.path.join(REPORTS, "p4_oracle_t3.log"))
    t3_args = ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=3,bridge_device=cpu"]
    loop3_blddl = run_server(BLD_DL, ["-dev", "none", "-ngl", "0", "-c", "2048"] + t3_args,
                             eval_prompts, port=18104, log_path=os.path.join(REPORTS, "p4_blddl_t3.log"))
    loop3_staging = run_server(DST, ["-dev", "none", "-ngl", "0", "-c", "2048"] + t3_args,
                               eval_prompts, port=18105, log_path=os.path.join(REPORTS, "p4_staging_t3.log"))

    t3_vs_oracle_blddl = {k: (oracle_t3[k] == loop3_blddl[k]) for k in oracle_t3}
    t3_vs_oracle_staging = {k: (oracle_t3[k] == loop3_staging[k]) for k in oracle_t3}

    summary = {
        "t1_vs_stock_staging_exact": t1_matches,
        "t3_blddl_vs_oracle_exact": t3_vs_oracle_blddl,
        "t3_staging_vs_oracle_exact": t3_vs_oracle_staging,
        "samples": {
            k: {
                "stock_staging": stock_staging[k],
                "loop1_staging": loop1_staging[k],
                "oracle_t3": oracle_t3[k],
                "loop3_blddl": loop3_blddl[k],
                "loop3_staging": loop3_staging[k],
            } for k, _ in FIVE_PROMPTS
        },
    }
    with open(os.path.join(REPORTS, "phase4_cpu_parity.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({
        "t1_vs_stock_staging_exact": t1_matches,
        "t3_blddl_vs_oracle_exact": t3_vs_oracle_blddl,
        "t3_staging_vs_oracle_exact": t3_vs_oracle_staging,
    }, indent=2))


def phase4_hybrid_stability():
    # Validate hot-swap (passthrough, loop T=1, T=2, T=3) and 3 consecutive load/unload cycles at ctx=49152 for T=3
    results = []
    configs = [
        ("passthrough", PT_DLL, "", 4096),
        ("loop_T1", LQ_DLL, f"file={ADAPTER},passes=1", 4096),
        ("loop_T2_auto", LQ_DLL, f"file={ADAPTER},passes=2,bridge_device=auto", 4096),
        ("loop_T3_auto_49k_c1", LQ_DLL, f"file={ADAPTER},passes=3,bridge_device=auto", 49152),
        ("loop_T3_auto_49k_c2", LQ_DLL, f"file={ADAPTER},passes=3,bridge_device=auto", 49152),
        ("loop_T3_auto_49k_c3", LQ_DLL, f"file={ADAPTER},passes=3,bridge_device=auto", 49152),
    ]
    for label, dll, args, ctx in configs:
        log_p = os.path.join(REPORTS, f"p4_hyb_{label}.log")
        extra = ["-dev", "HTP0,GPUOpenCL", "-ts", "95,5", "-ngl", "99", "-c", str(ctx), "--graph-plugin", dll]
        if args:
            extra += ["--graph-plugin-args", args]
        t0 = time.time()
        err = None
        out = None
        tps = None
        try:
            def probe(port):
                r = chat(port, [{"role": "user", "content": "Say hello and compute 17 * 23."}], max_tokens=64)
                return r
            r = run_server(DST, extra, probe, port=18110, log_path=log_p)
            out = extract_text(r)
            tps = r.get("timings", {}).get("predicted_per_second")
        except Exception as e:
            err = str(e)
        wall = time.time() - t0
        # Check log for HTP mapping errors/warnings
        log_issues = []
        if os.path.exists(log_p):
            txt = open(log_p, "r", encoding="utf-8", errors="replace").read()
            for line in txt.splitlines():
                if any(w in line.lower() for w in ["alloc failed", "mmap failed", "fastrpc", "error", "bridge buffer", "overrode memory"]):
                    log_issues.append(line.strip())
        results.append({
            "label": label,
            "ctx": ctx,
            "ok": err is None,
            "error": err,
            "gen_tps": tps,
            "wall_sec": round(wall, 2),
            "output_head": out[:200] if out else None,
            "log_notes": log_issues[:20],
        })
        print(f"[{label}] ok={err is None} tps={tps} wall={wall:.1f}s err={err}")
        if log_issues:
            for ln in log_issues[:6]:
                print("  LOG:", ln)
    with open(os.path.join(REPORTS, "phase4_hybrid_stability.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "p3_multiturn":
        phase3_multiturn()
    elif mode == "p4_cpu":
        phase4_cpu_parity()
    elif mode == "p4_hyb":
        phase4_hybrid_stability()
    else:
        raise ValueError(mode)
