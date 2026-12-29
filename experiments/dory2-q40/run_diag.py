import argparse
import collections
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

DEFAULT_EXP_DIR = Path(__file__).resolve().parent
ROOT = DEFAULT_EXP_DIR.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_agentic_energy as bae

DEFAULT_BIN_DIR = Path.home() / "llama-cpp" / "llama-bin-plugin-arm64"
DEFAULT_PORT = 18122


def run_diag(
    model_path,
    label,
    prompt="Explain in one sentence what a cache line is.",
    n_gen=8,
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
    log_path = str(exp_dir / f"diag_{label}.log")
    json_path = str(exp_dir / f"diag_{label}.json")

    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = bin_dir
    env["GGML_HEXAGON_OPBATCH"] = str(opbatch)
    env["GGML_HEXAGON_VTCM_SIZE"] = str(vtcm_size)
    env["GGML_HEXAGON_VERBOSE"] = "1"
    env["GGML_HEXAGON_PROFILE"] = "1"

    cmd = [
        os.path.join(bin_dir, "llama-server.exe"),
        "-m", str(model_path),
        "--port", str(port),
        "--host", "127.0.0.1",
        "-c", str(ctx),
        "-np", "1",
        "-lv", "5",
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

    print(f"=== DIAG {label}: {model_path} (n_gen={n_gen}) ===", flush=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd=bin_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            if not bae.wait_health(port, timeout_s=180):
                raise RuntimeError("Server did not become healthy")
            load_s = time.time() - t0
            body = json.dumps({
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": n_gen,
                "seed": 42,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read().decode("utf-8"))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
                proc.wait(timeout=10)

    # Parse diagnostic log
    buf_sizes = {}
    fallback_lines = []
    unsupported_ops = collections.Counter()
    rt_repack_count = 0
    rt_repack_by_type = collections.Counter()
    prof_ops = []  # (is_opbatch, op, usec, cycles, mhz, raw)
    prof_batches = []
    graph_splits = []
    mem_breakdown = []
    htp_warnings = []
    hwinfo = None
    power_mode = None
    realloc_lines = []

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            ls = line.strip()
            if "hwinfo:" in ls:
                hwinfo = ls
            if "power mode:" in ls:
                power_mode = ls
            m = re.search(r"load_tensors:\s+(CPU|HTP0|HTP0-HOST)\s+model buffer size =\s+([\d.]+)\s+MiB", ls)
            if m:
                buf_sizes[m.group(1)] = float(m.group(2))
            if "cannot be used with" in ls or "done_getting_tensors:" in ls:
                fallback_lines.append(ls)
            if "supports-op" in ls and "|no" in ls:
                m2 = re.search(r"supports-op\s+([^|\s]+)", ls)
                if m2:
                    unsupported_ops[m2.group(1)] += 1
            if "rt-repack" in ls:
                rt_repack_count += 1
                m3 = re.search(r"\|([a-z0-9_]+)\|", ls)
                if m3:
                    rt_repack_by_type[m3.group(1)] += 1
            if "profile-op" in ls:
                m4 = re.search(r"profile-op\s+([^|\s]+)\|.*usec\s+(\d+)\s+cycles\s+(\d+)\s+start\s+(\d+)\s+mhz\s+([\d.]+)", ls)
                if m4:
                    opname = m4.group(1)
                    usec = int(m4.group(2))
                    cycles = int(m4.group(3))
                    start = int(m4.group(4))
                    mhz = float(m4.group(5))
                    if opname == "OPBATCH":
                        m5 = re.search(r"n-ops\s+(\d+)", ls)
                        nops = int(m5.group(1)) if m5 else 0
                        prof_batches.append({"n_ops": nops, "usec": usec, "cycles": cycles, "start": start, "mhz": mhz})
                    else:
                        # extract weight type if present
                        prof_ops.append({"op": opname, "usec": usec, "cycles": cycles, "start": start, "mhz": mhz, "line": ls})
            if "memory breakdown" in ls or "|   - HTP0" in ls or "|   - Host" in ls or "|   - CPU" in ls:
                mem_breakdown.append(ls)
            if "graph reallocs" in ls:
                realloc_lines.append(ls)
            if any(k in ls.lower() for k in ["dspqueue", "fastrpc", "mmap failed", "remap failed"]):
                htp_warnings.append(ls)
            if "graph splits" in ls or "n_splits" in ls:
                graph_splits.append(ls)

    # Identify steady-state decode OPBATCHes (skip initial prompt-eval batches and final batch if tiny)
    # Group ops into batches using start/usec? Or simpler: look at OPBATCH list!
    # Every decode token invokes either 1 OPBATCH (no CPU fallback) or multiple OPBATCHes (CPU fallback).
    batch_summary = prof_batches
    # Sum ops across decode tokens: in dory2 with n_gen=8, prompt eval is the first token(s),
    # and decode tokens are the repeated batches at the end. We'll inspect exact batch sizes & counts.
    op_totals_all = collections.defaultdict(lambda: [0, 0, 0])  # count, usec, cycles
    for po in prof_ops:
        op_totals_all[po["op"]][0] += 1
        op_totals_all[po["op"]][1] += po["usec"]
        op_totals_all[po["op"]][2] += po["cycles"]

    timings = resp.get("timings", {})
    msg = resp["choices"][0]["message"]

    n_opbatches = len(prof_batches)
    n_pred = timings.get("predicted_n", 0)

    result = {
        "label": label,
        "model_path": str(model_path),
        "cmd": " ".join(cmd),
        "load_s": round(load_s, 2),
        "hwinfo": hwinfo,
        "power_mode": power_mode,
        "buffer_sizes_mib": buf_sizes,
        "fallback_lines": fallback_lines,
        "unsupported_ops": dict(unsupported_ops.most_common()),
        "rt_repack_count": rt_repack_count,
        "rt_repack_by_type": dict(rt_repack_by_type),
        "timings": timings,
        "n_opbatches": n_opbatches,
        "opbatches": batch_summary,
        "op_totals_all_ops_ms": {k: {"count": v[0], "usec": v[1], "cycles": v[2]} for k, v in sorted(op_totals_all.items(), key=lambda x: -x[1][1])},
        "mem_breakdown": mem_breakdown,
        "realloc_lines": realloc_lines,
        "htp_warnings": htp_warnings[:20],
        "graph_splits": graph_splits,
        "output_reasoning": msg.get("reasoning_content", ""),
        "output_content": msg.get("content", ""),
        "log_path": log_path,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"  buffers MiB: {buf_sizes}")
    print(f"  fallbacks: {len(fallback_lines)} -> {fallback_lines[:5]}")
    print(f"  unsupported_ops: {dict(unsupported_ops.most_common(15))}")
    print(f"  rt_repack: {rt_repack_count} ({dict(rt_repack_by_type)})")
    print(f"  timings: pp={timings.get('prompt_per_second', 0):.2f} t/s ({timings.get('prompt_n', 0)} tok), tg={timings.get('predicted_per_second', 0):.2f} t/s ({n_pred} tok)")
    print(f"  n_opbatches={n_opbatches} (batches={[(b['n_ops'], round(b['usec']/1000, 2), round(b['mhz'], 1)) for b in prof_batches]})")
    print(f"  reallocs: {realloc_lines}")
    print(f"  saved: {json_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-gen", type=int, default=8)
    ap.add_argument("--prompt", default="Explain in one sentence what a cache line is.")
    ap.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_EXP_DIR))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--num-loops", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--opbatch", type=int, default=512)
    ap.add_argument("--vtcm-size", default="8M")
    args = ap.parse_args()
    run_diag(
        args.model,
        args.label,
        prompt=args.prompt,
        n_gen=args.n_gen,
        bin_dir=args.bin_dir,
        out_dir=args.out_dir,
        port=args.port,
        num_loops=args.num_loops,
        ctx=args.ctx,
        threads=args.threads,
        opbatch=args.opbatch,
        vtcm_size=args.vtcm_size,
    )
