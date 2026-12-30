import json
import math
import re
import subprocess
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
EXP_DIR = OUT_DIR.parent
ROOT = EXP_DIR.parents[1]
PPL_EXE = ROOT / "wt-dory2" / "build-dl" / "bin" / "llama-perplexity.exe"
MODELS = {
    "BF16": ROOT / "models" / "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf",
    "Q4_K_M": ROOT / "models" / "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf",
    "Q4_0-bf16": EXP_DIR / "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16.gguf",
    "Q4_0-bf16-prot": EXP_DIR / "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot.gguf",
}
LOGITS_DIR = OUT_DIR / "logits_k2"
LOGITS_DIR.mkdir(parents=True, exist_ok=True)
DOMAINS = ["code", "math", "general", "tools"]
CTX = 512
CHUNKS = 4
THREADS = 12
OVERRIDE = "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop"

def parse_metrics(text):
    res = {}
    def grab(name, pat):
        m = re.search(pat, text)
        if m:
            res[name] = float(m.group(1))
    grab("ppl_q", r"Mean PPL\(Q\)\s*:\s*([-\d.]+)")
    grab("ppl_base", r"Mean PPL\(base\)\s*:\s*([-\d.]+)")
    grab("ppl_ratio", r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([-\d.]+)")
    grab("ppl_corr", r"Cor\(ln\(PPL\(Q\)\), ln\(PPL\(base\)\)\):\s*([-\d.]+)")
    grab("kld_mean", r"Mean\s+KLD:\s*([-\d.]+)")
    grab("kld_err", r"Mean\s+KLD:\s*[-\d.]+\s*±\s*([-\d.]+)")
    grab("kld_max", r"Maximum KLD:\s*([-\d.]+)")
    grab("kld_p99", r"99\.0%\s+KLD:\s*([-\d.]+)")
    grab("kld_p95", r"95\.0%\s+KLD:\s*([-\d.]+)")
    grab("kld_median", r"Median\s+KLD:\s*([-\d.]+)")
    grab("same_top_p", r"Same top p:\s*([-\d.]+)")
    grab("rms_dp", r"RMS Δp\s*:\s*([-\d.]+)")
    m_ch = re.search(r"computing over (\d+) chunks", text)
    if m_ch:
        res["chunks"] = int(m_ch.group(1))
    return res

def run_cmd(cmd, log_path):
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    log_path.write_text(p.stdout, encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(map(str, cmd))}\nTail:\n{p.stdout[-1500:]}")
    return p.stdout, dt

summary = {"config": {"ctx": CTX, "chunks_per_domain": CHUNKS, "threads": THREADS, "override_kv": OVERRIDE}, "domains": {}}

for dom in DOMAINS:
    corpus = OUT_DIR / f"eval_{dom}.txt"
    base_logits = LOGITS_DIR / f"bf16_k2_{dom}.bin"
    print(f"\n=== DOMAIN: {dom} ===", flush=True)
    dom_res = {}

    if not base_logits.exists():
        cmd = [
            str(PPL_EXE), "-m", str(MODELS["BF16"]), "-f", str(corpus),
            "-c", str(CTX), "--chunks", str(CHUNKS), "-t", str(THREADS),
            "--override-kv", OVERRIDE, "--save-all-logits", str(base_logits),
        ]
        log_p = OUT_DIR / f"ppl_k2_BF16_{dom}.log"
        print(f"  [BF16 baseline] saving logits -> {base_logits.name}", flush=True)
        out, dt = run_cmd(cmd, log_p)
        m_ch = re.search(r"saving .*logits|chunks|Final estimate: PPL = ([-\d.]+)", out)
        m_ppl = re.search(r"Final estimate: PPL = ([-\d.]+)\s*\+/-\s*([-\d.]+)", out)
        m_nc = re.search(r"chunks\s*=\s*(\d+)|over (\d+) chunks|\b(\d+)/(\d+)", out)
        dom_res["BF16"] = {"time_s": round(dt, 2), "logits_bytes": base_logits.stat().st_size, "ppl_str": m_ppl.group(0) if m_ppl else ""}
        print(f"    done in {dt:.1f}s, logits={base_logits.stat().st_size/1024**2:.1f} MiB", flush=True)
    else:
        print(f"  [BF16 baseline] reusing {base_logits.name}", flush=True)
        dom_res["BF16"] = {"reused": True, "logits_bytes": base_logits.stat().st_size}

    for qname in ["Q4_K_M", "Q4_0-bf16", "Q4_0-bf16-prot"]:
        cmd = [
            str(PPL_EXE), "-m", str(MODELS[qname]), "-f", str(corpus),
            "-c", str(CTX), "--chunks", str(CHUNKS), "-t", str(THREADS),
            "--override-kv", OVERRIDE, "--kl-divergence", "--kl-divergence-base", str(base_logits),
        ]
        log_p = OUT_DIR / f"ppl_k2_{qname}_{dom}.log"
        print(f"  [{qname}] computing KLD/PPL...", flush=True)
        out, dt = run_cmd(cmd, log_p)
        metrics = parse_metrics(out)
        metrics["time_s"] = round(dt, 2)
        dom_res[qname] = metrics
        print(
            f"    done in {dt:.1f}s | chunks={metrics.get('chunks')} | PPL={metrics.get('ppl_q'):.4f} (base {metrics.get('ppl_base'):.4f}, ratio {metrics.get('ppl_ratio'):.4f}) "
            f"| KLD={metrics.get('kld_mean'):.5f} (med {metrics.get('kld_median'):.5f}, p99 {metrics.get('kld_p99'):.4f}) | same_top_p={metrics.get('same_top_p'):.2f}%",
            flush=True,
        )
    summary["domains"][dom] = dom_res

# Aggregate weighted by chunks
agg = {}
for qname in ["Q4_K_M", "Q4_0-bf16", "Q4_0-bf16-prot"]:
    tot_c = sum(summary["domains"][d][qname].get("chunks", 0) for d in DOMAINS)
    w_kld = sum(summary["domains"][d][qname]["kld_mean"] * summary["domains"][d][qname]["chunks"] for d in DOMAINS) / tot_c
    w_ppl = math.exp(sum(math.log(summary["domains"][d][qname]["ppl_q"]) * summary["domains"][d][qname]["chunks"] for d in DOMAINS) / tot_c)
    w_base = math.exp(sum(math.log(summary["domains"][d][qname]["ppl_base"]) * summary["domains"][d][qname]["chunks"] for d in DOMAINS) / tot_c)
    w_top = sum(summary["domains"][d][qname]["same_top_p"] * summary["domains"][d][qname]["chunks"] for d in DOMAINS) / tot_c
    agg[qname] = {
        "total_chunks": tot_c,
        "mean_kld": round(w_kld, 6),
        "mean_ppl_q": round(w_ppl, 5),
        "mean_ppl_base": round(w_base, 5),
        "mean_ppl_ratio": round(w_ppl / w_base, 6),
        "mean_same_top_p": round(w_top, 3),
    }

base_kld = agg["Q4_K_M"]["mean_kld"]
for qname in ["Q4_K_M", "Q4_0-bf16", "Q4_0-bf16-prot"]:
    agg[qname]["kld_vs_q4km_ratio"] = round(agg[qname]["mean_kld"] / base_kld, 4)

summary["aggregate"] = agg
out_json = OUT_DIR / "kld_k2_summary.json"
out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\n=== AGGREGATE (k=2, per_loop, vs BF16) ===")
for qname, v in agg.items():
    print(f"  {qname:16s} chunks={v['total_chunks']} KLD={v['mean_kld']:.6f} ({v['kld_vs_q4km_ratio']:.4f}x Q4_K_M) PPL={v['mean_ppl_q']:.4f} (ratio {v['mean_ppl_ratio']:.4f}) same_top_p={v['mean_same_top_p']:.2f}%")
print(f"Saved: {out_json}")
