import argparse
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

# Fixed quality evaluation set covering required categories:
# 1. General instruction following
# 2. Multi-step reasoning
# 3. Coding
# 4. Structured output
# 5. Long-context retrieval/reasoning
# (Also runs 2 agentic tool prompts from bench_agentic_energy for continuity)
def make_long_ctx_prompt():
    filler = []
    for i in range(1, 61):
        filler.append(
            f"Record {i:02d}: service=svc-{i:02d}, region=eu-west-{(i % 3) + 1}, "
            f"owner=team-{(i % 5) + 1}, latency_ms={10 + (i * 7) % 90}, status=healthy."
        )
    # Insert one unique needle near the middle
    filler[27] = (
        "Record 28: service=svc-billing-canary, region=ap-south-2, "
        "owner=team-delta, latency_ms=413, status=degraded, error_code=E_QUOTA_742."
    )
    filler[49] = (
        "Record 50: service=svc-auth-edge, region=us-east-1, "
        "owner=team-sigma, latency_ms=289, status=degraded, error_code=E_TOKEN_109."
    )
    doc = "\n".join(filler)
    return (
        "Below is a log of 60 service records.\n\n"
        + doc
        + "\n\nList ONLY the degraded services as a JSON array of objects with keys "
        "`service`, `region`, `owner`, `latency_ms` (int), and `error_code`. No prose."
    )


EVAL_PROMPTS = [
    {
        "id": "Q1_instruction_following",
        "category": "instruction_following",
        "max_tokens": 512,
        "prompt": (
            "Write exactly 3 bullet points explaining why L1 cache is faster than DRAM. "
            "Each bullet must start with '- ' and contain at most 15 words. "
            "Do not include an intro or outro sentence. Include the word 'SRAM' in the first bullet."
        ),
    },
    {
        "id": "Q2_reasoning_arithmetic",
        "category": "reasoning",
        "max_tokens": 1024,
        "prompt": (
            "A train leaves Station A at 08:15 traveling at 80 km/h. A faster train leaves Station A "
            "on a parallel track at 09:00 traveling at 110 km/h. "
            "At what exact clock time (HH:MM) does the faster train catch up, and how many kilometers "
            "from Station A are they? Show concise steps and end with `ANSWER: HH:MM, N km`."
        ),
    },
    {
        "id": "Q3_reasoning_logic",
        "category": "reasoning",
        "max_tokens": 1024,
        "prompt": (
            "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every single label is guaranteed "
            "to be wrong. You may draw exactly one fruit from one box without looking inside. "
            "Which box do you draw from, and how do you deduce the contents of all three boxes? "
            "Be concise."
        ),
    },
    {
        "id": "Q4_coding_python",
        "category": "coding",
        "max_tokens": 1024,
        "prompt": (
            "Write a clean Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges overlapping or adjacent closed intervals (e.g. `[[1,3],[3,5],[7,8]] -> [[1,5],[7,8]]`), "
            "handles an empty list, and does not mutate the caller's list. "
            "Return only the Python code in a ```python block."
        ),
    },
    {
        "id": "Q5_coding_bugfix",
        "category": "coding",
        "max_tokens": 1024,
        "prompt": bae.PROMPTS[0]["prompt"],  # T1_lru_bugfix_tool
    },
    {
        "id": "Q6_structured_json",
        "category": "structured_output",
        "max_tokens": 1024,
        "prompt": bae.PROMPTS[2]["prompt"],  # T3_tool_routing_plan
    },
    {
        "id": "Q7_long_context_retrieval",
        "category": "long_context",
        "max_tokens": 1024,
        "prompt": make_long_ctx_prompt(),
    },
]


def extract_json_block(text):
    m = re.search(r"```json\s*([\s\S]*?)```", text)
    raw = m.group(1).strip() if m else text.strip()
    try:
        return json.loads(raw), None
    except Exception as e:
        return None, str(e)


def grade(pid, content):
    c = (content or "").strip()
    checks = {}
    if pid == "Q1_instruction_following":
        lines = [l for l in c.splitlines() if l.strip()]
        checks["exactly_3_lines"] = len(lines) == 3
        checks["all_start_dash"] = all(l.startswith("- ") for l in lines)
        checks["max_15_words"] = all(len(l[2:].split()) <= 15 for l in lines) if lines else False
        checks["has_sram_first"] = ("SRAM" in lines[0]) if lines else False
    elif pid == "Q2_reasoning_arithmetic":
        # 08:15 to 09:00 = 0.75 h -> 60 km head start. Rel speed = 30 km/h -> 2 h -> 11:00, 220 km!
        checks["time_11_00"] = "11:00" in c
        checks["dist_220"] = "220" in c
    elif pid == "Q3_reasoning_logic":
        cl = c.lower()
        checks["mentions_mixed"] = "mixed" in cl
        checks["deduces_correctly"] = ("apple" in cl and "orange" in cl) and ("cannot" not in cl or "must be" in cl)
    elif pid == "Q4_coding_python":
        m = re.search(r"```python\s*([\s\S]*?)```", c)
        code = m.group(1) if m else c
        checks["has_code_block"] = m is not None
        ok = False
        err = None
        if "def merge_intervals" in code:
            ns = {}
            try:
                exec(code, ns)
                fn = ns["merge_intervals"]
                inp = [[7, 8], [1, 3], [3, 5]]
                inp_copy = [x[:] for x in inp]
                out = fn(inp)
                ok = (
                    fn([]) == []
                    and out == [[1, 5], [7, 8]]
                    and inp == inp_copy
                    and fn([[1, 4], [2, 3]]) == [[1, 4]]
                )
            except Exception as e:
                err = str(e)
        checks["unit_tests_pass"] = ok
        if err:
            checks["exec_error"] = err
    elif pid == "Q5_coding_bugfix":
        obj, err = extract_json_block(c)
        checks["valid_json"] = isinstance(obj, dict)
        checks["mentions_lru"] = "lru.py" in c
        checks["mentions_edit_file"] = "edit_file" in c
        checks["mentions_capacity"] = "capacity" in c
    elif pid == "Q6_structured_json":
        obj, err = extract_json_block(c)
        checks["valid_json_array_4"] = isinstance(obj, list) and len(obj) == 4
        if isinstance(obj, list):
            tools = [x.get("tool") for x in obj if isinstance(x, dict)]
            checks["expected_tools"] = tools == ["grep_search", "read_file", "edit_file", "run_command"]
        else:
            checks["expected_tools"] = False
    elif pid == "Q7_long_context_retrieval":
        obj, err = extract_json_block(c)
        checks["valid_json_array"] = isinstance(obj, list)
        if isinstance(obj, list) and len(obj) == 2:
            by_svc = {x.get("service"): x for x in obj if isinstance(x, dict)}
            b = by_svc.get("svc-billing-canary", {})
            a = by_svc.get("svc-auth-edge", {})
            checks["exact_two_degraded"] = (
                b.get("region") == "ap-south-2"
                and b.get("owner") == "team-delta"
                and b.get("latency_ms") == 413
                and b.get("error_code") == "E_QUOTA_742"
                and a.get("region") == "us-east-1"
                and a.get("owner") == "team-sigma"
                and a.get("latency_ms") == 289
                and a.get("error_code") == "E_TOKEN_109"
            )
        else:
            checks["exact_two_degraded"] = False
    # Repetition check: detect any 40-char chunk repeated >= 4 times
    rep_hit = False
    if len(c) > 200:
        for step in range(0, len(c) - 40, 20):
            chunk = c[step:step + 40]
            if c.count(chunk) >= 4:
                rep_hit = True
                break
    checks["no_repetition_loop"] = not rep_hit
    bool_vals = [v for k, v in checks.items() if isinstance(v, bool)]
    checks["passed"] = all(bool_vals)
    return checks


def run_eval(
    model_path,
    label,
    enable_thinking=True,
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
    log_path = str(exp_dir / f"qual_{label}.log")
    json_path = str(exp_dir / f"qual_{label}.json")

    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = bin_dir
    env["GGML_HEXAGON_OPBATCH"] = str(opbatch)
    env["GGML_HEXAGON_VTCM_SIZE"] = str(vtcm_size)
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

    results = {}
    print(f"=== QUALITY EVAL {label} ===", flush=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, cwd=bin_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            if not bae.wait_health(port, timeout_s=180):
                raise RuntimeError("Server did not become healthy")
            for p in EVAL_PROMPTS:
                pid = p["id"]
                payload = {
                    "messages": [{"role": "user", "content": p["prompt"]}],
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": p["max_tokens"],
                    "cache_prompt": False,
                }
                if not enable_thinking:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                body = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                )
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=300) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                wall = time.time() - t0
                msg = resp["choices"][0]["message"]
                rc = msg.get("reasoning_content") or ""
                ct = msg.get("content") or ""
                fr = resp["choices"][0].get("finish_reason")
                tm = resp.get("timings", {})
                g = grade(pid, ct)
                results[pid] = {
                    "category": p["category"],
                    "finish_reason": fr,
                    "prompt_n": tm.get("prompt_n", 0),
                    "predicted_n": tm.get("predicted_n", 0),
                    "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
                    "wall_s": round(wall, 2),
                    "grade": g,
                    "reasoning": rc,
                    "content": ct,
                }
                print(
                    f"  [{pid}] finish={fr} gen={tm.get('predicted_n', 0)} tg={tm.get('predicted_per_second', 0):.2f} "
                    f"pass={g['passed']} checks={ {k:v for k,v in g.items() if k!='passed'} }",
                    flush=True,
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
                proc.wait(timeout=10)

    n_pass = sum(1 for r in results.values() if r["grade"]["passed"])
    out = {
        "label": label,
        "model_path": str(model_path),
        "passed": n_pass,
        "total": len(results),
        "results": results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"  QUALITY SUMMARY {label}: {n_pass}/{len(results)} passed -> {json_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_EXP_DIR))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--num-loops", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--opbatch", type=int, default=512)
    ap.add_argument("--vtcm-size", default="8M")
    args = ap.parse_args()
    run_eval(
        args.model,
        args.label,
        enable_thinking=not args.no_thinking,
        bin_dir=args.bin_dir,
        out_dir=args.out_dir,
        port=args.port,
        num_loops=args.num_loops,
        ctx=args.ctx,
        threads=args.threads,
        opbatch=args.opbatch,
        vtcm_size=args.vtcm_size,
    )
