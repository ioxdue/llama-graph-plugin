import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
ROOT = EXP_DIR.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(EXP_DIR))

import bench_agentic_energy as bae
import run_quality as rq

DEFAULT_BIN_DIR = Path.home() / "llama-cpp" / "llama-bin-plugin-arm64"
DEFAULT_PORT = 18124

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search for a literal or regex pattern across files in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "directory": {"type": "string"},
                    "is_regex": {"type": "boolean"},
                },
                "required": ["pattern", "directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
]


def detect_repetition(text, window=48, step=16, min_hits=4):
    if not text or len(text) < window * min_hits:
        return {"detected": False}
    for i in range(0, len(text) - window, step):
        chunk = text[i : i + window]
        if chunk.strip() == "":
            continue
        hits = text.count(chunk)
        if hits >= min_hits:
            return {
                "detected": True,
                "first_char": i,
                "occurrences": hits,
                "snippet": chunk[:120],
            }
    return {"detected": False}


def post_chat(port, payload, timeout=600):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read().decode("utf-8"))
    return resp, time.time() - t0


def parse_args_obj(tc):
    fn = tc.get("function", {})
    raw = fn.get("arguments", "")
    if isinstance(raw, dict):
        return raw, None
    try:
        return json.loads(raw), None
    except Exception as e:
        return None, str(e)


def grade_tool_case(case_id, resp):
    choice = resp["choices"][0]
    fr = choice.get("finish_reason")
    msg = choice.get("message", {})
    tcs = msg.get("tool_calls") or []
    ct = msg.get("content") or ""
    rc = msg.get("reasoning_content") or ""
    parsed = []
    errors = []
    for tc in tcs:
        args_obj, err = parse_args_obj(tc)
        parsed.append({"id": tc.get("id"), "name": tc.get("function", {}).get("name"), "args": args_obj, "raw_args": tc.get("function", {}).get("arguments")})
        if err:
            errors.append(err)

    checks = {"no_arg_json_error": len(errors) == 0}
    if case_id == "TC1_single_read":
        checks["finish_tool_calls"] = fr == "tool_calls"
        checks["count_1"] = len(parsed) == 1
        ok_call = False
        if len(parsed) == 1 and isinstance(parsed[0]["args"], dict):
            a = parsed[0]["args"]
            ok_call = (
                parsed[0]["name"] == "read_file"
                and "z-dory2.cpp" in str(a.get("path", ""))
                and a.get("start_line") == 10
                and a.get("end_line") == 40
            )
        checks["valid_schema_and_values"] = ok_call
    elif case_id == "TC2_multi_weather":
        checks["finish_tool_calls"] = fr == "tool_calls"
        checks["count_2"] = len(parsed) == 2
        cities = {}
        for p in parsed:
            if p["name"] == "get_weather" and isinstance(p["args"], dict):
                cities[str(p["args"].get("city", "")).lower()] = p["args"].get("unit")
        checks["both_cities_celsius"] = (
            cities.get("milan") == "celsius" and cities.get("rome") == "celsius"
        )
    elif case_id == "TC3_multi_mixed":
        checks["finish_tool_calls"] = fr == "tool_calls"
        checks["count_2"] = len(parsed) == 2
        names = [p["name"] for p in parsed]
        checks["has_search_and_shell"] = set(names) == {"search_text", "run_shell"}
        ok_s = any(
            p["name"] == "search_text" and isinstance(p["args"], dict)
            and "recurrent_kv_cache_mode" in str(p["args"].get("pattern", ""))
            and "src" in str(p["args"].get("directory", ""))
            for p in parsed
        )
        ok_r = any(
            p["name"] == "run_shell" and isinstance(p["args"], dict)
            and "git status" in str(p["args"].get("command", ""))
            for p in parsed
        )
        checks["valid_args"] = ok_s and ok_r
    elif case_id == "TC4_tool_followup":
        checks["finish_stop"] = fr == "stop"
        checks["no_extra_tool_calls"] = len(parsed) == 0
        checks["mentions_milan_9"] = "milan" in ct.lower() and "9" in ct
        checks["mentions_rome_14"] = "rome" in ct.lower() and "14" in ct

    rep_ct = detect_repetition(ct)
    rep_rc = detect_repetition(rc)
    checks["no_rep_content"] = not rep_ct["detected"]
    checks["no_rep_reasoning"] = not rep_rc["detected"]
    checks["passed"] = all(v for v in checks.values() if isinstance(v, bool))
    return checks, parsed, rep_ct, rep_rc


def run_suite(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"p3_{args.label}.log"
    json_path = out_dir / f"p3_{args.label}.json"

    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = args.bin_dir
    env["GGML_HEXAGON_OPBATCH"] = str(args.opbatch)
    env["GGML_HEXAGON_VTCM_SIZE"] = str(args.vtcm_size)
    env.pop("GGML_HEXAGON_VERBOSE", None)
    env.pop("GGML_HEXAGON_PROFILE", None)

    ngl = "0" if args.dev == "none" else "999"
    cmd = [
        os.path.join(args.bin_dir, "llama-server.exe"),
        "-m", str(args.model),
        "--port", str(args.port),
        "--host", "127.0.0.1",
        "--jinja",
        "-c", str(args.ctx),
        "-np", "1",
        "-lv", "3",
        "-dev", args.dev,
        "-ngl", ngl,
        "-fa", "on",
        "-ctk", "f16",
        "-ctv", "f16",
        "-t", str(args.threads),
        "-tb", str(args.threads),
        "--poll", "0",
        "--override-kv", f"dory2.num_loops=int:{args.num_loops},dory2.recurrent_kv_cache_mode=str:{args.cache_mode}",
    ]
    if args.cpu_range:
        cmd.extend(["-Cr", args.cpu_range, "-Crb", args.cpu_range, "--cpu-strict", "1", "--cpu-strict-batch", "1"])

    prompts_out = {}
    tools_out = {}
    only_ids = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else None

    print(f"=== PHASE 3 EVAL: {args.label} (k={args.num_loops}, dev={args.dev}, max_tokens={args.max_tokens}) ===", flush=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        t_start = time.time()
        proc = subprocess.Popen(cmd, cwd=args.bin_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            if not bae.wait_health(args.port, timeout_s=240):
                raise RuntimeError(f"Server did not become healthy for {args.label}")
            load_s = round(time.time() - t_start, 2)
            print(f"  Server ready in {load_s}s", flush=True)

            # 1. The 7 quality prompts (max_tokens=4096)
            if not args.tools_only:
                for p in rq.EVAL_PROMPTS:
                    pid = p["id"]
                    if only_ids and pid not in only_ids:
                        continue
                    payload = {
                        "messages": [{"role": "user", "content": p["prompt"]}],
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                        "min_p": args.min_p,
                        "repeat_penalty": args.repeat_penalty,
                        "seed": 42,
                        "max_tokens": args.max_tokens,
                        "cache_prompt": False,
                    }
                    if args.no_thinking:
                        payload["chat_template_kwargs"] = {"enable_thinking": False}
                    resp, wall = post_chat(args.port, payload, timeout=args.req_timeout)
                    choice = resp["choices"][0]
                    msg = choice["message"]
                    ct = msg.get("content") or ""
                    rc = msg.get("reasoning_content") or ""
                    fr = choice.get("finish_reason")
                    tm = resp.get("timings", {})
                    g = rq.grade(pid, ct)
                    rep_ct = detect_repetition(ct)
                    rep_rc = detect_repetition(rc)
                    prompts_out[pid] = {
                        "category": p["category"],
                        "finish_reason": fr,
                        "prompt_n": tm.get("prompt_n", 0),
                        "predicted_n": tm.get("predicted_n", 0),
                        "pp_tps": round(tm.get("prompt_per_second", 0.0), 2),
                        "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
                        "wall_s": round(wall, 2),
                        "grade": g,
                        "rep_content": rep_ct,
                        "rep_reasoning": rep_rc,
                        "reasoning": rc,
                        "content": ct,
                    }
                    rep_flag = ""
                    if rep_ct["detected"] or rep_rc["detected"]:
                        rep_flag = f" [REP! ct={rep_ct['detected']} rc={rep_rc['detected']}]"
                    print(
                        f"  [{pid}] finish={fr} gen={tm.get('predicted_n', 0)} tg={tm.get('predicted_per_second', 0):.2f} "
                        f"pass={g['passed']}{rep_flag}",
                        flush=True,
                    )

            # 2. --jinja tool calling suite (single + parallel multi + follow-up)
            if not args.prompts_only and not only_ids:
                tc_cases = [
                    (
                        "TC1_single_read",
                        [{"role": "user", "content": "Read lines 10 to 40 of src/models/z-dory2.cpp using the read_file tool."}],
                        True,
                    ),
                    (
                        "TC2_multi_weather",
                        [{"role": "user", "content": "Call get_weather in parallel for both Milan and Rome, using celsius for both."}],
                        True,
                    ),
                    (
                        "TC3_multi_mixed",
                        [{"role": "user", "content": "In parallel, search for the literal string 'recurrent_kv_cache_mode' inside directory 'src', and run the shell command 'git status --short'."}],
                        True,
                    ),
                ]
                tc2_assistant_msg = None
                for cid, msgs, use_tools in tc_cases:
                    payload = {
                        "messages": msgs,
                        "tools": TOOLS_SPEC,
                        "tool_choice": "auto",
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                        "min_p": args.min_p,
                        "repeat_penalty": args.repeat_penalty,
                        "seed": 42,
                        "max_tokens": args.tool_max_tokens,
                        "cache_prompt": False,
                    }
                    if args.no_thinking:
                        payload["chat_template_kwargs"] = {"enable_thinking": False}
                    resp, wall = post_chat(args.port, payload, timeout=args.req_timeout)
                    checks, parsed, rep_ct, rep_rc = grade_tool_case(cid, resp)
                    choice = resp["choices"][0]
                    msg = choice["message"]
                    tm = resp.get("timings", {})
                    if cid == "TC2_multi_weather":
                        tc2_assistant_msg = msg
                    tools_out[cid] = {
                        "finish_reason": choice.get("finish_reason"),
                        "prompt_n": tm.get("prompt_n", 0),
                        "predicted_n": tm.get("predicted_n", 0),
                        "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
                        "wall_s": round(wall, 2),
                        "checks": checks,
                        "parsed_calls": parsed,
                        "rep_content": rep_ct,
                        "rep_reasoning": rep_rc,
                        "reasoning": msg.get("reasoning_content") or "",
                        "content": msg.get("content") or "",
                    }
                    print(
                        f"  [{cid}] finish={choice.get('finish_reason')} gen={tm.get('predicted_n', 0)} "
                        f"calls={[(p['name'], p['args']) for p in parsed]} pass={checks['passed']}",
                        flush=True,
                    )

                # TC4 follow-up using TC2 tool calls (or synthetic IDs if TC2 returned none)
                tcs_ref = (tc2_assistant_msg or {}).get("tool_calls") or []
                if len(tcs_ref) == 2:
                    id1, id2 = tcs_ref[0]["id"], tcs_ref[1]["id"]
                    follow_msgs = [
                        {"role": "user", "content": "Call get_weather in parallel for both Milan and Rome, using celsius for both."},
                        {"role": "assistant", "content": tc2_assistant_msg.get("content") or "", "tool_calls": tcs_ref},
                        {"role": "tool", "tool_call_id": id1, "content": json.dumps({"city": "Milan", "temperature_c": 9, "condition": "overcast"})},
                        {"role": "tool", "tool_call_id": id2, "content": json.dumps({"city": "Rome", "temperature_c": 14, "condition": "sunny"})},
                    ]
                    payload = {
                        "messages": follow_msgs,
                        "tools": TOOLS_SPEC,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                        "min_p": args.min_p,
                        "repeat_penalty": args.repeat_penalty,
                        "seed": 42,
                        "max_tokens": args.tool_max_tokens,
                        "cache_prompt": False,
                    }
                    if args.no_thinking:
                        payload["chat_template_kwargs"] = {"enable_thinking": False}
                    resp, wall = post_chat(args.port, payload, timeout=args.req_timeout)
                    checks, parsed, rep_ct, rep_rc = grade_tool_case("TC4_tool_followup", resp)
                    choice = resp["choices"][0]
                    msg = choice["message"]
                    tm = resp.get("timings", {})
                    tools_out["TC4_tool_followup"] = {
                        "finish_reason": choice.get("finish_reason"),
                        "prompt_n": tm.get("prompt_n", 0),
                        "predicted_n": tm.get("predicted_n", 0),
                        "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
                        "wall_s": round(wall, 2),
                        "checks": checks,
                        "parsed_calls": parsed,
                        "rep_content": rep_ct,
                        "rep_reasoning": rep_rc,
                        "reasoning": msg.get("reasoning_content") or "",
                        "content": msg.get("content") or "",
                    }
                    print(
                        f"  [TC4_tool_followup] finish={choice.get('finish_reason')} gen={tm.get('predicted_n', 0)} pass={checks['passed']}",
                        flush=True,
                    )
                else:
                    tools_out["TC4_tool_followup"] = {
                        "skipped": True,
                        "reason": f"TC2 produced {len(tcs_ref)} tool_calls instead of 2",
                        "checks": {"passed": False},
                    }
                    print(f"  [TC4_tool_followup] SKIPPED (TC2 had {len(tcs_ref)} calls)", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
                proc.wait(timeout=10)

    p_pass = sum(1 for r in prompts_out.values() if r["grade"]["passed"])
    t_pass = sum(1 for r in tools_out.values() if r.get("checks", {}).get("passed"))
    out = {
        "label": args.label,
        "model_path": str(args.model),
        "num_loops": args.num_loops,
        "cache_mode": args.cache_mode,
        "dev": args.dev,
        "no_thinking": args.no_thinking,
        "max_tokens": args.max_tokens,
        "tool_max_tokens": args.tool_max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "load_s": load_s,
        "prompts_passed": p_pass,
        "prompts_total": len(prompts_out),
        "tools_passed": t_pass,
        "tools_total": len(tools_out),
        "prompts": prompts_out,
        "tools": tools_out,
    }
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  SUMMARY {args.label}: prompts={p_pass}/{len(prompts_out)}, tools={t_pass}/{len(tools_out)} -> {json_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--num-loops", type=int, default=2)
    ap.add_argument("--cache-mode", default="per_loop")
    ap.add_argument("--dev", default="HTP0")
    ap.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR))
    ap.add_argument("--out-dir", default=str(EXP_DIR / "phase3"))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpu-range", default="")
    ap.add_argument("--opbatch", type=int, default=512)
    ap.add_argument("--vtcm-size", default="8M")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--tool-max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--repeat-penalty", type=float, default=1.0)
    ap.add_argument("--req-timeout", type=int, default=600)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--prompts-only", action="store_true")
    ap.add_argument("--tools-only", action="store_true")
    ap.add_argument("--only", default="")
    run_suite(ap.parse_args())
