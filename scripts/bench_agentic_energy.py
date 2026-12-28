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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser("~")
DST = os.environ.get("LLAMA_STAGING_DIR", os.path.join(ROOT, "staging-bin"))
LQ_DLL = os.path.join(ROOT, "plugins", "looped_qwen4", "build", "looped_qwen4.dll")
MODEL = os.environ.get("QWEN4_MODEL", os.path.join(HOME, ".cache", "geniex", "models", "bartowski", "Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_0.gguf"))
ADAPTER = os.path.join(ROOT, "adapters", "looped-qwen4-loop.gguf")
REPORTS = os.path.join(ROOT, "reports")
COMMIT = "223a76a1f31bb95728a96ea5278a11c5f469a9c3"

# Calibrated against PDH / WMI Formatted Power / 0-1-12 core burn (probe_energy.py):
# Win32_PerfRawData_PowerMeterCounter_EnergyMeter.Energy is in picowatt-hours (pWh),
# internally quantized in 1/1024 J steps. 1 pWh = 3.6e-9 J. Time is in ms.
PWH_TO_J = 3.6e-9

MAX_TOKENS = 2048
CTX_SIZE = 4096
SEED = 42
PORT = 18121

RAILS = [
    "CPU_CLUSTER_0",
    "CPU_CLUSTER_1",
    "CPU_CLUSTER_2",
    "GPU",
    "NPU",
    "MEMORY",
    "INFRA",
    "SOC",
    "SYSTEM",
    "PSU_USB",
]

PROMPTS = [
    {
        "id": "T1_lru_bugfix_tool",
        "category": "bugfix+tool",
        "prompt": (
            "You are a coding agent with tools `read_file(path)` and `edit_file(path, old, new)`. "
            "A Python LRU cache in `lru.py` fails tests:\n"
            "```python\n"
            "from collections import OrderedDict\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self.data = OrderedDict()\n"
            "    def get(self, key):\n"
            "        if key not in self.data: return None\n"
            "        self.data.move_to_end(key)\n"
            "        return self.data[key]\n"
            "    def put(self, key, value):\n"
            "        self.data[key] = value\n"
            "        self.data.move_to_end(key)\n"
            "        if len(self.data) > self.capacity:\n"
            "            self.data.popitem(last=False)\n"
            "```\n"
            "When `capacity == 0`, `put()` still inserts and then pops; if a caller later calls `get()` while iterating "
            "`cache.data`, `move_to_end` raises `RuntimeError`. Briefly diagnose both bugs, show the exact minimal fix "
            "(add a non-mutating `peek(key)` or guard `get()`), and emit ONE JSON object in a ```json block for "
            "`edit_file` targeting `lru.py`."
        ),
        "checks": ["json", "edit_file", "lru.py", "capacity"],
    },
    {
        "id": "T2_retry_backoff_bugfix",
        "category": "bugfix+tool",
        "prompt": (
            "You are a coding agent with tool `edit_file(path, old, new)`. Diagnose all bugs in `http_retry.py` and fix them:\n"
            "```python\n"
            "import random, time\n"
            "def call_with_retry(fn, max_retries=3, base_delay=0.5, max_delay=4.0):\n"
            "    delay = base_delay\n"
            "    for attempt in range(max_retries):\n"
            "        try:\n"
            "            return fn()\n"
            "        except:\n"
            "            if attempt == max_retries:\n"
            "                raise\n"
            "            sleep_s = min(delay, max_delay) + random.uniform(0, delay)\n"
            "            time.sleep(sleep_s)\n"
            "            delay *= 2\n"
            "```\n"
            "Issues: (1) retries count is off-by-one (should make 1 initial call + `max_retries` retries and re-raise on the last), "
            "(2) bare `except:` swallows `KeyboardInterrupt`/`SystemExit` (should catch `Exception`), "
            "(3) jitter can push `sleep_s` above `max_delay` (cap total `sleep_s` at `max_delay`). "
            "Be concise and emit ONE JSON object in a ```json block for `edit_file` targeting `http_retry.py`."
        ),
        "checks": ["json", "edit_file", "http_retry.py", "Exception"],
    },
    {
        "id": "T3_tool_routing_plan",
        "category": "planning+tools",
        "prompt": (
            "You are a coding agent with tools: `grep_search(query, path)`, `read_file(path)`, "
            "`edit_file(path, old, new)`, `run_command(cmd)`. "
            "CI reports flaky failure in `tests/test_auth.py::test_auth_refresh_race` (`AssertionError: expired token returned`). "
            "Relevant files: `auth/token_manager.py`, `auth/cache.py`, `tests/test_auth.py`. "
            "Emit a concise dependency-ordered plan as ONE JSON array of exactly 4 tool-call objects "
            "(`{\"step\": int, \"tool\": str, \"args\": {...}, \"reason\": str}`) in a ```json block "
            "to locate the refresh lock, inspect the race window, apply a placeholder lock fix, and re-run only that test. "
            "No speculative calls."
        ),
        "checks": ["json_array_4", "grep_search", "read_file", "edit_file", "run_command"],
    },
    {
        "id": "T4_api_rename_compat",
        "category": "refactor+tool",
        "prompt": (
            "You are a coding agent with tool `edit_file(path, old, new)`. Refactor `client.py`:\n"
            "```python\n"
            "def create_session(endpoint: str, timeout_ms: int = 5000) -> dict:\n"
            "    if timeout_ms <= 0:\n"
            "        raise ValueError('timeout must be positive')\n"
            "    return {'endpoint': endpoint, 'timeout_ms': timeout_ms}\n"
            "```\n"
            "Rename the parameter to `timeout_sec: float = 5.0`, keep backward compatibility for callers passing "
            "`timeout_ms=...` as a keyword arg, raise `ValueError` if both `timeout_sec` and `timeout_ms` are explicitly supplied "
            "or if the effective timeout is <= 0, and return `{'endpoint': endpoint, 'timeout_sec': effective_sec}`. "
            "Show the concise fix and emit ONE JSON object in a ```json block for `edit_file` targeting `client.py`."
        ),
        "checks": ["json", "edit_file", "client.py", "timeout_sec", "timeout_ms", "ValueError"],
    },
    {
        "id": "T5_state_leak_review",
        "category": "review+tool",
        "prompt": (
            "You are a coding agent with tool `edit_file(path, old, new)`. Review `history.py` for state-leak bugs:\n"
            "```python\n"
            "class SessionHistory:\n"
            "    _cache = {}\n"
            "    def __init__(self, tenant_id, session_id, messages=[]):\n"
            "        self.tenant_id = tenant_id\n"
            "        self.session_id = session_id\n"
            "        self.messages = messages\n"
            "        self._cache[session_id] = self.messages\n"
            "    def add(self, msg):\n"
            "        self.messages.append(msg)\n"
            "    def clear(self):\n"
            "        self.messages = []\n"
            "```\n"
            "Bugs: mutable default `messages=[]`, class-level `_cache` keyed only by `session_id` (cross-tenant leak), "
            "and `clear()` rebinds `self.messages` so `_cache` retains stale messages. "
            "Be concise, fix all three (key by `(tenant_id, session_id)`, use instance-safe `messages=None`, mutate in place with `.clear()`), "
            "and emit ONE JSON object in a ```json block for `edit_file` targeting `history.py`."
        ),
        "checks": ["json", "edit_file", "history.py", "tenant_id", "clear"],
    },
]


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


def read_energy_raw():
    ps = (
        "Get-CimInstance Win32_PerfRawData_PowerMeterCounter_EnergyMeter "
        "| Select-Object Name,Energy,Time | ConvertTo-Json -Compress"
    )
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True)
    rows = json.loads(out)
    if isinstance(rows, dict):
        rows = [rows]
    return {r["Name"]: (int(r["Energy"]), int(r["Time"])) for r in rows}


def read_thermal_c():
    ps = (
        "Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation "
        "| Select-Object Name,Temperature,HighPrecisionTemperature | ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True)
        rows = json.loads(out)
        if isinstance(rows, dict):
            rows = [rows]
        temps = {}
        for r in rows:
            hp = r.get("HighPrecisionTemperature")
            if hp and hp > 2000:
                temps[r["Name"]] = round(hp / 10.0 - 273.15, 1)
            elif r.get("Temperature"):
                temps[r["Name"]] = round(r["Temperature"] - 273.15, 1)
        return temps
    except Exception:
        return {}


def energy_delta(e0, e1, idle_w=None):
    out = {}
    cpu_j = 0.0
    ref_dt_s = 0.0
    for k in RAILS:
        if k not in e0 or k not in e1:
            continue
        de_raw = e1[k][0] - e0[k][0]
        dt_ms = e1[k][1] - e0[k][1]
        dt_s = max(dt_ms / 1000.0, 1e-6)
        if k == "PSU_USB":
            ref_dt_s = dt_s
        e_j = de_raw * PWH_TO_J
        avg_w = e_j / dt_s
        row = {
            "energy_j": round(e_j, 3),
            "dt_s": round(dt_s, 3),
            "avg_power_w": round(avg_w, 3),
        }
        if idle_w and k in idle_w:
            row["net_energy_j"] = round(e_j - idle_w[k] * dt_s, 3)
            row["net_power_w"] = round(avg_w - idle_w[k], 3)
        out[k] = row
        if k.startswith("CPU_CLUSTER_"):
            cpu_j += e_j
    if ref_dt_s > 0:
        cpu_row = {
            "energy_j": round(cpu_j, 3),
            "dt_s": round(ref_dt_s, 3),
            "avg_power_w": round(cpu_j / ref_dt_s, 3),
        }
        if idle_w and "CPU_TOTAL" in idle_w:
            cpu_row["net_energy_j"] = round(cpu_j - idle_w["CPU_TOTAL"] * ref_dt_s, 3)
            cpu_row["net_power_w"] = round(cpu_j / ref_dt_s - idle_w["CPU_TOTAL"], 3)
        out["CPU_TOTAL"] = cpu_row
    return out


def measure_idle_baseline(seconds=8.0):
    print(f"Measuring idle power baseline for {seconds:.1f}s...", flush=True)
    e0 = read_energy_raw()
    time.sleep(seconds)
    e1 = read_energy_raw()
    delta = energy_delta(e0, e1)
    idle_w = {k: v["avg_power_w"] for k, v in delta.items()}
    print(
        f"  Idle baseline: PSU_USB={idle_w.get('PSU_USB', 0):.2f}W "
        f"SYSTEM={idle_w.get('SYSTEM', 0):.2f}W SOC={idle_w.get('SOC', 0):.2f}W "
        f"CPU_TOTAL={idle_w.get('CPU_TOTAL', 0):.2f}W GPU={idle_w.get('GPU', 0):.2f}W "
        f"NPU={idle_w.get('NPU', 0):.2f}W MEM={idle_w.get('MEMORY', 0):.2f}W",
        flush=True,
    )
    return {"duration_s": delta.get("PSU_USB", {}).get("dt_s", seconds), "avg_power_w": idle_w, "raw_delta": delta}


def check_output_quality(content, checks):
    json_blocks = re.findall(r"```json\s*(.*?)\s*```", content, flags=re.DOTALL | re.IGNORECASE)
    parsed = None
    for blk in json_blocks:
        try:
            parsed = json.loads(blk)
            break
        except Exception:
            pass
    results = {}
    for chk in checks:
        if chk == "json":
            results[chk] = isinstance(parsed, dict)
        elif chk == "json_array_4":
            results[chk] = isinstance(parsed, list) and len(parsed) == 4
        elif chk == "edit_file":
            # Accept either explicit "edit_file" mention or a valid edit_file args object {path, old, new}
            has_args = isinstance(parsed, dict) and {"path", "old", "new"}.issubset(parsed.keys())
            results[chk] = ("edit_file" in content) or has_args
        else:
            results[chk] = chk in content
    return {"passed": all(results.values()), "details": results, "json_found": parsed is not None}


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
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return len(json.loads(r.read().decode("utf-8")).get("tokens", []))
    except Exception:
        return -1


def run_config(cfg, idle_w, prompts_list=None, on_progress=None):
    if prompts_list is None:
        prompts_list = PROMPTS
    label = cfg["label"]
    env = os.environ.copy()
    env["ADSP_LIBRARY_PATH"] = DST
    log_p = os.path.join(REPORTS, f"energy2048_{label}.log")
    cmd = [
        os.path.join(DST, "llama-server.exe"),
        "-m", MODEL,
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "-c", str(CTX_SIZE),
        "-lv", "3",
    ] + cfg["args"]
    print(f"\n=== Running {label}: {' '.join(cfg['args'])} ===", flush=True)
    log_f = open(log_p, "w", encoding="utf-8", errors="replace")
    load_e0 = read_energy_raw()
    t_load0 = time.time()
    proc = subprocess.Popen(cmd, cwd=DST, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    peak_gb = 0.0
    stop_poll = threading.Event()

    def poll_mem():
        nonlocal peak_gb
        while not stop_poll.is_set():
            v = get_peak_ws_gb(proc.pid)
            if v > peak_gb:
                peak_gb = v
            time.sleep(0.5)

    t_mem = threading.Thread(target=poll_mem, daemon=True)
    t_mem.start()
    out_cfg = {
        "label": label,
        "cmd": " ".join(cmd),
        "backend_profile": cfg["backend_profile"],
        "bridge_device": cfg.get("bridge_device", "none"),
        "passes": cfg.get("passes", 1),
        "ok": False,
        "error": None,
        "load_wall_s": 0.0,
        "load_energy": {},
        "thermal_start_c": {},
        "thermal_end_c": {},
        "prompts": {},
    }
    try:
        if not wait_health(PORT, timeout_s=180):
            raise RuntimeError("Server did not become healthy within 180s")
        out_cfg["load_wall_s"] = round(time.time() - t_load0, 2)
        load_e1 = read_energy_raw()
        out_cfg["load_energy"] = energy_delta(load_e0, load_e1, idle_w)
        out_cfg["thermal_start_c"] = read_thermal_c()
        time.sleep(1.5)

        for pinfo in prompts_list:
            pname = pinfo["id"]
            ptxt = pinfo["prompt"]
            e0 = read_energy_raw()
            t0 = time.time()
            body = json.dumps({
                "messages": [{"role": "user", "content": ptxt}],
                "temperature": 0,
                "seed": SEED,
                "max_tokens": MAX_TOKENS,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.loads(r.read().decode("utf-8"))
            wall = time.time() - t0
            e1 = read_energy_raw()
            ed = energy_delta(e0, e1, idle_w)

            msg = resp["choices"][0]["message"]
            rc = msg.get("reasoning_content") or ""
            ct = msg.get("content") or ""
            timings = resp.get("timings", {})
            finish_reason = resp["choices"][0].get("finish_reason")
            think_toks = count_tokens(PORT, rc)
            content_toks = count_tokens(PORT, ct)
            gen_toks = timings.get("predicted_n", 0)
            qual = check_output_quality(ct, pinfo["checks"])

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
                f"PSU={psu_j:.1f}J CPU={cpu_j:.1f}J GPU={gpu_j:.1f}J NPU={npu_j:.1f}J | pass={qual['passed']}",
                flush=True,
            )
            if on_progress:
                out_cfg["peak_ram_gb"] = round(peak_gb, 2)
                on_progress(out_cfg)
        out_cfg["thermal_end_c"] = read_thermal_c()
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
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
        log_f.close()
        time.sleep(6.0)  # Let FastRPC DMA buffers fully release before next server start

    out_cfg["peak_ram_gb"] = round(peak_gb, 2)
    remap_warnings = []
    bridge_buf_line = None
    if os.path.exists(log_p):
        with open(log_p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                ll = line.lower()
                if any(k in ll for k in ["remap", "htp_session", "buffer size exceed", "fastrpc", "mmap failed"]):
                    remap_warnings.append(line.strip())
                if "allocated" in ll and "bridge buffer" in ll:
                    bridge_buf_line = line.strip()
    out_cfg["htp_session_buffer_remap_warnings"] = remap_warnings[:20]
    out_cfg["bridge_buffer_log"] = bridge_buf_line
    return out_cfg


def summarize_config(r):
    if not r.get("ok") or not r.get("prompts"):
        return None
    ps = list(r["prompts"].values())
    n = len(ps)
    completed = sum(1 for p in ps if p["completed_within_budget"])
    passed = sum(1 for p in ps if p["quality_check"]["passed"])
    tot_wall = sum(p["total_wall_time_sec"] for p in ps)
    tot_think = sum(max(p["thinking_tokens_count"], 0) for p in ps)
    tot_cont = sum(max(p["content_tokens_count"], 0) for p in ps)
    tot_gen = sum(p["completion_tokens"] for p in ps)
    avg_pp = sum(p["prompt_eval_tps"] for p in ps) / n
    avg_tg = sum(p["generation_tps"] for p in ps) / n

    def rail_sum(rk, field):
        return sum(p["energy"].get(rk, {}).get(field, 0.0) for p in ps)

    def rail_w_avg(rk):
        tot_dt = sum(p["energy"].get(rk, {}).get("dt_s", 0.0) for p in ps)
        tot_e = rail_sum(rk, "energy_j")
        return tot_e / tot_dt if tot_dt > 0 else 0.0

    soc_j = rail_sum("SOC", "energy_j")
    sys_j = rail_sum("SYSTEM", "energy_j")
    psu_j = rail_sum("PSU_USB", "energy_j")
    cpu_j = rail_sum("CPU_TOTAL", "energy_j")
    gpu_j = rail_sum("GPU", "energy_j")
    npu_j = rail_sum("NPU", "energy_j")
    mem_j = rail_sum("MEMORY", "energy_j")
    inf_j = rail_sum("INFRA", "energy_j")
    soc_net_j = rail_sum("SOC", "net_energy_j")
    sys_net_j = rail_sum("SYSTEM", "net_energy_j")
    psu_net_j = rail_sum("PSU_USB", "net_energy_j")

    return {
        "tasks_total": n,
        "tasks_stopped": completed,
        "tasks_quality_pass": passed,
        "avg_pp_tps": round(avg_pp, 2),
        "avg_tg_tps": round(avg_tg, 2),
        "total_think_tokens": tot_think,
        "total_content_tokens": tot_cont,
        "total_gen_tokens": tot_gen,
        "avg_think_tokens": round(tot_think / n, 1),
        "total_wall_s": round(tot_wall, 2),
        "avg_wall_s": round(tot_wall / n, 2),
        "total_energy_j": {
            "SOC": round(soc_j, 2),
            "SYSTEM": round(sys_j, 2),
            "PSU_USB": round(psu_j, 2),
            "CPU_TOTAL": round(cpu_j, 2),
            "GPU": round(gpu_j, 2),
            "NPU": round(npu_j, 2),
            "MEMORY": round(mem_j, 2),
            "INFRA": round(inf_j, 2),
        },
        "avg_energy_j_per_task": {
            "SOC": round(soc_j / n, 2),
            "SYSTEM": round(sys_j / n, 2),
            "PSU_USB": round(psu_j / n, 2),
        },
        "net_above_idle_energy_j": {
            "SOC": round(soc_net_j, 2),
            "SYSTEM": round(sys_net_j, 2),
            "PSU_USB": round(psu_net_j, 2),
        },
        "avg_power_w": {
            "SOC": round(rail_w_avg("SOC"), 2),
            "SYSTEM": round(rail_w_avg("SYSTEM"), 2),
            "PSU_USB": round(rail_w_avg("PSU_USB"), 2),
            "CPU_TOTAL": round(rail_w_avg("CPU_TOTAL"), 2),
            "GPU": round(rail_w_avg("GPU"), 2),
            "NPU": round(rail_w_avg("NPU"), 2),
            "MEMORY": round(rail_w_avg("MEMORY"), 2),
            "INFRA": round(rail_w_avg("INFRA"), 2),
        },
        "gen_tokens_per_joule_soc": round(tot_gen / soc_j, 3) if soc_j > 0 else 0.0,
        "gen_tokens_per_joule_sys": round(tot_gen / sys_j, 3) if sys_j > 0 else 0.0,
        "gen_tokens_per_joule_psu": round(tot_gen / psu_j, 3) if psu_j > 0 else 0.0,
        "wh_per_5_tasks_sys": round(sys_j / 3600.0, 4),
        "peak_ram_gb": r.get("peak_ram_gb", 0.0),
    }


def write_markdown(data, path):
    idle = data["idle_baseline"]["avg_power_w"]
    lines = [
        "# Snapdragon X2 Elite Extreme — Agentic Complete-Task Energy Benchmark (`max_tokens=2048`)",
        "",
        f"- **Date**: {data['date']}",
        f"- **Host Commit**: `{data['commit']}`",
        f"- **Model**: `Qwen4-35B-A3B-Q4_0.gguf` (`ctx={data['ctx_size']}`, `max_tokens={data['max_tokens']}`, `temp=0`, `seed={data['seed']}`)",
        f"- **Adapter**: `looped-qwen4-loop.gguf` (v2.2, core `[12, 28)`, mixers `[15, 19, 23, 27]`, LoopCD=0.0)",
        f"- **Power Telemetry**: `Win32_PerfRawData_PowerMeterCounter_EnergyMeter` (`1 tick = 1 pWh = 3.6e-9 J`, AC-connected)",
        f"- **Idle Baseline**: `SOC={idle.get('SOC', 0):.2f} W`, `SYSTEM={idle.get('SYSTEM', 0):.2f} W`, `PSU_USB={idle.get('PSU_USB', 0):.2f} W`, `CPU={idle.get('CPU_TOTAL', 0):.2f} W`, `GPU={idle.get('GPU', 0):.2f} W`, `NPU={idle.get('NPU', 0):.2f} W`, `MEM={idle.get('MEMORY', 0):.2f} W`",
        "",
        "## Aggregate Summary (5 Agentic Tasks)",
        "",
        "| Config | Backend | Done (stop) | Quality | Avg TG t/s | Tot Think | Tot Gen | Tot Wall (s) | Avg SOC (W) | Avg SYS (W) | Avg PSU (W) | Tot SOC (J) | Tot SYS (J) | Net SYS (J) | J/Task (SYS) | Tok/J (SYS) | Peak RAM (GB) |",
        "| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["runs"]:
        s = r.get("summary")
        if not s:
            lines.append(f"| {r['label']} | {r['backend_profile']} | FAIL | - | - | - | - | - | - | - | - | - | - | - | - | - | {r.get('peak_ram_gb', 0):.2f} |")
            continue
        lines.append(
            f"| {r['label']} | {r['backend_profile']} | {s['tasks_stopped']}/{s['tasks_total']} | "
            f"{s['tasks_quality_pass']}/{s['tasks_total']} | {s['avg_tg_tps']:.2f} | "
            f"{s['total_think_tokens']} | {s['total_gen_tokens']} | {s['total_wall_s']:.1f} | "
            f"{s['avg_power_w']['SOC']:.2f} | {s['avg_power_w']['SYSTEM']:.2f} | {s['avg_power_w']['PSU_USB']:.2f} | "
            f"{s['total_energy_j']['SOC']:.1f} | {s['total_energy_j']['SYSTEM']:.1f} | "
            f"{s['net_above_idle_energy_j']['SYSTEM']:.1f} | {s['avg_energy_j_per_task']['SYSTEM']:.1f} | "
            f"{s['gen_tokens_per_joule_sys']:.3f} | {s['peak_ram_gb']:.2f} |"
        )
    lines += [
        "",
        "## Per-Rail Average Power (W) & Total Energy (J)",
        "",
        "| Config | CPU_TOT (W/J) | GPU (W/J) | NPU (W/J) | MEMORY (W/J) | INFRA (W/J) | SOC (W/J) | SYSTEM (W/J) | PSU_USB (W/J) | Wh (5 tasks, SYS) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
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
            f"{pw['PSU_USB']:.2f}/{ej['PSU_USB']:.0f} | {s['wh_per_5_tasks_sys']:.4f} |"
        )
    lines += [
        "",
        "## Per-Task Breakdown",
        "",
        "| Config | Task | Finish | Qual | PP t/s | TG t/s | Think | Cont | Gen | Wall (s) | SOC (J) | SYS (J) | PSU (J) | Avg SYS (W) |",
        "| --- | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["runs"]:
        if not r.get("ok"):
            continue
        for pn, pm in r["prompts"].items():
            ed = pm["energy"]
            lines.append(
                f"| {r['label']} | {pn} | {pm['finish_reason']} | {'OK' if pm['quality_check']['passed'] else 'FAIL'} | "
                f"{pm['prompt_eval_tps']:.1f} | {pm['generation_tps']:.2f} | {pm['thinking_tokens_count']} | "
                f"{pm['content_tokens_count']} | {pm['completion_tokens']} | {pm['total_wall_time_sec']:.2f} | "
                f"{ed['SOC']['energy_j']:.1f} | {ed['SYSTEM']['energy_j']:.1f} | {ed['PSU_USB']['energy_j']:.1f} | "
                f"{ed['SYSTEM']['avg_power_w']:.2f} |"
            )
    lines += ["", "## Server Load Energy & Thermals", ""]
    for r in data["runs"]:
        le = r.get("load_energy", {})
        sys_lj = le.get("SYSTEM", {}).get("energy_j", 0.0)
        ts = r.get("thermal_start_c", {})
        te = r.get("thermal_end_c", {})
        max_ts = max(ts.values()) if ts else 0.0
        max_te = max(te.values()) if te else 0.0
        lines.append(
            f"- **{r['label']}**: load=`{r.get('load_wall_s', 0):.1f}s` / `{sys_lj:.1f} J` (SYS), "
            f"max_thermal=`{max_ts:.1f}C -> {max_te:.1f}C`, bridge=`{r.get('bridge_buffer_log')}`, "
            f"remap_warnings={len(r.get('htp_session_buffer_remap_warnings', []))}"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    hyb = ["-dev", "HTP0,GPUOpenCL", "-ts", "95,5", "-ngl", "99"]
    cpu = ["-dev", "none", "-ngl", "0"]
    configs = [
        {"label": "stock_hyb", "backend_profile": "HTP0,GPUOpenCL 95,5", "passes": 1, "args": hyb},
        {"label": "loop_T2_hyb_htp", "backend_profile": "HTP0,GPUOpenCL 95,5", "bridge_device": "htp", "passes": 2,
         "args": hyb + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=2,bridge_device=htp"]},
        {"label": "loop_T3_hyb_htp", "backend_profile": "HTP0,GPUOpenCL 95,5", "bridge_device": "htp", "passes": 3,
         "args": hyb + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=3,bridge_device=htp"]},
        {"label": "stock_cpu_ref", "backend_profile": "CPU", "passes": 1, "args": cpu},
        {"label": "loop_T2_cpu_ref", "backend_profile": "CPU", "bridge_device": "cpu", "passes": 2,
         "args": cpu + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=2,bridge_device=cpu"]},
        {"label": "loop_T3_cpu_ref", "backend_profile": "CPU", "bridge_device": "cpu", "passes": 3,
         "args": cpu + ["--graph-plugin", LQ_DLL, "--graph-plugin-args", f"file={ADAPTER},passes=3,bridge_device=cpu"]},
    ]
    json_p = os.path.join(REPORTS, "snapdragon_agentic_2048_energy.json")
    md_p = os.path.join(REPORTS, "snapdragon_agentic_2048_energy.md")

    args = sys.argv[1:]
    resume = "--resume" in args
    tasks_filter = None
    suffix = ""
    wanted = set()
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--resume":
            i += 1
        elif a == "--tasks" and i + 1 < len(args):
            tasks_filter = set(args[i + 1].split(","))
            i += 2
        elif a == "--suffix" and i + 1 < len(args):
            suffix = args[i + 1]
            i += 2
        else:
            wanted.add(a)
            i += 1

    if suffix:
        json_p = os.path.join(REPORTS, f"snapdragon_agentic_2048_energy_{suffix}.json")
        md_p = os.path.join(REPORTS, f"snapdragon_agentic_2048_energy_{suffix}.md")

    prompts_list = [p for p in PROMPTS if not tasks_filter or p["id"] in tasks_filter]
    if wanted:
        configs = [c for c in configs if c["label"] in wanted]

    existing_runs = {}
    idle_baseline = None
    if resume and os.path.exists(json_p):
        with open(json_p, "r", encoding="utf-8") as f:
            prev = json.load(f)
        idle_baseline = prev.get("idle_baseline")
        for r in prev.get("runs", []):
            if r.get("ok"):
                # Re-score quality with updated checker
                for pinfo in PROMPTS:
                    if pinfo["id"] in r.get("prompts", {}):
                        pm = r["prompts"][pinfo["id"]]
                        pm["quality_check"] = check_output_quality(pm.get("content", ""), pinfo["checks"])
                r["summary"] = summarize_config(r)
                existing_runs[r["label"]] = r

    if idle_baseline is None:
        idle_baseline = measure_idle_baseline(8.0)
    idle_w = idle_baseline["avg_power_w"]

    def save_snapshot(runs_list):
        data = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "commit": COMMIT,
            "model": MODEL,
            "adapter": ADAPTER,
            "ctx_size": CTX_SIZE,
            "max_tokens": MAX_TOKENS,
            "seed": SEED,
            "calibration": {
                "source": "Win32_PerfRawData_PowerMeterCounter_EnergyMeter",
                "energy_unit": "pWh (1 tick = 3.6e-9 J; internally quantized to 1/1024 J)",
                "time_unit": "ms",
                "power_online": True,
                "note": "AC-connected (Battery DischargeRate=0); rails verified via 0/1/12-core spin + PDH.",
            },
            "idle_baseline": idle_baseline,
            "runs": runs_list,
        }
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        write_markdown(data, md_p)

    all_runs = []
    for c in configs:
        if c["label"] in existing_runs:
            print(f"\n=== Skipping {c['label']} (resumed) ===", flush=True)
            all_runs.append(existing_runs[c["label"]])
            continue
        def _prog(partial):
            save_snapshot(all_runs + [partial])
        r = run_config(c, idle_w, prompts_list=prompts_list, on_progress=_prog)
        r["summary"] = summarize_config(r)
        all_runs.append(r)
        if r["summary"]:
            s = r["summary"]
            print(
                f"  >> SUMMARY {c['label']}: done={s['tasks_stopped']}/{s['tasks_total']} "
                f"qual={s['tasks_quality_pass']}/{s['tasks_total']} think={s['total_think_tokens']} "
                f"wall={s['total_wall_s']:.1f}s SOC={s['total_energy_j']['SOC']:.1f}J "
                f"SYS={s['total_energy_j']['SYSTEM']:.1f}J (net {s['net_above_idle_energy_j']['SYSTEM']:.1f}J) "
                f"PSU={s['total_energy_j']['PSU_USB']:.1f}J avgSYS={s['avg_power_w']['SYSTEM']:.1f}W",
                flush=True,
            )
        save_snapshot(all_runs)
        time.sleep(2.0)

    print(f"\nDONE! Saved {json_p} and {md_p}", flush=True)


if __name__ == "__main__":
    main()
