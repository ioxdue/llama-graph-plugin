import urllib.request, os, time, hashlib, json

repo = "maternion/Nemotron-Labs-Dory2.0-4B-GGUF"
fname = "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dst = os.path.join(ROOT, "models", fname)
url = f"https://huggingface.co/{repo}/resolve/main/{fname}"

# Get expected size from HF API
info = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main", timeout=30).read().decode())
expected = next((x["size"] for x in info if x["path"] == fname), None)
print(f"Downloading {fname} (expected {expected} bytes = {expected/1024**3:.2f} GiB)...", flush=True)

if os.path.exists(dst) and expected and os.path.getsize(dst) == expected:
    print("Already downloaded with exact size.", flush=True)
else:
    req = urllib.request.Request(url, headers={"User-Agent": "llama-graph-plugin-dl"})
    t0 = time.time()
    got = 0
    last_log = t0
    with urllib.request.urlopen(req, timeout=60) as r, open(dst + ".part", "wb") as f:
        while True:
            chunk = r.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            now = time.time()
            if now - last_log >= 5.0:
                print(f"  {got/1024**3:.2f}/{expected/1024**3:.2f} GiB ({got/(now-t0)/1024**2:.1f} MiB/s)", flush=True)
                last_log = now
    os.replace(dst + ".part", dst)
    print(f"Downloaded {got} bytes in {time.time()-t0:.1f}s", flush=True)
    if expected and got != expected:
        raise RuntimeError(f"Size mismatch: {got} != {expected}")
print("OK:", dst, flush=True)
