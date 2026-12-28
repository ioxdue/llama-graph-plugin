import subprocess, json, time, os, multiprocessing

def query_raw():
    ps = r"Get-CimInstance Win32_PerfRawData_PowerMeterCounter_EnergyMeter | Select-Object Name,Energy,Time | ConvertTo-Json -Compress"
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True)
    return {x["Name"]: x for x in json.loads(out)}

def burn(sec):
    end = time.time() + sec
    x = 1
    while time.time() < end:
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF

def run_load(label, nprocs, sec=4.0):
    procs = [multiprocessing.Process(target=burn, args=(sec + 3.0,)) for _ in range(nprocs)]
    for p in procs: p.start()
    time.sleep(1.5)
    r0 = query_raw()
    time.sleep(sec)
    r1 = query_raw()
    for p in procs: p.terminate(); p.join()
    dt = (r1["PSU_USB"]["Time"] - r0["PSU_USB"]["Time"]) / 1000.0
    print(f"=== {label} (nprocs={nprocs}, dt={dt:.2f}s) — assuming 1 tick = 1 pWh (3.6e-9 J) ===")
    for k in ["CPU_CLUSTER_0","CPU_CLUSTER_1","CPU_CLUSTER_2","GPU","NPU","MEMORY","INFRA","SOC","SYSTEM","PSU_USB"]:
        de_j = (r1[k]["Energy"] - r0[k]["Energy"]) * 3.6e-9
        print(f"  {k:15s}: {de_j:7.2f} J  |  {de_j/dt:6.2f} W")

if __name__ == "__main__":
    run_load("IDLE", 0, 4.0)
    run_load("1_CORE", 1, 4.0)
    run_load("12_CORES", 12, 4.0)
