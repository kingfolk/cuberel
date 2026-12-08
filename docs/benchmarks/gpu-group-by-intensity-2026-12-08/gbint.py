#!/usr/bin/env python3
"""Declared before sampling (2026-12-08, GROUP BY on the new CubeCL pin).
Build: feat/group-by-intensity-bench 77abb3e = #113 GB2 7580505 on #112 GB3 f803db2 on main 42b3c3b
(kingfolk/cubecl main-rel d08c133); Apple M1; metal backend.
Q1: GB2/GB3 GROUP BY as shipped, on the new pin: bench_group_by metal 8388608 262144 10
    (cardinality 16/1024/65536/1000000; device_e2e, device_resident, sql_device_p1/p4,
    host_hash, datafusion_p1/p4). 3 fresh processes.
Q2: Does more compute per row favour the device? bench_group_by_intensity metal 8388608 262144 5
    1,2,4,8,11 16,65536: count(*) + K sums of x*a_i+b_i over fixed input; device_e2e,
    device_resident vs host_hash (1 thread) and datafusion_p4. 3 fresh processes.
    Read-out: device/CPU ratio as a function of K, per cardinality, per round.
Every sample is checked against the host result in the harness. Order alternates per round.
Gate before every process: 1-min load < 5 and no foreign bench_*/sql_acceptance; wait up to
30 min, else abort. No retries; failures recorded; all samples kept."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gbint"
ENV = {k: x for k, x in os.environ.items() if not k.startswith(("CUBECL_", "CUBEREL_"))}
RUNS = {"gb": [str(ROOT / "bin/bench_group_by"), "metal", "8388608", "262144", "10"],
        "int": [str(ROOT / "bin/bench_group_by_intensity"), "metal", "8388608", "262144", "5", "1,2,4,8,11", "16,65536"]}
def load(): return subprocess.check_output(["sysctl", "-n", "vm.loadavg"]).decode().strip()
def others():
    out = subprocess.run(["pgrep", "-fl", "bench_|sql_acceptance"], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if "cuberel-cubecl-eval" not in l and "pgrep" not in l]
def gate():
    for _ in range(360):
        if float(load().split()[1]) < 5 and not others(): return
        time.sleep(5)
    print("ABORT busy", load(), others(), flush=True); sys.exit(3)
OUT.mkdir(exist_ok=False)
for rnd in range(3):
    for v in (["gb", "int"] if rnd % 2 == 0 else ["int", "gb"]):
        gate()
        l = load(); t = time.time()
        r = subprocess.run(RUNS[v], capture_output=True, text=True, env=ENV)
        (OUT / f"r{rnd}-{v}.csv").write_text(r.stdout); (OUT / f"r{rnd}-{v}.err").write_text(r.stderr)
        (OUT / f"r{rnd}-{v}.json").write_text(json.dumps({"argv": RUNS[v], "load_before": l, "load_after": load(), "secs": time.time() - t, "exit": r.returncode}))
        print(f"r{rnd}-{v} exit {r.returncode} {time.time()-t:.0f}s load {l}", flush=True)
print("DONE", load(), flush=True)
