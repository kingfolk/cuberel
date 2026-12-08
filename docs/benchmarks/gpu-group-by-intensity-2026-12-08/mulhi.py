#!/usr/bin/env python3
"""Declared before sampling (2026-12-08). Single-optimization screen.
Parent P: feat/group-by-intensity-bench 7bb297e (checked mul via U32 division, codegen 9/10).
Candidate C: perf/checked-mul-mulhi on 7bb297e (overflow = s_mul_hi != sign extension, codegen 11/12).
Q: does the mulhi overflow check cut device time per expression-chain step?
Fixture: bench_group_by_intensity metal 8M rows, 256K batch, cardinality 65536, depth 1,16,64,256,
first + 10 warm; profiling off. Read-out: device_resident and device_e2e, P vs C, per depth;
slope ms/step from d64->d256. host/DF variants are run by the harness but not compared.
Budget: 3 fresh processes per variant, order P C C P P C (6 processes; 4 depths x 2 device
variants x 10 warm = 80 device samples per process).
Gate before every process: 1-min load < 5 and no foreign bench_*/sql_acceptance; wait up to
30 min, else abort. No retries; failures recorded; all samples kept."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "mulhi"
ENV = {k: x for k, x in os.environ.items() if not k.startswith(("CUBECL_", "CUBEREL_"))}
BIN = {"P": str(ROOT / "bin/bench_group_by_intensity_plan"), "C": str(ROOT / "bin/bench_group_by_intensity_mulhi")}
ARGS = ["metal", "8388608", "262144", "10", "d1,d16,d64,d256", "65536"]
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
for i, v in enumerate("PCCPPC"):
    gate()
    argv = [BIN[v]] + ARGS
    l = load(); t = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, env=ENV)
    name = f"{i}-{v}"
    (OUT / f"{name}.csv").write_text(r.stdout); (OUT / f"{name}.err").write_text(r.stderr)
    (OUT / f"{name}.json").write_text(json.dumps({"argv": argv, "load_before": l, "load_after": load(), "secs": time.time() - t, "exit": r.returncode}))
    print(f"{name} exit {r.returncode} {time.time()-t:.0f}s load {l}", flush=True)
print("DONE", load(), flush=True)
