#!/usr/bin/env python3
"""Declared before sampling (2026-12-08), confirmation for gbdepth.
Build: feat/group-by-intensity-bench (DataFusion planning split on 6ca6615); Apple M1; metal.
Q: at depth D, how much of datafusion_p4 is planning (SQL -> physical plan), and how does
device_resident compare with DataFusion execution alone (p4 - p4_plan)?
Cases: depth 1,16,64,256; cardinality 65536 only (gbdepth r1 card 16 was contaminated; 65536 clean).
Budget: 3 fresh processes, first + 5 warm (3 x 4 x 5 variants x 6 = 360 samples); round 1 reversed.
Same gate; no retries; all samples kept."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gbplan"
ENV = {k: x for k, x in os.environ.items() if not k.startswith(("CUBECL_", "CUBEREL_"))}
BIN = str(ROOT / "bin/bench_group_by_intensity_plan")
FWD = [BIN, "metal", "8388608", "262144", "5", "d1,d16,d64,d256", "65536"]
REV = [BIN, "metal", "8388608", "262144", "5", "d256,d64,d16,d1", "65536"]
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
    argv = REV if rnd == 1 else FWD
    gate()
    l = load(); t = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, env=ENV)
    (OUT / f"r{rnd}.csv").write_text(r.stdout); (OUT / f"r{rnd}.err").write_text(r.stderr)
    (OUT / f"r{rnd}.json").write_text(json.dumps({"argv": argv, "load_before": l, "load_after": load(), "secs": time.time() - t, "exit": r.returncode}))
    print(f"r{rnd} exit {r.returncode} {time.time()-t:.0f}s load {l}", flush=True)
print("DONE", load(), flush=True)
