#!/usr/bin/env python3
"""Declared before sampling (2026-12-08).
Build: feat/group-by-intensity-bench 6ca6615 (depth axis on 77abb3e; #113 GB2 7580505 on #112 GB3
f803db2 on main 42b3c3b, kingfolk/cubecl main-rel d08c133); Apple M1; metal backend.
Q: with fixed input (8M rows nullable k/x, 256K batches), does more pure arithmetic per row favour
the device? One SUM over v_{j+1} = v_j*m_j + c_j, depth D in {1,4,16,64,256}, cardinality 16 and
65536; device_e2e, device_resident vs host_hash (1 thread) and datafusion_p4.
Read-out: device_resident / datafusion_p4 and / host_hash as a function of D, per cardinality,
per round; slope ms per depth step per variant.
Budget: 3 fresh processes, first + 5 warm each (720 samples); round 1 runs shapes and
cardinalities in reverse order. Every sample checked against host result in the harness.
Gate before every process: 1-min load < 5 and no foreign bench_*/sql_acceptance; wait up to
30 min, else abort. No retries; failures recorded; all samples kept."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gbdepth"
ENV = {k: x for k, x in os.environ.items() if not k.startswith(("CUBECL_", "CUBEREL_"))}
BIN = str(ROOT / "bin/bench_group_by_intensity_depth")
FWD = [BIN, "metal", "8388608", "262144", "5", "d1,d4,d16,d64,d256", "16,65536"]
REV = [BIN, "metal", "8388608", "262144", "5", "d256,d64,d16,d4,d1", "65536,16"]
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
