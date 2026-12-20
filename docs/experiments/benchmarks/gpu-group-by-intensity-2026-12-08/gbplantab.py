#!/usr/bin/env python3
"""Per process: DF exec = p4 median - plan median. Table: median over processes."""
import csv, glob, statistics, sys
from collections import defaultdict
vals = defaultdict(list)
for f in sorted(glob.glob(sys.argv[1])):
    rows = [l for l in open(f) if not l.startswith("rows=")]
    d = {(r["cardinality"], r["shape"], r["variant"]): float(r["p50_ms"]) for r in csv.DictReader(rows)}
    for (c, s, v), x in d.items():
        vals[(c, s, v)].append(x)
        if v == "datafusion_p4":
            vals[(c, s, "df_exec")].append(x - d[(c, s, "datafusion_p4_plan")])
V = ["device_e2e", "device_resident", "host_hash", "datafusion_p4", "datafusion_p4_plan", "df_exec"]
print("card|shape|" + "|".join(V) + "|res/DFexec|n")
for c, s in sorted({(c, s) for c, s, _ in vals}, key=lambda t: (int(t[0]), int(t[1][1:]))):
    m = {v: statistics.median(vals[(c, s, v)]) for v in V}
    rr = [a / b for a, b in zip(vals[(c, s, "device_resident")], vals[(c, s, "df_exec")])]
    print(f"{c}|{s}|" + "|".join(f"{m[v]:.1f}" for v in V) + f"|{statistics.median(rr):.2f} [{min(rr):.2f}-{max(rr):.2f}]|{len(rr)}")
