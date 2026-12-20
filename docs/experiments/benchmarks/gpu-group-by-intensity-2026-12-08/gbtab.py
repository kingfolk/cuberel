#!/usr/bin/env python3
"""Median-of-process-medians tables for the intensity screens. usage: gbtab.py <glob-of-csv>..."""
import csv, glob, statistics, sys
from collections import defaultdict
vals = defaultdict(list)
for pat in sys.argv[1:]:
    for f in sorted(glob.glob(pat)):
        rows = [l for l in open(f) if not l.startswith("rows=")]
        for r in csv.DictReader(rows):
            shape = r.get("shape") or "k" + r["k"]
            vals[(int(r["cardinality"]), shape, r["variant"])].append(float(r["p50_ms"]))
def key(s): return (s[0], int(s[1:]))
V = ["device_e2e", "device_resident", "host_hash", "datafusion_p4"]
for card in sorted({c for c, _, _ in vals}):
    print(f"\ncardinality {card}")
    print("shape | " + " | ".join(V) + " | res/DF4 | res/host | n")
    for shape in sorted({s for c, s, _ in vals if c == card}, key=key):
        m = {v: statistics.median(vals[(card, shape, v)]) for v in V}
        per = [f"{m[v]:.1f}" for v in V]
        n = len(vals[(card, shape, V[0])])
        rr = [a / b for a, b in zip(vals[(card, shape, 'device_resident')], vals[(card, shape, 'datafusion_p4')])]
        print(f"{shape} | " + " | ".join(per) + f" | {m['device_resident']/m['datafusion_p4']:.2f} [{min(rr):.2f}-{max(rr):.2f}] | {m['device_resident']/m['host_hash']:.2f} | {n}")
