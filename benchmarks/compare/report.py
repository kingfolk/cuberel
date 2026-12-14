"""Produce per-run validation, per-process memory and query medians."""
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from cross import GROUPS


def compare(rows, actual, schema=None):
    if rows == actual:
        return "exact"
    if len(rows) != len(actual):
        return "count"
    # TPC-H outputs are small. Preserve multiplicity and allow tied keys
    # to change order across engines. Only DuckDB DOUBLE can be approximate.
    def key(row):
        return tuple(str(v) for v in row)
    precision = False
    for left, right in zip(sorted(rows, key=key), sorted(actual, key=key)):
        if len(left) != len(right):
            return "columns"
        for i, (a, b) in enumerate(zip(left, right)):
            if str(a) == str(b) or (a is None and b == "NULL"):
                continue
            if isinstance(a, float):
                scale = re.search(r"Decimal128\(\d+, (\d+)\)", schema[i]) if schema else None
                delta = 10 ** -int(scale[1]) if scale else 1e-12
                if math.isclose(a, float(b), rel_tol=1e-12, abs_tol=delta):
                    precision = True
                    continue
            if schema and re.search(r":(?:Decimal128|Int\d+)", schema[i]) and a is not None:
                if Decimal(str(a)) == Decimal(str(b)):
                    continue
            return "values"
    if precision:
        return "precision"
    return "ordered" if list(map(key, rows)) == list(map(key, actual)) else "multiset"


def load(path, adapter=False):
    lines = (path / ("err" if adapter else "out")).read_text().splitlines()
    records = {}
    for line in lines:
        if line.startswith("sample " if adapter else "{"):
            row = json.loads(line.removeprefix("sample "))
            records[row["q"], row["run"]] = row
    return records


def memory(path):
    text = (path / "err").read_text()
    return [int(m[1]) if (m := re.search(r"(\d+)\s+" + name, text)) else None
            for name in ["maximum resident set size", "peak memory footprint"]]


def report(root):
    failures = []
    def writer(name, header):
        f = (root / (name + ".csv")).open("w")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        return w
    raw = writer("runs", "sf group q run df_ms adapter_ms duck_ms gpudb_ms route gpudb_vs_duck adapter_vs_df df_vs_duck rows hits misses cache_bytes host_peak device_peak gpu_resident gpu_allocated evictions nodes cpu_ops device_rows_scan cpu_reasons gpudb_reason")
    rss = writer("memory", "sf group mode maxrss_bytes footprint_bytes")
    summary = writer("summary", "sf q df_first adapter_first duck_first gpu_first df adapter duck gpu route")
    for sf, groups in GROUPS.items():
        for g, queries in enumerate(groups):
            paths = [root / f"{sf}-{g}-{s}" for s in ("duckdb", "gpudb", "adapter")]
            if not (paths[-1] / "out").exists():
                raise FileNotFoundError(paths[-1])
            for path in paths:
                rss.writerow([sf, g, path.name.split("-")[-1], *memory(path)])
            duck, gpu, adapter = [load(p, p == paths[-1]) for p in paths]
            plans = {}
            for line in (paths[-1] / "out").read_text().splitlines():
                if line.startswith("| Q"):
                    fields = [s.strip() for s in line.split("|")]
                    plans.setdefault(int(fields[1][1:]), []).append(fields[5:9])
            for q in queries:
                timings = []
                routes = set()
                for run in range(1, 5):
                    d, u, a = [t.get((q, run), {}) for t in (duck, gpu, adapter)]
                    check = cross = "missing"
                    if "rows" in d and "rows" in u:
                        check = compare(d["rows"], u["rows"])
                    result = paths[-1] / f"q{q:02}-{run}.json"
                    if result.exists() and "rows" in d:
                        schema, *rows = json.loads(result.read_text())
                        cross = compare(d["rows"], [r.split("|") for r in rows], schema.split("|"))
                    if (not a.get("ok") or check not in {"exact", "ordered", "multiset"}
                            or cross not in {"exact", "ordered", "multiset", "precision"}):
                        failures.append((sf, q, run, check, a.get("ok"), cross))
                    times = [a.get("cpu_ms"), a.get("adapter_ms"), d.get("ms"), u.get("ms")]
                    timings.append(times)
                    routes.add(u.get("route", "missing"))
                    plan = plans.get(q, [])
                    raw.writerow([sf, g, q, run, *times, u.get("route"), check, a.get("ok"), cross,
                                  len(d.get("rows", [])), a.get("hits"), a.get("misses"),
                                  a.get("cache_bytes"), a.get("peak_host"), a.get("peak_device"),
                                  u.get("resident"), u.get("allocated"), u.get("evictions"),
                                  *(plan[run-1] if run <= len(plan) else [None]*4), u.get("reason")])
                summary.writerow([sf, q, *timings[0],
                                  *[median(x) if None not in x else None for x in zip(*timings[1:])],
                                  "/".join(sorted(routes))])

    return failures


if __name__ == "__main__":
    failures = report(Path(sys.argv[1]))
    for failure in failures:
        print("unverified", *failure)
    sys.exit(bool(failures))
