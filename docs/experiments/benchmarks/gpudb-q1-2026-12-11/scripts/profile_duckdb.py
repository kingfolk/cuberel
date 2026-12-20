"""DuckDB's own profiler on one query, after warm-up.

usage: python profile_duckdb.py <db> <native|gpudb> <query.sql> <out-prefix> [detailed]
Writes <out-prefix>.json (enable_profiling='json'), <out-prefix>.explain.txt
(EXPLAIN ANALYZE) and prints a flattened operator table.
"""
import json
import sys
import time

db, mode, qpath, out = sys.argv[1:5]
detailed = len(sys.argv) > 5
sql = open(qpath).read().strip().rstrip(";")

if mode == "gpudb":
    import gpudb
    con = gpudb.connect(db, read_only=True, residency="eager")
    raw = con._raw
else:
    import duckdb
    con = duckdb.connect(db, read_only=True)
    raw = con
import duckdb

print("duckdb", duckdb.__version__, "mode", mode)
for _ in range(6):  # warm-up; gpudb uploads + passes its native probe here
    con.execute(sql).fetchall()
stmt = sql
if mode == "gpudb":
    lr = con.last_rewrite()
    print("rewritten", lr["rewritten"], lr["reason"])
    if lr["rewritten"]:
        stmt = lr["sql"]  # the statement gpudb hands DuckDB
        print("gpu_last_stats:", raw.execute("SELECT gpu_last_stats()").fetchone()[0])

if detailed:
    try:
        raw.execute("SET profiling_mode='detailed'")
    except duckdb.Error as e:
        print("profiling_mode:", str(e).splitlines()[0])
raw.execute("SET enable_profiling='json'")
raw.execute(f"SET profiling_output='{out}.json'")
t = time.perf_counter()
raw.execute(stmt).fetchall()
print(f"profiled run {1e3 * (time.perf_counter() - t):.2f} ms (client wall)")
raw.execute("PRAGMA disable_profiling")
if mode == "gpudb":
    print("gpu_last_stats:", raw.execute("SELECT gpu_last_stats()").fetchone()[0])

with open(f"{out}.explain.txt", "w") as f:
    for row in raw.execute("EXPLAIN ANALYZE " + stmt).fetchall():
        f.write(row[-1] + "\n")

prof = json.load(open(f"{out}.json"))
top = {k: v for k, v in prof.items() if k != "children" and not isinstance(v, (dict, list))}
print("query-level:", json.dumps(top, sort_keys=True))
for k, v in prof.items():
    if isinstance(v, dict) and k != "children":
        print(k, json.dumps(v)[:600])


def walk(node, depth=0):
    name = node.get("operator_name") or node.get("name") or node.get("operator_type")
    timing = node.get("operator_timing")
    card = node.get("operator_cardinality")
    extra = node.get("extra_info") or {}
    func = extra.get("Function") or extra.get("Table") or ""
    print(f"{'  ' * depth}{name} {func} time={timing} rows={card}")
    for c in node.get("children", []):
        walk(c, depth + 1)


for c in prof.get("children", []):
    walk(c)
