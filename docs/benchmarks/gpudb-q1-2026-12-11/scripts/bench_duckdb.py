"""DuckDB native vs DuckDB+gpudb (Metal) on one TPC-H query.

usage: python bench_duckdb.py <db> <mode: gen|native|native1|gpudb> <query.sql> [warm=10] [sf=1]
Prints one CSV row per sample: mode,sample,elapsed_ms,route,detail
and the result rows on stderr for cross-checking.
"""
import json
import sys
import time

db, mode = sys.argv[1], sys.argv[2]

if mode == "gen":
    import duckdb
    sf = float(sys.argv[3]) if len(sys.argv) > 3 else 1
    con = duckdb.connect(db)
    con.execute("INSTALL tpch; LOAD tpch")
    t = time.perf_counter()
    con.execute(f"CALL dbgen(sf={sf})")
    print(f"dbgen sf={sf} {time.perf_counter() - t:.1f}s", file=sys.stderr)
    for (name,) in con.execute("SHOW TABLES").fetchall():
        print(name, con.execute(f"SELECT count(*) FROM {name}").fetchone()[0], file=sys.stderr)
    print(con.execute("DESCRIBE lineitem").fetchall(), file=sys.stderr)
    sys.exit(0)

sql = open(sys.argv[3]).read().strip().rstrip(";")
warm = int(sys.argv[4]) if len(sys.argv) > 4 else 10

if mode == "gpudb":
    import gpudb
    con = gpudb.connect(db, read_only=True, residency="eager")
    print(con.execute("SELECT gpu_build_info()").fetchone()[0], file=sys.stderr)
else:
    import duckdb
    con = duckdb.connect(db, read_only=True)
    if mode == "native1":
        con.execute("SET threads=1")
print("threads", con.execute("SELECT current_setting('threads')").fetchone()[0], file=sys.stderr)

print("mode,sample,elapsed_ms,route,detail")
rows = None
for i in range(warm + 1):
    t = time.perf_counter()
    rows = con.execute(sql).fetchall()
    ms = (time.perf_counter() - t) * 1e3
    route, detail = "native", ""
    if mode == "gpudb":
        lr = con.last_rewrite()
        route = "gpu" if lr.get("rewritten") else f"native:{lr.get('reason')}"
        detail = json.dumps(lr, default=str).replace(",", ";")[:400]
    print(f"{mode},{'first' if i == 0 else f'warm{i}'},{ms:.3f},{route},{detail}", flush=True)
for r in rows:
    print("ROW", r, file=sys.stderr)
if mode == "gpudb":
    print("memory", json.dumps(con.memory(), default=str)[:600], file=sys.stderr)
