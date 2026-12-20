"""Run from the repository root on macOS. See docs/experiments/tpch-g28.md."""
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

GROUPS = {
    1: [list(range(1, 23))],
    10: [[1, 6, 15], [2, 11, 13, 16, 22], [3, 5, 7, 8, 9, 10, 14],
         [4, 12, 21], [17, 18, 19, 20]],
}


def duck(mode, database, queries):
    import duckdb
    gpu = mode == "gpudb"
    if gpu:
        # Stop the child itself (including native calls). The parent retains
        # completed samples and continues with the other groups.
        signal.alarm(int(os.getenv("GPUDB_TIMEOUT_SECONDS", "180")))
        import gpudb
        # Optional for isolated diagnostics only. Do not silently mix
        # separately capped runs into the standard comparison.
        limit = os.getenv("GPUDB_DUCKDB_MEMORY_LIMIT")
        config = {"memory_limit": limit} if limit else None
        con = gpudb.connect(database, read_only=True, residency="eager", config=config)
        info = con.execute("SELECT gpu_build_info()").fetchone()[0]
        print(importlib.metadata.version("duckdb-gpudb"), info, flush=True)
        if "runtime=metal" not in info:
            raise RuntimeError(info)
    else:
        con = duckdb.connect(database, read_only=True)
    print(duckdb.__version__, con.execute("SELECT current_setting('threads')").fetchone(), flush=True)
    for q in queries:
        sql = Path(f"benchmarks/tpch/q{q:02}.sql").read_text().strip().rstrip(";")
        for run in range(1, 5):
            start = time.perf_counter_ns()
            try:
                rows = con.execute(sql).fetchall()
            except Exception as error:
                print(json.dumps(dict(q=q, run=run, error=str(error))), flush=True)
                break
            ms = (time.perf_counter_ns() - start) / 1e6
            rewrite = con.last_rewrite() if gpu else {}
            route = ("fallback" if rewrite.get("fallback") else
                     "GPU" if rewrite.get("rewritten") else "CPU")
            memory = con.memory() if gpu else {}
            print(json.dumps(dict(q=q, run=run, ms=ms, route=route, rows=rows,
                                  reason=rewrite.get("reason", ""),
                                  resident=memory.get("bytes"),
                                  allocated=memory.get("device_allocated"),
                                  evictions=memory.get("evictions")), default=str), flush=True)


def run_all(binary, destination, db1, db10):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TPCH_")}
    env.pop("GPUDB_DUCKDB_MEMORY_LIMIT", None)
    for sf, db in [(1, db1), (10, db10)]:
        for group, queries in enumerate(GROUPS[sf]):
            for mode in ["duckdb", "gpudb", "adapter"]:
                dest = Path(destination).resolve() / f"{sf}-{group}-{mode}"
                dest.mkdir(parents=True)
                options = env.copy()
                if mode == "adapter":
                    options.update(TPCH_INPUT_CACHE_MIB="512", TPCH_BUILD_CACHE_MIB="128",
                                   TPCH_RESULT_CACHE_MIB="256", TPCH_RESULTS_DIR=str(dest))
                    repeated = ",".join(str(q) for q in queries for _ in range(4))
                    args = [binary, "metal", str(sf), "4", repeated, "--sequence"]
                    if sf == 10:
                        options["TPCH_DEVICE_MIB"] = "1024"
                        args.append("--project-inputs")
                else:
                    args = [sys.executable, __file__, mode, db, *map(str, queries)]
                print(dest.name, time.ctime(), flush=True)
                with (dest / "out").open("x") as out, (dest / "err").open("x") as err:
                    proc = subprocess.run(["/usr/bin/time", "-l", *args], env=options,
                                          stdout=out, stderr=err)
                print("exit", proc.returncode, flush=True)


if __name__ == "__main__":
    if sys.argv[1] in ("gpudb", "duckdb"):
        duck(sys.argv[1], sys.argv[2], list(map(int, sys.argv[3:])))
    else:
        run_all(*sys.argv[1:])
