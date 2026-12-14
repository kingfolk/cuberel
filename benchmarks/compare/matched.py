"""Export the same DuckDB rows and re-run only the Rust pair."""
from pathlib import Path
import os
import re
import subprocess
import sys
import time
from cross import GROUPS


def export(db, directory, queries):
    import duckdb
    import pyarrow as pa
    directory.mkdir()
    with duckdb.connect(db, read_only=True) as con:
        # Use a single scan thread for repeatable contiguous partitions.
        con.execute("SET threads=1")
        words = set()
        for q in queries:
            sql = Path(f"benchmarks/tpch/q{q:02}.sql").read_text().lower()
            words.update(re.findall(r"[a-z0-9_]+", sql))
        for table in ("region", "nation", "part", "supplier", "partsupp",
                      "customer", "orders", "lineitem"):
            fields = [r[0] for r in con.execute(f"describe {table}").fetchall()
                      if r[0] in words]
            if not fields:
                continue
            sql = f"select {','.join(fields)} from {table}"
            reader = con.execute(sql).to_arrow_reader(8192)
            with pa.ipc.new_file(str(directory / f"{table}.arrow"), reader.schema) as writer:
                for batch in reader:
                    writer.write_batch(batch)


def main(binary, base, root, db1, db10):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TPCH_")}
    for sf, db in [(1, db1), (10, db10)]:
        for group, queries in enumerate(GROUPS[sf]):
            tag = f"{sf}-{group}"
            dest = Path(root).resolve() / f"{tag}-adapter"
            dest.mkdir(parents=True)
            for mode in ["duckdb", "gpudb"]:
                folder = f"{tag}-{mode}"
                (dest.parent / folder).symlink_to(Path(base).resolve() / folder)
            print(tag, time.ctime(), flush=True)
            directory = dest / "ipc"
            export(db, directory, queries)
            options = dict(env, TPCH_INPUT_CACHE_MIB="512", TPCH_BUILD_CACHE_MIB="128",
                           TPCH_RESULT_CACHE_MIB="256", TPCH_RESULTS_DIR=str(dest),
                           TPCH_IPC_DIR=str(directory))
            if sf == 10:
                options["TPCH_DEVICE_MIB"] = "1024"
            repeated = ",".join(str(q) for q in queries for _ in range(4))
            args = [binary, "metal", str(sf), "4", repeated, "--sequence", "--project-inputs"]
            with (dest / "out").open("x") as out, (dest / "err").open("x") as err:
                proc = subprocess.run(["/usr/bin/time", "-l", *args], env=options,
                                      stdout=out, stderr=err)
            print("exit", proc.returncode, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
