#!/usr/bin/env python3
"""Compare Cuberel, DataFusion and DuckDB on queries over Parquet files.

    scripts/bench_parquet.py tpch DATA        # DATA/lineitem.parquet, ...
    scripts/bench_parquet.py clickbench DATA  # hits.parquet or a directory

DATA for TPC-H can be made by DuckDB:

    scripts/bench_parquet.py export tpch.duckdb DATA

Needs the `duckdb` Python package and a release build of the `parquet_queries`
example. "first" starts with empty column caches but a warm file cache;
"repeat" is the fastest of the runs after it. Each engine runs alone.
"""
import argparse
import json
import math
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES = "nation region part supplier partsupp customer orders lineitem".split()


def export(database, data):
    import duckdb

    data.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(database), read_only=True)
    for table in TABLES:
        path = data / f"{table}.parquet"
        connection.execute(
            f"COPY {table} TO '{path}' (FORMAT parquet, COMPRESSION zstd)"
        )


def queries(suite):
    folder = ROOT / "benchmarks" / suite
    if suite == "tpch":
        return folder, [p.read_text() for p in sorted(folder.glob("q*.sql"))]
    path = folder / "queries.sql"
    lines = [l for l in path.read_text().splitlines() if not l.startswith("--")]
    return path, lines


def duckdb_times(suite, data, runs, only):
    import duckdb

    connection = duckdb.connect()
    connection.execute("SET TimeZone = 'UTC'")
    if suite == "tpch":
        for table in TABLES:
            connection.execute(
                f"CREATE VIEW {table} AS FROM '{data}/{table}.parquet'"
            )
    else:
        files = data / "*.parquet" if data.is_dir() else data
        connection.execute(
            "CREATE VIEW hits AS SELECT * REPLACE "
            "(CAST('1970-01-01'::DATE + EventDate::INTEGER AS DATE) AS EventDate) "
            f"FROM read_parquet('{files}', binary_as_string = true)"
        )
        connection.execute("CREATE MACRO to_timestamp_seconds(x) AS make_timestamp(x * 1000000)")
        connection.execute("CREATE MACRO octet_length(x) AS strlen(x)")
    for n, sql in enumerate(queries(suite)[1], 1):
        if only and n not in only:
            continue
        times = []
        for _ in range(runs + 1):
            start = time.perf_counter()
            connection.execute(sql).arrow()
            times.append((time.perf_counter() - start) * 1e3)
        yield {
            "query": n,
            "engine": "duckdb",
            "first_ms": times[0],
            "repeat_ms": min(times[1:]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite", choices=["tpch", "clickbench", "export"])
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path, nargs="?")
    parser.add_argument("--device", default="metal", choices=["cpu", "metal"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only", default="", help="query numbers, as 1,6")
    parser.add_argument(
        "--binary",
        default=ROOT / "target/release/examples/parquet_queries",
        type=pathlib.Path,
    )
    parser.add_argument("--json", type=pathlib.Path, help="write the raw results")
    args = parser.parse_args()
    if args.suite == "export":
        return export(args.data, args.output)
    only = {int(q) for q in args.only.split(",") if q}
    sql = queries(args.suite)[0]
    create = ROOT / "benchmarks" / args.suite / "create.sql"
    results = list(duckdb_times(args.suite, args.data, args.runs, only))
    command = [args.binary, args.device, args.data, create, sql, "--runs", args.runs]
    if only:
        command += ["--only", args.only]
    output = subprocess.run(
        [str(c) for c in command], check=True, stdout=subprocess.PIPE, text=True
    ).stdout
    results += [json.loads(line) for line in output.splitlines()]
    if args.json:
        args.json.write_text("".join(json.dumps(r) + "\n" for r in results))
    table = {}
    for r in results:
        table.setdefault(r["query"], {})[r["engine"]] = r
    print("query | DuckDB first, repeat | DataFusion | Cuberel | device")
    for n, row in table.items():
        cells = [
            f"{row[e]['first_ms']:.0f}, {row[e]['repeat_ms']:.0f}"
            for e in ("duckdb", "datafusion", "cuberel")
        ]
        mine = row["cuberel"]
        note = "" if mine["same_rows"] else " DIFFERENT ROWS"
        print(f"{n} | {' | '.join(cells)} | {len(mine['device_nodes'])}{note}")
    for kind in ("first_ms", "repeat_ms"):
        for engine in ("duckdb", "datafusion"):
            logs = [
                math.log(row["cuberel"][kind] / row[engine][kind])
                for row in table.values()
            ]
            ratio = math.exp(sum(logs) / len(logs))
            print(f"{kind[:-3]}: Cuberel / {engine} = {ratio:.3f} (geometric mean)")


if __name__ == "__main__":
    main()
