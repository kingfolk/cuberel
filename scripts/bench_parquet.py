#!/usr/bin/env python3
"""Compare Cuberel, DataFusion and DuckDB on queries over Parquet files.

    scripts/bench_parquet.py tpch DATA        # DATA/lineitem.parquet, ...
    scripts/bench_parquet.py ssb DATA         # DATA/lineorder.parquet, ...
    scripts/bench_parquet.py clickbench DATA  # hits.parquet or a directory
    scripts/bench_parquet.py heldout DATA     # other queries on TPC-H's tables

DATA for TPC-H can be made by DuckDB, and SSB from TPC-H's Parquet files:

    scripts/bench_parquet.py export tpch.duckdb DATA
    scripts/bench_parquet.py ssb-export TPCH_DATA DATA

Needs the `duckdb` Python package and a release build of the `parquet_queries`
example. Each engine runs alone, in its own process.

Two modes:

* default: "first" starts with empty column caches but a warm file cache;
  "repeat" is the fastest of the runs after it.
* `--resident`: every engine first reads the columns the queries name into
  memory (DuckDB and gpudb into in-memory tables, DataFusion and Cuberel into
  one shared `MemTable`), untimed. "first" is then the first run of a query,
  "resident" the median of `--runs` runs after `--warmup` untimed ones, so that
  device copies and gpudb's per-statement decision are made before timing.
  This is how Sirius and gpudb report their hot runs. `--engines` may add
  `gpudb` (the `duckdb-gpudb` package, `residency='eager'`).
  Resident TPC-H uses a fresh process per query by default. Use `--no-isolated`
  to share a process or `--isolated` to isolate other suites.

`--check` fails when a query is slower than DataFusion alone, or has other
rows. Both then share one table in memory, and a query that is slower is timed
again before it counts. Run it before a change to the plans is merged:

    scripts/bench_parquet.py heldout DATA --check
"""
import argparse
import json
import math
import pathlib
import re
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES = {
    "tpch": "nation region part supplier partsupp customer orders lineitem".split(),
    "ssb": "lineorder customer supplier part dwdate".split(),
}
TABLES["heldout"] = TABLES["tpch"]
# How much slower than DataFusion a query may be: what repeats differ by.
SLOWER, SLOWER_MS = 1.15, 1.0


def export(database, data):
    import duckdb

    data.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(database), read_only=True)
    for table in TABLES["tpch"]:
        path = data / f"{table}.parquet"
        connection.execute(
            f"COPY {table} TO '{path}' (FORMAT parquet, COMPRESSION zstd)"
        )


def ssb_export(tpch, data):
    """SSB tables derived from TPC-H's by benchmarks/ssb/from_tpch.sql."""
    import duckdb

    data.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    connection.execute("SET enable_progress_bar = false")
    connection.execute("CREATE SCHEMA tpch")
    for table in TABLES["tpch"]:
        connection.execute(
            f"CREATE VIEW tpch.{table} AS FROM read_parquet('{tpch}/{table}.parquet')"
        )
    for statement in statements(ROOT / "benchmarks/ssb/from_tpch.sql"):
        connection.execute(statement)
    for table in TABLES["ssb"]:
        path = data / f"{table}.parquet"
        connection.execute(
            f"COPY {table} TO '{path}' (FORMAT parquet, COMPRESSION zstd)"
        )
        rows = connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"{table}: {rows} rows")


def statements(path):
    text = "\n".join(
        l for l in path.read_text().splitlines() if not l.strip().startswith("--")
    )
    return [s.strip() for s in text.split(";") if s.strip()]


def queries(suite):
    """The path `parquet_queries` reads and [(name, sql)] in its order."""
    folder = ROOT / "benchmarks" / suite
    if suite in TABLES:
        if suite != "tpch":
            folder = folder / "queries"
        files = sorted(folder.glob("q*.sql" if suite != "heldout" else "*.sql"))
        return folder, [(p.stem, p.read_text().strip().rstrip(";")) for p in files]
    path = folder / "queries.sql"
    lines = [
        l for l in path.read_text().splitlines() if l.strip() and not l.startswith("--")
    ]
    return path, [(str(n), l) for n, l in enumerate(lines, 1)]


def words(texts):
    out = set()
    for text in texts:
        out.update(re.findall(r"[a-z0-9_]+", text.lower()))
    return out


def sources(suite, data):
    """{table: the DuckDB relation that reads it}."""
    if suite in TABLES:
        return {t: f"read_parquet('{data}/{t}.parquet')" for t in TABLES[suite]}
    files = data / "*.parquet" if data.is_dir() else data
    return {
        "hits": "(SELECT * REPLACE "
        "(CAST('1970-01-01'::DATE + EventDate::INTEGER AS DATE) AS EventDate) "
        f"FROM read_parquet('{files}', binary_as_string = true))"
    }


def python_engine(engine, suite, data, runs, warmup, only, resident, threads):
    """One JSON line per query for DuckDB or gpudb."""
    if engine == "gpudb":
        import gpudb

        connection = gpudb.connect(
            ":memory:", config={"threads": threads}, residency="eager"
        )
        raw = connection._raw
    else:
        import duckdb

        connection = raw = duckdb.connect(config={"threads": threads})
    raw.execute("SET enable_progress_bar = false")
    raw.execute("SET TimeZone = 'UTC'")
    picked = [(name, sql) for n, (name, sql) in enumerate(queries(suite)[1], 1)
              if not only or n in only]
    needed = words(sql for _, sql in picked)
    start = time.perf_counter()
    for table, relation in sources(suite, data).items():
        if resident:
            schema = raw.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
            columns = [r[0] for r in schema if r[0].lower() in needed]
            if not columns and table.lower() in needed:
                # A standalone COUNT(*) still needs a resident table.
                columns = [schema[0][0]]
            if not columns:
                continue
            connection.execute(
                f"CREATE TABLE {table} AS SELECT {', '.join(columns)} FROM {relation}"
            )
        else:
            raw.execute(f"CREATE VIEW {table} AS SELECT * FROM {relation}")
    if suite == "clickbench":
        raw.execute("CREATE MACRO to_timestamp_seconds(x) AS make_timestamp(x * 1000000)")
        raw.execute("CREATE MACRO octet_length(x) AS strlen(x)")
    print(json.dumps({"load_ms": (time.perf_counter() - start) * 1e3}), flush=True)
    for n, (name, sql) in enumerate(queries(suite)[1], 1):
        if only and n not in only:
            continue
        times, rows = [], None
        for run in range(1 + warmup + runs):
            start = time.perf_counter()
            rows = connection.execute(sql).fetchall()
            times.append((time.perf_counter() - start) * 1e3)
            if engine == "gpudb" and run == 0:
                manager = getattr(connection, "_manager", None)
                if manager is not None and hasattr(manager, "wait_idle"):
                    manager.wait_idle(120.0)
        record = {"query": n, "name": name, "engine": engine, "times_ms": times,
                  "rows": sorted(map(str, rows))}
        if engine == "gpudb":
            rewrite = connection.last_rewrite()
            record.update(rewritten=bool(rewrite.get("rewritten")),
                          reason=rewrite.get("reason", ""))
        print(json.dumps(record, default=str), flush=True)


def summarize(record, warmup, resident):
    times = record["times_ms"]
    record["first_ms"] = times[0]
    record["repeat_ms"] = min(times[1:])
    if resident:
        record["resident_ms"] = statistics.median(times[1 + warmup:])
    return record


def create(suite):
    return ROOT / "benchmarks" / ("tpch" if suite == "heldout" else suite) / "create.sql"


def ours(args, numbers):
    """The records of Cuberel and DataFusion."""
    path, named = queries(args.suite)
    command = [args.binary, args.device, args.data, create(args.suite), path,
               "--runs", args.warmup + args.runs, "--partitions", args.threads]
    if args.resident:
        command.append("--memory")
    command += args.cuberel_flags.split()
    if args.isolated:
        picks = [[n] for n in numbers]
    else:
        picks = [numbers]
    results = []
    for pick in picks:
        only = ["--only", ",".join(map(str, pick))]
        output = subprocess.run([str(c) for c in command + only], check=True,
                                stdout=subprocess.PIPE, text=True).stdout
        for line in output.splitlines():
            record = json.loads(line)
            record["name"] = named[record["query"] - 1][0]
            results.append(record)
    return results


def check(args, table):
    """Whether no query is slower than DataFusion alone, nor answers otherwise."""
    def slower(row):
        mine, other = row["cuberel"]["resident_ms"], row["datafusion"]["resident_ms"]
        return mine > other * SLOWER and mine > other + SLOWER_MS

    wrong = [n for n, row in table.items() if not row["cuberel"]["same_rows"]]
    slow = [n for n, row in table.items() if slower(row)]
    if slow:
        again = {}
        for r in ours(args, slow):
            r = summarize(r, args.warmup, args.resident)
            again.setdefault(r["query"], {})[r["engine"]] = r
        slow = [n for n in slow if slower(again[n])]
        for n in slow:
            times = [f"{row[n]['cuberel']['resident_ms']:.1f} against "
                     f"{row[n]['datafusion']['resident_ms']:.1f} ms" for row in (table, again)]
            print(f"SLOWER THAN DATAFUSION: {again[n]['cuberel']['name']}, {', then '.join(times)}")
    print(f"check: {len(table)} queries, {len(slow)} slower than DataFusion, "
          f"{len(wrong)} with other rows")
    return not slow and not wrong


def child(engine, args, only):
    command = [sys.executable, "-I", __file__, "_engine", args.suite, str(args.data),
               "--engine", engine, "--runs", str(args.runs), "--warmup", str(args.warmup),
               "--threads", str(args.threads), "--only", ",".join(map(str, sorted(only)))]
    if args.resident:
        command.append("--resident")
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "suite", choices=["tpch", "ssb", "clickbench", "heldout", "export", "ssb-export"]
    )
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path, nargs="?")
    parser.add_argument("--device", default="metal", choices=["cpu", "metal", "host", "none"],
                        help="host: rewrites and CPU operators, no device; none: DataFusion alone")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=None,
                        help="untimed runs after the first (default 3 with --resident, else 0)")
    parser.add_argument("--threads", type=int, default=8,
                        help="DuckDB and gpudb threads, DataFusion partitions")
    parser.add_argument("--only", default="", help="query numbers, as 1,6")
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--check", action="store_true",
                        help="fail when a query is slower than DataFusion; implies "
                        "--resident --isolated --engines cuberel")
    parser.add_argument("--isolated", action=argparse.BooleanOptionalAction,
                        help="use a fresh process per query (default for resident TPC-H)")
    parser.add_argument("--engines", default="duckdb,cuberel",
                        help="any of duckdb, gpudb, cuberel (cuberel includes DataFusion)")
    parser.add_argument("--cuberel-flags", default="",
                        help="more arguments for parquet_queries, as --cpu-placement")
    parser.add_argument("--engine", help=argparse.SUPPRESS)
    parser.add_argument(
        "--binary",
        default=ROOT / "target/release/examples/parquet_queries",
        type=pathlib.Path,
    )
    parser.add_argument("--json", type=pathlib.Path, help="write the raw results")
    args = parser.parse_args()
    if args.check:
        args.resident, args.engines = True, "cuberel"
        if args.isolated is None:
            args.isolated = True
    if args.isolated is None:
        args.isolated = args.resident and args.suite == "tpch"
    if args.warmup is None:
        args.warmup = 3 if args.resident else 0
    if args.suite == "export":
        return export(args.data, args.output)
    if args.suite == "ssb-export":
        return ssb_export(args.data, args.output)
    only = {int(q) for q in args.only.split(",") if q}
    engines = args.engines.split(",")
    results = []
    picked_numbers = sorted(only) if only else list(range(1, len(queries(args.suite)[1]) + 1))
    for engine in ("duckdb", "gpudb"):
        if engine in engines:
            if args.isolated:
                for number in picked_numbers:
                    results += [r for r in child(engine, args, {number}) if "query" in r]
            else:
                results += [r for r in child(engine, args, only) if "query" in r]
    if "cuberel" in engines:
        results += ours(args, picked_numbers)
    results = [summarize(r, args.warmup, args.resident) for r in results]
    table = {}
    for r in results:
        table.setdefault(r["query"], {})[r["engine"]] = r
    reference = {n: row["duckdb"].pop("rows") for n, row in table.items() if "duckdb" in row}
    for n, row in table.items():
        if "gpudb" in row:
            rows = row["gpudb"].pop("rows")
            row["gpudb"]["same_rows"] = n not in reference or rows == reference[n]
    if args.json:
        args.json.write_text("".join(json.dumps(r) + "\n" for r in results))
    shown = [e for e in ("duckdb", "gpudb", "datafusion", "cuberel")
             if any(e in row for row in table.values())]
    kind = "resident_ms" if args.resident else "repeat_ms"
    print(f"query | {' | '.join(f'{e} first, {kind[:-3]}' for e in shown)} | device")
    for n, row in table.items():
        cells = [
            f"{row[e]['first_ms']:.0f}, {row[e][kind]:.1f}" if e in row else "-"
            for e in shown
        ]
        mine = row.get("cuberel", {})
        notes = []
        # Compared with DataFusion, if it ran.
        if mine and "datafusion" in row and not mine["same_rows"]:
            notes.append("DIFFERENT ROWS")
        if "gpudb" in row:
            if not row["gpudb"]["same_rows"]:
                notes.append("GPUDB DIFFERENT ROWS")
            notes.append("gpudb " + ("GPU" if row["gpudb"]["rewritten"]
                                     else f"DuckDB ({row['gpudb']['reason']})"))
        name = next(iter(row.values()))["name"]
        device = len(mine.get("device_nodes", [])) if mine else "-"
        print(f"{name} | {' | '.join(cells)} | {device} {' '.join(notes)}".rstrip())
    for measure in ("first_ms", kind):
        for mine in [e for e in ("cuberel", "gpudb") if e in shown]:
            for other in [e for e in shown if e != mine]:
                pairs = [(row[mine][measure], row[other][measure])
                         for row in table.values() if mine in row and other in row]
                if not pairs:
                    continue
                ratio = math.exp(sum(math.log(a / b) for a, b in pairs) / len(pairs))
                print(f"{measure[:-3]}: {mine} / {other} = {ratio:.3f} (geometric mean)")
    if args.check and not check(args, table):
        sys.exit(1)


def engine_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("marker")
    parser.add_argument("suite")
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("--engine")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--only", default="")
    parser.add_argument("--resident", action="store_true")
    args = parser.parse_args()
    only = {int(q) for q in args.only.split(",") if q}
    python_engine(args.engine, args.suite, args.data, args.runs, args.warmup, only,
                  args.resident, args.threads)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_engine":
        engine_main()
    else:
        main()
