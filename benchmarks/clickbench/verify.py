#!/usr/bin/env python3
"""Check Cuberel's answers to the 43 ClickBench queries against DuckDB's.

    cargo build --release --locked --features cli --bin cuberel
    benchmarks/clickbench/verify.py DATA [--only 1,24]

DATA is a directory with the parts of `hits`, or one file. Needs the `duckdb`
Python package.

Most queries end in ORDER BY ... LIMIT with ties, so that several answers are
right. Two checks take the place of comparing them:

* without ORDER BY and LIMIT, both must return the same rows, all of them;
* with them, Cuberel must return the right number of rows, and each one must be
  among those that some order of the ties puts within the limit.
"""
import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import duckdb

ROOT = pathlib.Path(__file__).resolve().parent
QUERIES = ROOT / "queries.sql"
# The sort key of these is not a column of the result.
HIDDEN_KEYS = {24: '"EventTime"', 25: '"EventTime"', 27: '"EventTime", "SearchPhrase"'}


def lines(path):
    text = [l.strip() for l in path.read_text().splitlines()]
    return [l.rstrip(";") for l in text if l and not l.startswith("--")]


def split(query):
    """The query without its order and limit, the order, the limit, the offset."""
    limit = offset = order = None
    if found := re.search(r"\sLIMIT (\d+)(?: OFFSET (\d+))?$", query):
        limit, offset = int(found[1]), int(found[2] or 0)
        query = query[: found.start()]
    if (at := query.rfind(" ORDER BY ")) > 0:
        query, order = query[:at], query[at + 10 :]
    return query, order, limit, offset


def normal(name, data_type):
    """An expression for column `name` that both engines give the same value."""
    column = f'"{name}"'
    if data_type in ("DOUBLE", "FLOAT"):
        # The last digits depend on the order of a sum.
        return f"printf('%.12e', {column}::DOUBLE)"
    if "INT" in data_type:
        return f"{column}::HUGEINT"
    if data_type == "TIMESTAMP":
        return f"epoch({column})::HUGEINT"
    return column


def sort_column(number, order, names):
    """Which column of the result `order` sorts by."""
    if number == 43:
        # It repeats the expression of the first one.
        return 0
    key = order.removesuffix(" DESC").strip('"')
    return names.index("count_star()" if key == "COUNT(*)" else
                       next(name for name in names if name.lower() == key.lower()))


def within(key, down, limit, offset):
    """Whether a row can be within the limit: the places that the rows with its
    `key` share reach into it."""
    first = f"rank() OVER (ORDER BY {key} {down})"
    last = f"{first} + count(*) OVER (PARTITION BY {key}) - 1"
    return f"{first} <= {offset + limit} AND {last} > {offset}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("--only", default="", help="query numbers, as 1,24")
    parser.add_argument("--memory-limit", default="6GB")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "metal"])
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT.parent.parent / "target/release/cuberel"
    )
    args = parser.parse_args()
    only = {int(n) for n in args.only.split(",") if n}
    queries = {n: q for n, q in enumerate(lines(QUERIES), 1) if not only or n in only}
    files = args.data / "*.parquet" if args.data.is_dir() else args.data

    db = duckdb.connect(config={"memory_limit": "5GB"})
    db.execute("SET enable_progress_bar = false; SET TimeZone = 'UTC'")
    db.execute("CREATE MACRO to_timestamp_seconds(x) AS make_timestamp(x::BIGINT * 1000000)")
    db.execute("CREATE MACRO octet_length(x) AS strlen(x)")
    db.execute(
        "CREATE VIEW hits AS SELECT * EXCLUDE (EventDate), "
        "CAST('1970-01-01'::DATE + EventDate::INTEGER AS DATE) AS EventDate "
        f"FROM read_parquet('{files}', binary_as_string = true)"
    )
    work = pathlib.Path(tempfile.mkdtemp(prefix="clickbench-"))
    wrong = 0
    try:
        script = [l.replace("{data}", str(args.data)) + ";" for l in lines(ROOT / "create.sql")]
        for n, query in queries.items():
            script.append(f"COPY ({split(query)[0]}) TO '{work}/{n}-all.parquet';")
            script.append(f"COPY ({query}) TO '{work}/{n}.parquet';")
        (work / "queries.sql").write_text("\n".join(script))
        command = [args.binary, "--memory-limit", args.memory_limit, "--device", args.device,
                   "-o", "csv", "-f", work / "queries.sql"]
        subprocess.run([str(c) for c in command], check=True, stdout=subprocess.DEVNULL)
        for n, query in queries.items():
            base, order, limit, offset = split(query)
            columns = [(name, t) for name, t, *_ in db.execute(f"DESCRIBE {base}").fetchall()]
            numbered = [(f"c{i}", t) for i, (_, t) in enumerate(columns)]
            names = ", ".join(c for c, _ in numbered)
            select = ", ".join(f"{normal(c, t)} AS {c}" for c, t in numbered)

            def written(file):
                """What Cuberel wrote. Parquet has no timestamps in seconds."""
                types = db.execute(f"DESCRIBE FROM read_parquet('{work}/{file}')").fetchall()
                seconds = [t == "TIMESTAMP" and w[1] == "BIGINT"
                           for (_, t), w in zip(numbered, types)]
                exprs = [f"{c}::HUGEINT" if s else normal(c, t)
                         for (c, t), s in zip(numbered, seconds)]
                exprs = ", ".join(f"{e} AS {c}" for e, (c, _) in zip(exprs, numbered))
                return f"SELECT {exprs} FROM read_parquet('{work}/{file}') t({names})"

            count = lambda sql: db.execute(f"SELECT count(*) FROM ({sql})").fetchone()[0]
            db.execute(f"CREATE OR REPLACE TEMP TABLE want AS SELECT {select} FROM ({base}) t({names})")
            db.execute(f"CREATE OR REPLACE TEMP TABLE have AS {written(f'{n}-all.parquet')}")
            rows = count("FROM want")
            problems = [
                f"{count('FROM want EXCEPT ALL FROM have')} rows are missing",
                f"{count('FROM have EXCEPT ALL FROM want')} are too many",
            ]
            problems = [p for p in problems if not p.startswith("0 ")]
            if limit is not None:
                db.execute(f"CREATE OR REPLACE TEMP TABLE part AS {written(f'{n}.parquet')}")
                expected = min(limit, max(0, rows - offset))
                if (found := count("FROM part")) != expected:
                    problems.append(f"{found} rows instead of {expected} within the limit")
                if not order:
                    candidates = "FROM want"
                elif n in HIDDEN_KEYS:
                    inner = f"{base} QUALIFY {within(HIDDEN_KEYS[n], '', limit, offset)}"
                    candidates = f"SELECT {select} FROM ({inner}) t({names})"
                else:
                    place = sort_column(n, order, [name for name, _ in columns])
                    key = f"c{place}::DOUBLE" if columns[place][1] == "DOUBLE" else f"c{place}"
                    down = "DESC" if order.endswith(" DESC") else ""
                    candidates = f"FROM want QUALIFY {within(key, down, limit, offset)}"
                if outside := count(f"FROM part EXCEPT ALL ({candidates})"):
                    problems.append(f"{outside} rows do not belong within the limit")
            wrong += bool(problems)
            print(f"{n:>2} {rows:>9} rows {'; '.join(problems) or 'ok'}", flush=True)
    finally:
        shutil.rmtree(work)
    sys.exit(f"{wrong} queries are wrong" if wrong else 0)


if __name__ == "__main__":
    main()
