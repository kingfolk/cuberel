#!/usr/bin/env python3
"""Optimistic resident Metal star-join + exact aggregate experiment for SSB Q2–Q4.

Prepares dense dimension maps and immutable fact columns outside GPU timing.
Checks every group, sum and count against DuckDB over the original Parquet
files. The GPU wall time includes dispatch, synchronization, and combining
partial aggregates. Map preparation is reported separately. This is a native
Metal prototype, not the Cuberel SQL execution path.

--tuned-cpu runs benchmarks/ssb/fusion_cpu.rs on the same maps and columns: the
control that a gain of the device has to beat. Its groups are checked as well.
It tests the dimensions in their fastest order; --best-order does the same for
the Metal kernel, so give both for a fair comparison.
"""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DIMS = [("dwdate", "d_datekey"), ("customer", "c_custkey"),
        ("supplier", "s_suppkey"), ("part", "p_partkey")]
FACT = ["lo_orderdate", "lo_custkey", "lo_suppkey", "lo_partkey", "lo_revenue", "lo_supplycost"]
# Each entry is (dimension predicate, optional grouping column). None means
# the query does not join that dimension. The SQL reference is read directly
# from the benchmark files so disagreement fails the result check.
def eq(column, *values):
    return column, "in", values


def between(column, low, high):
    return column, "between", (low, high)


DATE = (None, "d_year")
DATE_97 = (between("d_year", 1992, 1997), "d_year")
DATE_98 = (eq("d_year", 1997, 1998), "d_year")
CUSTOMER_AMERICA = (eq("c_region", "AMERICA"), None)
SUPPLIER_AMERICA = (eq("s_region", "AMERICA"), None)
MFG = (eq("p_mfgr", "MFGR#1", "MFGR#2"), None)
CITY_CUSTOMER = (eq("c_city", "UNITED KI1", "UNITED KI5"), "c_city")
CITY_SUPPLIER = (eq("s_city", "UNITED KI1", "UNITED KI5"), "s_city")
SPECS = {
    "q2.1": (DATE, None, SUPPLIER_AMERICA, (eq("p_category", "MFGR#12"), "p_brand1")),
    "q2.2": (DATE, None, (eq("s_region", "ASIA"), None), (between("p_brand1", "MFGR#2221", "MFGR#2228"), "p_brand1")),
    "q2.3": (DATE, None, (eq("s_region", "EUROPE"), None), (eq("p_brand1", "MFGR#2239"), "p_brand1")),
    "q3.1": (DATE_97, (eq("c_region", "ASIA"), "c_nation"), (eq("s_region", "ASIA"), "s_nation"), None),
    "q3.2": (DATE_97, (eq("c_nation", "UNITED STATES"), "c_city"), (eq("s_nation", "UNITED STATES"), "s_city"), None),
    "q3.3": (DATE_97, CITY_CUSTOMER, CITY_SUPPLIER, None),
    "q3.4": ((eq("d_yearmonth", "Dec1997"), "d_year"), CITY_CUSTOMER, CITY_SUPPLIER, None),
    "q4.1": (DATE, (CUSTOMER_AMERICA[0], "c_nation"), SUPPLIER_AMERICA, MFG),
    "q4.2": (DATE_98, CUSTOMER_AMERICA, (SUPPLIER_AMERICA[0], "s_nation"), (MFG[0], "p_category")),
    "q4.3": (DATE_98, CUSTOMER_AMERICA, (eq("s_nation", "UNITED STATES"), "s_city"), (eq("p_category", "MFGR#14"), "p_brand1")),
}


def predicate_sql(predicate):
    if predicate is None:
        return "TRUE"
    column, op, values = predicate
    literals = ["'" + v.replace("'", "''") + "'" if isinstance(v, str) else str(v) for v in values]
    if op == "between":
        return f"{column} BETWEEN {literals[0]} AND {literals[1]}"
    return f"{column} IN ({', '.join(literals)})"


def mask_values(column, op, values):
    if pa.types.is_dictionary(column.type):
        accepted = pc.indices_nonzero(mask_values(column.dictionary, op, values))
        return pc.is_in(column.indices, value_set=pc.cast(accepted, column.indices.type))
    if op == "between":
        return pc.and_(pc.greater_equal(column, values[0]), pc.less_equal(column, values[1]))
    return pc.is_in(column, value_set=pa.array(values, type=column.type))


def load_dimensions(data):
    snapshots = {}
    encode_ms = 0.0
    for i, (table, key) in enumerate(DIMS):
        columns = {key}
        for specs in SPECS.values():
            if specs[i] is not None:
                predicate, group = specs[i]
                if predicate:
                    columns.add(predicate[0])
                if group:
                    columns.add(group)
        snapshot = pq.read_table(data / f"{table}.parquet", columns=sorted(columns)).combine_chunks()
        start = time.perf_counter()
        arrays = {}
        for name in snapshot.column_names:
            column = snapshot[name].combine_chunks()
            arrays[name] = pc.dictionary_encode(column) if pa.types.is_string(column.type) else column
        encode_ms += (time.perf_counter() - start) * 1000
        snapshots[table] = arrays
    return snapshots, encode_ms


def filtered_columns(db, snapshots, table, key, predicate, group):
    if snapshots is None:
        select = f"{key}, {group}" if group else key
        rows = db.execute(f"SELECT {select} FROM {table} WHERE {predicate_sql(predicate)}").to_arrow_table()
        return rows[key].combine_chunks(), rows[group].combine_chunks() if group else None
    columns = snapshots[table]
    keys = columns[key]
    labels = columns[group] if group else None
    if predicate:
        column, op, values = predicate
        mask = mask_values(columns[column], op, values)
        keys = pc.filter(keys, mask)
        if labels is not None:
            labels = pc.filter(labels, mask)
    return keys, labels


def group_ordinals(column):
    if pa.types.is_dictionary(column.type):
        # Restrict the group domain to surviving dictionary entries.
        present = pc.unique(column.indices).to_pylist()
        by_label = sorted((column.dictionary[i].as_py(), i) for i in present)
        values, ids = zip(*by_label)
        return values, pc.index_in(column.indices, value_set=pa.array(ids, type=column.indices.type))
    values = sorted(pc.unique(column).to_pylist())
    return values, pc.index_in(column, value_set=pa.array(values, type=column.type))


def export_fact(data, output):
    parquet = pq.ParquetFile(data / "lineorder.parquet")
    for index, name in enumerate(FACT):
        with (output / f"fact-{index}.i32").open("wb") as file:
            for batch in parquet.iter_batches(columns=[name], batch_size=1 << 20):
                col = batch.column(0)
                if str(col.type) != "int32" or col.null_count:
                    raise ValueError(f"{name} must be a non-null Int32 column")
                start = col.offset * 4
                file.write(memoryview(col.buffers()[1])[start:start + len(col) * 4])
    return parquet.metadata.num_rows


def prepare_query(db, snapshots, output, name, specs, domains):
    prepare_ms = 0.0
    groups, mask = 1, 0
    columns, codes, bases, lengths = [], [], [], []
    for index, ((table, key), spec) in enumerate(zip(DIMS, specs)):
        start = time.perf_counter()
        if spec is None:
            mapping, base = pa.array([0], type=pa.int32()), 0
        else:
            mask |= 1 << index
            predicate, group = spec
            base, high = domains[table]
            keys, labels = filtered_columns(db, snapshots, table, key, predicate, group)
            indices = pc.subtract_checked(keys, pa.scalar(base, pa.int32()))
            if group:
                values, ordinals = group_ordinals(labels)
                encode = {value: i * groups for i, value in enumerate(values)}
                payload = pc.multiply_checked(ordinals, pa.scalar(groups, pa.int32()))
                columns.append(group)
                codes.append(encode)
                groups *= len(values)
            else:
                payload = pa.repeat(pa.scalar(0, pa.int32()), len(indices))
            mapping = pc.fill_null(pc.scatter(payload, indices, max_index=high - base), -1)
            if len(mapping) != high - base + 1:
                raise ValueError(f"{name}: incorrect lookup map length for {table}")
        bases.append(base)
        lengths.append(len(mapping))
        prepare_ms += (time.perf_counter() - start) * 1000
        with (output / f"{name}-map-{index}.i32").open("wb") as file:
            file.write(memoryview(mapping.buffers()[1])[:len(mapping) * 4])
    # Reuse the original FROM/WHERE, not the manually described maps, to
    # independently evaluate exact groups and row counts.
    sql = (ROOT / "benchmarks/ssb/queries" / f"{name}.sql").read_text()
    match = re.search(r"\bFROM\b(.*?)\bGROUP BY\b(.*?)\bORDER BY\b", sql, re.I | re.S)
    assert match and set(map(str.strip, match[2].split(","))) == set(columns)
    profit = name.startswith("q4.")
    value = "lo_revenue - lo_supplycost" if profit else "lo_revenue"
    keys = ", ".join(columns)
    reference = db.execute(f"SELECT {keys}, sum({value}), count(*) FROM {match[1]} GROUP BY {keys}").fetchall()
    expected = {str(sum(code[v] for code, v in zip(codes, row[:-2]))): list(row[-2:])
                for row in reference}
    if not groups or len(expected) != len(reference):
        raise ValueError(f"{name}: invalid group encoding")
    return dict(name=name, groups=groups, mask=mask, profit=profit, bases=bases,
                lengths=lengths, expected=expected, prepare_ms=prepare_ms)


def run_tuned_cpu(output, queries, rounds, threads):
    """Times of the Rust control for each query, after checking its groups."""
    binary = output / "fusion_cpu"
    subprocess.run(["rustc", "-O", "-C", "target-cpu=native", "--edition", "2024",
                    str(ROOT / "benchmarks/ssb/fusion_cpu.rs"), "-o", str(binary)], check=True)
    with (output / "queries.txt").open("w") as file:
        for q in queries:
            print(q["name"], q["groups"], q["mask"], int(q["profit"]), *q["bases"], file=file)
    lines = subprocess.run([str(binary.resolve()), str(output), str(rounds), str(threads)],
                           stdout=subprocess.PIPE, text=True, check=True).stdout.splitlines()
    times = {}
    for query, line in zip(queries, lines, strict=True):
        record = json.loads(line)
        if record["query"] != query["name"] or record["groups"] != query["expected"]:
            raise ValueError(f"{query['name']}: the CPU control's groups are wrong")
        times[query["name"]] = record["tuned_cpu_ms"]
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--cpu-partitions", type=int, help="pair the Metal kernel with a CPU scan on the same buffers")
    parser.add_argument("--tuned-cpu", type=int, metavar="THREADS", help="also time the tuned Rust CPU control")
    parser.add_argument("--best-order", action="store_true",
                        help="the Metal kernel tries every order of the dimensions and uses 16-bit maps")
    parser.add_argument("--shards", type=int, default=128)
    parser.add_argument("--map-engine", choices=["arrow", "duckdb"], default="arrow")
    parser.add_argument("--runner", type=Path, help="previously built fusion_probe executable")
    args = parser.parse_args()
    if args.rounds < 1 or args.shards < 1:
        parser.error("rounds and shards must be positive")
    if args.cpu_partitions is not None and not 1 <= args.cpu_partitions <= 256:
        parser.error("cpu-partitions must be between 1 and 256")
    if args.tuned_cpu is not None and not 1 <= args.tuned_cpu <= 256:
        parser.error("tuned-cpu must be between 1 and 256")
    args.output.mkdir(parents=True)
    runner = args.runner or args.output / "fusion_probe"
    if not args.runner:
        subprocess.run(["swiftc", "-O", str(ROOT / "benchmarks/ssb/fusion_probe.swift"),
                        "-o", str(runner)], check=True)
    rows = export_fact(args.data, args.output)
    db = duckdb.connect(config={"threads": 8})
    for table, _ in DIMS:
        db.from_parquet(str(args.data / f"{table}.parquet")).create(table)
    db.from_parquet(str(args.data / "lineorder.parquet")).create_view("lineorder")
    domains = {table: db.execute(f"SELECT min({key}), max({key}) FROM {table}").fetchone()
               for table, key in DIMS}
    snapshots, encode_ms = load_dimensions(args.data) if args.map_engine == "arrow" else (None, 0.0)
    queries = [prepare_query(db, snapshots, args.output, name, specs, domains) for name, specs in SPECS.items()]
    db.close()
    del snapshots
    (args.output / "manifest.json").write_text(json.dumps(dict(rows=rows, queries=queries, map_engine=args.map_engine, snapshot_encode_ms=encode_ms)))
    with (args.output / "raw.jsonl").open("w") as raw:
        extra = [str(args.cpu_partitions)] if args.cpu_partitions is not None else []
        extra += ["--best-order"] if args.best_order else []
        subprocess.run([str(runner.resolve()), str(args.output), str(args.rounds), str(args.shards), *extra],
                       stdout=raw, check=True)
    records = [json.loads(line) for line in (args.output / "raw.jsonl").read_text().splitlines()]
    assert len(records) == len(queries) and all(r["correct"] for r in records)
    tuned = run_tuned_cpu(args.output, queries, args.rounds, args.tuned_cpu) if args.tuned_cpu else {}
    if tuned:
        (args.output / "tuned-cpu.json").write_text(json.dumps(tuned))
    for record in records:
        cpu = ""
        if args.cpu_partitions is not None:
            if record.get("cpu_partitions") != args.cpu_partitions or len(record["cpu_ms"]) != args.rounds:
                raise ValueError("missing matched CPU timings")
            cpu = f"CPU {statistics.median(record['cpu_ms']):.2f} ms, "
        if tuned:
            # The first run also brings the columns into memory.
            cpu += f"tuned CPU {statistics.median(tuned[record['query']][1:]):.2f} ms, "
        print(f"{record['query']}: wall {statistics.median(record['wall_ms']):.2f} ms, "
              f"GPU {statistics.median(record['gpu_ms']):.2f} ms, "
              f"{cpu}map preparation {record['prepare_ms']:.1f} ms")


if __name__ == "__main__":
    main()
