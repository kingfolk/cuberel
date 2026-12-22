#!/usr/bin/env python3
"""Compare resident host and Metal queries in alternating fresh processes."""
import argparse
import json
import pathlib
import statistics
import subprocess

from bench_parquet import ROOT, queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["tpch", "ssb", "clickbench"])
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("--binary", type=pathlib.Path,
                        default=ROOT / "target/release/examples/parquet_queries")
    parser.add_argument("--only", default="", help="query numbers such as 1,6")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=pathlib.Path, required=True, help="new JSONL file")
    parser.add_argument("--engine", choices=["both", "cuberel"], default="both",
                        help="both validates Cuberel against DataFusion in each process")
    args = parser.parse_args()
    if min(args.rounds, args.runs, args.threads) < 1 or args.warmup < 0:
        parser.error("rounds, runs and threads must be positive; warmup nonnegative")
    path, suite = queries(args.suite)
    selected = [int(q) for q in args.only.split(",") if q] or list(range(1, len(suite) + 1))
    if len(set(selected)) != len(selected) or any(q < 1 or q > len(suite) for q in selected):
        parser.error("queries must be unique numbers within the suite")
    create = ROOT / "benchmarks" / args.suite / "create.sql"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mismatch = []
    with args.output.open("x") as output:
        for query in selected:
            records = {"host": [], "metal": []}
            for round_index in range(args.rounds):
                modes = ("host", "metal") if (round_index + query) % 2 else ("metal", "host")
                for mode in modes:
                    command = [args.binary, mode, args.data, create, path,
                               "--only", query, "--memory", "--engine", args.engine,
                               "--partitions", args.threads, "--runs", args.warmup + args.runs]
                    process = subprocess.run([str(c) for c in command], check=True,
                                             stdout=subprocess.PIPE, text=True)
                    found = [json.loads(line) for line in process.stdout.splitlines()]
                    cuberel = [r for r in found if r["engine"] == "cuberel"]
                    if len(cuberel) != 1 or any(r["query"] != query for r in found):
                        raise RuntimeError(f"{mode} query {query}: unexpected records")
                    for record in found:
                        times = record["times_ms"]
                        if len(times) != 1 + args.warmup + args.runs:
                            raise RuntimeError(f"{mode} query {query}: incomplete samples")
                        record.update(suite=args.suite, name=suite[query - 1][0], mode=mode,
                                      round=round_index + 1,
                                      resident_ms=statistics.median(times[1 + args.warmup:]))
                        output.write(json.dumps(record) + "\n")
                    output.flush()
                    record = cuberel[0]
                    if args.engine == "both" and record.get("same_rows") is not True:
                        mismatch.append((query, mode, round_index + 1))
                    records[mode].append(record)
            host, metal = (statistics.median(r["resident_ms"] for r in records[mode])
                           for mode in ("host", "metal"))
            first_host, first_metal = (statistics.median(r["first_ms"] for r in records[mode])
                                       for mode in ("host", "metal"))
            nodes = sorted({node for r in records["metal"] for node in r["device_nodes"]})
            print(f"Q{query}: host {host:.1f} ms, metal {metal:.1f} ms, "
                  f"host/metal {host / metal:.3f}x; first {first_host:.1f}/{first_metal:.1f}; "
                  f"device {', '.join(nodes) or '-'}", flush=True)
    if mismatch:
        raise SystemExit(f"Row mismatches (query, mode, round): {mismatch}")


if __name__ == "__main__":
    main()
