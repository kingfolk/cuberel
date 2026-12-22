#!/usr/bin/env python3
"""Compare fresh-process Metal MSL cache and compiled binary archives.

Build parquet_queries with --features metal,cubecl/persistence first. The
experiment creates separate CubeCL environments under the output directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

from bench_parquet import ROOT, queries


def config(directory, cache, log=False, binary_archive=False):
    directory.mkdir()
    text = '[environment]\npath = "local"\n[compilation]\ncache = ' + str(cache).lower() + '\n'
    if binary_archive:
        text += 'metal_binary_archive = true\n'
    if log:
        text += 'logger = { level = "full", file = "compiled.log", append = true }\n'
    (directory / "cubecl.toml").write_text(text)


def query(binary, directory, suite, data, number, reference=False, trace_archive=False):
    path, _ = queries(suite)
    sql = ROOT / "benchmarks" / suite / "create.sql"
    command = [binary, "metal", data, sql, path, "--memory", "--only", number,
               "--partitions", 8, "--runs", 1, "--engine", "both" if reference else "cuberel"]
    env = dict(os.environ, CUBECL_ENVIRONMENT=f"{suite}-{number}", CUBECL_ENVIRONMENT_RECORDS="off")
    if trace_archive:
        command.append("--trace-metal-cache")
    process = subprocess.run(list(map(str, command)), cwd=directory, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE if trace_archive else None,
                             text=True, check=True)
    records = [json.loads(line) for line in process.stdout.splitlines() if line.startswith("{")]
    adapted = [r for r in records if r["engine"] == "cuberel" and r["query"] == number]
    if len(adapted) != 1 or not adapted[0]["device_nodes"]:
        raise RuntimeError(f"{suite} Q{number}: expected a device aggregate/join")
    if reference and adapted[0]["same_rows"] is not True:
        raise RuntimeError(f"{suite} Q{number}: row mismatch")
    if trace_archive:
        adapted[0].update(archive_hits=process.stderr.count("Metal binary archive hit"),
                          archive_misses=(process.stderr.count("Metal binary archive miss")
                                          + process.stderr.count("Unable to open Metal binary archive")),
                          archive_log=process.stderr)
        if not adapted[0]["archive_hits"] or adapted[0]["archive_misses"]:
            raise RuntimeError(f"{suite} Q{number}: expected cached Metal pipelines\n{process.stderr}")
    return adapted[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--tpch", type=Path, required=True)
    parser.add_argument("--clickbench", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--archive-probe", action="store_true")
    parser.add_argument("--binary-cache", action="store_true",
                        help="also measure the experimental CubeCL Metal binary archive cache")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    binary = args.binary.resolve()
    args.output.mkdir(parents=True)
    root = args.output.resolve()
    on, off, logging = (root / name for name in ("cache-on", "cache-off", "sources-log"))
    config(on, True)
    config(off, False)
    directories = {"off": off, "on": on}
    if args.binary_cache:
        archives = root / "cache-binary"
        config(archives, True, binary_archive=True)
        directories["binary"] = archives
    cases = [("tpch", args.tpch.resolve(), q) for q in (1, 13, 15)]
    cases.append(("clickbench", args.clickbench.resolve(), 13))
    with (root / "msl-cache.jsonl").open("w") as raw:
        for suite, data, number in cases:
            for mode, directory in directories.items():
                if mode == "off":
                    continue
                first = query(binary, directory, suite, data, number, reference=True)
                first.update(suite=suite, mode=f"fill-{mode}", round=0)
                raw.write(json.dumps(first) + "\n")
            values = {mode: [] for mode in directories}
            for round_index in range(args.rounds):
                mode_names = list(directories)
                offset = round_index % len(mode_names)
                modes = mode_names[offset:] + mode_names[:offset]
                for mode in modes:
                    record = query(binary, directories[mode], suite, data, number)
                    record.update(suite=suite, mode=mode, round=round_index + 1)
                    values[mode].append(record["times_ms"][0])
                    raw.write(json.dumps(record) + "\n")
                    raw.flush()
            cells = ", ".join(f"{mode} {statistics.median(times):.1f} ms" for mode, times in values.items())
            print(f"{suite} Q{number}: {cells}", flush=True)
            for mode, directory in directories.items():
                if mode == "off":
                    continue
                checked = query(binary, directory, suite, data, number, reference=True,
                                trace_archive=mode == "binary")
                checked.update(suite=suite, mode=f"check-{mode}", round=args.rounds + 1)
                raw.write(json.dumps(checked) + "\n")
                raw.flush()
    if not args.archive_probe:
        return
    config(logging, False, log=True)
    for suite, data, number in cases:
        query(binary, logging, suite, data, number)
    sources, archives = root / "sources", root / "archives"
    sources.mkdir()
    archives.mkdir()
    log = (logging / "compiled.log").read_text()
    for source in re.findall(r"source:\s*```msl\s*\n(.*?)\n```\s*\[END_KERNEL_COMPILATION\]", log, flags=re.S):
        digest = hashlib.sha256(source.encode()).hexdigest()
        (sources / f"{digest}.msl").write_text(source)
    if not list(sources.glob("*.msl")):
        raise RuntimeError("no generated MSL found in compilation log")
    runner = root / "metal_archive_probe"
    subprocess.run(["swiftc", "-O", str(ROOT / "benchmarks/compare/metal_archive_probe.swift"),
                    "-o", str(runner)], check=True)
    with (root / "archives.jsonl").open("w") as output:
        for round_index, mode in enumerate(["fill", "plain", "hit", "hit", "plain", "plain", "hit"]):
            text = subprocess.check_output([str(runner), mode, str(sources), str(archives)], text=True)
            for line in text.splitlines():
                record = json.loads(line)
                record["round"] = round_index
                output.write(json.dumps(record) + "\n")
            output.flush()
            print(f"binary archives {mode}, round {round_index}", flush=True)


if __name__ == "__main__":
    main()
