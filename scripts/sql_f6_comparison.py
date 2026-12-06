#!/usr/bin/env python3
"""Run a bounded, fresh-process SQL F6 aggregate-completion comparison."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import sql_acceptance as acceptance
import sql_candidate_comparison as comparison
import sql_reduction_comparison as reduction

ROOT = Path(__file__).resolve().parents[1]
SAFE_ENV = comparison.SAFE_ENV
STUDIES = ("bitmap", "completion", "same-binary")
AGGREGATE_COMPLETION_MODES = ("per-batch", "windowed")
FIXTURE_BATCHES = (65536, 262144)
REQUIRED_METRICS = (
    "upload_calls", "upload_buffers", "upload_bytes", "readback_calls", "readback_bytes",
    "readback_buffers", "allocation_calls", "allocation_bytes", "launches", "count_reads",
    "input_batches", "completed_requests", "actual_fused_requests", "actual_unfused_requests",
    "output_rows", "peak_device_bytes", "peak_host_bytes", "max_request_device_bytes",
    "shared_host_limit_bytes", "shared_device_limit_bytes", "peak_requests", "define_calls",
)
PROFILE_COUNTS = comparison.PROFILE_COUNTS
PROFILE_BYTES = comparison.PROFILE_BYTES
aggregate_budget = reduction.aggregate_budget


def validate_fixture(case):
    if case["workload"] not in ("aggregate", "project"):
        raise ValueError("reduction comparison workloads must be aggregate or project")
    if (type(case["rows"]) is not int or case["rows"] <= 0 or case["pass_percent"] != 50
            or case["null_percent"] not in (0, 20) or case["batches"] != 1
            or case["partitions"] != 1 or len(case["batch_sizes"]) != 1
            or case["batch_sizes"][0] not in FIXTURE_BATCHES
            or case["rows"] % case["batch_sizes"][0] != 0
            or case["readback_modes"] != ["batched"]):
        raise ValueError("fixtures require positive rectangular rows, threshold 50, NULL 0/20, "
                         "one source batch/partition, batch size 65536/262144, and batched readback")
    if case["workload"] == "project" and (case["rows"] != 65536
                                           or case["batch_sizes"][0] != 65536
                                           or case["null_percent"] != 20):
        raise ValueError("projection control is fixed at 65536 rows, batch size 65536, NULL 20")


def validate_manifest_cases(cases):
    """Pin this runner to the five F5 fixtures and their known order/shapes."""
    required = {
        "primary": ("aggregate", 1048576, 20, 262144),
        "no-null": ("aggregate", 1048576, 0, 262144),
        "batch64k": ("aggregate", 1048576, 20, 65536),
        "scale8m": ("aggregate", 8388608, 20, 262144),
        "project-output": ("project", 65536, 20, 65536),
    }
    if (len(cases) != 5 or [case.get("id") for case in cases] !=
            ["primary", "scale8m", "batch64k", "no-null", "project-output"]):
        raise ValueError("F6 manifest must contain exactly the five frozen F5 fixtures")
    for case in cases:
        validate_fixture(case)
        workload, rows, null_percent, batch = required[case["id"]]
        if (case["workload"], case["rows"], case["null_percent"], case["batch_sizes"][0]) != (
                workload, rows, null_percent, batch):
            raise ValueError(f"F6 fixture {case['id']} differs from the frozen five-case shape")
        if case["pass_percent"] != 50 or case["batches"] != 1 or case["partitions"] != 1:
            raise ValueError(f"F6 fixture {case['id']} differs from the frozen five-case shape")
        if (case["shared_host_bytes"], case["shared_device_bytes"]) != (268435456, 67108864):
            raise ValueError(f"F6 fixture {case['id']} differs from frozen shared caps")


def _integer(row, field, label="metric"):
    value = row.get(field)
    if value is None or not value.isdecimal():
        raise RuntimeError(f"missing/noninteger {field} in {label}")
    return int(value)


def aggregate_completion_budget(case, mode):
    """Return F5 multirow counters with the frozen F6 completion changes."""
    if mode not in AGGREGATE_COMPLETION_MODES:
        raise ValueError("aggregate completion mode must be per-batch or windowed")
    expected = aggregate_budget(case, "multirow")
    if mode == "windowed" and case["workload"] == "aggregate":
        n = case["rows"] // case["batch_sizes"][0]
        if n % 2:
            raise ValueError("windowed aggregate fixtures require an even batch count")
        expected["readback_calls"] = n // 2
        expected["readback_bytes"] = 36 * n
        expected["readback_buffers"] = 9 * n
        expected["peak_requests"] = 2
        expected["peak_device_bytes"] = 2 * expected["max_request_device_bytes"]
    elif case["workload"] == "aggregate":
        expected["peak_requests"] = 1
    else:
        expected["peak_requests"] = 1
    return expected


def completion_workspace_bytes(case):
    return 11264 + 224 * case["batch_sizes"][0]


PROJECT_BUDGET = {
    "upload_calls": 1, "upload_buffers": 5, "upload_bytes": 802816,
    "allocation_calls": 16, "allocation_bytes": 3432580,
    "max_request_device_bytes": 3432580, "peak_device_bytes": 3432580,
    "launches": 11, "readback_calls": 7, "readback_bytes": 629140,
    "readback_buffers": 7, "count_reads": 1, "input_batches": 2,
    "completed_requests": 2, "actual_fused_requests": 0,
    "actual_unfused_requests": 2, "output_rows": 26214,
    "peak_requests": 1,
}
F5_PEAK_HOST_BYTES = {
    "primary": 67387160,
    "no-null": 67124888,
    "batch64k": 23346968,
    "scale8m": 127942424,
    "project-output": 15498916,
}


def _check_expected(row, expected, label):
    internal = {"n", "payload", "partial_per_batch"}
    for field, value in expected.items():
        # Profiling Off correctly leaves optional scopes blank. Host graph and
        # byte metrics are checked independently by _check_profile below.
        if field in internal or field.startswith("profile_"):
            continue
        if _integer(row, field, label) != value:
            raise RuntimeError(f"{label} {field} differs from frozen contract: "
                               f"expected {value}, got {row.get(field)!r}")


def _check_profile(row, case, mode, label):
    for field in PROFILE_BYTES:
        _integer(row, field, label)
    for field in PROFILE_COUNTS:
        _integer(row, field, label)
    if case["workload"] == "aggregate":
        n = case["rows"] // case["batch_sizes"][0]
        expected = {"profile_value_encode_bytes": 8 * case["rows"],
                    "profile_validity_expand_bytes": 0,
                    "profile_validity_expand_ns": 0,
                    "profile_validity_encode_bytes": aggregate_budget(case, mode)["payload"] - 8 * case["rows"],
                    "profile_graph_aggregate_partial": n,
                    "profile_graph_aggregate_merge": aggregate_budget(case, mode)["profile_graph_aggregate_merge"],
                    "profile_graph_other_kernels": 0}
        for field, value in expected.items():
            if _integer(row, field, label) != value:
                raise RuntimeError(f"{label} {field} differs from frozen profile contract")
    else:
        if _integer(row, "profile_value_encode_bytes", label) != 786432:
            raise RuntimeError(f"{label} profile_value_encode_bytes differs from F4 projection contract")
        if _integer(row, "profile_validity_expand_bytes", label) != 0:
            raise RuntimeError(f"{label} compact projection expands no validity bytes")
        if _integer(row, "profile_validity_expand_ns", label) != 0:
            raise RuntimeError(f"{label} compact projection expansion time must be zero")
        if _integer(row, "profile_validity_encode_bytes", label) != 16384:
            raise RuntimeError(f"{label} profile_validity_encode_bytes differs from F4 projection contract")


def validate_workloads(rows_by_variant, case, study, include_host=False):
    """Check matched F5 work and exact F6 completion resource deltas."""
    validate_fixture(case)
    if study not in STUDIES:
        raise ValueError("study must be bitmap, completion, or same-binary")
    candidate_mode = "per-batch" if study == "bitmap" else "windowed"
    metal = ["baseline-off", "candidate-off"]
    if include_host:
        metal.extend(("baseline-host", "candidate-host"))
    for variant in metal:
        if variant not in rows_by_variant or not rows_by_variant[variant]:
            raise RuntimeError(f"missing samples for {variant}")
    count = len(rows_by_variant[metal[0]])
    if any(len(rows_by_variant[v]) != count for v in metal):
        raise RuntimeError("Metal variant sample counts differ")
    for sample in range(count):
        for variant in ("baseline-off", "baseline-host"):
            if variant not in rows_by_variant:
                continue
            row = rows_by_variant[variant][sample]
            mode_present = "aggregate_completion_mode" in row
            mode_value = row.get("aggregate_completion_mode")
            if study == "same-binary" and (not mode_present or mode_value != "per-batch"):
                raise RuntimeError(f"{variant} sample {sample} aggregate_completion_mode must be per-batch")
            if study == "completion" and mode_present and mode_value != "per-batch":
                raise RuntimeError(f"{variant} sample {sample} aggregate_completion_mode must be per-batch when present")
            if study == "bitmap" and mode_present:
                raise RuntimeError(f"{variant} sample {sample} must omit aggregate_completion_mode")
        for variant in metal:
            mode = candidate_mode if variant.startswith("candidate") else "per-batch"
            row = rows_by_variant[variant][sample]
            label = f"{variant} sample {sample}"
            if row.get("aggregate_reduction_mode") != "multirow":
                raise RuntimeError(f"{label} aggregate_reduction_mode must be multirow")
            mode_present = "aggregate_completion_mode" in row
            if study == "bitmap" and mode_present:
                raise RuntimeError(f"{label} must omit aggregate_completion_mode")
            if study != "bitmap" and variant.startswith("candidate") and (
                    not mode_present or row.get("aggregate_completion_mode") != mode):
                raise RuntimeError(f"{label} aggregate_completion_mode differs from required {mode}")
            if study == "same-binary" and not mode_present:
                raise RuntimeError(f"{label} aggregate_completion_mode is required")
            for field, required in (("input_upload_mode", "batched"),
                                    ("input_validity_mode", "compact"),
                                    ("aggregate_readback_mode", "batched")):
                if row.get(field) != required:
                    raise RuntimeError(f"{label} {field} must be {required}")
            for field in REQUIRED_METRICS:
                _integer(row, field, label)
            if case["workload"] == "aggregate":
                expected = aggregate_completion_budget(case, mode)
                if case["null_percent"] == 0:
                    expected["upload_buffers"] = expected["n"] * 2
            else:
                expected = PROJECT_BUDGET
            _check_expected(row, expected, label)
            expected_host_peak = F5_PEAK_HOST_BYTES[case["id"]]
            if variant.startswith("candidate") and candidate_mode == "windowed" and case["workload"] == "aggregate":
                expected_host_peak += completion_workspace_bytes(case)
            if _integer(row, "peak_host_bytes", label) != expected_host_peak:
                raise RuntimeError(f"{label} peak_host_bytes differs from frozen host peak contract")
            if variant.endswith("host"):
                _check_profile(row, case, "multirow", label)
        pairs = [("baseline-off", "candidate-off")]
        if include_host:
            pairs.append(("baseline-host", "candidate-host"))
        for left, right in pairs:
            a, b = rows_by_variant[left][sample], rows_by_variant[right][sample]
            variable = set()
            if candidate_mode == "windowed" and case["workload"] == "aggregate":
                variable = {"readback_calls", "peak_device_bytes", "peak_requests", "peak_host_bytes"}
            variable.add("define_calls")
            for field in (set(REQUIRED_METRICS) | set(comparison.METAL_COUNTS)) - variable:
                av, bv = a.get(field), b.get(field)
                if av is None or bv is None or not av.isdecimal() or not bv.isdecimal():
                    raise RuntimeError(f"missing/noninteger {field} in {left} or {right}")
                if av != bv:
                    raise RuntimeError(f"{field} differs between {left} and {right}")
            if candidate_mode == "windowed" and case["workload"] == "aggregate":
                if _integer(b, "peak_host_bytes", right) - _integer(a, "peak_host_bytes", left) != completion_workspace_bytes(case):
                    raise RuntimeError(f"peak_host_bytes differs by more than the window workspace for {right}")
        if include_host:
            a, b = rows_by_variant["baseline-host"][sample], rows_by_variant["candidate-host"][sample]
            for field in PROFILE_BYTES:
                if a.get(field) != b.get(field):
                    raise RuntimeError(f"{field} differs between baseline-host and candidate-host")
            for field in PROFILE_COUNTS:
                if a.get(field) != b.get(field):
                    raise RuntimeError(f"{field} differs between baseline-host and candidate-host")
    cpu = rows_by_variant.get("cpu")
    if cpu is not None:
        for sample in range(count):
            output = cpu[sample].get("output_rows")
            if output is None or not output.isdecimal():
                raise RuntimeError("CPU output_rows is missing/noninteger")
            for variant in metal:
                if rows_by_variant[variant][sample].get("output_rows") != output:
                    raise RuntimeError(f"output_rows differs from CPU oracle in {variant}")


def _metadata(args, manifest_bytes, identity, baseline, candidate):
    source_files = sorted((ROOT / "src").rglob("*.rs")) + [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    source_files += sorted((ROOT / "examples").rglob("*.rs"))
    return {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "command": sys.argv, "platform": platform.platform(),
        "hardware": acceptance.command_output(["sysctl", "-n", "hw.model", "hw.memsize", "hw.ncpu"]),
        "os": acceptance.command_output(["sw_vers"]), "rust": acceptance.command_output(["rustc", "-Vv"]),
        "cargo": acceptance.command_output(["cargo", "-V"]),
        "git_revision": acceptance.command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_status": acceptance.command_output(["git", "-C", str(ROOT), "status", "--short"]),
        "source_sha256": {str(p.relative_to(ROOT)): comparison.sha256(p) for p in source_files},
        "runner_sha256": {"scripts/sql_acceptance.py": comparison.sha256(acceptance.__file__),
                          "scripts/sql_candidate_comparison.py": comparison.sha256(comparison.__file__),
                          "scripts/sql_reduction_comparison.py": comparison.sha256(reduction.__file__),
                          "scripts/sql_f6_comparison.py": comparison.sha256(__file__),
                          "scripts/validate_sql_f6_comparison.py": comparison.sha256(
                              Path(__file__).with_name("validate_sql_f6_comparison.py"))},
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_description": json.loads(manifest_bytes)["description"],
        "baseline": {"path": str(baseline), "sha256": comparison.sha256(baseline)},
        "candidate": {"path": str(candidate), "sha256": comparison.sha256(candidate)},
        "baseline_build_identity": identity, "baseline_identity_key": args.baseline_key,
        "safe_environment": {key: os.environ[key] for key in SAFE_ENV if key in os.environ},
        "repeats": args.repeats, "warm_samples": args.warm, "include_host": args.include_host,
        "study": args.study,
        "candidate_aggregate_completion_mode": "per-batch" if args.study == "bitmap" else "windowed",
        "note": "Sequential fresh processes; caches are not cleared; no concurrent queries.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--baseline-identity", required=True, type=Path)
    parser.add_argument("--baseline-key", default="candidate")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=acceptance.positive_int, default=5)
    parser.add_argument("--warm", type=acceptance.positive_int, default=30)
    parser.add_argument("--include-host", action="store_true")
    parser.add_argument("--study", choices=STUDIES, required=True)
    args = parser.parse_args(argv)
    baseline, candidate = args.baseline.resolve(strict=True), args.candidate.resolve(strict=True)
    baseline_hash = comparison.sha256(baseline)
    candidate_hash = comparison.sha256(candidate)
    if args.study == "same-binary" and baseline_hash != candidate_hash:
        parser.error("same-binary study requires identical baseline and candidate executable hashes")
    raw_manifest, manifest = acceptance.load_manifest(args.manifest)
    try:
        validate_manifest_cases(manifest["cases"])
    except ValueError as error:
        parser.error(str(error))
    identity = json.loads(args.baseline_identity.read_text())
    try:
        expected = identity["binaries"][args.baseline_key]["sha256"]
    except (KeyError, TypeError) as error:
        parser.error(f"baseline identity lacks binaries.{args.baseline_key}.sha256: {error}")
    if baseline_hash != expected:
        parser.error(f"baseline SHA-256 does not match baseline identity binaries.{args.baseline_key}.sha256")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "baseline-build-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    metadata = _metadata(args, raw_manifest, identity, baseline, candidate)
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.out / "workload-manifest.json").write_bytes(raw_manifest)
    all_samples, processes = [], []
    for case in manifest["cases"]:
        case_tuple = (case["workload"], case["rows"], case["pass_percent"], case["null_percent"], 1, 1)
        for repeat in range(1, args.repeats + 1):
            run_rows = {}
            for variant in comparison.order_for(repeat, args.include_host):
                binary = baseline if variant == "cpu" or variant.startswith("baseline") else candidate
                backend = "datafusion" if variant == "cpu" else "metal"
                host = variant.endswith("host")
                job = {"backend": backend, "path": "sql", "case": case_tuple,
                       "batch_size": case["batch_sizes"][0], "repeat": repeat,
                       "readback_mode": None if backend == "datafusion" else "batched",
                       "profiling_mode": None if backend == "datafusion" else ("host" if host else "off"),
                       "case_id": case["id"], "manifest": True,
                       "shared_host_bytes": case["shared_host_bytes"],
                       "shared_device_bytes": case["shared_device_bytes"],
                       "name": f"{case['id']}-{variant}-repeat{repeat}"}
                if backend == "metal":
                    job["input_upload_mode"] = "batched"
                    job["input_validity_mode"] = "compact"
                    job["aggregate_reduction_mode"] = "multirow"
                    if args.study != "bitmap":
                        if variant.startswith("candidate"):
                            job["aggregate_completion_mode"] = "windowed"
                        elif args.study == "same-binary" and variant.startswith("baseline"):
                            job["aggregate_completion_mode"] = "per-batch"
                command = acceptance.build_command(binary, job, args.warm)
                if job.get("aggregate_completion_mode") is not None:
                    command.extend(["--aggregate-completion", job["aggregate_completion_mode"]])
                stem = job["name"]
                (args.out / f"{stem}.command.json").write_text(json.dumps(
                    {"argv": command, "safe_environment": metadata["safe_environment"]}, indent=2) + "\n")
                print(f"[{case['id']} repeat {repeat}] {variant}: {' '.join(command)}", flush=True)
                try:
                    completed = subprocess.run(command, capture_output=True, text=True)
                except OSError as error:
                    (args.out / f"{stem}.stdout.csv").write_text("")
                    (args.out / f"{stem}.stderr.txt").write_text(f"process spawn failed: {error}\n")
                    (args.out / f"{stem}.exit-status.json").write_text(json.dumps(
                        {"exit_code": None, "spawn_error": str(error)}, indent=2) + "\n")
                    raise RuntimeError(f"{stem} could not start; spawn evidence preserved") from error
                (args.out / f"{stem}.stdout.csv").write_text(completed.stdout)
                (args.out / f"{stem}.stderr.txt").write_text(completed.stderr)
                (args.out / f"{stem}.exit-status.json").write_text(json.dumps(
                    {"exit_code": completed.returncode}, indent=2) + "\n")
                if completed.returncode:
                    raise RuntimeError(f"{stem} failed with exit code {completed.returncode}; raw output preserved")
                rows = list(csv.DictReader(completed.stdout.splitlines()))
                acceptance.validate_output(rows, job, args.warm)
                run_rows[variant] = rows
                all_samples.extend(dict(row, case_id=case["id"], repeat=repeat, variant=variant) for row in rows)
                processes.append({"case_id": case["id"], "repeat": repeat, "variant": variant,
                                  "metrics": comparison._process_metrics(rows)})
            validate_workloads(run_rows, case, args.study, args.include_host)
            _write_tables(args.out, all_samples, processes)
    if comparison.sha256(baseline) != baseline_hash or comparison.sha256(candidate) != candidate_hash:
        raise RuntimeError("baseline or candidate binary changed during comparison; COMPLETE not written")
    tables = comparison.summarize(processes, [case["id"] for case in manifest["cases"]], args.repeats)
    (args.out / "tables.json").write_text(json.dumps(tables, indent=2, allow_nan=False) + "\n")
    (args.out / "COMPLETE").write_text(f"{len(processes)} verified processes, {len(all_samples)} samples\n")


def _write_tables(out, samples, processes):
    fields = list(dict.fromkeys(key for row in samples for key in row))
    with (out / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(samples)
    with (out / "process-summary.csv").open("w", newline="") as handle:
        fields = ["case_id", "repeat", "variant", "first_ms", "p50_ms", "p95_ms"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({"case_id": p["case_id"], "repeat": p["repeat"], "variant": p["variant"],
                          **p["metrics"]} for p in processes)


if __name__ == "__main__":
    main()
