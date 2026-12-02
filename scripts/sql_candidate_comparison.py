#!/usr/bin/env python3
"""Run a bounded, fresh-process SQL A/B comparison against a frozen manifest."""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys

import sql_acceptance as acceptance

ROOT = Path(__file__).resolve().parents[1]

METAL_COUNTS = (
    "upload_calls", "upload_bytes", "readback_calls", "readback_bytes",
    "readback_buffers", "allocation_calls", "allocation_bytes", "launches",
    "count_reads", "input_batches", "completed_requests", "actual_fused_requests",
    "actual_unfused_requests", "output_rows",
)
PROFILE_BYTES = tuple(k for k in acceptance.PROFILE_COLUMNS if k.endswith("_bytes"))
PROFILE_COUNTS = ("profile_device_windows", "profile_device_unavailable", "profile_device_failed",
                  "profile_graph_aggregate_partial", "profile_graph_aggregate_merge",
                  "profile_graph_other_kernels")
SAFE_ENV = ("PATH", "TMPDIR", "RAYON_NUM_THREADS", "TOKIO_WORKER_THREADS", "CUBECL_LOG_LEVEL")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nearest(values, fraction):
    return acceptance.percentile([float(v) for v in values], fraction)


def order_for(repeat, include_host):
    labels = ["cpu", "baseline-off", "candidate-off"]
    if include_host:
        labels += ["baseline-host", "candidate-host"]
    if repeat % 2 == 0:
        labels.reverse()
    offset = (repeat - 1) % len(labels)
    return labels[offset:] + labels[:offset]


def _same(rows_by_variant, variants, fields, case_id, repeat, sample):
    reference = rows_by_variant[variants[0]][sample]
    for variant in variants[1:]:
        other = rows_by_variant[variant][sample]
        for field in fields:
            if field not in reference or not reference[field].isdecimal():
                raise RuntimeError(f"{case_id} repeat {repeat} sample {sample}: missing/noninteger {field} "
                                   f"in {variants[0]}")
            if field not in other or not other[field].isdecimal():
                raise RuntimeError(f"{case_id} repeat {repeat} sample {sample}: missing/noninteger {field} "
                                   f"in {variant}")
            if reference.get(field) != other.get(field):
                raise RuntimeError(f"{case_id} repeat {repeat} sample {sample}: {field} differs "
                                   f"between {variants[0]}={reference.get(field)!r} and "
                                   f"{variant}={other.get(field)!r}")


def validate_case(case, candidate_input_upload):
    if candidate_input_upload == "batched":
        if (case["workload"] not in ("aggregate", "project") or case["batches"] != 1
                or case["partitions"] != 1 or len(case["batch_sizes"]) != 1
                or case["rows"] % case["batch_sizes"][0] != 0):
            raise ValueError("batched comparison requires rectangular single-source/partition fixtures")
        # These fixed row/plane shapes have no native CPU/Metal backing padding.
        if case["batch_sizes"][0] % 65536:
            raise ValueError("batched comparison requires batch size divisible by 65536")


def _integer(row, field):
    value = row.get(field)
    if value is None or not value.isdecimal():
        raise RuntimeError(f"missing/noninteger {field}")
    return int(value)


def _upload_contract(parent, candidate, mode, case):
    calls = _integer(parent, "upload_calls")
    if "input_upload_mode" in parent and parent["input_upload_mode"] != "separate":
        raise RuntimeError("baseline input_upload_mode must be separate")
    if "upload_buffers" in parent and _integer(parent, "upload_buffers") != calls:
        raise RuntimeError("baseline upload_buffers differs from upload_calls")
    if candidate.get("input_upload_mode") != mode:
        raise RuntimeError("candidate input_upload_mode differs from requested mode")
    if mode == "separate":
        expected_calls, expected_allocations = calls, _integer(parent, "allocation_calls")
    else:
        planes = 4 if case["workload"] == "aggregate" else 6
        batches = case["rows"] // case["batch_sizes"][0]
        if calls != batches * planes:
            raise RuntimeError("baseline upload_calls differs from fixed fixture plane count")
        expected_calls = batches
        expected_allocations = _integer(parent, "allocation_calls") - (calls - batches)
    for field, expected in (("upload_calls", expected_calls), ("upload_buffers", calls),
                            ("allocation_calls", expected_allocations)):
        if _integer(candidate, field) != expected:
            raise RuntimeError(f"candidate {field} differs from transport contract")
    # The fixed aligned fixtures must retain the same request budget.
    if _integer(parent, "max_request_device_bytes") != _integer(candidate, "max_request_device_bytes"):
        raise RuntimeError("max_request_device_bytes differs")


def validate_validity_case(case, baseline_upload, candidate_upload):
    if baseline_upload != "batched" or candidate_upload != "batched":
        raise ValueError("validity comparison requires matched explicit batched uploads")
    validate_case(case, candidate_upload)
    if case["rows"] <= 0 or case["null_percent"] not in (0, 20) or case["pass_percent"] != 50:
        raise ValueError("validity comparison requires fixed positive 0/20-NULL fixtures at threshold 50")


def _validity_contract(parent, candidate, mode, case, host):
    rows, batch = case["rows"], case["batch_sizes"][0]
    batches = rows // batch
    columns = 2 if case["workload"] == "aggregate" else 3
    bitmaps = 2 if case["null_percent"] else 0
    dense_payload = rows * columns * 8
    values = rows * columns * 4
    flags = dense_payload - values if mode == "dense" else batches * ((batch + 31) // 32) * 4 * bitmaps
    payload = values + flags
    saved = dense_payload - payload
    for label, row in (("baseline", parent), ("candidate", candidate)):
        if row.get("input_upload_mode") != "batched":
            raise RuntimeError(f"{label} input_upload_mode must be batched")
        if _integer(row, "upload_calls") != batches:
            raise RuntimeError(f"{label} upload_calls differs from fixture")
    if "input_validity_mode" in parent and parent["input_validity_mode"] != "dense":
        raise RuntimeError("baseline input_validity_mode must be dense")
    if candidate.get("input_validity_mode") != mode:
        raise RuntimeError("candidate input_validity_mode differs from requested mode")
    expected = ((parent, "upload_buffers", batches * columns * 2),
                (parent, "upload_bytes", dense_payload),
                (candidate, "upload_buffers", batches * (columns * 2 if mode == "dense" else columns + bitmaps)),
                (candidate, "upload_bytes", payload),
                (candidate, "allocation_bytes", _integer(parent, "allocation_bytes") - saved))
    for row, field, value in expected:
        if _integer(row, field) != value:
            raise RuntimeError(f"{field} differs from validity representation contract")
    for field in ("max_request_device_bytes", "peak_device_bytes"):
        if _integer(candidate, field) != _integer(parent, field) - saved // batches:
            raise RuntimeError(f"{field} differs from validity representation contract")
    if _integer(parent, "peak_host_bytes") != _integer(candidate, "peak_host_bytes"):
        raise RuntimeError("peak_host_bytes differs")
    if host:
        for row, expanded, encoded in ((parent, rows * 8 if bitmaps else 0, rows * columns * 4),
                                       (candidate, rows * 8 if bitmaps and mode == "dense" else 0, flags)):
            for field, value in (("profile_validity_expand_bytes", expanded),
                                 ("profile_validity_encode_bytes", encoded),
                                 ("profile_value_encode_bytes", values)):
                if _integer(row, field) != value:
                    raise RuntimeError(f"{field} differs from validity representation contract")
        if mode == "compact" and _integer(candidate, "profile_validity_expand_ns") != 0:
            raise RuntimeError("compact validity expansion scope must be zero")


def validate_workloads(rows_by_variant, case_id, repeat, include_host,
                       candidate_input_upload=None, case=None, baseline_input_upload=None,
                       candidate_input_validity=None):
    metal = ["baseline-off", "candidate-off"]
    if include_host:
        metal += ["baseline-host", "candidate-host"]
    count_fields = list(METAL_COUNTS)
    if candidate_input_validity is not None:
        if candidate_input_validity not in ("dense", "compact"):
            raise ValueError("invalid candidate validity mode")
        if case is None:
            raise ValueError("validity comparison requires fixture contract")
        validate_validity_case(case, baseline_input_upload, candidate_input_upload)
        if candidate_input_validity == "compact":
            count_fields = [f for f in count_fields if f not in ("upload_bytes", "allocation_bytes")]
    elif candidate_input_upload == "batched":
        if case is None:
            raise ValueError("batched comparison requires fixture contract")
        validate_case(case, candidate_input_upload)
        count_fields = [f for f in count_fields if f not in ("upload_calls", "allocation_calls")]
    sample_count = len(rows_by_variant[metal[0]])
    if any(len(rows_by_variant[v]) != sample_count for v in ["cpu", *metal]):
        raise RuntimeError("variant sample counts differ")
    for sample in range(sample_count):
        _same(rows_by_variant, metal, count_fields, case_id, repeat, sample)
        if candidate_input_validity is not None:
            for suffix in (["off", "host"] if include_host else ["off"]):
                _validity_contract(rows_by_variant["baseline-" + suffix][sample],
                                   rows_by_variant["candidate-" + suffix][sample],
                                   candidate_input_validity, case, suffix == "host")
        elif candidate_input_upload is not None:
            for suffix in (["off", "host"] if include_host else ["off"]):
                _upload_contract(rows_by_variant["baseline-" + suffix][sample],
                                 rows_by_variant["candidate-" + suffix][sample],
                                 candidate_input_upload, case)
        if include_host:
            hosts = ["baseline-host", "candidate-host"]
            profile_fields = list(PROFILE_BYTES + PROFILE_COUNTS)
            if candidate_input_validity == "compact":
                profile_fields = [f for f in profile_fields if f not in ("profile_validity_expand_bytes", "profile_validity_encode_bytes")]
            _same(rows_by_variant, hosts, profile_fields,
                  case_id, repeat, sample)
        expected = rows_by_variant["cpu"][sample].get("output_rows")
        if expected is None or not expected.isdecimal():
            raise RuntimeError(f"{case_id} repeat {repeat} sample {sample}: CPU output_rows is invalid")
        for variant in metal:
            actual = rows_by_variant[variant][sample].get("output_rows")
            if actual is None or not actual.isdecimal() or actual != expected:
                raise RuntimeError(f"{case_id} repeat {repeat} sample {sample}: output_rows "
                                   f"differs from CPU oracle in {variant}")


def _stats(values):
    vals = [float(value) for value in values]
    if not vals or any(not math.isfinite(value) for value in vals):
        raise ValueError("missing or nonfinite process metrics")
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals),
            "process_values": vals}


def _process_metrics(rows):
    first = rows[0]
    totals = [row["total_ms"] for row in rows[1:]]
    return {"first_ms": float(first["total_ms"]), "p50_ms": nearest(totals, .5),
            "p95_ms": nearest(totals, .95)}


def summarize(samples, cases, repeats):
    result = {"method": "nearest-rank p50/p95 per process; median across processes; no pooling",
              "repeats": repeats, "cases": {}}
    for case_id in cases:
        processes = [p for p in samples if p["case_id"] == case_id]
        entry = {"variants": {}, "paired_percent": {}}
        variants = sorted({p["variant"] for p in processes})
        for variant in variants:
            group = [p for p in processes if p["variant"] == variant]
            entry["variants"][variant] = {metric: _stats([p["metrics"][metric] for p in group])
                                          for metric in ("first_ms", "p50_ms", "p95_ms")}
        for left, right, label in (("baseline-off", "candidate-off", "candidate-off_vs_baseline-off"),
                                   ("baseline-host", "candidate-host", "candidate-host_vs_baseline-host")):
            if left not in variants or right not in variants:
                continue
            paired = []
            for repeat in range(1, repeats + 1):
                a = next(p for p in processes if p["repeat"] == repeat and p["variant"] == left)
                b = next(p for p in processes if p["repeat"] == repeat and p["variant"] == right)
                for metric in ("first_ms", "p50_ms", "p95_ms"):
                    if not math.isfinite(a["metrics"][metric]) or a["metrics"][metric] <= 0:
                        raise ValueError(f"{case_id} repeat {repeat}: {left} {metric} must be positive "
                                         "for paired percentage calculation")
                paired.append({metric: (b["metrics"][metric] / a["metrics"][metric] - 1) * 100
                               for metric in ("first_ms", "p50_ms", "p95_ms")})
            entry["paired_percent"][label] = {
                metric: _stats([pair[metric] for pair in paired])
                for metric in ("first_ms", "p50_ms", "p95_ms")}
        result["cases"][case_id] = entry
    return result


def _metadata(args, manifest_bytes, identity, baseline, candidate):
    source_files = sorted((ROOT / "src").rglob("*.rs"))
    source_files += [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    source_files += sorted((ROOT / "examples").rglob("*.rs"))
    return {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "command": sys.argv, "platform": platform.platform(),
        "hardware": acceptance.command_output(["sysctl", "-n", "hw.model", "hw.memsize", "hw.ncpu"]),
        "os": acceptance.command_output(["sw_vers"]), "rust": acceptance.command_output(["rustc", "-Vv"]),
        "cargo": acceptance.command_output(["cargo", "-V"]),
        "git_revision": acceptance.command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_status": acceptance.command_output(["git", "-C", str(ROOT), "status", "--short"]),
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files},
        "runner_sha256": {"scripts/sql_candidate_comparison.py": sha256(__file__),
                          "scripts/sql_acceptance.py": sha256(Path(acceptance.__file__))},
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_description": json.loads(manifest_bytes)["description"],
        "baseline": {"path": str(baseline), "sha256": sha256(baseline)},
        "candidate": {"path": str(candidate), "sha256": sha256(candidate)},
        "baseline_build_identity": identity,
        "baseline_identity_key": args.baseline_key,
        "safe_environment": {key: os.environ[key] for key in SAFE_ENV if key in os.environ},
        "repeats": args.repeats, "warm_samples": args.warm,
        "include_host": args.include_host,
        "candidate_input_upload": args.candidate_input_upload,
        "baseline_input_upload": args.baseline_input_upload,
        "candidate_input_validity": args.candidate_input_validity,
        "note": "Sequential fresh processes; caches are not cleared; no concurrent queries.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--baseline-identity", required=True, type=Path)
    parser.add_argument("--baseline-key", default="stock",
                        help="named binary in baseline identity (default: stock)")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=acceptance.positive_int, default=5)
    parser.add_argument("--warm", type=acceptance.positive_int, default=30)
    parser.add_argument("--include-host", action="store_true")
    parser.add_argument("--candidate-input-upload", choices=("separate", "batched"))
    parser.add_argument("--baseline-input-upload", choices=("separate", "batched"))
    parser.add_argument("--candidate-input-validity", choices=("dense", "compact"))
    args = parser.parse_args(argv)
    if args.baseline_input_upload is not None and args.candidate_input_validity is None:
        parser.error("baseline upload override requires a matched validity comparison")
    baseline, candidate = args.baseline.resolve(strict=True), args.candidate.resolve(strict=True)
    binary_hashes = {"baseline": sha256(baseline), "candidate": sha256(candidate)}
    raw_manifest, manifest = acceptance.load_manifest(args.manifest)
    for case in manifest["cases"]:
        if case["workload"] not in ("project", "aggregate"):
            parser.error("comparison manifest workloads must be project or aggregate")
        if len(case["batch_sizes"]) != 1 or case["readback_modes"] != ["batched"]:
            parser.error("each comparison case must have one batch size and batched readback")
    for case in manifest["cases"]:
        try:
            validate_case(case, args.candidate_input_upload)
            if args.candidate_input_validity is not None:
                validate_validity_case(case, args.baseline_input_upload, args.candidate_input_upload)
        except ValueError as error:
            parser.error(str(error))
    identity = json.loads(args.baseline_identity.read_text())
    try:
        expected = identity["binaries"][args.baseline_key]["sha256"]
    except (KeyError, TypeError) as error:
        parser.error(f"baseline identity lacks binaries.{args.baseline_key}.sha256: {error}")
    if binary_hashes["baseline"] != expected:
        parser.error(f"baseline SHA-256 does not match baseline identity binaries.{args.baseline_key}.sha256")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "baseline-build-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    metadata = _metadata(args, raw_manifest, identity, baseline, candidate)
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.out / "workload-manifest.json").write_bytes(raw_manifest)

    all_samples, processes = [], []
    for case in manifest["cases"]:
        case_tuple = (case["workload"], case["rows"], case["pass_percent"], case["null_percent"],
                      case["batches"], case["partitions"])
        for repeat in range(1, args.repeats + 1):
            run_rows = {}
            for variant in order_for(repeat, args.include_host):
                binary = baseline if variant.startswith("baseline") or variant == "cpu" else candidate
                backend = "datafusion" if variant == "cpu" else "metal"
                mode = "host" if variant.endswith("host") else "off"
                job = {"backend": backend, "path": "sql", "case": case_tuple,
                       "batch_size": case["batch_sizes"][0], "repeat": repeat,
                       "readback_mode": None if backend == "datafusion" else case["readback_modes"][0],
                       "profiling_mode": None if backend == "datafusion" else mode,
                       "case_id": case["id"], "manifest": True,
                       "shared_host_bytes": case["shared_host_bytes"],
                       "shared_device_bytes": case["shared_device_bytes"],
                       "name": f"{case['id']}-{variant}-repeat{repeat}"}
                if variant.startswith("candidate") and args.candidate_input_upload is not None:
                    job["input_upload_mode"] = args.candidate_input_upload
                if variant.startswith("baseline") and args.baseline_input_upload is not None:
                    job["input_upload_mode"] = args.baseline_input_upload
                if variant.startswith("candidate") and args.candidate_input_validity is not None:
                    job["input_validity_mode"] = args.candidate_input_validity
                command = acceptance.build_command(binary, job, args.warm)
                stem = job["name"]
                (args.out / f"{stem}.command.json").write_text(json.dumps({
                    "argv": command, "safe_environment": metadata["safe_environment"]}, indent=2) + "\n")
                print(f"[{case['id']} repeat {repeat}] {variant}: {' '.join(command)}", flush=True)
                try:
                    completed = subprocess.run(command, capture_output=True, text=True)
                except OSError as error:
                    (args.out / f"{stem}.stdout.csv").write_text("")
                    (args.out / f"{stem}.stderr.txt").write_text(f"process spawn failed: {error}\n")
                    (args.out / f"{stem}.exit-status.json").write_text(json.dumps({
                        "exit_code": None, "spawn_error": str(error)}, indent=2) + "\n")
                    raise RuntimeError(f"{stem} could not start; spawn evidence preserved") from error
                (args.out / f"{stem}.stdout.csv").write_text(completed.stdout)
                (args.out / f"{stem}.stderr.txt").write_text(completed.stderr)
                (args.out / f"{stem}.exit-status.json").write_text(json.dumps({
                    "exit_code": completed.returncode}, indent=2) + "\n")
                if completed.returncode:
                    raise RuntimeError(f"{stem} failed with exit code {completed.returncode}; raw output preserved")
                rows = list(csv.DictReader(completed.stdout.splitlines()))
                acceptance.validate_output(rows, job, args.warm)
                run_rows[variant] = rows
                for row in rows:
                    all_samples.append(dict(row, case_id=case["id"], repeat=repeat, variant=variant))
                processes.append({"case_id": case["id"], "repeat": repeat, "variant": variant,
                                  "metrics": _process_metrics(rows)})
            validate_workloads(run_rows, case["id"], repeat, args.include_host,
                               args.candidate_input_upload, case, args.baseline_input_upload,
                               args.candidate_input_validity)
            with (args.out / "samples.csv").open("w", newline="") as handle:
                fields = list(dict.fromkeys(key for row in all_samples for key in row))
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(all_samples)
            with (args.out / "process-summary.csv").open("w", newline="") as handle:
                fields = ["case_id", "repeat", "variant", "first_ms", "p50_ms", "p95_ms"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows({"case_id": p["case_id"], "repeat": p["repeat"],
                                  "variant": p["variant"], **p["metrics"]} for p in processes)
    if sha256(baseline) != binary_hashes["baseline"] or sha256(candidate) != binary_hashes["candidate"]:
        raise RuntimeError("baseline or candidate binary changed during comparison; COMPLETE not written")
    tables = summarize(processes, [case["id"] for case in manifest["cases"]], args.repeats)
    (args.out / "tables.json").write_text(json.dumps(tables, indent=2, allow_nan=False) + "\n")
    (args.out / "COMPLETE").write_text(f"{len(processes)} verified processes, {len(all_samples)} samples\n")


if __name__ == "__main__":
    main()
