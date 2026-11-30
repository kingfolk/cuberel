#!/usr/bin/env python3
"""Run and validate the sequential runtime event attribution study.

This study is diagnostic: process and cache state can affect latency.  It does
not claim that per-event intervals are independent or additive.
"""
import argparse
import csv
import datetime
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ACCEPTANCE_PATH = ROOT / "scripts" / "sql_acceptance.py"
_spec = importlib.util.spec_from_file_location("sql_acceptance", ACCEPTANCE_PATH)
sql_acceptance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sql_acceptance)

TRACE_ENV = "CUBEREL_RUNTIME_TRACE_FILE"
SAFE_ENV_KEYS = ("RAYON_NUM_THREADS", "TOKIO_WORKER_THREADS", "CUBECL_LOG_LEVEL")
VARIANTS = ("cpu", "stock-off", "stock-host", "probe-disabled", "probe-enabled")
TRACE_NAMES = (
    "client_clone1", "client_clone2", "client_layout", "client_create_enqueue",
    "client_create_queue", "server_create_task", "metal_initialize", "metal_write",
    "metal_write_flush", "metal_write_wait", "metal_write_copy", "client_sync_dispatch",
    "client_sync_queue", "client_sync_await", "metal_sync", "client_read_dispatch",
    "client_read_queue", "server_read", "metal_event_wait", "metal_flush",
    "metal_flush_work", "metal_flush_signal", "metal_storage_alloc",
    "metal_launch", "metal_kernel_load",
)
UPLOAD_COPY_NAMES = ("client_clone1", "client_clone2", "metal_write_copy")
UPLOAD_CALL_NAMES = ("client_create_queue", "metal_write", "metal_write_wait", "metal_write_flush")
SYNC_NAMES = ("client_sync_queue", "client_sync_dispatch", "client_sync_await", "metal_sync")
READ_NAMES = ("client_read_queue", "server_read")


def positive_int(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values, fraction):
    if not values:
        raise ValueError("percentile requires at least one value")
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def validate_study_manifest(raw, manifest):
    """Require a frozen manifest whose cases each define one batched SQL job."""
    for case in manifest["cases"]:
        if len(case["batch_sizes"]) != 1:
            raise ValueError(f"{case['id']}: runtime attribution requires exactly one batch size")
        if case["readback_modes"] != ["batched"]:
            raise ValueError(f"{case['id']}: runtime attribution requires readback_modes=[\"batched\"]")
        if case["batches"] != 1:
            raise ValueError(f"{case['id']}: runtime attribution requires exactly one source batch")
    return raw, manifest


def make_job(case, repeat, variant):
    workload = (case["workload"], case["rows"], case["pass_percent"], case["null_percent"],
                case["batches"], case["partitions"])
    if variant == "cpu":
        backend, profile, binary_kind = "datafusion", None, "stock"
    elif variant == "stock-off":
        backend, profile, binary_kind = "metal", "off", "stock"
    elif variant == "stock-host":
        backend, profile, binary_kind = "metal", "host", "stock"
    elif variant in ("probe-disabled", "probe-enabled"):
        backend, profile, binary_kind = "metal", "host", "probe"
    else:
        raise ValueError(f"unknown variant: {variant}")
    return {
        "backend": backend, "path": "sql", "case": workload,
        "batch_size": case["batch_sizes"][0], "repeat": repeat,
        "readback_mode": None if backend == "datafusion" else "batched",
        "profiling_mode": profile, "case_id": case["id"], "manifest": True,
        "shared_host_bytes": case["shared_host_bytes"],
        "shared_device_bytes": case["shared_device_bytes"],
        "variant": variant, "binary_kind": binary_kind,
    }


def job_name(job):
    return f"{job['case_id']}-repeat{job['repeat']}-{job['variant']}"


def _parse_nonnegative_int(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _trace_records(path, warm, rows):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as error:
        raise ValueError(f"missing runtime trace: {path}") from error
    if len(lines) != warm + 1:
        raise ValueError(f"trace must contain exactly {warm + 1} records, got {len(lines)}")
    records = []
    for sample, line in enumerate(lines):
        try:
            obj = json.loads(line, object_pairs_hook=sql_acceptance._unique_object)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid trace JSON at sample {sample}: {error}") from error
        if not isinstance(obj, dict) or set(obj) != {"sample", "active", "dropped", "events"}:
            raise ValueError(f"trace sample {sample} must contain exactly sample, active, dropped, events")
        if type(obj["sample"]) is not int or obj["sample"] != sample:
            raise ValueError(f"trace sample sequence mismatch at {sample}")
        if _parse_nonnegative_int(obj["active"], "active") != 0:
            raise ValueError(f"trace sample {sample} has active events")
        if _parse_nonnegative_int(obj["dropped"], "dropped") != 0:
            raise ValueError(f"trace sample {sample} has dropped events")
        if not isinstance(obj["events"], list):
            raise ValueError(f"trace sample {sample} events must be an array")
        events = []
        for event_index, event in enumerate(obj["events"]):
            label = f"sample {sample} event {event_index}"
            if not isinstance(event, dict) or set(event) != {"name", "start_ns", "end_ns", "bytes", "thread"}:
                raise ValueError(f"{label} must contain exactly name, start_ns, end_ns, bytes, thread")
            if not isinstance(event["name"], str) or not event["name"]:
                raise ValueError(f"{label} name must be nonempty text")
            if event["name"] not in TRACE_NAMES:
                raise ValueError(f"{label} has unknown trace event name: {event['name']}")
            start = _parse_nonnegative_int(event["start_ns"], f"{label} start_ns")
            end = _parse_nonnegative_int(event["end_ns"], f"{label} end_ns")
            _parse_nonnegative_int(event["bytes"], f"{label} bytes")
            if not isinstance(event["thread"], str) or not event["thread"]:
                raise ValueError(f"{label} thread must be nonempty text")
            if end < start:
                raise ValueError(f"{label} end_ns precedes start_ns")
            events.append(event)
        validate_event_contract(events, rows[sample], sample)
        records.append((obj, events))
    return records


def _csv_counter(row, name):
    value = row.get(name)
    if value is None or re.fullmatch(r"[0-9]+", value) is None:
        raise ValueError(f"CSV {name} must be a nonnegative integer")
    return int(value)


def validate_event_contract(events, row, sample):
    """Check event counts/bytes against the corresponding runtime CSV counters."""
    totals = {}
    for event in events:
        entry = totals.setdefault(event["name"], [0, 0])
        entry[0] += 1
        entry[1] += event["bytes"]
    upload_calls = _csv_counter(row, "upload_calls")
    upload_bytes = _csv_counter(row, "upload_bytes")
    for name in UPLOAD_COPY_NAMES:
        if totals.get(name, [0, 0]) != [upload_calls, upload_bytes]:
            raise ValueError(f"sample {sample} {name} count/bytes do not match upload_calls/upload_bytes")
    for name in UPLOAD_CALL_NAMES:
        if totals.get(name, [0, 0])[0] != upload_calls:
            raise ValueError(f"sample {sample} {name} count does not match upload_calls")
    if row.get("workload") == "aggregate":
        # DataFusion may append an empty request; it completes without a sync.
        # This protocol has one source chunk/partition and fixed session batching.
        rows = _csv_counter(row, "rows")
        batch_size = _csv_counter(row, "session_batch_size")
        if batch_size == 0:
            raise ValueError("session_batch_size must be positive")
        nonempty = (rows + batch_size - 1) // batch_size
        if _csv_counter(row, "actual_fused_requests") != nonempty:
            raise ValueError("aggregate nonempty request count differs from the fixed batching contract")
        for name in SYNC_NAMES:
            if totals.get(name, [0, 0])[0] != nonempty:
                raise ValueError(f"sample {sample} {name} count does not match nonempty requests")
    launches = _csv_counter(row, "launches")
    for name in ("metal_launch", "metal_kernel_load"):
        if totals.get(name, [0, 0])[0] != launches:
            raise ValueError(f"sample {sample} {name} count does not match launches")
    readbacks = _csv_counter(row, "readback_calls")
    for name in READ_NAMES:
        if totals.get(name, [0, 0])[0] != readbacks:
            raise ValueError(f"sample {sample} {name} count does not match readback_calls")


def _event_summary(trace_data, case_id, repeat, variant):
    rows = []
    for obj, events in trace_data:
        totals = {name: {"count": 0, "total_ns": 0, "bytes": 0} for name in TRACE_NAMES}
        for event in events:
            value = totals.setdefault(event["name"], {"count": 0, "total_ns": 0, "bytes": 0})
            value["count"] += 1
            value["total_ns"] += event["end_ns"] - event["start_ns"]
            value["bytes"] += event["bytes"]
        sync = [(event["start_ns"], event["end_ns"]) for event in events
                if event["name"] == "client_sync_queue"]
        write_wait = [(event["start_ns"], event["end_ns"]) for event in events
                      if event["name"] == "metal_write_wait"]
        totals["sync_queue_union"] = {"count": len(sync), "total_ns": interval_union_duration(sync), "bytes": 0}
        totals["write_wait_union"] = {"count": len(write_wait), "total_ns": interval_union_duration(write_wait), "bytes": 0}
        totals["sync_queue_overlap_write_wait"] = {
            "count": min(len(sync), len(write_wait)),
            "total_ns": interval_intersection_duration(sync, write_wait), "bytes": 0,
        }
        for name in ("metal_launch", "metal_initialize", "metal_write_copy"):
            intervals = [(event["start_ns"], event["end_ns"]) for event in events if event["name"] == name]
            totals["sync_queue_overlap_" + name] = {
                "count": 1, "total_ns": interval_intersection_duration(sync, intervals), "bytes": 0,
            }
        phase = "first" if obj["sample"] == 0 else "warm"
        rows.extend(dict(case_id=case_id, repeat=repeat, variant=variant, sample=obj["sample"],
                         phase=phase, event=name, count=values["count"], total_ns=values["total_ns"],
                         bytes=values["bytes"],
                         note="Intervals may overlap or nest; totals are descriptive and not additive.")
                     for name, values in sorted(totals.items()))
    return rows


def _merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("interval end precedes start")
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def interval_union_duration(intervals):
    return sum(end - start for start, end in _merge_intervals(intervals))


def interval_intersection_duration(left, right):
    left_union, right_union = _merge_intervals(left), _merge_intervals(right)
    i = j = total = 0
    while i < len(left_union) and j < len(right_union):
        start = max(left_union[i][0], right_union[j][0])
        end = min(left_union[i][1], right_union[j][1])
        total += max(0, end - start)
        if left_union[i][1] <= right_union[j][1]:
            i += 1
        else:
            j += 1
    return total


def _job_specs(manifest, repeats):
    jobs = []
    for case in manifest["cases"]:
        for repeat in range(1, repeats + 1):
            shift = (repeat - 1) % len(VARIANTS)
            order = VARIANTS[shift:] + VARIANTS[:shift]
            for variant in order:
                jobs.append(make_job(case, repeat, variant))
    return jobs


def _read_csv(path):
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"missing or duplicate CSV header: {path}")
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"CSV row width differs from header: {path}")
        return rows


def _expected_job(job, warm):
    rowjob = dict(job, name=job_name(job))
    return rowjob


def analyze(out_dir, require_binaries=True):
    """Fail-closed validation and summary generation for an existing study."""
    out = Path(out_dir)
    (out / "COMPLETE").unlink(missing_ok=True)
    metadata_path = out / "environment.json"
    manifest_path = out / "workload-manifest.json"
    if not metadata_path.is_file() or not manifest_path.is_file():
        raise ValueError("environment.json and workload-manifest.json are required")
    metadata = json.loads(metadata_path.read_text())
    raw, manifest = sql_acceptance.load_manifest(manifest_path)
    validate_study_manifest(raw, manifest)
    if metadata.get("manifest_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("manifest SHA256 does not match environment metadata")
    warm = metadata.get("warm_samples")
    repeats = metadata.get("repeats")
    if type(warm) is not int or warm < 1 or type(repeats) is not int or repeats < 1:
        raise ValueError("environment warm_samples/repeats are invalid")
    binaries = metadata.get("binaries")
    if not isinstance(binaries, dict) or set(binaries) != {"stock", "probe"}:
        raise ValueError("environment must record stock and probe binaries")
    for kind, record in binaries.items():
        binary_path = Path(record.get("path", ""))
        digest = record.get("sha256", "")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"invalid {kind} binary hash")
        if require_binaries and (not binary_path.is_file() or sha256(binary_path) != digest):
            raise ValueError(f"{kind} binary missing or SHA256 mismatch")
    identity_raw = (out / "build-identity.json").read_bytes()
    if hashlib.sha256(identity_raw).hexdigest() != metadata.get("build_identity_sha256"):
        raise ValueError("build identity hash mismatch")
    identity = json.loads(identity_raw)
    if identity.get("binaries") != binaries:
        raise ValueError("build identity does not match the measured binaries")

    all_rows, summaries, trace_summaries = [], [], []
    raw_event_count = 0
    expected_specs = _job_specs(manifest, repeats)
    for job in expected_specs:
        name = job_name(job)
        folder = out / "runs" / name
        required = (folder / "command.json", folder / "environment.json", folder / "exit_code.txt",
                    folder / "stdout.csv", folder / "stderr.txt")
        if any(not path.is_file() for path in required):
            raise ValueError(f"incomplete process evidence: {name}")
        command = json.loads((folder / "command.json").read_text())
        if not isinstance(command, list) or not command:
            raise ValueError(f"invalid command record: {name}")
        binary = Path(binaries[job["binary_kind"]]["path"])
        expected_command = sql_acceptance.build_command(binary, job, warm)
        if command != expected_command:
            raise ValueError(f"command does not match requested job: {name}")
        env = json.loads((folder / "environment.json").read_text())
        if (folder / "exit_code.txt").read_text().strip() != "0":
            raise ValueError(f"process did not exit successfully: {name}")
        enabled = job["variant"] == "probe-enabled"
        trace_path = env.get(TRACE_ENV)
        if enabled:
            if not isinstance(trace_path, str) or not Path(trace_path).is_absolute():
                raise ValueError(f"probe-enabled trace path must be absolute: {name}")
            original_folder = Path(metadata["output_path"]) / "runs" / name
            if Path(trace_path) != original_folder / "trace.jsonl":
                raise ValueError(f"trace path must be unique inside its process evidence folder: {name}")
        elif trace_path is not None:
            raise ValueError(f"runtime trace environment must be absent for {name}")
        rows = _read_csv(folder / "stdout.csv")
        sql_acceptance.validate_output(rows, _expected_job(job, warm), warm)
        if len(rows) != warm + 1:
            raise ValueError(f"wrong row count: {name}")
        for row in rows:
            all_rows.append(dict(row, case_id=job["case_id"], repeat=job["repeat"], variant=job["variant"]))
        summary = {"case_id": job["case_id"], "repeat": job["repeat"], "variant": job["variant"],
                   "warm_samples": warm}
        for timing in sql_acceptance.TIMING_COLUMNS:
            summary[f"first_{timing}"] = rows[0][timing]
            values = [float(row[timing]) for row in rows[1:]]
            summary[f"warm_p50_{timing}"] = f"{percentile(values, .5):.6f}"
            summary[f"warm_p95_{timing}"] = f"{percentile(values, .95):.6f}"
        summaries.append(summary)
        if enabled:
            trace_data = _trace_records(folder / "trace.jsonl", warm, rows)
            raw_event_count += sum(len(events) for _, events in trace_data)
            trace_summaries.extend(_event_summary(trace_data, job["case_id"], job["repeat"], job["variant"]))
        elif any((folder / file).exists() for file in ("trace.jsonl",)):
            raise ValueError(f"non-enabled run unexpectedly has a trace: {name}")

    verify_matched_work(all_rows)

    sample_fields = list(all_rows[0]) if all_rows else []
    _write_csv(out / "samples.csv", all_rows, sample_fields)
    summary_fields = ["case_id", "repeat", "variant", "warm_samples"]
    for timing in sql_acceptance.TIMING_COLUMNS:
        summary_fields.extend((f"first_{timing}", f"warm_p50_{timing}", f"warm_p95_{timing}"))
    _write_csv(out / "summary.csv", summaries, summary_fields)
    _write_csv(out / "trace-summary.csv", trace_summaries,
               ["case_id", "repeat", "variant", "sample", "phase", "event", "count",
                "total_ns", "bytes", "note"])
    return {"processes": len(expected_specs), "samples": len(all_rows),
            "trace_events": raw_event_count, "trace_summary_rows": len(trace_summaries)}


def verify_matched_work(rows):
    """Require Metal variants and CPU outputs to match counted work per sample."""
    metal_variants = set(VARIANTS) - {"cpu"}
    columns = ("upload_calls", "upload_bytes", "readback_calls", "readback_bytes", "launches",
               "count_reads", "allocation_calls", "allocation_bytes", "completed_requests")
    grouped = {}
    for row in rows:
        key = (row["case_id"], row["repeat"], row["sample"])
        if row["variant"] != "cpu":
            for column in columns:
                _csv_counter(row, column)
        _csv_counter(row, "output_rows")
        group = grouped.setdefault(key, {})
        if row["variant"] in group:
            raise ValueError(f"duplicate variant for {key}")
        group[row["variant"]] = row
    for key, variants in grouped.items():
        if set(variants) != set(VARIANTS):
            raise ValueError(f"matched variants incomplete for {key}")
        for column in columns:
            values = {variant: variants[variant].get(column) for variant in metal_variants}
            if len(set(values.values())) != 1:
                raise ValueError(f"work counter {column} differs across variants for {key}: {values}")
        result_rows = {variant: variants[variant].get("output_rows") for variant in VARIANTS}
        if len(set(result_rows.values())) != 1:
            raise ValueError(f"output_rows differs across variants for {key}: {result_rows}")


def _write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    stock = args.stock.resolve(strict=True)
    probe = args.probe.resolve(strict=True)
    manifest_raw, manifest = sql_acceptance.load_manifest(args.manifest)
    validate_study_manifest(manifest_raw, manifest)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "runs").mkdir()
    (out / "workload-manifest.json").write_bytes(manifest_raw)
    binaries = {"stock": stock, "probe": probe}
    identity_raw = args.build_identity.read_bytes()
    identity = json.loads(identity_raw)
    binary_records = {kind: {"path": str(path), "sha256": sha256(path)} for kind, path in binaries.items()}
    if identity.get("binaries") != binary_records:
        raise ValueError("verified build identity does not match the supplied binaries")
    (out / "build-identity.json").write_bytes(identity_raw)
    metadata = {
        "output_path": str(out),
        "build_identity_sha256": hashlib.sha256(identity_raw).hexdigest(),
        "study_sha256": sha256(Path(__file__)),
        "acceptance_runner_sha256": sha256(ACCEPTANCE_PATH),
        "protocol_git_revision": sql_acceptance.command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "protocol_git_status": sql_acceptance.command_output(["git", "-C", str(ROOT), "status", "--porcelain"]),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "command": sys.argv, "platform": platform.platform(), "python": sys.version,
        "warm_samples": args.warm, "repeats": args.repeats,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "manifest_description": manifest["description"],
        "binaries": binary_records,
        "environment_inherited": {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ},
        "environment_capture": "safe runtime settings only; credentials and unrelated environment values are omitted",
        "note": "Sequential fresh processes; latency is diagnostic; OS and driver caches are not cleared.",
    }
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    specs = _job_specs(manifest, args.repeats)
    for index, job in enumerate(specs, 1):
        name = job_name(job)
        folder = out / "runs" / name
        folder.mkdir()
        binary = binaries[job["binary_kind"]]
        command = sql_acceptance.build_command(binary, job, args.warm)
        child_env = os.environ.copy()
        child_env.pop(TRACE_ENV, None)
        if job["variant"] == "probe-enabled":
            trace = (folder / "trace.jsonl").resolve()
            child_env[TRACE_ENV] = str(trace)
        (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        recorded_env = {key: child_env[key] for key in SAFE_ENV_KEYS if key in child_env}
        if TRACE_ENV in child_env:
            recorded_env[TRACE_ENV] = child_env[TRACE_ENV]
        (folder / "environment.json").write_text(json.dumps(recorded_env, indent=2, sort_keys=True) + "\n")
        print(f"[{index}/{len(specs)}] {name}", flush=True)
        try:
            completed = subprocess.run(command, capture_output=True, text=True, env=child_env)
        except OSError as error:
            (folder / "exit_code.txt").write_text("spawn-error\n")
            (folder / "stdout.csv").write_text("")
            (folder / "stderr.txt").write_text(str(error) + "\n")
            raise RuntimeError(f"could not start process: {name}; evidence in {folder}") from error
        (folder / "exit_code.txt").write_text(f"{completed.returncode}\n")
        (folder / "stdout.csv").write_text(completed.stdout)
        (folder / "stderr.txt").write_text(completed.stderr)
        if completed.returncode:
            raise RuntimeError(f"process failed ({completed.returncode}): {name}; evidence in {folder}")
    result = analyze(out)
    (out / "COMPLETE").write_text(
        f"{result['processes']} processes, {result['samples']} verified samples\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, help="stock sql_acceptance binary")
    parser.add_argument("--probe", type=Path, help="probe-enabled sql_acceptance binary")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--build-identity", type=Path, help="verified-build.json from verify_build.py")
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--warm", type=positive_int, default=30)
    parser.add_argument("--analyze-only", action="store_true", help="validate/analyze an existing output directory")
    args = parser.parse_args(argv)
    try:
        if args.analyze_only:
            result = analyze(args.out, require_binaries=False)
            (args.out / "COMPLETE").write_text(f"{result['processes']} processes, {result['samples']} verified samples\n")
        else:
            if args.stock is None or args.probe is None or args.manifest is None or args.build_identity is None:
                parser.error("--stock, --probe, --manifest, and --build-identity are required unless --analyze-only is set")
            result = run(args)
        print(json.dumps(result, sort_keys=True))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"runtime attribution study failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
