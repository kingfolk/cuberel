#!/usr/bin/env python3
"""Bounded F6 scale8m host completion attribution runner."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import sql_acceptance as acceptance
import sql_f6_comparison as f6

EXPECTED_STOCK_SHA256 = "97638115ed3a9a2ed6027fc7971369b29d8c492fbc9047c880a73fda86e7b95e"
CASE = {
    "id": "scale8m", "workload": "aggregate", "rows": 8388608,
    "pass_percent": 50, "null_percent": 20, "batches": 1, "partitions": 1,
    "batch_sizes": [262144], "readback_modes": ["batched"],
    "shared_host_bytes": 268435456, "shared_device_bytes": 67108864,
}
WARM_SAMPLES = 2
TRACE_KEY = "CUBEREL_RUNTIME_TRACE_FILE"
SAFE_ENV = f6.SAFE_ENV


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def instrumentation_names(source):
    return sorted(key for key in source if (
        key == TRACE_KEY or re.search(r"(?:NATIVE|DIAGNOSTIC|TIMELINE|FLAMECHART|TRACE|CAPTURE)", key, re.I)
        or key.startswith(("CUBEREL_PROFILE", "CUBEREL_CAPTURE", "CUBEREL_DIAGNOSTIC"))))


def sanitized_env(source, trace_path=None):
    # Keep ordinary process environment, but strip inherited instrumentation knobs.
    result = dict(source)
    for key in instrumentation_names(source):
        result.pop(key, None)
    if trace_path is not None:
        result[TRACE_KEY] = str(trace_path)
    return result


def reported_environment(source, trace_path=None):
    """Return only experiment knobs and removed variable names, never process env secrets."""
    child = sanitized_env(source, trace_path)
    return {
        "allowlisted": {key: child[key] for key in SAFE_ENV if key in child},
        "removed_instrumentation_variables": instrumentation_names(source),
        "injected_runtime_trace_file": str(trace_path) if trace_path is not None else None,
    }


def job_spec(label, binary, mode, trace=False):
    job = {
        "name": label, "backend": "metal", "path": "sql",
        "case": ("aggregate", CASE["rows"], CASE["pass_percent"], CASE["null_percent"],
                 CASE["batches"], CASE["partitions"]),
        "batch_size": CASE["batch_sizes"][0], "readback_mode": "batched",
        "profiling_mode": mode, "input_upload_mode": "batched",
        "input_validity_mode": "compact", "aggregate_reduction_mode": "multirow",
        "aggregate_completion_mode": "windowed", "manifest": True,
        "shared_host_bytes": CASE["shared_host_bytes"],
        "shared_device_bytes": CASE["shared_device_bytes"],
        "binary": str(Path(binary).resolve()), "trace": trace,
    }
    argv = acceptance.build_command(binary, job, WARM_SAMPLES)
    argv += ["--aggregate-completion", "windowed"]
    return job, argv


def prepare(args, env):
    stock = Path(args.stock_binary).expanduser().resolve()
    diagnostic = Path(args.diagnostic_binary).expanduser().resolve() if args.diagnostic_binary else None
    out = Path(args.out).expanduser().resolve()
    for label, binary in (("stock", stock), ("diagnostic", diagnostic)):
        if binary is None:
            continue
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"{label} binary must be an executable file: {binary}")
    actual = sha256(stock)
    if actual != EXPECTED_STOCK_SHA256:
        raise ValueError(f"stock SHA-256 mismatch: expected {EXPECTED_STOCK_SHA256}, got {actual}")
    if out.exists():
        raise ValueError(f"output directory must be new: {out}")
    jobs = []
    for label, mode, binary, trace in (
            ("stock-off", "off", stock, False), ("stock-host", "host", stock, False)):
        spec, argv = job_spec(label, binary, mode, trace)
        jobs.append({"job": spec, "argv": argv, "sha256": actual})
    if diagnostic:
        spec, argv = job_spec("diagnostic-host", diagnostic, "host", True)
        jobs.append({"job": spec, "argv": argv, "sha256": sha256(diagnostic)})
    samples = len(jobs) * (WARM_SAMPLES + 1)
    plan = {"processes": len(jobs), "samples": samples,
            "jobs": [{"name": item["job"]["name"], "argv": item["argv"],
                      "sha256": item["sha256"], "environment": reported_environment(env,
                      "<out>/runtime.jsonl" if item["job"]["trace"] else None)} for item in jobs]}
    return stock, diagnostic, out, jobs, plan


def _check_stderr(stderr, label):
    plans = [line for line in stderr.splitlines()
             if "CubeAggregateExec:" in line and "stage_graph_capture_limit=" in line]
    if len(plans) < 2:
        raise RuntimeError(f"{label} stderr must include first and final CubeAggregateExec plans")
    for index, line in enumerate((plans[0], plans[-1])):
        if not re.search(r"\bstage_graph_capture_limit=0\b", line):
            raise RuntimeError(f"{label} CubeAggregateExec plan {index} must have stage_graph_capture_limit=0")
        if not re.search(r"\bhost_timeline=false\b", line):
            raise RuntimeError(f"{label} CubeAggregateExec plan {index} must have host_timeline=false")


def validate_rows(rows, job):
    acceptance.validate_output(rows, job, WARM_SAMPLES)
    for index, row in enumerate(rows):
        if row.get("aggregate_completion_mode") != "windowed":
            raise RuntimeError(f"{job['name']} sample {index} must report windowed completion")
        expected = f6.aggregate_completion_budget(CASE, "windowed")
        f6._check_expected(row, expected, f"{job['name']} sample {index}")
        expected_host = f6.F5_PEAK_HOST_BYTES["scale8m"] + f6.completion_workspace_bytes(CASE)
        if int(row.get("peak_host_bytes", "-1")) != expected_host:
            raise RuntimeError(f"{job['name']} sample {index} peak_host_bytes differs from expected completion workspace")
        if int(row.get("peak_host_bytes", "-1")) > CASE["shared_host_bytes"]:
            raise RuntimeError(f"{job['name']} sample {index} exceeds host cap")
        if int(row.get("peak_device_bytes", "-1")) > CASE["shared_device_bytes"]:
            raise RuntimeError(f"{job['name']} sample {index} exceeds device cap")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-binary", required=True)
    parser.add_argument("--diagnostic-binary")
    parser.add_argument("--out", required=True)
    parser.add_argument("--execute", action="store_true", help="execute exactly the printed sequential plan")
    args = parser.parse_args(argv)
    try:
        stock, diagnostic, out, jobs, plan = prepare(args, os.environ)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"mode": "execute" if args.execute else "dry-run", **plan}, indent=2))
    if not args.execute:
        return 0
    out.mkdir(parents=True, exist_ok=False)
    records, all_rows = [], []
    base_env = sanitized_env(os.environ)
    for item in jobs:
        spec, command = item["job"], item["argv"]
        child_env = sanitized_env(base_env, out / "runtime.jsonl" if spec["trace"] else None)
        start = dt.datetime.now(dt.timezone.utc)
        started = time.monotonic()
        record = {"name": spec["name"], "argv": command,
                  "binary": spec["binary"], "sha256": item["sha256"],
                  "environment": reported_environment(os.environ,
                  out / "runtime.jsonl" if spec["trace"] else None), "start_time_utc": start.isoformat(),
                  "profiling_mode": spec["profiling_mode"], "aggregate_completion_mode": "windowed"}
        current_hash = sha256(spec["binary"])
        record["sha256_before"] = current_hash
        if current_hash != item["sha256"]:
            record["binary_changed_before_run"] = True
            record["sha256_after"] = current_hash
            record["exit_code"] = None
            record["validation_error"] = "binary changed after plan creation; job not started"
            records.append(record)
            (out / f"{spec['name']}.command.json").write_text(json.dumps(record, indent=2) + "\n")
            (out / f"{spec['name']}.stdout.csv").write_text("")
            (out / f"{spec['name']}.stderr.txt").write_text(record["validation_error"] + "\n")
            (out / f"{spec['name']}.exit-status.json").write_text(json.dumps({"exit_code": None}, indent=2) + "\n")
            break
        (out / f"{spec['name']}.command.json").write_text(json.dumps(record, indent=2) + "\n")
        try:
            completed = subprocess.run(command, capture_output=True, text=True, env=child_env, check=False)
            stdout, stderr, status = completed.stdout, completed.stderr, completed.returncode
        except OSError as error:
            stdout, stderr, status = "", f"process spawn failed: {error}\n", None
            record["spawn_error"] = str(error)
        record["duration_seconds"] = time.monotonic() - started
        record["end_time_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        record["exit_code"] = status
        post_hash = sha256(spec["binary"])
        record["sha256_after"] = post_hash
        if post_hash != item["sha256"]:
            record["binary_changed_during_run"] = True
        (out / f"{spec['name']}.stdout.csv").write_text(stdout)
        (out / f"{spec['name']}.stderr.txt").write_text(stderr)
        (out / f"{spec['name']}.exit-status.json").write_text(json.dumps({"exit_code": status}, indent=2) + "\n")
        (out / f"{spec['name']}.command.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
        if status != 0 or post_hash != item["sha256"]:
            if post_hash != item["sha256"]:
                record["validation_error"] = "binary changed during job; no rerun attempted"
            break
        try:
            _check_stderr(stderr, spec["name"])
            rows = list(csv.DictReader(stdout.splitlines()))
            validate_rows(rows, spec)
        except Exception as error:
            record["validation_error"] = str(error)
            break
        record["sample_count"] = len(rows)
        all_rows.extend(dict(row, job=spec["name"], sample_index=index) for index, row in enumerate(rows))
    data = {"format": "post-f6-attribution-v1", "case": CASE,
            "requested_processes": len(jobs), "requested_samples": len(jobs) * 3,
            "jobs": records, "rows": all_rows, "complete": len(records) == len(jobs) and
            all("sample_count" in record for record in records)}
    (out / "run.json").write_text(json.dumps(data, indent=2) + "\n")
    return 0 if data["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
