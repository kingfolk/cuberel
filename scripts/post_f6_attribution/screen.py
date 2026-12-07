#!/usr/bin/env python3
"""Bounded A/B screening runner: parent vs candidate, one F6 fixture, Windowed, profiling off."""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

acceptance = run.acceptance
CASE = run.CASE
VARIANTS = ("parent", "candidate")
COUNTER_COLUMNS = ("launches", "readback_calls", "allocation_calls", "peak_host_bytes")


MANIFEST = HERE.parents[1] / "benchmarks" / "sql-f6.json"


def select_case(case_id):
    """Use one single-batch-size fixture from the frozen F6 manifest (default scale8m)."""
    global CASE
    cases = {c["id"]: c for c in json.loads(MANIFEST.read_text())["cases"]}
    case = cases.get(case_id)
    if case is None or case["workload"] not in ("aggregate", "project") or len(case["batch_sizes"]) != 1:
        raise ValueError(f"unsupported screening case: {case_id}")
    run.CASE = CASE = case
    return case


def job_spec(label, binary, backend="metal"):
    if backend == "cpu":
        # Matched one-partition DataFusion plan, built exactly as the F6 study did.
        return {"name": label, "backend": "datafusion", "path": "sql",
                "case": (CASE["workload"], CASE["rows"], CASE["pass_percent"], CASE["null_percent"],
                         CASE["batches"], CASE["partitions"]),
                "batch_size": CASE["batch_sizes"][0], "readback_mode": None,
                "profiling_mode": None, "manifest": True,
                "shared_host_bytes": CASE["shared_host_bytes"],
                "shared_device_bytes": CASE["shared_device_bytes"],
                "binary": str(Path(binary).resolve())}
    job, _ = run.job_spec(label, binary, "off", False)
    job["case"] = (CASE["workload"],) + tuple(job["case"][1:])
    return job


PRESET_MODE_KEYS = ("readback_mode", "input_upload_mode", "input_validity_mode",
                    "aggregate_reduction_mode")


def build_argv(job, binary, warm, preset=None):
    if preset is not None:
        # The harness preset sets every mode itself and rejects mode flags.
        job = dict(job, **{key: None for key in PRESET_MODE_KEYS})
        return acceptance.build_command(binary, job, warm) + ["--preset", preset]
    argv = acceptance.build_command(binary, job, warm)
    if job["backend"] == "datafusion":
        return argv
    return argv + ["--aggregate-completion", "windowed"]


def cpu_gate(summary):
    """F7 CPU-win checks for one fixture: every paired candidate/CPU <= 0.90 and
    max(candidate process p50) < min(CPU process p50)."""
    parent = summary["variants"]["parent"]["per_process"]
    candidate = summary["variants"]["candidate"]["per_process"]
    ratios = {k: candidate[k]["warm_p50_ms"] / parent[k]["warm_p50_ms"] for k in candidate if k in parent}
    return {"paired_ratios": ratios,
            "every_pair_at_most_0_90": bool(ratios) and all(r <= 0.90 for r in ratios.values()),
            "disjoint_faster_ranges": max(c["warm_p50_ms"] for c in candidate.values())
            < min(c["warm_p50_ms"] for c in parent.values())}


def prepare(args, env):
    binaries = {}
    for variant in VARIANTS:
        path = Path(getattr(args, variant)).expanduser().resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"{variant} binary must be an executable file: {path}")
        binaries[variant] = path
    out = Path(args.out).expanduser().resolve()
    if out.exists():
        raise ValueError(f"output directory must be new: {out}")
    if args.processes < 1 or args.warm < 1:
        raise ValueError("processes and warm must be >= 1")
    hashes = {v: run.sha256(p) for v, p in binaries.items()}
    jobs = []
    for process in range(args.processes):
        order = VARIANTS if process % 2 == 0 else VARIANTS[::-1]
        for variant in order:
            name = f"p{process}-{variant}"
            backend = getattr(args, "parent_backend", "metal") if variant == "parent" else "metal"
            spec = job_spec(name, binaries[variant], backend)
            preset = getattr(args, "candidate_preset", None) if variant == "candidate" else None
            argv = build_argv(spec, binaries[variant], args.warm, preset)
            window = getattr(args, f"{variant}_window_requests", None)
            if preset is not None and window is not None:
                raise ValueError("--candidate-preset sets the window; omit --candidate-window-requests")
            if window is not None:
                if variant == "parent" and backend == "cpu":
                    raise ValueError("--parent-window-requests needs a Metal parent")
                argv = argv + ["--aggregate-window-requests", str(window)]
            jobs.append({"job": spec, "variant": variant, "process": process,
                         "argv": argv, "sha256": hashes[variant]})
    plan = {"processes": len(jobs), "ab_pairs": args.processes, "warm": args.warm,
            "samples": len(jobs) * (args.warm + 1),
            "binaries": {v: {"path": str(binaries[v]), "sha256": hashes[v]} for v in VARIANTS},
            "environment": run.reported_environment(env),
            "jobs": [{"name": j["job"]["name"], "variant": j["variant"], "process": j["process"],
                      "argv": j["argv"], "sha256": j["sha256"]} for j in jobs]}
    return out, jobs, plan


def validate_rows(rows, job, warm):
    acceptance.validate_output(rows, job, warm)
    if job["backend"] == "datafusion":
        return
    for index, row in enumerate(rows):
        where = f"{job['name']} sample {index}"
        if row.get("aggregate_completion_mode") != "windowed":
            raise RuntimeError(f"{where} must report windowed completion")
        if int(row.get("peak_host_bytes", "-1")) > CASE["shared_host_bytes"]:
            raise RuntimeError(f"{where} exceeds host cap")
        if int(row.get("peak_device_bytes", "-1")) > CASE["shared_device_bytes"]:
            raise RuntimeError(f"{where} exceeds device cap")


def summarize(results):
    """results: {(variant, process): [row dicts in sample order]} -> summary dict."""
    variants = {}
    for variant in VARIANTS:
        procs = {}
        counters = {c: set() for c in COUNTER_COLUMNS}
        for (v, process), rows in sorted(results.items(), key=lambda kv: kv[0][1]):
            if v != variant:
                continue
            totals = [float(r["total_ms"]) for r in rows]
            warm = totals[1:]
            procs[process] = {"first_ms": totals[0],
                              "warm_p50_ms": acceptance.percentile(warm, 0.5),
                              "warm_p95_ms": acceptance.percentile(warm, 0.95),
                              "warm_samples": len(warm)}
            for row in rows:
                for c in COUNTER_COLUMNS:
                    counters[c].add(row.get(c))
        p50s = [p["warm_p50_ms"] for p in procs.values()]
        variants[variant] = {
            "per_process": {str(k): v for k, v in procs.items()},
            "median_of_p50_ms": statistics.median(p50s) if p50s else None,
            "counter_values": {c: sorted(vals, key=lambda x: (x is None, str(x)))
                               for c, vals in counters.items()}}
    paired = {}
    for process in sorted({p for (_, p) in results}):
        if ("parent", process) in results and ("candidate", process) in results:
            base = variants["parent"]["per_process"][str(process)]["warm_p50_ms"]
            cand = variants["candidate"]["per_process"][str(process)]["warm_p50_ms"]
            paired[str(process)] = cand / base - 1
    return {"variants": variants, "paired_p50_change": paired,
            "median_paired_p50_change": statistics.median(paired.values()) if paired else None}


def format_table(summary):
    lines = [f"{'variant':<10}{'proc':>5}{'first_ms':>12}{'p50_ms':>12}{'p95_ms':>12}"]
    for variant, data in summary["variants"].items():
        for process, p in data["per_process"].items():
            lines.append(f"{variant:<10}{process:>5}{p['first_ms']:>12.3f}"
                         f"{p['warm_p50_ms']:>12.3f}{p['warm_p95_ms']:>12.3f}")
        med = data["median_of_p50_ms"]
        lines.append(f"{variant:<10}{'med':>5}{'':>12}{(med if med is not None else float('nan')):>12.3f}")
    for process, change in summary["paired_p50_change"].items():
        lines.append(f"paired p50 change process {process}: {change * 100:+.2f}%")
    med = summary["median_paired_p50_change"]
    if med is not None:
        lines.append(f"median paired p50 change: {med * 100:+.2f}%")
    for variant, data in summary["variants"].items():
        lines.append(f"{variant} counters: {json.dumps(data['counter_values'])}")
    return "\n".join(lines)


def _write(out, name, record, stdout, stderr):
    (out / f"{name}.command.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / f"{name}.stdout.csv").write_text(stdout)
    (out / f"{name}.stderr.txt").write_text(stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--execute", action="store_true", help="execute exactly the printed sequential plan")
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--warm", type=int, default=10)
    parser.add_argument("--case", default="scale8m", help="fixture id from benchmarks/sql-f6.json")
    parser.add_argument("--candidate-window-requests", type=int, default=None,
                        help="explicit Windowed request bound for the candidate only")
    parser.add_argument("--parent-window-requests", type=int, default=None,
                        help="explicit Windowed request bound for a Metal parent only")
    parser.add_argument("--candidate-preset", choices=("throughput",), default=None,
                        help="run the candidate with sql_acceptance --preset instead of mode flags")
    parser.add_argument("--parent-backend", choices=("metal", "cpu"), default="metal",
                        help="cpu: parent is the matched DataFusion CPU plan of the --parent binary")
    args = parser.parse_args(argv)
    try:
        select_case(args.case)
    except ValueError as error:
        parser.error(str(error))
    try:
        out, jobs, plan = prepare(args, os.environ)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"mode": "execute" if args.execute else "dry-run", **plan}, indent=2))
    if not args.execute:
        return 0
    out.mkdir(parents=True, exist_ok=False)
    child_env = run.sanitized_env(os.environ)
    records, results, all_rows = [], {}, []
    for item in jobs:
        spec, command = item["job"], item["argv"]
        name = spec["name"]
        record = {"name": name, "variant": item["variant"], "process": item["process"],
                  "argv": command, "binary": spec["binary"], "sha256": item["sha256"],
                  "start_time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                  "backend": spec["backend"],
                  "profiling_mode": "off" if spec["backend"] != "datafusion" else None,
                  "aggregate_completion_mode": "windowed" if spec["backend"] != "datafusion" else None}
        before = run.sha256(spec["binary"])
        record["sha256_before"] = before
        records.append(record)
        if before != item["sha256"]:
            record["binary_changed_before_run"] = True
            record["exit_code"] = None
            record["validation_error"] = "binary changed after plan creation; job not started"
            _write(out, name, record, "", record["validation_error"] + "\n")
            break
        started = time.monotonic()
        try:
            completed = subprocess.run(command, capture_output=True, text=True, env=child_env, check=False)
            stdout, stderr, status = completed.stdout, completed.stderr, completed.returncode
        except OSError as error:
            stdout, stderr, status = "", f"process spawn failed: {error}\n", None
            record["spawn_error"] = str(error)
        record["duration_seconds"] = time.monotonic() - started
        record["end_time_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        record["exit_code"] = status
        after = run.sha256(spec["binary"])
        record["sha256_after"] = after
        if after != item["sha256"]:
            record["binary_changed_during_run"] = True
            record["validation_error"] = "binary changed during job; no rerun attempted"
        _write(out, name, record, stdout, stderr)
        if status != 0 or after != item["sha256"]:
            break
        try:
            # CubeAggregateExec plan lines only exist for aggregate workloads.
            if spec["backend"] != "datafusion" and CASE["workload"] == "aggregate":
                run._check_stderr(stderr, name)
            rows = list(csv.DictReader(stdout.splitlines()))
            validate_rows(rows, spec, args.warm)
        except Exception as error:
            record["validation_error"] = str(error)
            _write(out, name, record, stdout, stderr)
            break
        record["sample_count"] = len(rows)
        _write(out, name, record, stdout, stderr)
        results[(item["variant"], item["process"])] = rows
        all_rows.extend(dict(row, job=name, variant=item["variant"], process=item["process"],
                             sample_index=index) for index, row in enumerate(rows))
    complete = len(records) == len(jobs) and all("sample_count" in r for r in records)
    data = {"format": "post-f6-screen-v1", "case": CASE, "warm": args.warm,
            "requested_processes": len(jobs), "requested_samples": len(jobs) * (args.warm + 1),
            "binaries": plan["binaries"], "environment": plan["environment"],
            "jobs": records, "rows": all_rows, "complete": complete}
    (out / "run.json").write_text(json.dumps(data, indent=2) + "\n")
    summary = summarize(results)
    summary["complete"] = complete
    summary["parent_backend"] = args.parent_backend
    if args.parent_backend == "cpu" and complete:
        summary["cpu_gate"] = cpu_gate(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(format_table(summary))
    if "cpu_gate" in summary:
        print("cpu gate: " + json.dumps(summary["cpu_gate"]))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
