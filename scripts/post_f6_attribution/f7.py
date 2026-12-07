#!/usr/bin/env python3
"""F7 final-acceptance runner: five F6 fixtures x CPU/parent/candidate, windowed, profiling off."""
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
sha256 = run.sha256
MANIFEST = HERE.parents[1] / "benchmarks" / "sql-f6.json"
FIXTURE_ORDER = ("primary", "scale8m", "batch64k", "no-null", "project-output")
LABELS = ("cpu", "parent", "candidate")
GATE_FIXTURES = ("primary", "scale8m")
# All names verified present in the sql_acceptance CSV header (examples/sql_acceptance.rs); none dropped.
COUNTER_FIELDS = ("launches", "readback_calls", "readback_bytes", "allocation_calls",
                  "allocation_bytes", "upload_bytes", "peak_host_bytes", "peak_device_bytes",
                  "output_rows")
LOAD_POLL_SECONDS = 5
LOAD_MAX_WAIT_SECONDS = 300
TAGS = ("fixture", "repeat", "variant", "sample_index")


def order_for(repeat):
    """Same rule as sql_candidate_comparison.order_for with include_host False."""
    labels = list(LABELS)
    if repeat % 2 == 0:
        labels.reverse()
    offset = (repeat - 1) % len(labels)
    return labels[offset:] + labels[:offset]


def load_fixtures(path=MANIFEST):
    cases = json.loads(Path(path).read_text())["cases"]
    ids = [c["id"] for c in cases]
    if ids != list(FIXTURE_ORDER):
        raise ValueError(f"manifest fixtures must be {list(FIXTURE_ORDER)} in order, got {ids}")
    for c in cases:
        if len(c["batch_sizes"]) < 1:
            raise ValueError(f"fixture {c['id']} lacks batch_sizes")
    return cases


def job_spec(case, variant, repeat, binary):
    name = f"{case['id']}-r{repeat}-{variant}"
    case_tuple = (case["workload"], case["rows"], case["pass_percent"], case["null_percent"],
                  case["batches"], case["partitions"])
    job = {"name": name, "path": "sql", "case": case_tuple, "batch_size": case["batch_sizes"][0],
           "manifest": True, "shared_host_bytes": case["shared_host_bytes"],
           "shared_device_bytes": case["shared_device_bytes"],
           "binary": str(Path(binary).resolve()), "fixture": case["id"], "repeat": repeat,
           "variant": variant}
    if variant == "cpu":
        job.update(backend="datafusion", readback_mode=None, profiling_mode=None)
    else:
        job.update(backend="metal", readback_mode="batched", profiling_mode="off",
                   input_upload_mode="batched", input_validity_mode="compact",
                   aggregate_reduction_mode="multirow", aggregate_completion_mode="windowed")
    return job


PRESET_MODE_KEYS = ("readback_mode", "input_upload_mode", "input_validity_mode",
                    "aggregate_reduction_mode")


def build_argv(job, warm, preset=None):
    if preset is not None:
        # The harness preset sets every mode itself and rejects mode flags; the
        # job keeps the modes so validate_rows still checks the reported ones.
        bare = dict(job, **{key: None for key in PRESET_MODE_KEYS})
        return acceptance.build_command(job["binary"], bare, warm) + ["--preset", preset]
    argv = acceptance.build_command(job["binary"], job, warm)
    if job["backend"] != "datafusion":
        argv += ["--aggregate-completion", "windowed"]
    return argv


def prepare(args, env):
    binaries = {}
    for variant in ("parent", "candidate"):
        path = Path(getattr(args, variant)).expanduser().resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"{variant} binary must be an executable file: {path}")
        binaries[variant] = path
    binaries["cpu"] = binaries["parent"]
    out = Path(args.out).expanduser().resolve()
    if out.exists():
        raise ValueError(f"output directory must be new: {out}")
    if args.repeats < 1 or args.warm < 1:
        raise ValueError("repeats and warm must be >= 1")
    freeze_path = Path(args.freeze).expanduser().resolve()
    freeze = json.loads(freeze_path.read_text())
    hashes = {v: sha256(binaries[v]) for v in ("parent", "candidate")}
    hashes["cpu"] = hashes["parent"]
    for variant in ("parent", "candidate"):
        expected = freeze.get(variant, {}).get("binary_sha256")
        if expected != hashes[variant]:
            raise ValueError(f"{variant} sha256 {hashes[variant]} differs from freeze {expected}")
    preset = getattr(args, "candidate_preset", None)
    if freeze.get("candidate", {}).get("preset") != preset:
        raise ValueError(f"--candidate-preset {preset!r} differs from freeze "
                         f"{freeze.get('candidate', {}).get('preset')!r}")
    jobs = []
    for case in load_fixtures():
        for repeat in range(1, args.repeats + 1):
            for variant in order_for(repeat):
                spec = job_spec(case, variant, repeat, binaries[variant])
                argv = build_argv(spec, args.warm, preset if variant == "candidate" else None)
                jobs.append({"job": spec, "fixture": case["id"], "repeat": repeat, "variant": variant,
                             "argv": argv, "sha256": hashes[variant]})
    plan = {"processes": len(jobs), "samples": len(jobs) * (args.warm + 1),
            "candidate_preset": preset,
            "counter_parity": preset is None,
            "repeats": args.repeats, "warm": args.warm, "load_limit": args.load_limit,
            "freeze": {"path": str(freeze_path), "sha256": sha256(freeze_path)},
            "binaries": {v: {"path": str(binaries[v]), "sha256": hashes[v]} for v in LABELS},
            "environment": run.reported_environment(env),
            "jobs": [{"name": j["job"]["name"], "fixture": j["fixture"], "repeat": j["repeat"],
                      "variant": j["variant"], "argv": j["argv"], "sha256": j["sha256"]} for j in jobs]}
    return out, jobs, plan


def validate_rows(rows, job, warm):
    acceptance.validate_output(rows, job, warm)
    if job["backend"] == "datafusion":
        return
    for index, row in enumerate(rows):
        where = f"{job['name']} sample {index}"
        for field, expected in (("aggregate_completion_mode", "windowed"),
                                ("aggregate_reduction_mode", "multirow"),
                                ("input_upload_mode", "batched"),
                                ("input_validity_mode", "compact"),
                                ("aggregate_readback_mode", "batched")):
            if row.get(field) != expected:
                raise RuntimeError(f"{where} {field} must be {expected}, got {row.get(field)!r}")
        if int(row.get("peak_host_bytes", "-1")) > job["shared_host_bytes"]:
            raise RuntimeError(f"{where} exceeds host cap")
        if int(row.get("peak_device_bytes", "-1")) > job["shared_device_bytes"]:
            raise RuntimeError(f"{where} exceeds device cap")


def check_counter_parity(parent_rows, candidate_rows, label):
    if len(parent_rows) != len(candidate_rows):
        raise RuntimeError(f"{label}: parent/candidate sample counts differ")
    for index, (p, c) in enumerate(zip(parent_rows, candidate_rows)):
        for field in COUNTER_FIELDS:
            if p.get(field) != c.get(field):
                raise RuntimeError(f"{label} sample {index} {field}: parent {p.get(field)!r} "
                                   f"!= candidate {c.get(field)!r}")


def wait_for_load(limit):
    """Poll the 1-minute load average every 5 s up to 300 s. Never skips the job."""
    waited = 0
    before = os.getloadavg()[0]
    load = before
    while load >= limit and waited < LOAD_MAX_WAIT_SECONDS:
        time.sleep(LOAD_POLL_SECONDS)
        waited += LOAD_POLL_SECONDS
        load = os.getloadavg()[0]
    return {"load_before": before, "load_at_start": load, "load_wait_seconds": waited,
            "load_wait_timeout": load >= limit}


def process_stats(rows):
    totals = [float(r["total_ms"]) for r in rows]
    warm = totals[1:]
    return {"first_ms": totals[0], "warm_p50_ms": acceptance.percentile(warm, 0.5),
            "warm_p95_ms": acceptance.percentile(warm, 0.95), "n_warm": len(warm)}


def _rng(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)} if values else None


def analyze(results, repeats):
    """results: {(fixture, repeat, variant): [row dicts]} -> analysis dict."""
    stats = {k: process_stats(rows) for k, rows in results.items()}
    fixtures = {}
    for fixture in FIXTURE_ORDER:
        entry = {"variants": {}, "paired": {}}
        for variant in LABELS:
            procs = [stats[(fixture, r, variant)] for r in range(1, repeats + 1)
                     if (fixture, r, variant) in stats]
            if not procs:
                continue
            p50 = [p["warm_p50_ms"] for p in procs]
            entry["variants"][variant] = {
                "processes": len(procs), "median_of_p50_ms": statistics.median(p50),
                "min_p50_ms": min(p50), "max_p50_ms": max(p50),
                "median_of_p95_ms": statistics.median([p["warm_p95_ms"] for p in procs]),
                "median_first_ms": statistics.median([p["first_ms"] for p in procs])}
        for name, num, den in (("candidate_over_cpu", "candidate", "cpu"),
                               ("candidate_over_parent", "candidate", "parent")):
            ratios = {str(r): stats[(fixture, r, num)]["warm_p50_ms"] / stats[(fixture, r, den)]["warm_p50_ms"]
                      for r in range(1, repeats + 1)
                      if (fixture, r, num) in stats and (fixture, r, den) in stats}
            entry["paired"][name] = {"per_repeat": ratios, **(_rng(list(ratios.values())) or {})}
        fixtures[fixture] = entry
    gate = {}
    for fixture in GATE_FIXTURES:
        v = fixtures[fixture]["variants"]
        ratios = fixtures[fixture]["paired"]["candidate_over_cpu"]["per_repeat"]
        complete = len(ratios) == repeats and "cpu" in v and "candidate" in v
        gate[fixture] = {
            "every_repeat_candidate_le_0_90_cpu": bool(complete and all(r <= 0.90 for r in ratios.values())),
            "max_candidate_p50_lt_min_cpu_p50": bool(complete and v["candidate"]["max_p50_ms"] < v["cpu"]["min_p50_ms"])}
    gate_passed = all(all(g.values()) for g in gate.values())
    return {"format": "post-f6-f7-analysis-v1", "repeats": repeats, "fixtures": fixtures,
            "gate": gate, "gate_passed": gate_passed,
            "controls_note": "batch64k, no-null, project-output reported but not part of the gate"}


def format_table(analysis):
    lines = [f"{'fixture':<15}{'variant':<10}{'med_p50':>10}{'min_p50':>10}{'max_p50':>10}{'med_p95':>10}{'med_first':>11}"]
    for fixture, entry in analysis["fixtures"].items():
        for variant, v in entry["variants"].items():
            lines.append(f"{fixture:<15}{variant:<10}{v['median_of_p50_ms']:>10.3f}{v['min_p50_ms']:>10.3f}"
                         f"{v['max_p50_ms']:>10.3f}{v['median_of_p95_ms']:>10.3f}{v['median_first_ms']:>11.3f}")
        for name, p in entry["paired"].items():
            if p.get("median") is not None:
                lines.append(f"{fixture:<15}{name}: median {p['median']:.4f} range [{p['min']:.4f}, {p['max']:.4f}]")
    for fixture, g in analysis["gate"].items():
        lines.append(f"gate {fixture}: {json.dumps(g)}")
    lines.append(f"gate_passed: {analysis['gate_passed']}")
    return "\n".join(lines)


def _write(out, name, record, stdout, stderr):
    (out / f"{name}.command.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / f"{name}.stdout.csv").write_text(stdout)
    (out / f"{name}.stderr.txt").write_text(stderr)


def write_tables(out, results, all_rows):
    if all_rows:
        keys = list(TAGS) + [k for k in all_rows[0] if k not in TAGS]
        with (out / "samples.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
    else:
        (out / "samples.csv").write_text("")
    with (out / "process-summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fixture", "repeat", "variant", "first_ms", "warm_p50_ms", "warm_p95_ms", "n_warm"])
        for (fixture, repeat, variant), rows in results.items():
            s = process_stats(rows)
            w.writerow([fixture, repeat, variant, s["first_ms"], s["warm_p50_ms"], s["warm_p95_ms"], s["n_warm"]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--execute", action="store_true", help="execute exactly the printed sequential plan")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warm", type=int, default=30)
    parser.add_argument("--load-limit", type=float, default=5.0)
    parser.add_argument("--candidate-preset", choices=("throughput",), default=None,
                        help="run the candidate with sql_acceptance --preset; its execution "
                             "intentionally differs from the parent, so counter parity is not checked")
    args = parser.parse_args(argv)
    try:
        out, jobs, plan = prepare(args, os.environ)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"mode": "execute" if args.execute else "dry-run", **plan}, indent=2))
    if not args.execute:
        return 0
    out.mkdir(parents=True, exist_ok=False)
    child_env = run.sanitized_env(os.environ)
    records, results, all_rows = [], {}, []
    failure = None
    for item in jobs:
        spec, command, name = item["job"], item["argv"], item["job"]["name"]
        record = {"name": name, "fixture": item["fixture"], "repeat": item["repeat"],
                  "variant": item["variant"], "argv": command, "binary": spec["binary"],
                  "sha256": item["sha256"], "backend": spec["backend"]}
        records.append(record)
        before = sha256(spec["binary"])
        record["sha256_before"] = before
        if before != item["sha256"]:
            record["binary_changed_before_run"] = True
            record["exit_code"] = None
            record["validation_error"] = "binary changed after plan creation; job not started"
            _write(out, name, record, "", record["validation_error"] + "\n")
            failure = record["validation_error"]
            break
        record.update(wait_for_load(args.load_limit))
        record["start_time_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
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
        record["load_after"] = os.getloadavg()[0]
        after = sha256(spec["binary"])
        record["sha256_after"] = after
        if after != item["sha256"]:
            record["binary_changed_during_run"] = True
            record["validation_error"] = "binary changed during job; no rerun attempted"
        _write(out, name, record, stdout, stderr)
        if status != 0 or after != item["sha256"]:
            failure = record.get("validation_error") or f"{name} exit code {status}"
            break
        try:
            # F6 aggregate plan lines only exist for aggregate workloads.
            if spec["backend"] != "datafusion" and spec["case"][0] == "aggregate":
                run._check_stderr(stderr, name)
            rows = list(csv.DictReader(stdout.splitlines()))
            validate_rows(rows, spec, args.warm)
            if item["variant"] == "candidate" and plan["counter_parity"]:
                parent_rows = results.get((item["fixture"], item["repeat"], "parent"))
                if parent_rows is not None:
                    check_counter_parity(parent_rows, rows, f"{item['fixture']} r{item['repeat']}")
        except Exception as error:
            record["validation_error"] = str(error)
            _write(out, name, record, stdout, stderr)
            failure = str(error)
            break
        record["sample_count"] = len(rows)
        _write(out, name, record, stdout, stderr)
        results[(item["fixture"], item["repeat"], item["variant"])] = rows
        all_rows.extend(dict(row, fixture=item["fixture"], repeat=item["repeat"],
                             variant=item["variant"], sample_index=i) for i, row in enumerate(rows))
        if item["variant"] == "parent" and plan["counter_parity"]:
            cand = results.get((item["fixture"], item["repeat"], "candidate"))
            if cand is not None:
                try:
                    check_counter_parity(rows, cand, f"{item['fixture']} r{item['repeat']}")
                except RuntimeError as error:
                    record["validation_error"] = str(error)
                    _write(out, name, record, stdout, stderr)
                    failure = str(error)
                    break
    complete = failure is None and len(records) == len(jobs) and all("sample_count" in r for r in records)
    data = {"format": "post-f6-f7-v1", "warm": args.warm, "repeats": args.repeats,
            "requested_processes": len(jobs), "requested_samples": len(jobs) * (args.warm + 1),
            "load_limit": args.load_limit, "binaries": plan["binaries"], "freeze": plan["freeze"],
            "candidate_preset": plan["candidate_preset"], "counter_parity": plan["counter_parity"],
            "environment": plan["environment"], "jobs": records, "rows": all_rows,
            "failure": failure, "complete": complete}
    (out / "run.json").write_text(json.dumps(data, indent=2) + "\n")
    write_tables(out, results, all_rows)
    analysis = analyze(results, args.repeats)
    analysis["complete"] = complete
    if not complete:
        analysis["gate_passed"] = False
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(format_table(analysis))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
