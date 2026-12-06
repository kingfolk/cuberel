#!/usr/bin/env python3
"""Run exactly one diagnostic Host trace process (first + 2 warm) for a candidate.

Reuses run.py's argv, environment sanitizing and plan checks. Writes the same
layout run.py does (run.json, runtime.jsonl, runtime.native.jsonl), so
summarize.py applies unchanged. No retries; the output directory must be new.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402
import screen  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-binary", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--case", default="scale8m")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    screen.select_case(args.case)
    binary = Path(args.diagnostic_binary).resolve()
    out = Path(args.out).resolve()
    if out.exists():
        parser.error(f"output directory must be new: {out}")
    job, command = run.job_spec(args.label, binary, "host", True)
    digest = run.sha256(binary)
    plan = {"processes": 1, "samples": run.WARM_SAMPLES + 1, "argv": command, "sha256": digest,
            "case": run.CASE["id"],
            "environment": run.reported_environment(os.environ, "<out>/runtime.jsonl")}
    print(json.dumps({"mode": "execute" if args.execute else "dry-run", **plan}, indent=2))
    if not args.execute:
        return 0
    out.mkdir(parents=True)
    env = run.sanitized_env(run.sanitized_env(os.environ), out / "runtime.jsonl")
    done = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    (out / f"{args.label}.stdout.csv").write_text(done.stdout)
    (out / f"{args.label}.stderr.txt").write_text(done.stderr)
    record = {**plan, "name": args.label, "exit_code": done.returncode,
              "sha256_after": run.sha256(binary)}
    rows = []
    if done.returncode == 0 and record["sha256_after"] == digest:
        try:
            run._check_stderr(done.stderr, args.label)
            rows = list(csv.DictReader(done.stdout.splitlines()))
            run.acceptance.validate_output(rows, job, run.WARM_SAMPLES)
            if any(row.get("aggregate_completion_mode") != "windowed" for row in rows):
                raise RuntimeError("every sample must report windowed completion")
            record["sample_count"] = len(rows)
        except Exception as error:  # recorded, never retried
            record["validation_error"] = str(error)
    data = {"format": "post-f6-attribution-v1", "case": run.CASE, "jobs": [record],
            "rows": [dict(row, job=args.label, sample_index=i) for i, row in enumerate(rows)],
            "complete": "sample_count" in record}
    (out / "run.json").write_text(json.dumps(data, indent=2) + "\n")
    return 0 if data["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
