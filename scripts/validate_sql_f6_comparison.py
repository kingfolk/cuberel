#!/usr/bin/env python3
"""Offline verification for an archived SQL F6 completion comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import sql_acceptance as acceptance
import sql_candidate_comparison as comparison
import sql_f6_comparison as f6


def read_csv(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"missing/duplicate CSV header: {path.name}")
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"CSV row width mismatch: {path.name}")
        return rows


def validate_sha256(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(
            char not in "0123456789abcdef" for char in value):
        raise ValueError(f"invalid {label} SHA-256")


def validate_exit_status(status, label):
    if status != {"exit_code": 0}:
        raise ValueError(f"failed process: {label}")


def validate_command_record(actual, expected, label):
    if actual != expected:
        raise ValueError(f"command/environment mismatch: {label}")


def verify(out):
    marker = out / "VERIFIED.json"
    marker.unlink(missing_ok=True)
    meta = json.loads((out / "environment.json").read_text())
    modules = {
        "scripts/sql_acceptance.py": acceptance.__file__,
        "scripts/sql_candidate_comparison.py": comparison.__file__,
        "scripts/sql_reduction_comparison.py": f6.reduction.__file__,
        "scripts/sql_f6_comparison.py": f6.__file__,
        "scripts/validate_sql_f6_comparison.py": __file__,
    }
    for name, path in modules.items():
        if comparison.sha256(path) != meta["runner_sha256"][name]:
            raise ValueError(f"runner version mismatch for {name}; use the archived companion scripts")
    raw_manifest, manifest = acceptance.load_manifest(out / "workload-manifest.json")
    if hashlib.sha256(raw_manifest).hexdigest() != meta["manifest_sha256"]:
        raise ValueError("manifest hash mismatch")
    identity = json.loads((out / "baseline-build-identity.json").read_text())
    if identity != meta["baseline_build_identity"]:
        raise ValueError("baseline build identity differs from archived copy")
    key = meta["baseline_identity_key"]
    if meta["baseline"]["sha256"] != identity["binaries"][key]["sha256"]:
        raise ValueError("baseline identity mismatch")
    for name in ("baseline", "candidate"):
        validate_sha256(meta[name].get("sha256"), name)
    if meta["study"] == "same-binary" and meta["baseline"]["sha256"] != meta["candidate"]["sha256"]:
        raise ValueError("same-binary study requires identical executable hashes")
    f6.validate_manifest_cases(manifest["cases"])
    if meta.get("study") not in f6.STUDIES:
        raise ValueError("invalid study")
    expected_mode = "per-batch" if meta["study"] == "bitmap" else "windowed"
    if meta.get("candidate_aggregate_completion_mode") != expected_mode:
        raise ValueError("candidate aggregate completion mode does not match study")
    if type(meta.get("repeats")) is not int or meta["repeats"] < 1:
        raise ValueError("invalid repeats")
    if type(meta.get("warm_samples")) is not int or meta["warm_samples"] < 1:
        raise ValueError("invalid warm sample count")
    if type(meta.get("include_host")) is not bool:
        raise ValueError("invalid include_host")
    safe = meta["safe_environment"]
    if not isinstance(safe, dict) or any(k not in f6.SAFE_ENV or not isinstance(v, str)
                                          for k, v in safe.items()):
        raise ValueError("unsafe or malformed safe environment")
    expected_samples, processes = [], []
    for case in manifest["cases"]:
        for repeat in range(1, meta["repeats"] + 1):
            variants = {}
            for variant in comparison.order_for(repeat, meta["include_host"]):
                baseline_variant = variant == "cpu" or variant.startswith("baseline")
                binary = meta["baseline"] if baseline_variant else meta["candidate"]
                backend = "datafusion" if variant == "cpu" else "metal"
                host = variant.endswith("host")
                job = {"backend": backend, "path": "sql",
                       "case": (case["workload"], case["rows"], case["pass_percent"],
                                case["null_percent"], 1, 1),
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
                    if meta["study"] != "bitmap":
                        if variant.startswith("candidate"):
                            job["aggregate_completion_mode"] = "windowed"
                        elif meta["study"] == "same-binary" and variant.startswith("baseline"):
                            job["aggregate_completion_mode"] = "per-batch"
                stem = out / job["name"]
                expected_argv = acceptance.build_command(binary["path"], job, meta["warm_samples"])
                if job.get("aggregate_completion_mode") is not None:
                    expected_argv.extend(["--aggregate-completion", job["aggregate_completion_mode"]])
                expected_command = {"argv": expected_argv,
                                    "safe_environment": safe}
                validate_command_record(json.loads(Path(str(stem) + ".command.json").read_text()),
                                        expected_command, job["name"])
                status = json.loads(Path(str(stem) + ".exit-status.json").read_text())
                validate_exit_status(status, job["name"])
                if not Path(str(stem) + ".stderr.txt").is_file():
                    raise ValueError(f"missing plan evidence: {job['name']}")
                rows = read_csv(Path(str(stem) + ".stdout.csv"))
                acceptance.validate_output(rows, job, meta["warm_samples"])
                variants[variant] = rows
                expected_samples.extend(dict(row, case_id=case["id"], repeat=str(repeat), variant=variant)
                                        for row in rows)
                processes.append({"case_id": case["id"], "repeat": repeat, "variant": variant,
                                  "metrics": comparison._process_metrics(rows)})
            f6.validate_workloads(variants, case, meta["study"], meta["include_host"])
    fields = list(dict.fromkeys(key for row in expected_samples for key in row))
    expected_samples = [{key: row.get(key, "") for key in fields} for row in expected_samples]
    if read_csv(out / "samples.csv") != expected_samples:
        raise ValueError("unified samples differ from raw process CSVs")
    expected_summary = [{"case_id": p["case_id"], "repeat": str(p["repeat"]), "variant": p["variant"],
                         **{key: str(value) for key, value in p["metrics"].items()}} for p in processes]
    if read_csv(out / "process-summary.csv") != expected_summary:
        raise ValueError("process summary differs from raw observations")
    tables = comparison.summarize(processes, [case["id"] for case in manifest["cases"]], meta["repeats"])
    if json.loads((out / "tables.json").read_text()) != tables:
        raise ValueError("table statistics differ from regenerated values")
    if (out / "COMPLETE").read_text() != f"{len(processes)} verified processes, {len(expected_samples)} samples\n":
        raise ValueError("completion count mismatch")
    result = {"processes": len(processes), "samples": len(expected_samples),
              "cases": len(manifest["cases"]), "baseline_sha256": meta["baseline"]["sha256"],
              "candidate_sha256": meta["candidate"]["sha256"],
              "study": meta["study"],
              "candidate_aggregate_completion_mode": expected_mode,
              "validator_sha256": comparison.sha256(__file__),
              "tables_exactly_regenerated": True}
    marker.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.out)
    print(json.dumps({key: result[key] for key in ("processes", "samples", "cases",
                                                    "study", "tables_exactly_regenerated")},
                     sort_keys=True))
