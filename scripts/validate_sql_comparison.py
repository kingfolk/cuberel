#!/usr/bin/env python3
"""Revalidate archived A/B evidence and regenerate its statistics exactly."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import sql_acceptance as acceptance
import sql_candidate_comparison as comparison


def read_csv(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"missing/duplicate CSV header: {path}")
        rows = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f"CSV row width mismatch: {path}")
        return rows


def verify(out):
    marker = out / "VERIFIED.json"
    marker.unlink(missing_ok=True)
    meta = json.loads((out / "environment.json").read_text())
    for name, module in (("scripts/sql_acceptance.py", acceptance),
                         ("scripts/sql_candidate_comparison.py", comparison)):
        if comparison.sha256(module.__file__) != meta["runner_sha256"][name]:
            raise ValueError("runner version mismatch; use the archived companion scripts")
    raw, manifest = acceptance.load_manifest(out / "workload-manifest.json")
    if hashlib.sha256(raw).hexdigest() != meta["manifest_sha256"]:
        raise ValueError("manifest hash mismatch")
    key = meta.get("baseline_identity_key", "stock")
    if meta["baseline"]["sha256"] != meta["baseline_build_identity"]["binaries"][key]["sha256"]:
        raise ValueError("baseline identity mismatch")
    for name in ("baseline", "candidate"):
        digest = meta[name]["sha256"]
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError("invalid binary hash")
    expected, processes = [], []
    for case in manifest["cases"]:
        for repeat in range(1, meta["repeats"] + 1):
            variants = {}
            for variant in comparison.order_for(repeat, meta["include_host"]):
                binary = meta["baseline"] if variant == "cpu" or variant.startswith("baseline") else meta["candidate"]
                backend = "datafusion" if variant == "cpu" else "metal"
                job = {"backend": backend, "path": "sql",
                       "case": (case["workload"], case["rows"], case["pass_percent"], case["null_percent"], case["batches"], case["partitions"]),
                       "batch_size": case["batch_sizes"][0], "repeat": repeat,
                       "readback_mode": None if variant == "cpu" else "batched",
                       "profiling_mode": None if variant == "cpu" else ("host" if variant.endswith("host") else "off"),
                       "case_id": case["id"], "manifest": True,
                       "shared_host_bytes": case["shared_host_bytes"], "shared_device_bytes": case["shared_device_bytes"],
                       "name": f"{case['id']}-{variant}-repeat{repeat}"}
                if variant.startswith("candidate") and meta.get("candidate_input_upload") is not None:
                    job["input_upload_mode"] = meta["candidate_input_upload"]
                if variant.startswith("baseline") and meta.get("baseline_input_upload") is not None:
                    job["input_upload_mode"] = meta["baseline_input_upload"]
                if variant.startswith("candidate") and meta.get("candidate_input_validity") is not None:
                    job["input_validity_mode"] = meta["candidate_input_validity"]
                stem = out / job["name"]
                command = json.loads(Path(str(stem) + ".command.json").read_text())
                if command != {"argv": acceptance.build_command(binary["path"], job, meta["warm_samples"]),
                               "safe_environment": meta["safe_environment"]}:
                    raise ValueError(f"command mismatch: {job['name']}")
                if json.loads(Path(str(stem) + ".exit-status.json").read_text()) != {"exit_code": 0}:
                    raise ValueError(f"failed process: {job['name']}")
                if not Path(str(stem) + ".stderr.txt").is_file():
                    raise ValueError("missing plan evidence")
                rows = read_csv(Path(str(stem) + ".stdout.csv"))
                acceptance.validate_output(rows, job, meta["warm_samples"])
                variants[variant] = rows
                expected.extend(dict(row, case_id=case["id"], repeat=str(repeat), variant=variant) for row in rows)
                processes.append({"case_id": case["id"], "repeat": repeat, "variant": variant,
                                  "metrics": comparison._process_metrics(rows)})
            comparison.validate_workloads(variants, case["id"], repeat, meta["include_host"],
                                         meta.get("candidate_input_upload"), case, meta.get("baseline_input_upload"),
                                         meta.get("candidate_input_validity"))
    fields = list(dict.fromkeys(key for row in expected for key in row))
    expected = [{key: row.get(key, "") for key in fields} for row in expected]
    if read_csv(out / "samples.csv") != expected:
        raise ValueError("unified samples differ from raw process CSVs")
    summary = [{"case_id": p["case_id"], "repeat": str(p["repeat"]), "variant": p["variant"],
                **{k:str(v) for k,v in p["metrics"].items()}} for p in processes]
    if read_csv(out / "process-summary.csv") != summary:
        raise ValueError("process summary differs from raw observations")
    tables = comparison.summarize(processes, [c["id"] for c in manifest["cases"]], meta["repeats"])
    if json.loads((out / "tables.json").read_text()) != tables:
        raise ValueError("table statistics differ from regenerated values")
    if (out / "COMPLETE").read_text() != f"{len(processes)} verified processes, {len(expected)} samples\n":
        raise ValueError("completion count mismatch")
    result = {"processes":len(processes), "samples":len(expected), "cases":len(manifest["cases"]),
              "baseline_sha256":meta["baseline"]["sha256"], "candidate_sha256":meta["candidate"]["sha256"],
              "validator_sha256":comparison.sha256(__file__), "tables_exactly_regenerated":True}
    result["host_metrics_ms"] = {}
    for case in manifest["cases"]:
        case_metrics = {}
        for variant in ("baseline-host", "candidate-host") if meta["include_host"] else ():
            metrics = {}
            for field in acceptance.PROFILE_COLUMNS:
                if not field.endswith("_ns"):
                    continue
                groups = [[row[field] for row in expected if row["case_id"] == case["id"]
                           and row["variant"] == variant and row["phase"] == "warm"
                           and row["repeat"] == str(rep)] for rep in range(1,meta["repeats"]+1)]
                if all(value == "" for group in groups for value in group):
                    metrics[field] = None  # unavailable, not a measured zero
                else:
                    values = [acceptance.percentile([int(v) for v in group],.5)/1e6 for group in groups]
                    metrics[field] = comparison._stats(values)
            case_metrics[variant] = metrics
        result["host_metrics_ms"][case["id"]] = case_metrics
    marker.write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    result = verify(args.out)
    print(json.dumps({key:result[key] for key in ("processes","samples","cases","tables_exactly_regenerated")},sort_keys=True))
