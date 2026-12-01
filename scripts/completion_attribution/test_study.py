"""Synthetic end-to-end validation for completion attribution archives."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import study


CASE = {"id": "fixture", "workload": "aggregate", "rows": 64, "pass_percent": 50,
        "null_percent": 20, "batches": 1, "partitions": 1, "batch_sizes": [64],
        "readback_modes": ["batched"], "shared_host_bytes": 4096, "shared_device_bytes": 4096}


def event(name, size=0, index=1):
    return {"name": name, "start_ns": index * 100, "end_ns": index * 100 + 20,
            "bytes": size, "thread": "ThreadId(1)"}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_evidence(out):
    out.mkdir(); (out / "runs").mkdir()
    manifest_raw = json.dumps({"version": 1, "description": "synthetic", "cases": [CASE]},
                              separators=(",", ":")).encode()
    (out / "workload-manifest.json").write_bytes(manifest_raw)
    binaries = {}
    for kind in ("stock", "probe"):
        binary = out.parent / f"sql_acceptance-{kind}"
        binary.write_text(f"synthetic {kind}\n")
        binaries[kind] = {"path": str(binary.resolve()), "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
    identity = {"binaries": binaries, "analysis_sha256": {
        name: study.host.sha256(path) for name, path in study.companion_files().items()}}
    identity_raw = (json.dumps(identity, sort_keys=True) + "\n").encode()
    (out / "build-identity.json").write_bytes(identity_raw)
    metadata = {"output_path": str(out.resolve()), "warm_samples": 1, "repeats": 1,
                "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
                "build_identity_sha256": hashlib.sha256(identity_raw).hexdigest(), "binaries": binaries,
                "study_sha256": study.host.sha256(Path(study.__file__)),
                "acceptance_runner_sha256": study.host.sha256(study.host.ACCEPTANCE_PATH)}
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")

    jobs = study.job_specs({"cases": [CASE]}, 1)
    for job in jobs:
        folder = out / "runs" / study.host.job_name(job); folder.mkdir()
        binary = Path(binaries[job["binary_kind"]]["path"])
        command = study.host.sql_acceptance.build_command(binary, job, 1)
        (folder / "command.json").write_text(json.dumps(command) + "\n")
        env = {}
        if job["variant"] == "probe-enabled":
            env[study.host.TRACE_ENV] = str((folder / "trace.jsonl").resolve())
        (folder / "environment.json").write_text(json.dumps(env) + "\n")
        (folder / "exit_code.txt").write_text("0\n"); (folder / "stderr.txt").write_text("")
        rows = []
        for sample in (0, 1):
            row = {"backend": job["backend"], "path": "sql", "workload": "aggregate",
                   "rows": "64", "pass_percent": "50", "null_percent": "20", "batches": "1",
                   "partitions": "1", "session_batch_size": "64",
                   "phase": "first" if sample == 0 else "warm", "sample": str(sample),
                   "aggregate_readback_mode": "" if job["backend"] == "datafusion" else "batched",
                   "profiling_mode": "" if job["profiling_mode"] is None else job["profiling_mode"],
                   "case_id": "fixture", "shared_host_limit_bytes": "4096", "shared_device_limit_bytes": "4096",
                   "init_ms": "1.0" if sample == 0 else "0", "prepare_ms": "2.0", "execute_ms": "3.0",
                   "total_ms": "6.0", "upload_calls": "1", "upload_bytes": "64", "readback_calls": "1",
                   "readback_bytes": "8", "readback_buffers": "1", "launches": "1", "count_reads": "1",
                   "allocation_calls": "3", "allocation_bytes": "96", "completed_requests": "2",
                   "actual_fused_requests": "1", "actual_unfused_requests": "0", "input_batches": "1",
                   "output_rows": "1"}
            for field in study.comparison.PROFILE_BYTES + study.comparison.PROFILE_COUNTS:
                row[field] = "0" if job["profiling_mode"] == "host" else ""
            for field in study.host.sql_acceptance.PROFILE_COLUMNS:
                if job["profiling_mode"] == "host":
                    row[field] = "" if field == "profile_device_window_ns" else "0"
                else:
                    row.setdefault(field, "")
            rows.append(row)
        write_csv(folder / "stdout.csv", rows)
        if job["variant"] == "probe-enabled":
            events = [event("client_owned_bytes", 64), event("client_layout"),
                      event("client_create_enqueue"), event("client_create_queue"),
                      event("server_create_task"), event("metal_write"), event("metal_write_wait"),
                      event("metal_write_flush"), event("metal_write_copy", 64),
                      event("client_sync_dispatch"), event("client_sync_queue"),
                      event("client_sync_await"), event("metal_sync"),
                      event("client_read_dispatch"), event("client_read_queue"), event("server_read"),
                      event("metal_launch"), event("metal_kernel_load"), event("metal_flush"),
                      event("metal_flush"), event("metal_flush_work"), event("metal_flush_signal")]
            (folder / "trace.jsonl").write_text("\n".join(json.dumps({
                "sample": sample, "active": 0, "dropped": 0,
                "events": [dict(e, start_ns=e["start_ns"] + sample * 1000,
                                end_ns=e["end_ns"] + sample * 1000) for e in events]})
                for sample in (0, 1)) + "\n")
            native = [{"sample": sample, "dropped": 0, "pending": 0, "drain_ns": 9,
                       "buffers": [{"id": 1, "ops": 1, "registered_ns": 1, "callback_ns": 2,
                                    "completed": True, "gpu_start_ns": 100, "gpu_end_ns": 200,
                                    "kernel_start_ns": 110, "kernel_end_ns": 150},
                                   {"id": 2, "ops": 0, "registered_ns": 3, "callback_ns": 4,
                                    "completed": True, "gpu_start_ns": 180, "gpu_end_ns": 220,
                                    "kernel_start_ns": None, "kernel_end_ns": None}]}
                      for sample in (0, 1)]
            (folder / "trace.native.jsonl").write_text("\n".join(map(json.dumps, native)) + "\n")
    return jobs


class CompletionStudyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name) / "evidence"
        self.jobs = make_evidence(self.out)

    def tearDown(self):
        self.temp.cleanup()

    def enabled_folder(self):
        job = next(job for job in self.jobs if job["variant"] == "probe-enabled")
        return self.out / "runs" / study.host.job_name(job)

    def fail_analysis(self, pattern):
        (self.out / "COMPLETE").write_text("stale\n")
        with self.assertRaisesRegex((ValueError, RuntimeError), pattern):
            study.analyze(self.out, require_binaries=False)
        self.assertFalse((self.out / "COMPLETE").exists())

    def test_valid_full_archive_writes_native_and_host_summaries(self):
        result = study.analyze(self.out, require_binaries=False)
        self.assertEqual((result["processes"], result["samples"], result["native_samples"]), (5, 10, 2))
        with (self.out / "native-summary.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["gpu_all_union_ns"], "120")
        self.assertTrue((self.out / "trace-summary.csv").is_file())

    def test_corrupt_native_records_fail_closed(self):
        path = self.enabled_folder() / "trace.native.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for corruption, pattern in (("pending", "dropped or pending"), ("gpu", "gpu_start_ns"),
                                    ("counts", "native buffer counts")):
            changed = json.loads(json.dumps(records))
            if corruption == "pending": changed[0]["pending"] = 1
            elif corruption == "gpu": changed[0]["buffers"][0]["gpu_start_ns"] = 0
            else: changed[0]["buffers"].pop()
            path.write_text("\n".join(map(json.dumps, changed)) + "\n")
            self.fail_analysis(pattern)

    def test_each_comparison_is_counterbalanced_and_environment_is_checked(self):
        jobs = study.job_specs({'cases':[CASE]}, 5)
        orders = [[j['variant'] for j in jobs[i:i+5]] for i in range(0,25,5)]
        for left,right in [('stock-off','stock-host'),('stock-host','probe-disabled'),('probe-disabled','probe-enabled')]:
            self.assertEqual(sum(order.index(left)<order.index(right) for order in orders),3)
        path = self.enabled_folder() / 'environment.json'
        env = json.loads(path.read_text()); env['RAYON_NUM_THREADS']='17'
        path.write_text(json.dumps(env))
        self.fail_analysis('process environment differs')

    def test_wrong_companion_hash_fails_closed(self):
        identity_path = self.out / "build-identity.json"
        identity = json.loads(identity_path.read_text())
        identity["analysis_sha256"]["native.py"] = "0" * 64
        identity_raw = (json.dumps(identity, sort_keys=True) + "\n").encode()
        identity_path.write_bytes(identity_raw)
        metadata_path = self.out / "environment.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["build_identity_sha256"] = hashlib.sha256(identity_raw).hexdigest()
        metadata_path.write_text(json.dumps(metadata))
        self.fail_analysis("companion hash mismatch: native.py")


if __name__ == "__main__":
    unittest.main()
