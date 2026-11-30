"""End-to-end synthetic evidence checks for runtime attribution analysis."""
import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import study


CASE = {
    "id": "fixture", "workload": "aggregate", "rows": 64,
    "pass_percent": 50, "null_percent": 20, "batches": 1, "partitions": 1,
    "batch_sizes": [64], "readback_modes": ["batched"],
    "shared_host_bytes": 4096, "shared_device_bytes": 4096,
}
EVENT_SIZES = {
    "client_clone1": 64, "client_clone2": 64, "client_layout": 0,
    "client_create_enqueue": 0, "client_create_queue": 0, "server_create_task": 0,
    "metal_initialize": 0, "metal_write": 0, "metal_write_flush": 0,
    "metal_write_wait": 0, "metal_write_copy": 64, "client_sync_dispatch": 0,
    "client_sync_queue": 0, "client_sync_await": 0, "metal_sync": 0,
    "client_read_dispatch": 0, "client_read_queue": 0, "server_read": 0,
    "metal_event_wait": 0, "metal_flush": 0, "metal_flush_work": 0,
    "metal_flush_signal": 0, "metal_storage_alloc": 0,
    "metal_launch": 0, "metal_kernel_load": 0,
}


def trace_record(sample):
    return {
        "sample": sample, "active": 0, "dropped": 0,
        "events": [
            {"name": name, "start_ns": index * 100, "end_ns": index * 100 + 20,
             "bytes": size, "thread": "ThreadId(1)"}
            for index, (name, size) in enumerate(EVENT_SIZES.items())
        ],
    }


def csv_record(job, sample):
    row = {
        "backend": job["backend"], "path": "sql", "workload": "aggregate",
        "rows": "64", "pass_percent": "50", "null_percent": "20",
        "batches": "1", "partitions": "1", "session_batch_size": "64",
        "phase": "first" if sample == 0 else "warm", "sample": str(sample),
        "aggregate_readback_mode": "" if job["backend"] == "datafusion" else "batched",
        "profiling_mode": "" if job["profiling_mode"] is None else job["profiling_mode"],
        "case_id": "fixture", "shared_host_limit_bytes": "4096",
        "shared_device_limit_bytes": "4096", "init_ms": "1.0" if sample == 0 else "0",
        "prepare_ms": "2.0", "execute_ms": "3.0", "total_ms": "6.0",
        "upload_calls": "1", "upload_bytes": "64", "readback_calls": "1",
        "readback_bytes": "8", "launches": "1", "count_reads": "1",
        "allocation_calls": "3", "allocation_bytes": "96", "completed_requests": "2",
        "actual_fused_requests": "1", "output_rows": "1",
    }
    for field in study.sql_acceptance.PROFILE_COLUMNS:
        row[field] = ""
    if job["profiling_mode"] == "host":
        for field in study.sql_acceptance.PROFILE_COLUMNS:
            if field != "profile_device_window_ns":
                row[field] = "0"
    return row


def write_csv(path, rows):
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_evidence(out):
    out.mkdir(parents=True)
    (out / "runs").mkdir()
    manifest_raw = json.dumps(
        {"version": 1, "description": "fixed synthetic evidence fixture", "cases": [CASE]},
        separators=(",", ":"),
    ).encode()
    (out / "workload-manifest.json").write_bytes(manifest_raw)
    binary_records = {}
    for kind in ("stock", "probe"):
        binary = out.parent / f"sql_acceptance-{kind}"
        binary.write_bytes(f"synthetic {kind} binary\n".encode())
        binary_records[kind] = {"path": str(binary.resolve()), "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
    identity_raw = json.dumps({"binaries": binary_records}, sort_keys=True).encode() + b"\n"
    (out / "build-identity.json").write_bytes(identity_raw)
    metadata = {
        "output_path": str(out.resolve()), "warm_samples": 1, "repeats": 1,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "build_identity_sha256": hashlib.sha256(identity_raw).hexdigest(),
        "binaries": binary_records,
    }
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")

    manifest = {"cases": [CASE]}
    jobs = study._job_specs(manifest, repeats=1)
    for job in jobs:
        name = study.job_name(job)
        folder = out / "runs" / name
        folder.mkdir()
        binary = Path(binary_records[job["binary_kind"]]["path"])
        command = study.sql_acceptance.build_command(binary, job, 1)
        (folder / "command.json").write_text(json.dumps(command) + "\n")
        child_env = {}
        if job["variant"] == "probe-enabled":
            child_env[study.TRACE_ENV] = str((folder / "trace.jsonl").resolve())
            (folder / "trace.jsonl").write_text(
                "\n".join(json.dumps(trace_record(sample)) for sample in (0, 1)) + "\n")
        (folder / "environment.json").write_text(json.dumps(child_env) + "\n")
        (folder / "exit_code.txt").write_text("0\n")
        (folder / "stderr.txt").write_text("")
        write_csv(folder / "stdout.csv", [csv_record(job, sample) for sample in (0, 1)])
    return jobs


class EvidenceAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.out = self.root / "evidence"
        self.jobs = make_evidence(self.out)

    def tearDown(self):
        self.temp.cleanup()

    def fail_analysis(self, regex):
        (self.out / "COMPLETE").write_text("stale\n")
        with self.assertRaisesRegex((ValueError, RuntimeError), regex):
            study.analyze(self.out)
        self.assertFalse((self.out / "COMPLETE").exists())

    def test_valid_five_variant_evidence_analyzes(self):
        result = study.analyze(self.out)
        self.assertEqual(result["processes"], 5)
        self.assertEqual(result["samples"], 10)
        self.assertTrue((self.out / "trace-summary.csv").is_file())

    def test_exact_command_mismatch_fails_and_leaves_no_complete_marker(self):
        job = self.jobs[0]
        path = self.out / "runs" / study.job_name(job) / "command.json"
        command = json.loads(path.read_text())
        command[1] = "metal"
        path.write_text(json.dumps(command))
        self.fail_analysis("command does not match")

    def test_trace_upload_byte_mismatch_fails_closed(self):
        job = next(job for job in self.jobs if job["variant"] == "probe-enabled")
        trace = self.out / "runs" / study.job_name(job) / "trace.jsonl"
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        records[0]["events"][0]["bytes"] = 63
        trace.write_text("\n".join(json.dumps(record) for record in records) + "\n")
        self.fail_analysis("client_clone1 count/bytes")

    def test_cpu_output_row_mismatch_fails_closed(self):
        job = next(job for job in self.jobs if job["variant"] == "cpu")
        path = self.out / "runs" / study.job_name(job) / "stdout.csv"
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = reader.fieldnames
        rows[1]["output_rows"] = "2"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        self.fail_analysis("output_rows differs")

    def test_relocated_archive_uses_current_trace_and_original_environment_path(self):
        enabled_job = next(job for job in self.jobs if job["variant"] == "probe-enabled")
        original_run = self.out / "runs" / study.job_name(enabled_job)
        recorded_env = json.loads((original_run / "environment.json").read_text())
        self.assertEqual(Path(recorded_env[study.TRACE_ENV]), (original_run / "trace.jsonl").resolve())
        archive = self.root / "archive-copy"
        shutil.copytree(self.out, archive)
        # The trace env remains evidence of the original run; archived analysis must read
        # the copied trace from its current folder, even after the original is unavailable.
        (original_run / "trace.jsonl").unlink()
        for record in json.loads((self.out / "environment.json").read_text())["binaries"].values():
            Path(record["path"]).unlink()
        result = study.analyze(archive, require_binaries=False)
        self.assertEqual(result["processes"], 5)
        self.assertTrue((archive / "runs" / study.job_name(enabled_job) / "trace.jsonl").is_file())
        self.assertEqual(json.loads((archive / "environment.json").read_text())["output_path"], str(self.out.resolve()))


if __name__ == "__main__":
    unittest.main()
