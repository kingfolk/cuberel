import json
import tempfile
import unittest
from pathlib import Path

import study


def row():
    return {
        "workload": "aggregate", "upload_calls": "1", "upload_bytes": "64",
        "completed_requests": "2", "readback_calls": "1",
        "rows": "64", "session_batch_size": "64", "actual_fused_requests": "1", "launches": "1",
    }


def events():
    result = []
    for name, size in (("client_clone1", 64), ("client_clone2", 64),
                       ("metal_write_copy", 64), ("client_create_queue", 0),
                       ("metal_write", 0), ("metal_write_wait", 0),
                       ("metal_write_flush", 0), ("client_sync_queue", 0),
                       ("client_sync_dispatch", 0), ("client_sync_await", 0),
                       ("metal_sync", 0), ("client_read_queue", 0), ("server_read", 0),
                       ("metal_launch", 0), ("metal_kernel_load", 0)):
        result.append({"name": name, "start_ns": 10, "end_ns": 20, "bytes": size,
                       "thread": "ThreadId(7)"})
    return result


def write_trace(path, records):
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")


def valid_record(sample=0, event_list=None):
    return {"sample": sample, "active": 0, "dropped": 0,
            "events": events() if event_list is None else event_list}


class TraceValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "trace.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_complete_records_are_accepted_and_overlaps_are_allowed(self):
        first = valid_record(0)
        second_events = events()
        # These intervals overlap in time; they remain separate diagnostic spans.
        second_events[0]["start_ns"], second_events[0]["end_ns"] = 10, 100
        second_events[1]["start_ns"], second_events[1]["end_ns"] = 50, 120
        write_trace(self.path, [first, valid_record(1, second_events)])
        rows = [row(), row()]
        parsed = study._trace_records(self.path, 1, rows)
        self.assertEqual([entry[0]["sample"] for entry in parsed], [0, 1])

    def test_missing_or_invalid_record_fails_closed(self):
        write_trace(self.path, [valid_record(0)])
        with self.assertRaisesRegex(ValueError, "exactly 2 records"):
            study._trace_records(self.path, 1, [row(), row()])
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "missing runtime trace"):
            study._trace_records(self.path, 0, [row()])
        write_trace(self.path, [{"sample": 0, "active": 1, "dropped": 0, "events": events()}])
        with self.assertRaisesRegex(ValueError, "active events"):
            study._trace_records(self.path, 0, [row()])

    def test_count_and_byte_mismatches_are_rejected(self):
        altered = events()
        altered.pop(0)
        with self.assertRaisesRegex(ValueError, "client_clone1 count/bytes"):
            study.validate_event_contract(altered, row(), 0)
        altered = events()
        altered[0]["bytes"] = 63
        with self.assertRaisesRegex(ValueError, "client_clone1 count/bytes"):
            study.validate_event_contract(altered, row(), 0)

    def test_invalid_interval_and_sample_order_are_rejected(self):
        bad_events = events()
        bad_events[0]["end_ns"] = 9
        write_trace(self.path, [valid_record(0, bad_events)])
        with self.assertRaisesRegex(ValueError, "precedes start_ns"):
            study._trace_records(self.path, 0, [row()])
        write_trace(self.path, [valid_record(1)])
        with self.assertRaisesRegex(ValueError, "sequence mismatch"):
            study._trace_records(self.path, 0, [row()])


class OrderingAndSummaryTests(unittest.TestCase):
    def test_repeat_rotation_is_stable_and_balanced(self):
        manifest = {"cases": [{
            "id": "fixture", "workload": "aggregate", "rows": 100,
            "pass_percent": 50, "null_percent": 20, "batches": 1,
            "partitions": 1, "batch_sizes": [64], "readback_modes": ["batched"],
            "shared_host_bytes": 4096, "shared_device_bytes": 4096,
        }]}
        jobs = study._job_specs(manifest, 3)
        self.assertEqual([job["variant"] for job in jobs[:5]],
                         ["cpu", "stock-off", "stock-host", "probe-disabled", "probe-enabled"])
        self.assertEqual([job["variant"] for job in jobs[5:10]],
                         ["stock-off", "stock-host", "probe-disabled", "probe-enabled", "cpu"])
        self.assertEqual([job["variant"] for job in jobs[10:15]],
                         ["stock-host", "probe-disabled", "probe-enabled", "cpu", "stock-off"])

    def test_percentiles_use_nearest_rank_and_summary_separates_first(self):
        values = [8.0, 1.0, 5.0, 3.0]
        self.assertEqual(study.percentile(values, .5), 3.0)
        self.assertEqual(study.percentile(values, .95), 8.0)
        trace = [(valid_record(0), events())]
        summary = study._event_summary(trace, "fixture", 1, "probe-enabled")
        clone = next(item for item in summary if item["event"] == "client_clone1")
        self.assertEqual((clone["count"], clone["total_ns"], clone["bytes"]), (1, 10, 64))
        self.assertIn("not additive", clone["note"])

    def test_interval_union_and_intersection_have_independent_expected_values(self):
        left = [(0, 10), (8, 15), (20, 25)]
        right = [(5, 12), (14, 22)]
        self.assertEqual(study.interval_union_duration(left), 20)
        self.assertEqual(study.interval_union_duration(right), 15)
        self.assertEqual(study.interval_intersection_duration(left, right), 10)

    def test_matched_work_excludes_cpu_runtime_counters_but_matches_result_rows(self):
        rows = []
        for variant in study.VARIANTS:
            sample = {"case_id": "fixture", "repeat": 1, "sample": "0", "variant": variant,
                      "upload_calls": "3", "upload_bytes": "64", "readback_calls": "1",
                      "readback_bytes": "16", "launches": "2", "count_reads": "1",
                      "allocation_calls": "4", "allocation_bytes": "80",
                      "completed_requests": "1", "output_rows": "10"}
            if variant == "cpu":
                sample.update(upload_calls="0", upload_bytes="0", launches="0", completed_requests="")
            rows.append(sample)
        study.verify_matched_work(rows)
        rows[0]["output_rows"] = "11"
        with self.assertRaisesRegex(ValueError, "output_rows differs"):
            study.verify_matched_work(rows)


if __name__ == "__main__":
    unittest.main()
