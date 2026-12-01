"""Offline contract tests for native completion trace parsing."""
import json
import tempfile
import unittest
from pathlib import Path

from native import parse_native


def buf(ident, ops=1, gs=100, ge=200, ks=10, ke=20, reg=1000, cb=2000):
    return {"id": ident, "ops": ops, "registered_ns": reg, "callback_ns": cb,
            "completed": True, "gpu_start_ns": gs, "gpu_end_ns": ge,
            "kernel_start_ns": ks, "kernel_end_ns": ke}


def obj(sample=0, buffers=None, **updates):
    value = {"sample": sample, "dropped": 0, "pending": 0, "drain_ns": 7,
             "buffers": buffers if buffers is not None else [buf(1)]}
    value.update(updates)
    return value


def host(events):
    return ({"sample": 0}, events)


def flush_events(work, signal):
    return ([{"name": "metal_flush", "start_ns": 1, "end_ns": 9} for _ in range(work + signal)] +
            [{"name": "metal_flush_work", "start_ns": 2, "end_ns": 8} for _ in range(work)] +
            [{"name": "metal_flush_signal", "start_ns": 2, "end_ns": 8} for _ in range(signal)])


class NativeParserTests(unittest.TestCase):
    def parse(self, record, events=None, row=None):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "native.jsonl"
            path.write_text(json.dumps(record, allow_nan=True) + "\n")
            return parse_native(path, 0, [row or {"launches": "1"}], [host(events if events is not None else flush_events(1, 0))])

    def test_exact_overlapping_interval_unions(self):
        result = self.parse(obj(buffers=[buf(1, 2, 100, 300, 1, 10), buf(2, 0, 200, 400, 20, 40)]),
                            flush_events(1, 1), {"launches": "2"})[0]
        self.assertEqual((result["gpu_work_union_ns"], result["gpu_signal_union_ns"], result["gpu_all_union_ns"]), (200, 200, 300))
        self.assertEqual((result["gpu_work_span_ns"], result["gpu_all_span_ns"]), (200, 300))
        self.assertEqual(result["cpu_schedule_union_ns"], 29)
        self.assertEqual(result["dispatches"], 2)

    def test_unrelated_host_clock_and_callback_order_are_accepted(self):
        result = self.parse(obj(buffers=[buf(2, 0, 1_000_000, 1_000_010, None, None, 9000, 9001),
                                         buf(1, 1, 2_000_000, 2_000_020, 100, 110, 100, 101)]),
                            flush_events(1, 1))[0]
        self.assertEqual(result["gpu_all_union_ns"], 30)
        self.assertEqual(result["cpu_schedule_union_ns"], None)
        self.assertEqual(result["cpu_schedule_unavailable_buffers"], 1)

    def test_missing_or_zero_gpu_timestamps_rejected(self):
        for key, value in (("gpu_start_ns", None), ("gpu_end_ns", 0)):
            record = obj()
            record["buffers"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.parse(record)

    def test_one_missing_cpu_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            self.parse(obj(buffers=[buf(1, ks=None, ke=20)]))

    def test_boolean_integer_and_nonfinite_rejected(self):
        record = obj()
        record["buffers"][0]["ops"] = True
        with self.assertRaises(ValueError):
            self.parse(record)
        with self.assertRaises(ValueError):
            self.parse(obj(drain_ns=float("nan")))

    def test_operation_and_host_count_mismatches_rejected(self):
        with self.assertRaises(ValueError):
            self.parse(obj(), row={"launches": "2"})
        with self.assertRaises(ValueError):
            self.parse(obj(), flush_events(0, 1))

    def test_dropped_pending_duplicate_id_and_extra_fields_rejected(self):
        for update in ({"dropped": 1}, {"pending": 1}, {"extra": 4}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.parse(obj(**update))
        with self.assertRaises(ValueError):
            self.parse(obj(buffers=[buf(1), buf(1, 0)]), flush_events(1, 1))

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "native.jsonl"
            path.write_text('{"sample":0,"sample":0,"dropped":0,"pending":0,"drain_ns":0,"buffers":[]}\n')
            with self.assertRaises(ValueError):
                parse_native(path, 0, [{"launches": "0"}], [host([])])


if __name__ == "__main__":
    unittest.main()
