import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import test_query_flamechart as fixtures  # noqa: E402
import timeline_perfetto as perfetto  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
REAL = [
    ROOT / "docs/experiments/benchmarks/query-flamechart-2026-12-06/source-functions-selected-query.json",
    ROOT / "docs/experiments/benchmarks/2026-12-06-correlated-observation/selected.timeline.json",
]


def replay(trace):
    """Replay B/E per track like a trace viewer; return slices with their visual parent."""
    stacks, slices = {}, []
    events = sorted(enumerate(trace["traceEvents"]), key=lambda item: (item[1].get("ts", -1), item[0]))
    for _, event in events:
        if event["ph"] not in ("B", "E"):
            continue
        key = (event["pid"], event["tid"])
        stack = stacks.setdefault(key, [])
        if event["ph"] == "B":
            record = {"event": event, "visual_parent": stack[-1]["event"] if stack else None, "end": None}
            stack.append(record)
            slices.append(record)
        else:
            if not stack:
                raise AssertionError(f"unmatched E on {key}")
            record = stack.pop()
            if event["ts"] < record["event"]["ts"]:
                raise AssertionError("slice ends before it starts")
            record["end"] = event["ts"]
    for key, stack in stacks.items():
        if stack:
            raise AssertionError(f"unclosed B on {key}")
    return slices


def assert_faithful(test, trace):
    for record in replay(trace):
        args, parent = record["event"]["args"], record["visual_parent"]
        if parent is None:
            continue
        parent_args = parent["args"]
        if "span_id" in args:
            test.assertEqual(parent_args.get("span_id"), args["parent_id"], record["event"]["name"])
        elif "event_id" in args:
            test.assertEqual(parent_args.get("event_id"), args.get("parent_id"), record["event"]["name"])
        else:
            test.fail(f"GPU command buffers must not nest: {record['event']['name']}")


class TimelinePerfettoTests(unittest.TestCase):
    def test_application_spans_nest_only_under_recorded_parent(self):
        trace = perfetto.convert(fixtures.timeline())
        assert_faithful(self, trace)
        slices = [r for r in replay(trace) if r["event"]["cat"] == "application"]
        # Every closed span of every traced sample is exported exactly once.
        expected = sum(sum(s["end_ns"] is not None for s in sample["trace"]["spans"])
                       for sample in fixtures.timeline()["samples"] if sample["trace"])
        self.assertEqual(len(slices), expected)
        # Overlapping validity-encode siblings are not stacked on each other.
        encode = [r for r in slices if r["event"]["name"] == "profile_validity_encode_ns"]
        self.assertTrue(all(r["visual_parent"] is None for r in encode))
        root = next(r for r in slices if r["event"]["name"] == "完整查询：准备＋执行")
        self.assertEqual(root["event"]["args"]["work.rows"], 123)
        self.assertIn("说明", root["event"]["args"])

    def test_off_samples_skipped_and_selection(self):
        trace = perfetto.convert(fixtures.timeline(), sample_ids=["warm-2", "trace-off"], include_off=True)
        names = [e["args"]["name"] for e in trace["traceEvents"] if e["ph"] == "M" and e["name"] == "process_name"]
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].startswith("warm-2"))
        self.assertEqual(trace["metadata"]["untraced_samples"], ["trace-off"])
        with self.assertRaisesRegex(ValueError, "unknown sample"):
            perfetto.convert(fixtures.timeline(), sample_ids=["nope"])
        with self.assertRaisesRegex(ValueError, "no traced"):
            perfetto.convert(fixtures.timeline(), sample_ids=["trace-off"])

    def test_open_span_becomes_instant_not_stretched(self):
        value = fixtures.timeline()
        value["samples"] = [fixtures.sample("broken", warning=True)]
        trace = perfetto.convert(value)
        assert_faithful(self, trace)
        instants = [e for e in trace["traceEvents"] if e["ph"] == "i"]
        self.assertEqual([e["name"] for e in instants], ["profile_runtime_upload_ns（未结束）"])
        self.assertEqual(instants[0]["ts"], 250_000)

    def test_runtime_and_gpu_layers(self):
        trace = perfetto.convert(fixtures.runtime_fixture(), sample_ids=["warm-1"])
        assert_faithful(self, trace)
        processes = [e["args"]["name"] for e in trace["traceEvents"] if e["ph"] == "M" and e["name"] == "process_name"]
        self.assertEqual(len(processes), 2)
        self.assertIn(perfetto.GPU_CLOCK_WARNING, processes[1])
        launch = next(e for e in trace["traceEvents"] if e.get("name") == "metal_launch")
        self.assertEqual(launch["args"]["host_span"], "profile_runtime_upload_ns")
        self.assertEqual(launch["args"]["bytes"], 4096)
        gpu = next(e for e in trace["traceEvents"] if e.get("cat") == "gpu.command_buffer")
        self.assertEqual(gpu["args"]["kernels"], ["sum_kernel#42"])
        self.assertEqual(gpu["args"]["gpu_duration_ns"], 30_000)
        depth = [e["args"]["depth"] for e in trace["traceEvents"] if e["ph"] == "C"]
        self.assertEqual(depth, [1, 0])

    def test_aligned_gpu_joins_sample_process(self):
        value = fixtures.runtime_fixture()
        runtime = value["samples"][1]["runtime"]
        runtime["native_clock"] = {"origin_ns": "123", "alignment": "query_host", "uncertainty_ns": 42}
        command = runtime["commands"][0]
        command.update(gpu_start_ns=902_000_000, gpu_end_ns=925_000_000)
        trace = perfetto.convert(value, sample_ids=["warm-1"])
        assert_faithful(self, trace)
        processes = [e for e in trace["traceEvents"] if e["ph"] == "M" and e["name"] == "process_name"]
        self.assertEqual(len(processes), 1)
        gpu = next(e for e in trace["traceEvents"] if e.get("cat") == "gpu.command_buffer")
        self.assertEqual(gpu["pid"], processes[0]["pid"])
        self.assertEqual(gpu["ts"], 902_000)
        self.assertEqual(gpu["args"]["clock"], perfetto.GPU_CLOCK_ALIGNED)
        busy = [(e["ts"], e["args"]["depth"]) for e in trace["traceEvents"]
                if e["ph"] == "C" and e["name"].startswith("GPU 忙碌")]
        self.assertEqual(busy, [(902_000, 1), (925_000, 0)])
        # The viewer schema needs the uncertainty for aligned clocks and rejects unknown modes.
        del runtime["native_clock"]["uncertainty_ns"]
        with self.assertRaises(ValueError):
            perfetto.convert(copy.deepcopy(value))
        runtime["native_clock"] = {"origin_ns": "123", "alignment": "guessed"}
        with self.assertRaises(ValueError):
            perfetto.convert(value)

    def test_thread_cpu_time_args_and_validation(self):
        value = fixtures.timeline()
        value["samples"] = [value["samples"][1]]
        spans = value["samples"][0]["trace"]["spans"]
        for span in spans:
            span["cpu_ns"] = None
        spans[5]["cpu_ns"] = 50_000_000  # 20% of a 250 ms worker span
        trace = perfetto.convert(copy.deepcopy(value))
        encode = next(e for e in trace["traceEvents"]
                      if e.get("ph") == "B" and e["args"].get("span_id") == 5)
        self.assertEqual(encode["args"]["cpu_ns"], 50_000_000)
        self.assertEqual(encode["args"]["cpu_pct_of_wall"], 20.0)
        root = next(e for e in trace["traceEvents"] if e.get("ph") == "B" and e["args"].get("span_id") == 0)
        self.assertNotIn("cpu_ns", root["args"])
        bad = copy.deepcopy(value)
        bad["samples"][0]["trace"]["spans"][0]["cpu_ns"] = 1  # async span
        with self.assertRaisesRegex(ValueError, "async"):
            perfetto.convert(bad)
        bad = copy.deepcopy(value)
        bad["samples"][0]["trace"]["spans"][5]["cpu_ns"] = -1
        with self.assertRaises(ValueError):
            perfetto.convert(bad)

    def test_role_tracks_merge_serial_threads(self):
        value = fixtures.timeline()
        value["samples"] = [value["samples"][1]]
        spans = value["samples"][0]["trace"]["spans"]
        spans[6].update(start_ns=560_000_000, end_ns=600_000_000)  # serial after span 5, other thread
        for mode, expected in (("role", 1), ("threads", 2)):
            trace = perfetto.convert(copy.deepcopy(value), track_mode=mode)
            tids = {e["tid"] for e in trace["traceEvents"] if e.get("name") == "profile_validity_encode_ns"}
            self.assertEqual(len(tids), expected, mode)

    def test_rejects_invalid_timeline(self):
        value = fixtures.timeline()
        value["samples"][1]["trace"]["spans"][1]["parent_id"] = 5
        with self.assertRaises(ValueError):
            perfetto.convert(value)

    def test_cli_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            inp, out = Path(directory) / "in.json", Path(directory) / "out.json"
            inp.write_text(json.dumps(fixtures.timeline()), encoding="utf-8")
            self.assertEqual(perfetto.main([str(inp), "--out", str(out)]), 0)
            json.loads(out.read_text(encoding="utf-8"))
            before = out.read_bytes()
            self.assertEqual(perfetto.main([str(inp), "--out", str(out)]), 2)
            self.assertEqual(out.read_bytes(), before)

    def test_real_evidence(self):
        for path in REAL:
            with self.subTest(path=path.name):
                data = perfetto.timeline.load_timeline(path)
                trace = perfetto.convert(data)
                assert_faithful(self, trace)
                for mode in ("threads",):
                    assert_faithful(self, perfetto.convert(perfetto.timeline.load_timeline(path), track_mode=mode))
                closed = sum(sum(s["end_ns"] is not None for s in sample["trace"]["spans"])
                             + sum(e["end_ns"] is not None for e in (sample.get("runtime") or {}).get("events", []))
                             + sum(c["gpu_start_ns"] is not None for c in (sample.get("runtime") or {}).get("commands", []))
                             for sample in data["samples"] if sample["trace"])
                self.assertEqual(sum(e["ph"] == "B" for e in trace["traceEvents"]), closed)


if __name__ == "__main__":
    unittest.main()
