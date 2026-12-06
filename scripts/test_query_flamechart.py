import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, str(Path(__file__).parent))
import query_flamechart as viewer


NODE = shutil.which("node") or str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node")
DOM_TEST = Path(__file__).with_name("test_query_flamechart_dom.cjs")


def sample(sample_id="warm-1", *, phase="warm", mode="on", wall=1_000_000_000, warning=False):
    trace = None
    if mode == "on":
        trace = {
            "query_id": 17, "clock": "monotonic_host_ns", "dropped": 1 if warning else 0,
            "open_spans": 1 if warning else 0, "sealed": not warning,
            "spans": [
                {"id": 0, "parent_id": None, "name": "完整查询：准备＋执行", "start_ns": 100_000_000, "end_ns": 900_000_000, "thread": "async", "partition": None, "request_id": None, "fragment": None},
                {"id": 1, "parent_id": 0, "name": "准备", "start_ns": 120_000_000, "end_ns": 200_000_000, "thread": "async", "partition": None, "request_id": None, "fragment": "prepare"},
                {"id": 2, "parent_id": 0, "name": "执行", "start_ns": 200_000_000, "end_ns": 850_000_000, "thread": "async", "partition": None, "request_id": None, "fragment": None},
                {"id": 3, "parent_id": 2, "name": "请求（含排队）", "start_ns": 220_000_000, "end_ns": 820_000_000, "thread": "async", "partition": 2, "request_id": 3, "fragment": "execute"},
                {"id": 4, "parent_id": 3, "name": "profile_runtime_upload_ns", "start_ns": 250_000_000, "end_ns": 800_000_000, "thread": "ThreadId(42)", "partition": 2, "request_id": 3, "fragment": "execute", "source": None},
                {"id": 5, "parent_id": 2, "name": "profile_validity_encode_ns", "start_ns": 300_000_000, "end_ns": 550_000_000, "thread": "ThreadId(42)", "partition": 2, "request_id": 3, "fragment": "execute", "source": {"function": "cuberel::encode::ValidityEncoder::encode", "file": "src/encode/validity.rs", "line": 87, "operation": "Bitmap::from_iter"}},
                {"id": 6, "parent_id": 2, "name": "profile_validity_encode_ns", "start_ns": 400_000_000, "end_ns": 600_000_000, "thread": "ThreadId(43)", "partition": 2, "request_id": 3, "fragment": "execute", "source": {"function": "cuberel::expand::ValidityExpander::expand", "file": "src/expand/validity.rs", "line": 142, "operation": None}},
                {"id": 7, "parent_id": 2, "name": "zero duration", "start_ns": 700_000_000, "end_ns": 700_000_000, "thread": "ThreadId(42)", "partition": 2, "request_id": 3, "fragment": "execute", "source": {"function": "</code><img src=x>", "file": "<svg onload=alert(1)>", "line": 7, "operation": "<script>bad()</script>"}},
            ],
        }
        if warning:
            trace["containment_violations"] = 2
            trace["spans"][0]["end_ns"] = 700_000_000
            trace["spans"][4]["end_ns"] = None
    value = {"id": sample_id, "phase": phase, "mode": mode, "wall_ns": wall, "trace": trace}
    value.update({"work": {"backend": "metal", "rows": 123}, "result": "success", "repeat": 0, "source_file": "sample.json"})
    return value


def timeline():
    empty = {"query_id": 18, "clock": "monotonic_host_ns", "spans": [], "dropped": 0,
             "open_spans": 0, "sealed": True, "containment_violations": 0}
    empty_sample = {"id": "empty", "phase": "first", "mode": "on", "wall_ns": 1_000_000_000, "trace": empty}
    return {"format": viewer.FORMAT, "metadata": {"suite": "synthetic fixture", "backend": "metal", "rows": 123, "source_batch_rows": 64, "sql": "select sum(x) from t"},
            "samples": [sample("first", phase="first"), sample("warm-1", wall=900_000_000), sample("warm-2", wall=1_100_000_000), sample("trace-off", mode="off"), empty_sample]}


def runtime_fixture():
    value=timeline()
    item=value["samples"][1]
    context={"query_id":17,"request_id":3,"host_span_id":4,"partition":2}
    item["runtime"]={
        "version":1,"sample":1,"query_id":17,"clock":"query_host_ns","dropped":0,"active":0,"pending":0,
        "callback_drain_ns":700,"native_clock":{"origin_ns":"18446744073709551615","alignment":"unavailable"},
        "events":[
            {"id":0,"parent_id":None,"related_event_id":None,"name":"metal_queue_wait","kind":"queue","start_ns":820_000_000,"end_ns":900_000_000,"thread":"ThreadId(90)","end_thread":"ThreadId(91)","bytes":0,"query_id":17,"request_id":3,"host_span_id":4,"partition":2},
            {"id":1,"parent_id":None,"related_event_id":0,"name":"metal_launch","kind":"scope","start_ns":905_000_000,"end_ns":920_000_000,"thread":"ThreadId(91)","end_thread":None,"bytes":4096,"query_id":17,"request_id":3,"host_span_id":4,"partition":2,"detail":"sum_kernel#42"},
        ],
        "commands":[{"id":42,"ops":1,"cause":{"context":context,"event_id":0},
            "dispatches":[{"context":context,"event_id":1}],"registered_ns":901_000_000,"callback_ns":930_000_000,
            "completed":True,"gpu_start_ns":0,"gpu_end_ns":30_000,"cpu_schedule_duration_ns":55_000}],
    }
    return value


class QueryFlamechartTests(unittest.TestCase):
    def test_loads_and_validates_plain_text_help_catalog(self):
        catalog = viewer.load_help_catalog()
        self.assertGreaterEqual(len(catalog), 31)
        for name in ("profile_pipeline_submit_ns", "profile_completion_sync_ns", "profile_readback_api_ns"):
            self.assertEqual(set(catalog[name]), {"summary", "includes", "meaning"})
            self.assertTrue(all(isinstance(value, str) and value.strip() for value in catalog[name].values()))
        for bad in ([], {"span": {"summary": "a", "includes": "b"}},
                    {"span": {"summary": "a", "includes": "b", "meaning": " "}},
                    {"span": {"summary": "a", "includes": 2, "meaning": "c"}},
                    {"span": {"summary": "a" * (viewer.MAX_HELP_TEXT + 1), "includes": "b", "meaning": "c"}}):
            with self.subTest(bad=str(bad)[:80]), self.assertRaises(ValueError):
                viewer.validate_help_catalog(bad)

    def test_help_json_is_script_safe_and_missing_catalog_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evil = {"x</script><img src=x>": {"summary": "</script><img src=x>", "includes": "& separator \u2028 end", "meaning": "separator \u2029 end"}}
            catalog_path = root / "evil.json"
            catalog_path.write_text(json.dumps(evil, ensure_ascii=False), encoding="utf-8")
            help_catalog = viewer.load_help_catalog(catalog_path)
            html = viewer.render_html(timeline(), help_catalog)
            payload = html.split('<script type="application/json" id="span-help">', 1)[1].split("</script>", 1)[0]
            self.assertNotIn("</script", payload.lower())
            self.assertIn("\\u003c/script", payload)
            self.assertIn("\\u2028", payload)
            self.assertIn("\\u2029", payload)
            self.assertNotIn("https://", html)

            inp, out = root / "input.json", root / "must-not-exist.html"
            inp.write_text(json.dumps(timeline()), encoding="utf-8")
            missing = root / "missing.json"
            with unittest.mock.patch.object(viewer, "HELP_CATALOG", missing):
                result = viewer.main([str(inp), "--out", str(out)])
            self.assertEqual(result, 2)
            self.assertFalse(out.exists(), "catalog errors must happen before exclusive output creation")

    def test_template_tokens_in_user_text_round_trip(self):
        data = timeline()
        data["metadata"]["note"] = "__SPAN_HELP_JSON__ __TIMELINE_JSON__"
        help_catalog = {"custom": {"summary": "__TIMELINE_JSON__", "includes": "__SPAN_HELP_JSON__", "meaning": "literal tokens"}}
        html = viewer.render_html(data, help_catalog)
        for block_id, expected in (("timeline", data), ("span-help", help_catalog)):
            payload = html.split(f'<script type="application/json" id="{block_id}">', 1)[1].split("</script>", 1)[0]
            self.assertEqual(json.loads(payload), expected)

    def test_validates_schema_and_complete_containment(self):
        self.assertIs(viewer.validate_timeline(timeline())["samples"][0]["phase"], "first")
        bad = timeline()
        bad["samples"][1]["trace"]["spans"][0]["end_ns"] = 250_000_000
        with self.assertRaisesRegex(ValueError, "containment_violations does not match"):
            viewer.validate_timeline(bad)
        bad = timeline()
        bad["samples"][1]["trace"]["spans"][1]["parent_id"] = 1
        with self.assertRaisesRegex(ValueError, "earlier span"):
            viewer.validate_timeline(bad)

    def test_allows_real_parent_child_violation_and_unfinished_span(self):
        value = {"format": viewer.FORMAT, "metadata": {}, "samples": [sample("partial", warning=True)]}
        viewer.validate_timeline(value)
        html = viewer.render_html(value)
        self.assertIn("parent ended before child; cancellation/early close", html)
        self.assertIn("GPU kernel：不可用", html)
        self.assertIn("未结束", html)

    def test_rejects_bad_values_and_safe_embedding(self):
        attack = timeline()
        attack["metadata"]["note"] = "</script><img src=x>\u2028\u2029"
        html = viewer.render_html(viewer.validate_timeline(attack))
        payload = html.split('<script type="application/json" id="timeline">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("</script", payload.lower())
        self.assertIn("\\u003c/script", payload)
        self.assertIn("\\u2028", payload)
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("https://", html)
        bads = []
        bad = timeline(); bad["samples"][0]["wall_ns"] = True; bads.append(bad)
        bad = timeline(); bad["samples"][0]["trace"]["spans"][1]["id"] = 9; bads.append(bad)
        bad = timeline(); bad["samples"][0]["trace"]["clock"] = "gpu"; bads.append(bad)
        bad = timeline(); bad["samples"][0]["trace"]["spans"][1]["end_ns"] = -1; bads.append(bad)
        bad = timeline(); bad["samples"][0]["unexpected"] = "unknown"; bads.append(bad)
        bad = timeline(); bad["samples"][0]["trace"]["open_spans"] = 1; bads.append(bad)
        bad = timeline(); bad["samples"][0]["trace"]["containment_violations"] = 1; bads.append(bad)
        bad = timeline(); bad["samples"][0]["trace"]["spans"][4]["request_id"] = 2; bads.append(bad)
        for bad in bads:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                viewer.validate_timeline(bad)

    def test_validates_optional_source_schema_and_legacy_spans(self):
        value = timeline()
        spans = value["samples"][0]["trace"]["spans"]
        spans[0]["source"] = None
        viewer.validate_timeline(value)
        for source in (
            {"function": "f", "file": "x.rs", "line": 1},
            {"function": "f", "file": "x.rs", "line": 1, "operation": None, "extra": 1},
            {"function": 3, "file": "x.rs", "line": 1, "operation": None},
            {"function": "f", "file": "x.rs", "line": True, "operation": None},
            {"function": "f", "file": "x.rs", "line": 0, "operation": None},
            {"function": "f", "file": "x.rs", "line": 2**53, "operation": None},
            {"function": "x" * (viewer.MAX_TEXT + 1), "file": "x.rs", "line": 1, "operation": None},
            {"function": "f", "file": "x.rs", "line": 1, "operation": 4},
        ):
            bad = timeline()
            bad["samples"][0]["trace"]["spans"][0]["source"] = source
            with self.subTest(source=str(source)[:80]), self.assertRaises(ValueError):
                viewer.validate_timeline(bad)
        legacy = timeline()
        for span in legacy["samples"][0]["trace"]["spans"]:
            span.pop("source", None)
        viewer.validate_timeline(legacy)

    def test_runtime_schema_refs_and_legacy_null(self):
        value=runtime_fixture()
        viewer.validate_timeline(value)
        value["samples"][1]["runtime"]=None
        viewer.validate_timeline(value)
        mutations=[]
        bad=runtime_fixture();bad["samples"][1]["runtime"]["query_id"]=18;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["events"][1]["parent_id"]=0;bad["samples"][1]["runtime"]["events"][1]["thread"]="ThreadId(99)";mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["events"][1]["related_event_id"]=2;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["commands"][0]["dispatches"][0]["context"]["query_id"]=18;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["commands"][0]["dispatches"][0]["event_id"]=0;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["commands"][0]["gpu_start_ns"]=True;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["events"][0]["detail"]="x"*1025;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["commands"][0]["callback_ns"]=900_000_000;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["active"]=1;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["pending"]=1;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["commands"][0]["gpu_end_ns"]=None;mutations.append(bad)
        bad=runtime_fixture();bad["samples"][1]["runtime"]["native_clock"]=None;mutations.append(bad)
        bad=runtime_fixture();cmd=bad["samples"][1]["runtime"]["commands"][0];cmd["ops"]=2;cmd["dispatches"].append(copy.deepcopy(cmd["dispatches"][0]));mutations.append(bad)
        bad=runtime_fixture();events=bad["samples"][1]["runtime"]["events"];events[0].update({"kind":"scope","name":"parent","start_ns":900_000_000,"end_ns":910_000_000,"thread":"ThreadId(91)"});events[1].update({"parent_id":0,"start_ns":905_000_000,"end_ns":920_000_000,"thread":"ThreadId(91)"});mutations.append(bad)
        bad=runtime_fixture();events=bad["samples"][1]["runtime"]["events"];events[0].update({"kind":"scope","name":"parent","start_ns":900_000_000,"end_ns":950_000_000,"thread":"ThreadId(91)"});events[1].update({"parent_id":0,"start_ns":905_000_000,"end_ns":920_000_000,"thread":"ThreadId(91)","request_id":None,"host_span_id":None,"partition":None});mutations.append(bad)
        for bad in mutations:
            with self.subTest(runtime=bad["samples"][1]["runtime"]),self.assertRaises(ValueError):
                viewer.validate_timeline(bad)

    def test_runtime_aggregate_record_limit(self):
        value=runtime_fixture()
        base=value["samples"][1]["runtime"]
        events=[]
        for index in range(10_001):
            events.append({"id":index,"parent_id":None,"related_event_id":None,"name":"scope","kind":"scope",
                "start_ns":index,"end_ns":None,"thread":"worker","end_thread":None,"bytes":0,"query_id":17,
                "request_id":3,"host_span_id":4,"partition":2})
        base["events"]=events
        base["active"]=len(events)
        base["commands"]=[]
        for n in range(2):
            extra=copy.deepcopy(value["samples"][1])
            extra["id"]=f"extra-{n}"
            extra["runtime"]["sample"]=n+2
            value["samples"].append(extra)
        with self.assertRaisesRegex(ValueError,"total application spans, runtime events, and commands exceed"):
            viewer.validate_timeline(value)

    def test_cli_writes_offline_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            inp, out = Path(directory) / "input.json", Path(directory) / "out.html"
            inp.write_text(json.dumps(timeline()), encoding="utf-8")
            command = [sys.executable, str(Path(viewer.__file__)), str(inp), "--out", str(out)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("<!doctype html>", out.read_text(encoding="utf-8").lower())
            original = out.read_bytes()
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(original, out.read_bytes())

    def test_dom_interactions(self):
        if not Path(NODE).exists():
            self.skipTest(f"bundled Node runtime missing: {NODE}")
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("normal.html", "partial.html", "help.html", "runtime.html", "runtime-missing.html", "gpu-help.html", "default-sample.html")]
            fixtures = [timeline(), {"format": viewer.FORMAT, "metadata": {}, "samples": [sample("partial", warning=True), sample("off", mode="off")]}]
            help_fixture = timeline()
            spans = help_fixture["samples"][1]["trace"]["spans"]
            for name, start in (("profile_pipeline_submit_ns", 300_000_000), ("profile_completion_sync_ns", 350_000_000),
                                ("profile_readback_api_ns", 400_000_000), ("constructor", 450_000_000)):
                spans.append({"id": len(spans), "parent_id": 0, "name": name, "start_ns": start, "end_ns": start + 10_000_000,
                              "thread": "ThreadId(42)", "partition": None, "request_id": None, "fragment": None,
                              "source": {"function": "test::recorded_function", "file": "src/test.rs", "line": 1, "operation": None}})
            fixtures.append(help_fixture)
            fixtures.append(runtime_fixture())
            missing_gpu=runtime_fixture()
            missing_gpu["samples"][1]["runtime"]["pending"]=1
            missing_gpu["samples"][1]["runtime"]["commands"]=[{"id":42,"ops":0,"cause":missing_gpu["samples"][1]["runtime"]["commands"][0]["cause"],"dispatches":[],"registered_ns":901_000_000,"callback_ns":None,"completed":False,"gpu_start_ns":None,"gpu_end_ns":None,"cpu_schedule_duration_ns":None}]
            fixtures.append(missing_gpu)
            for path, value in zip(paths[:5], fixtures):
                path.write_text(viewer.render_html(viewer.validate_timeline(value)), encoding="utf-8")
            gpu_help={"gpu_command_buffer":{"summary":"GPU command summary","includes":"Recorded GPU timestamp interval","meaning":"Command buffer wall interval"}}
            paths[5].write_text(viewer.render_html(viewer.validate_timeline(runtime_fixture()),gpu_help),encoding="utf-8")
            default_fixture=timeline();default_fixture["metadata"]["default_sample_id"]="warm-2"
            paths[6].write_text(viewer.render_html(viewer.validate_timeline(default_fixture)),encoding="utf-8")
            environment = os.environ.copy()
            environment["NODE_PATH"] = os.pathsep.join(filter(None, [environment.get("NODE_PATH"), str(Path(__file__).parents[1] / "target/viewer-dom/node_modules")]))
            dependency = subprocess.run([str(NODE), "-e", "require.resolve('jsdom')"], env=environment, capture_output=True)
            if dependency.returncode:
                self.skipTest("optional DOM checks require jsdom")
            result = subprocess.run([str(NODE), str(DOM_TEST), *(str(p) for p in paths)], capture_output=True, text=True, timeout=90, env=environment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("DOM query flamechart checks passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
