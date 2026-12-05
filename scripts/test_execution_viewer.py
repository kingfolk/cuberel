import json
import copy
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import execution_viewer as viewer


NODE = shutil.which("node") or str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node")
DOM_TEST = Path(__file__).with_name("test_execution_viewer_dom.cjs")


def snapshot():
    """Synthetic schema fixture, not measured execution evidence."""
    return {
        "format": "cuberel-execution-v1",
        "backend": "metal",
        "sql": "select sum(x) from t",
        "logical_plan": "Aggregate: groupBy=[], aggr=[sum(x)]",
        "original_plan": "ProjectionExec: sum(x)\n  AggregateExec",
        "executed_plan": "CubeAggregateExec: global aggregate\n  DataSourceExec: t",
        "result": "sum(x)\n17",
        "query_wall_ns": 418000,
        "nodes": [
            {"id": "root", "name": "ProjectionExec", "description": "select output columns",
             "children": ["root.0"], "metrics": [{"name": "output_rows", "value": 1, "unit": "rows"}]},
            {"id": "root.0", "name": "CubeAggregateExec", "description": "global aggregate fragment",
             "children": [], "metrics": [{"name": "kernel_launches", "value": 1, "unit": "launches"},
                                          {"name": "host_elapsed", "value": 81, "unit": "µs"}]},
        ],
        "fragments": [{
            "node_id": "root.0",
            "source_plan": "Aggregate: groupBy=[], aggr=[sum(x)]",
            "captures": [{"partition": 0, "dropped": 1, "requests": [{
                "input_rows": 2048, "fused": True, "fusion_reason": None, "kernel_launches": 1,
                "stages": [
                    {"id": 4, "kind": "Upload", "dependencies": []},
                    {"id": 8, "kind": "FusedAggregatePartial", "dependencies": [4]},
                    {"id": 9, "kind": "Materialize", "dependencies": [8]},
                ],
            }]}],
        }],
    }


def multiple_partition_snapshot():
    data = snapshot()
    request = data["fragments"][0]["captures"][0]["requests"][0]
    data["fragments"][0]["captures"] = [
        {"partition": 0, "dropped": 1,
         "requests": [copy.deepcopy(request), copy.deepcopy(request)]},
        {"partition": 1, "dropped": 2, "requests": [copy.deepcopy(request)]},
    ]
    return data


def omitted_only_snapshot():
    data = snapshot()
    data["fragments"][0]["captures"] = [
        {"partition": 0, "dropped": 3, "requests": []},
        {"partition": 1, "dropped": 0, "requests": []},
    ]
    data["query_wall_ns"] = 0
    return data


def maximum_depth_snapshot():
    data = snapshot()
    stages = []
    for stage_id in range(viewer.MAX_STAGES):
        if stage_id == 0:
            kind = "Upload"
        elif stage_id == viewer.MAX_STAGES - 1:
            kind = "Materialize"
        else:
            kind = "Predicate"
        stages.append({"id": stage_id, "kind": kind,
                       "dependencies": [] if stage_id == 0 else [stage_id - 1]})
    request = data["fragments"][0]["captures"][0]["requests"][0]
    request["stages"] = stages
    request["fused"] = False
    request["kernel_launches"] = viewer.MAX_STAGES - 2
    data["nodes"][1]["metrics"][0]["value"] = viewer.MAX_STAGES - 2
    return data


class ExecutionViewerTests(unittest.TestCase):
    def test_minimal_snapshot_renders_offline_dashboard(self):
        html = viewer.render_html(viewer.validate_snapshot(snapshot()))
        self.assertIn("Physical plan nodes", html)
        self.assertIn("Submission dependency graph", html)
        self.assertIn("Host aggregate timings can overlap and are not additive", html)
        self.assertIn("after submission and before checked completion", html)
        self.assertIn("CubeCL CPU device executor", html)
        self.assertIn("omitted by the capture limit", html)
        self.assertIn('id="snapshot"', html)
        self.assertNotIn("fetch(", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("<script src=", html)
        self.assertIn("stable compaction; this is not a SQL table scan", html)
        self.assertIn("do not identify individual SQL expression provenance", html)

    def test_inline_json_cannot_close_script_or_break_javascript_lines(self):
        data = snapshot()
        attack = "</script><img src=x onerror=alert(1)>\u2028\u2029"
        data["sql"] = attack
        html = viewer.render_html(viewer.validate_snapshot(data))
        payload = html.split('<script type="application/json" id="snapshot">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("</", payload.lower())
        self.assertIn("\\u2028", payload)
        self.assertIn("\\u2029", payload)
        self.assertIn("\\u003c/script", payload)

    def test_rejects_bad_references_and_stage_graphs(self):
        cases = []
        value = snapshot()
        value["nodes"][0]["children"] = ["root.404"]
        cases.append((value, "missing child"))
        value = snapshot()
        value["fragments"][0]["node_id"] = "root.404"
        cases.append((value, "missing node"))
        value = snapshot()
        value["fragments"][0]["captures"][0]["requests"][0]["stages"][0]["dependencies"] = [999]
        cases.append((value, "missing dependency"))
        value = snapshot()
        value["fragments"][0]["captures"][0]["requests"][0]["stages"][0]["dependencies"] = [4]
        cases.append((value, "cannot depend on itself"))
        value = snapshot()
        stages = value["fragments"][0]["captures"][0]["requests"][0]["stages"]
        stages[0]["dependencies"] = [8]
        cases.append((value, "dependency cycle"))
        for bad, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                viewer.validate_snapshot(bad)

    def test_rejects_non_schema_values_and_duplicate_ids(self):
        cases = []
        value = snapshot()
        value["query_wall_ns"] = True
        cases.append(value)
        value = snapshot()
        value["nodes"][1]["metrics"][0]["value"] = -1
        cases.append(value)
        value = snapshot()
        value["nodes"][1]["id"] = "root"
        cases.append(value)
        value = snapshot()
        value["fragments"][0]["captures"][0]["requests"][0]["fused"] = 1
        cases.append(value)
        value = snapshot()
        value["format"] = "other-version"
        cases.append(value)
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                viewer.validate_snapshot(bad)

    def test_cli_writes_one_file_and_reports_invalid_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "capture.json"
            output = Path(directory) / "capture.html"
            source.write_text(json.dumps(snapshot()), encoding="utf-8")
            result = subprocess.run([sys.executable, str(Path(viewer.__file__)), str(source),
                                     "--out", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.read_text(encoding="utf-8").startswith("<!doctype html>"))
            before = output.read_bytes()
            again = subprocess.run([sys.executable, str(Path(viewer.__file__)), str(source),
                                    "--out", str(output)], capture_output=True, text=True)
            self.assertEqual(again.returncode, 2)
            self.assertEqual(output.read_bytes(), before)
            source.write_text('{"format":"wrong"}', encoding="utf-8")
            result = subprocess.run([sys.executable, str(Path(viewer.__file__)), str(source),
                                     "--out", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("snapshot must be an object", result.stderr)

    def test_missing_template_does_not_leave_an_empty_output(self):
        with tempfile.TemporaryDirectory() as directory:
            copied_script = Path(directory) / "execution_viewer.py"
            copied_script.write_text(Path(viewer.__file__).read_text(encoding="utf-8"), encoding="utf-8")
            source = Path(directory) / "input.json"
            source.write_text(json.dumps(snapshot()), encoding="utf-8")
            output = Path(directory) / "output.html"
            result = subprocess.run([sys.executable, str(copied_script), str(source), "--out", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())

    def test_dom_interactions_and_maximum_accepted_graph(self):
        if not Path(NODE).exists():
            self.skipTest(f"bundled Node runtime missing: {NODE}")
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("interactive.html", "omitted.html", "long.html")]
            fixtures = [multiple_partition_snapshot(), omitted_only_snapshot(), maximum_depth_snapshot()]
            for path, data in zip(paths, fixtures):
                path.write_text(viewer.render_html(viewer.validate_snapshot(data)), encoding="utf-8")
            environment = os.environ.copy()
            environment["NODE_PATH"] = os.pathsep.join(filter(None, [environment.get("NODE_PATH"), str(Path(__file__).parents[1] / "target/viewer-dom/node_modules")]))
            dependency = subprocess.run([str(NODE), "-e", "require.resolve('jsdom')"], env=environment, capture_output=True)
            if dependency.returncode:
                self.skipTest("optional DOM checks require jsdom; set NODE_PATH to its node_modules")
            result = subprocess.run(
                [str(NODE), str(DOM_TEST), *(str(path) for path in paths)],
                capture_output=True, text=True, timeout=90, env=environment,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("DOM execution viewer checks passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
