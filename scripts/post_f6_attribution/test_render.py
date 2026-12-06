"""Focused synthetic checks for the offline renderer; no benchmark execution."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE_PATH = Path(__file__).with_name("render.py")
spec = importlib.util.spec_from_file_location("post_f6_render", MODULE_PATH)
render_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_module)


def fixture():
    events = [
        {"name": "outer", "start_ns": 100, "end_ns": 300, "bytes": 8, "thread": "worker A", "detail": None},
        {"name": "nested", "start_ns": 150, "end_ns": 200, "bytes": 4, "thread": "worker A", "detail": "<script>alert(1)</script>"},
        {"name": "other-thread", "start_ns": 160, "end_ns": 240, "bytes": 0, "thread": "worker B", "detail": "safe"},
    ]
    buffers = [
        {"id": 3, "ops": 2, "registered_ns": 90, "callback_ns": 350, "completed": True,
         "gpu_start_ns": 10_000, "gpu_end_ns": 11_000, "kernel_start_ns": 10_200, "kernel_end_ns": 10_800},
        {"id": 4, "ops": 0, "registered_ns": 400, "callback_ns": 500, "completed": True,
         "gpu_start_ns": 15_000, "gpu_end_ns": 15_100, "kernel_start_ns": None, "kernel_end_ns": None},
    ]
    return {
        "format": "post-f6-report-v1",
        "runs": [{"name": "Host", "first_ms": 8.1, "warm_ms": [7.2, 7.4], "median_warm_ms": 7.3}],
        "trace_samples": [{"sample": 1, "phase": "first", "events": events,
                           "scope_stats": [{"name": "scope", "count": 2, "sum_ns": 250, "union_ns": 200}],
                           "native": {"sample": 1, "dropped": 0, "pending": 0, "drain_ns": 20, "buffers": buffers}}],
        "scope_sources": {"scope": {"label": "scope", "path": "src/main.rs", "function": "work"}},
        "checks": {"ok": True}, "findings": ["synthetic"], "limits": ["diagnostic"],
    }


class RenderTests(unittest.TestCase):
    def test_synthetic_overlapping_events_and_separate_gpu_clock(self):
        page = render_module.render(fixture())
        self.assertIn("outer", page)
        self.assertIn("nested", page)
        self.assertIn("worker A", page)
        self.assertIn("start_ns: ${e.start_ns}", page)
        self.assertIn("e.gpu_start_ns", page)
        self.assertIn("(evStart-start)", page.replace(" ", ""))
        self.assertIn("The axis preserves gaps between buffers", page)
        self.assertIn("not a shader-busy measurement", page)
        self.assertIn("if(i===1)o.selected=true", page)

    def test_json_payload_escapes_script_terminators_and_unicode_separators(self):
        data = fixture()
        data["findings"] = ["</script>\u2028\u2029"]
        page = render_module.render(data)
        self.assertNotIn("</script>\\u2028", page)
        self.assertIn("\\u003c/script>", page)
        self.assertIn("\\u2028", page)
        self.assertIn("\\u2029", page)

    def test_cli_writes_new_file_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "report-data.json"
            out = root / "report.html"
            source.write_text(json.dumps(fixture()), encoding="utf-8")
            self.assertEqual(render_module.main([str(source), "--out", str(out)]), 0)
            self.assertTrue(out.is_file())
            with self.assertRaises(SystemExit) as raised:
                render_module.main([str(source), "--out", str(out)])
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
