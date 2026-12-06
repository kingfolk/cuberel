import importlib.util
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("post_f6_run", HERE / "run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def executable(self, path, content=b"binary"):
        path.write_bytes(content)
        path.chmod(0o755)
        return path

    def test_dry_run_plan_counts_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock = self.executable(root / "stock", b"frozen")
            diagnostic = self.executable(root / "diag")
            with mock.patch.object(runner, "EXPECTED_STOCK_SHA256", runner.sha256(stock)):
                args = type("Args", (), {"stock_binary": str(stock), "diagnostic_binary": str(diagnostic),
                                          "out": str(root / "new-out")})()
                _, _, _, jobs, plan = runner.prepare(args, {
                    "PATH": "/bin", "CUBEREL_RUNTIME_TRACE_FILE": "/bad",
                    "CUBEREL_NATIVE_TRACE": "1", "CUBECL_LOG_LEVEL": "warn",
                    "AWS_SECRET_ACCESS_KEY": "fake-super-secret-token"})
            self.assertEqual((plan["processes"], plan["samples"]), (3, 9))
            self.assertEqual([j["job"]["name"] for j in jobs], ["stock-off", "stock-host", "diagnostic-host"])
            self.assertTrue(all("--aggregate-completion" in j["argv"] for j in jobs))
            self.assertNotIn("CUBEREL_RUNTIME_TRACE_FILE", plan["jobs"][0]["environment"])
            self.assertEqual(plan["jobs"][2]["environment"]["injected_runtime_trace_file"], "<out>/runtime.jsonl")
            rendered = json.dumps(plan)
            self.assertNotIn("fake-super-secret-token", rendered)
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", rendered)
            self.assertEqual(plan["jobs"][0]["environment"]["allowlisted"],
                             {"PATH": "/bin", "CUBECL_LOG_LEVEL": "warn"})
            self.assertIn("CUBEREL_NATIVE_TRACE",
                          plan["jobs"][0]["environment"]["removed_instrumentation_variables"])
            for item in jobs:
                argv = item["argv"]
                self.assertIn("--input-upload", argv)
                self.assertIn("--input-validity", argv)
                self.assertIn("--aggregate-reduction", argv)
                self.assertNotIn("--profile", argv)

    def test_stock_hash_and_new_output_required(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock = self.executable(root / "stock")
            args = type("Args", (), {"stock_binary": str(stock), "diagnostic_binary": None,
                                      "out": str(root)})()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                runner.prepare(args, {})
            with mock.patch.object(runner, "EXPECTED_STOCK_SHA256", runner.sha256(stock)):
                with self.assertRaisesRegex(ValueError, "must be new"):
                    runner.prepare(args, {})

    def test_completion_budget_and_host_peak_validation(self):
        expected = runner.f6.aggregate_completion_budget(runner.CASE, "windowed")
        self.assertEqual(expected["peak_requests"], 2)
        self.assertEqual(runner.f6.F5_PEAK_HOST_BYTES["scale8m"] +
                         runner.f6.completion_workspace_bytes(runner.CASE), 186673944)
        self.assertTrue(callable(runner.validate_rows))

    def test_sanitizer_preserves_normal_env_and_strips_instrumentation(self):
        result = runner.sanitized_env({"PATH": "/bin", "CUBECL_LOG_LEVEL": "warn",
                                       "CUBEREL_TIMELINE": "1", "RAYON_NUM_THREADS": "2"})
        self.assertEqual(result, {"PATH": "/bin", "CUBECL_LOG_LEVEL": "warn", "RAYON_NUM_THREADS": "2"})

    def test_plan_requires_both_capture_and_timeline_disabled(self):
        first = "  CubeAggregateExec: stage_graph_capture_limit=0, host_timeline=false"
        final = first + ", metrics=[output_rows=1]"
        runner._check_stderr(first + "\n" + final, "stock")
        for bad in (
                first + "\n" + final.replace("host_timeline=false", "host_timeline=true"),
                first + "\n" + final.replace("stage_graph_capture_limit=0", "stage_graph_capture_limit=1"),
                first):
            with self.assertRaises(RuntimeError):
                runner._check_stderr(bad, "stock")

    def test_execution_records_hash_change_and_does_not_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock = self.executable(root / "stock", b"frozen")
            out = root / "out"

            def mutate(*args, **kwargs):
                stock.write_bytes(b"changed")
                return type("Completed", (), {"stdout": "", "stderr": "", "returncode": 0})()

            with mock.patch.object(runner, "EXPECTED_STOCK_SHA256", runner.sha256(stock)), \
                    mock.patch.object(runner.subprocess, "run", side_effect=mutate) as invoke, \
                    mock.patch.object(runner, "validate_rows"), contextlib.redirect_stdout(io.StringIO()):
                result = runner.main(["--stock-binary", str(stock), "--out", str(out), "--execute"])
            self.assertEqual(result, 1)
            invoke.assert_called_once()
            run = json.loads((out / "run.json").read_text())
            self.assertEqual(len(run["jobs"]), 1)
            self.assertTrue(run["jobs"][0]["binary_changed_during_run"])
            self.assertNotEqual(run["jobs"][0]["sha256_after"], run["jobs"][0]["sha256"])


if __name__ == "__main__":
    unittest.main()
