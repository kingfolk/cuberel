import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("post_f6_screen", HERE / "screen.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def make_rows(totals):
    return [{"total_ms": str(t), "launches": "5", "readback_calls": "2",
             "allocation_calls": "7", "peak_host_bytes": "100"} for t in totals]


class ScreenTests(unittest.TestCase):
    def executable(self, path, content=b"binary"):
        path.write_bytes(content)
        path.chmod(0o755)
        return path

    def argv(self, root, *extra):
        return ["--parent", str(root / "parent"), "--candidate", str(root / "cand"),
                "--out", str(root / "out"), *extra]

    def setup_bins(self, root):
        self.executable(root / "parent", b"parent")
        self.executable(root / "cand", b"cand")

    def test_dry_run_plan_rotation_and_warm(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.setup_bins(root)
            buf = io.StringIO()
            with mock.patch.object(screen.subprocess, "run") as invoke, contextlib.redirect_stdout(buf):
                self.assertEqual(screen.main(self.argv(root)), 0)
            invoke.assert_not_called()
            self.assertFalse((root / "out").exists())
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["mode"], "dry-run")
            self.assertEqual(plan["processes"], 6)
            self.assertEqual(plan["samples"], 66)
            self.assertEqual([j["variant"] for j in plan["jobs"]],
                             ["parent", "candidate", "candidate", "parent", "parent", "candidate"])
            for j in plan["jobs"]:
                self.assertIn("10", j["argv"])
                self.assertEqual(j["argv"][-2:], ["--aggregate-completion", "windowed"])
                self.assertNotIn("--profile", j["argv"])

    def test_warm_override_in_argv(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.setup_bins(root)
            out, jobs, plan = screen.prepare(
                type("A", (), {"parent": str(root / "parent"), "candidate": str(root / "cand"),
                               "out": str(root / "out"), "processes": 2, "warm": 4})(), {})
            self.assertEqual(len(jobs), 4)
            self.assertEqual(jobs[0]["argv"][9], "4")  # warm count follows the six case fields

    def test_refuses_existing_out_and_non_executable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.setup_bins(root)
            (root / "out").mkdir()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                screen.main(self.argv(root))
            (root / "out").rmdir()
            (root / "cand").chmod(0o644)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                screen.main(self.argv(root))

    def test_hash_change_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.setup_bins(root)

            def mutate(*args, **kwargs):
                (root / "parent").write_bytes(b"changed")
                return type("C", (), {"stdout": "", "stderr": "", "returncode": 0})()

            with mock.patch.object(screen.subprocess, "run", side_effect=mutate) as invoke, \
                    mock.patch.object(screen, "validate_rows"), contextlib.redirect_stdout(io.StringIO()):
                result = screen.main(self.argv(root, "--execute"))
            self.assertEqual(result, 1)
            invoke.assert_called_once()
            data = json.loads((root / "out" / "run.json").read_text())
            self.assertEqual(len(data["jobs"]), 1)
            self.assertTrue(data["jobs"][0]["binary_changed_during_run"])
            self.assertFalse(data["complete"])

    def test_nonzero_exit_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.setup_bins(root)
            fail = type("C", (), {"stdout": "", "stderr": "boom", "returncode": 3})()
            with mock.patch.object(screen.subprocess, "run", return_value=fail) as invoke, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(screen.main(self.argv(root, "--execute")), 1)
            invoke.assert_called_once()

    def test_summary_math(self):
        results = {
            ("parent", 0): make_rows([50] + list(range(10, 20))),      # warm p50 = 14, p95 = 19
            ("candidate", 0): make_rows([40] + [7 * i for i in range(2, 12)]),
            ("parent", 1): make_rows([60] + [20] * 10),
            ("candidate", 1): make_rows([55] + [10] * 10),
            ("parent", 2): make_rows([60] + [10] * 10),
            ("candidate", 2): make_rows([55] + [12] * 10),
        }
        s = screen.summarize(results)
        p0 = s["variants"]["parent"]["per_process"]["0"]
        self.assertEqual((p0["first_ms"], p0["warm_p50_ms"], p0["warm_p95_ms"]), (50.0, 14.0, 19.0))
        self.assertEqual(s["variants"]["candidate"]["per_process"]["0"]["warm_p50_ms"], 42.0)
        self.assertEqual(s["variants"]["parent"]["median_of_p50_ms"], 14.0)
        paired = s["paired_p50_change"]
        self.assertAlmostEqual(paired["0"], 42 / 14 - 1)
        self.assertAlmostEqual(paired["1"], -0.5)
        self.assertAlmostEqual(paired["2"], 0.2)
        self.assertAlmostEqual(s["median_paired_p50_change"], 0.2)
        self.assertEqual(s["variants"]["parent"]["counter_values"]["launches"], ["5"])
        self.assertIn("median paired", screen.format_table(s))


class CaseSelectionTest(unittest.TestCase):
    def tearDown(self):
        screen.select_case("scale8m")

    def test_selects_aggregate_fixture_into_job_argv(self):
        case = screen.select_case("batch64k")
        self.assertEqual((case["rows"], case["batch_sizes"]), (1048576, [65536]))
        job = screen.job_spec("x", "/bin/echo")
        self.assertEqual(job["case"][1], 1048576)
        self.assertEqual(job["batch_size"], 65536)

    def test_selects_projection_fixture_with_project_workload(self):
        screen.select_case("project-output")
        self.assertEqual(screen.job_spec("x", "/bin/echo")["case"][:2], ("project", 65536))
        self.assertEqual(screen.job_spec("x", "/bin/echo", "cpu")["case"][:2], ("project", 65536))
        screen.select_case("scale8m")

    def test_candidate_window_requests_only_change_candidate_argv(self):
        import tempfile, types
        screen.select_case("batch64k")
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "bin"
            binary.write_text("#!/bin/sh\n")
            binary.chmod(0o755)
            args = types.SimpleNamespace(parent=str(binary), candidate=str(binary),
                                         out=str(Path(tmp) / "out"), processes=1, warm=1,
                                         parent_backend="metal", candidate_window_requests=8)
            _, jobs, _ = screen.prepare(args, {})
        argv = {j["variant"]: j["argv"] for j in jobs}
        self.assertEqual(argv["candidate"][-2:], ["--aggregate-window-requests", "8"])
        self.assertNotIn("--aggregate-window-requests", argv["parent"])
        screen.select_case("scale8m")

    def test_parent_window_requests_change_only_a_metal_parent(self):
        import tempfile, types
        screen.select_case("batch64k")
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "bin"
            binary.write_text("#!/bin/sh\n")
            binary.chmod(0o755)
            args = types.SimpleNamespace(parent=str(binary), candidate=str(binary),
                                         out=str(Path(tmp) / "out"), processes=1, warm=1,
                                         parent_backend="metal", candidate_window_requests=16,
                                         parent_window_requests=16)
            _, jobs, _ = screen.prepare(args, {})
            argv = {j["variant"]: j["argv"] for j in jobs}
            self.assertEqual(argv["parent"][-2:], ["--aggregate-window-requests", "16"])
            self.assertEqual(argv["candidate"][-2:], ["--aggregate-window-requests", "16"])
            args.parent_backend = "cpu"
            with self.assertRaises(ValueError):
                screen.prepare(args, {})
        screen.select_case("scale8m")

    def test_candidate_preset_replaces_mode_flags(self):
        import tempfile, types
        screen.select_case("project-output")
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "bin"
            binary.write_text("#!/bin/sh\n")
            binary.chmod(0o755)
            args = types.SimpleNamespace(parent=str(binary), candidate=str(binary),
                                         out=str(Path(tmp) / "out"), processes=1, warm=1,
                                         parent_backend="cpu", candidate_preset="throughput")
            _, jobs, _ = screen.prepare(args, {})
            argv = {j["variant"]: j["argv"] for j in jobs}
            self.assertEqual(argv["candidate"][-2:], ["--preset", "throughput"])
            self.assertEqual(argv["candidate"][1:4], ["metal", "sql", "project"])
            for flag in ("--input-upload", "--input-validity", "--aggregate-reduction",
                         "--aggregate-completion", "--aggregate-window-requests", "batched"):
                self.assertNotIn(flag, argv["candidate"])
            self.assertEqual(argv["parent"][1], "datafusion")
            self.assertNotIn("--preset", argv["parent"])
            args.candidate_window_requests = 16
            with self.assertRaises(ValueError):
                screen.prepare(args, {})
        screen.select_case("scale8m")

    def test_rejects_unknown_fixture(self):
        with self.assertRaises(ValueError):
            screen.select_case("missing")


if __name__ == "__main__":
    unittest.main()


class CpuParentTest(unittest.TestCase):
    def test_cpu_parent_argv_is_matched_datafusion_plan(self):
        job = screen.job_spec("p0-parent", "/bin/echo", "cpu")
        argv = screen.build_argv(job, "/bin/echo", 10)
        self.assertEqual(argv[1:3], ["datafusion", "sql"])
        self.assertNotIn("--aggregate-completion", argv)
        self.assertNotIn("--profiling", argv)
        self.assertIn("--shared-host-bytes", argv)

    def test_cpu_gate_requires_every_pair_and_disjoint_ranges(self):
        def summary(parent, candidate):
            proc = lambda values: {str(i): {"warm_p50_ms": v} for i, v in enumerate(values)}
            return {"variants": {"parent": {"per_process": proc(parent)},
                                 "candidate": {"per_process": proc(candidate)}}}
        passing = screen.cpu_gate(summary([10.0, 10.2, 10.1], [8.9, 9.0, 8.8]))
        self.assertTrue(passing["every_pair_at_most_0_90"])
        self.assertTrue(passing["disjoint_faster_ranges"])
        failing = screen.cpu_gate(summary([10.0, 10.2, 10.1], [8.9, 9.5, 8.8]))
        self.assertFalse(failing["every_pair_at_most_0_90"])
        self.assertTrue(failing["disjoint_faster_ranges"])
