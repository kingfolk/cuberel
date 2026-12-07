import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("post_f6_f7", HERE / "f7.py")
f7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f7)


def h(data):
    return hashlib.sha256(data).hexdigest()


class Completed:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


class F7Tests(unittest.TestCase):
    def setup(self, root, freeze_preset=None):
        for name, data in (("parent", b"parent"), ("cand", b"cand")):
            (root / name).write_bytes(data)
            (root / name).chmod(0o755)
        candidate = {"binary_sha256": h(b"cand")}
        if freeze_preset is not None:
            candidate["preset"] = freeze_preset
        (root / "freeze.json").write_text(json.dumps(
            {"parent": {"binary_sha256": h(b"parent")}, "candidate": candidate}))
        return ["--parent", str(root / "parent"), "--candidate", str(root / "cand"),
                "--freeze", str(root / "freeze.json"), "--out", str(root / "out")]

    def dry(self, root, *extra):
        buf = io.StringIO()
        with mock.patch.object(f7.subprocess, "run") as invoke, contextlib.redirect_stdout(buf):
            self.assertEqual(f7.main(self.setup(root) + list(extra)), 0)
        invoke.assert_not_called()
        return json.loads(buf.getvalue())

    def test_order_rotation(self):
        self.assertEqual([f7.order_for(r) for r in range(1, 6)], [
            ["cpu", "parent", "candidate"], ["parent", "cpu", "candidate"],
            ["candidate", "cpu", "parent"], ["candidate", "parent", "cpu"],
            ["parent", "candidate", "cpu"]])

    def test_dry_run_plan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = self.dry(root)
            self.assertFalse((root / "out").exists())
            self.assertEqual((plan["processes"], plan["samples"]), (75, 2325))
            jobs = plan["jobs"]
            self.assertEqual([j["fixture"] for j in jobs[::15]],
                             ["primary", "scale8m", "batch64k", "no-null", "project-output"])
            for i in range(5):
                self.assertEqual([j["variant"] for j in jobs[i * 3:i * 3 + 3]], f7.order_for(i + 1))
            for j in jobs:
                argv = j["argv"]
                self.assertIn("30", argv)
                if j["variant"] == "cpu":
                    self.assertEqual(argv[1], "datafusion")
                    self.assertNotIn("--profiling", argv)
                    self.assertNotIn("--aggregate-completion", argv)
                    self.assertEqual(j["sha256"], h(b"parent"))
                else:
                    self.assertEqual(argv[1], "metal")
                    self.assertEqual(argv[-2:], ["--aggregate-completion", "windowed"])
                    for flag, val in (("--profiling", "off"), ("--input-upload", "batched"),
                                      ("--input-validity", "compact"), ("--aggregate-reduction", "multirow")):
                        self.assertEqual(argv[argv.index(flag) + 1], val)
                    self.assertIn("batched", argv)
                    self.assertEqual(j["sha256"], h(b"parent" if j["variant"] == "parent" else b"cand"))
                self.assertIn("--shared-host-bytes", argv)
            proj = [j for j in jobs if j["fixture"] == "project-output"]
            self.assertEqual(len(proj), 15)
            self.assertEqual(proj[0]["argv"][2:5], ["sql", "project", "65536"])
            self.assertEqual(proj[0]["argv"][10], "65536")
            primary = jobs[0]["argv"]
            self.assertEqual(primary[2:4], ["sql", "aggregate"])
            self.assertEqual(primary[10], "262144")
            b64 = [j for j in jobs if j["fixture"] == "batch64k"][0]["argv"]
            self.assertEqual(b64[10], "65536")

    def test_existing_out_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            argv = self.setup(root)
            (root / "out").mkdir()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                f7.main(argv)

    def test_freeze_mismatch_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            argv = self.setup(root)
            (root / "cand").write_bytes(b"other")
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                f7.main(argv)

    def fake_rows(self, job, warm, launches="5"):
        rows = []
        for i in range(warm + 1):
            row = {"total_ms": str(10 + i), "launches": launches, "readback_calls": "1",
                   "readback_bytes": "8", "allocation_calls": "2", "allocation_bytes": "9",
                   "upload_bytes": "7", "peak_host_bytes": "100", "peak_device_bytes": "50",
                   "output_rows": "1"}
            rows.append(row)
        return rows

    def csv_of(self, rows):
        keys = list(rows[0])
        return "\n".join([",".join(keys)] + [",".join(r[k] for k in keys) for r in rows]) + "\n"

    def run_exec(self, root, hasher=None, launches_for=None, warm=2, repeats=1, preset=None):
        argv = self.setup(root, preset) + ["--execute", "--warm", str(warm), "--repeats", str(repeats)]
        if preset is not None:
            argv += ["--candidate-preset", preset]
        calls = []

        def fake_run(command, **kw):
            calls.append(command)
            variant = "cpu" if command[1] == "datafusion" else (
                "cand" if command[0].endswith("cand") else "parent")
            launches = launches_for(variant, len(calls)) if launches_for else "5"
            return Completed(self.csv_of(self.fake_rows(None, warm, launches)), "stderr")

        patches = [mock.patch.object(f7.subprocess, "run", side_effect=fake_run),
                   mock.patch.object(f7, "validate_rows", lambda rows, job, w: None),
                   mock.patch.object(f7.run, "_check_stderr", lambda *a: None),
                   mock.patch.object(f7.os, "getloadavg", lambda: (0.1, 0, 0)),
                   mock.patch.object(f7.time, "sleep", lambda s: None)]
        if hasher:
            patches.append(mock.patch.object(f7, "sha256", hasher))
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for p in patches:
                stack.enter_context(p)
            code = f7.main(argv)
        return code, calls, json.loads((root / "out" / "run.json").read_text())

    def test_full_mock_execution_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            code, calls, data = self.run_exec(root)
            self.assertEqual(code, 0)
            self.assertEqual(len(calls), 15)
            self.assertTrue(data["complete"])
            out = root / "out"
            for name in ("run.json", "samples.csv", "process-summary.csv", "analysis.json",
                         "primary-r1-cpu.stdout.csv", "primary-r1-cpu.stderr.txt",
                         "primary-r1-cpu.command.json"):
                self.assertTrue((out / name).exists(), name)
            self.assertEqual(len((out / "samples.csv").read_text().splitlines()), 1 + 15 * 3)
            self.assertIn("load_wait_seconds", data["jobs"][0])

    def test_hash_change_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seen = {"n": 0}
            real = f7.sha256

            def hasher(path):
                if str(path).endswith("cand"):
                    seen["n"] += 1
                    if seen["n"] >= 4:  # plan check + a few job checks, then change
                        return "deadbeef"
                return real(path)

            code, calls, data = self.run_exec(root, hasher=hasher)
            self.assertEqual(code, 1)
            self.assertLess(len(calls), 15)
            self.assertFalse(data["complete"])
            self.assertTrue(any(j.get("binary_changed_before_run") or j.get("binary_changed_during_run")
                                for j in data["jobs"]))
            self.assertEqual(len(calls), len({tuple(c) for c in calls}))

    def test_counter_mismatch_stops(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            code, calls, data = self.run_exec(
                root, launches_for=lambda variant, n: "6" if variant == "cand" else "5")
            self.assertEqual(code, 1)
            self.assertLessEqual(len(calls), 3)
            self.assertIn("launches", data["failure"])
            self.assertFalse(data["complete"])

    def test_candidate_preset_replaces_mode_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            buf = io.StringIO()
            argv = self.setup(root, "throughput") + ["--candidate-preset", "throughput"]
            with mock.patch.object(f7.subprocess, "run") as invoke, contextlib.redirect_stdout(buf):
                self.assertEqual(f7.main(argv), 0)
            invoke.assert_not_called()
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["candidate_preset"], "throughput")
            self.assertFalse(plan["counter_parity"])
            mode_flags = ("--input-upload", "--input-validity", "--aggregate-reduction",
                          "--aggregate-completion")
            for job in plan["jobs"]:
                argv = job["argv"]
                if job["variant"] == "candidate":
                    self.assertEqual(argv[-2:], ["--preset", "throughput"])
                    self.assertFalse(any(flag in argv for flag in mode_flags), argv)
                    self.assertNotIn("batched", argv)
                elif job["variant"] == "parent":
                    self.assertNotIn("--preset", argv)
                    self.assertIn("--aggregate-completion", argv)

    def test_candidate_preset_must_match_freeze(self):
        for freeze_preset, flag in (("throughput", []), (None, ["--candidate-preset", "throughput"])):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                argv = self.setup(root, freeze_preset) + flag
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()), \
                        contextlib.redirect_stdout(io.StringIO()):
                    f7.main(argv)

    def test_candidate_preset_skips_counter_parity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            code, calls, data = self.run_exec(
                root, launches_for=lambda variant, n: "6" if variant == "cand" else "5",
                preset="throughput")
            self.assertEqual(code, 0)
            self.assertEqual(len(calls), 15)
            self.assertTrue(data["complete"])
            self.assertFalse(data["counter_parity"])

    def test_nonzero_exit_stops(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            argv = self.setup(root) + ["--execute", "--warm", "2", "--repeats", "1"]
            with mock.patch.object(f7.subprocess, "run", return_value=Completed("", "boom", 3)) as r, \
                    mock.patch.object(f7.os, "getloadavg", lambda: (0.1, 0, 0)), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(f7.main(argv), 1)
            self.assertEqual(r.call_count, 1)
            self.assertTrue((root / "out" / "run.json").exists())

    def test_load_wait_timeout_still_runs(self):
        sleeps = []
        with mock.patch.object(f7.os, "getloadavg", lambda: (9.0, 0, 0)), \
                mock.patch.object(f7.time, "sleep", sleeps.append):
            info = f7.wait_for_load(5.0)
        self.assertTrue(info["load_wait_timeout"])
        self.assertEqual(info["load_wait_seconds"], 300)
        self.assertEqual(len(sleeps), 60)
        self.assertEqual(sleeps[0], 5)

    def test_load_wait_clears(self):
        values = iter([9.0, 7.0, 1.0])
        with mock.patch.object(f7.os, "getloadavg", lambda: (next(values), 0, 0)), \
                mock.patch.object(f7.time, "sleep", lambda s: None):
            info = f7.wait_for_load(5.0)
        self.assertFalse(info["load_wait_timeout"])
        self.assertEqual(info["load_wait_seconds"], 10)
        self.assertEqual(info["load_before"], 9.0)

    def test_load_timeout_recorded_in_job(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            argv = self.setup(root) + ["--execute", "--warm", "2", "--repeats", "1"]
            with mock.patch.object(f7.subprocess, "run", return_value=Completed("", "", 3)) as r, \
                    mock.patch.object(f7.os, "getloadavg", lambda: (9.0, 0, 0)), \
                    mock.patch.object(f7.time, "sleep", lambda s: None), \
                    contextlib.redirect_stdout(io.StringIO()):
                f7.main(argv)
            self.assertEqual(r.call_count, 1)
            job = json.loads((root / "out" / "run.json").read_text())["jobs"][0]
            self.assertTrue(job["load_wait_timeout"])
            self.assertEqual(job["load_wait_seconds"], 300)

    def results(self, spec, repeats=3):
        """spec: {(fixture, variant): [p50 per repeat]}; warm samples constant = p50."""
        res = {}
        for fixture in f7.FIXTURE_ORDER:
            for variant in f7.LABELS:
                for r in range(1, repeats + 1):
                    p50 = spec.get((fixture, variant), spec.get(("*", variant)))[r - 1]
                    res[(fixture, r, variant)] = [{"total_ms": str(p50 * 2)}] + [{"total_ms": str(p50)}] * 4
        return res

    def test_analysis_pass(self):
        res = self.results({("*", "cpu"): [100, 102, 101], ("*", "parent"): [95, 96, 97],
                            ("*", "candidate"): [80, 82, 85]})
        a = f7.analyze(res, 3)
        self.assertTrue(a["gate_passed"])
        self.assertTrue(a["gate"]["primary"]["every_repeat_candidate_le_0_90_cpu"])
        self.assertTrue(a["gate"]["scale8m"]["max_candidate_p50_lt_min_cpu_p50"])
        s = a["fixtures"]["primary"]
        self.assertEqual(s["variants"]["cpu"]["median_of_p50_ms"], 101)
        self.assertEqual((s["variants"]["cpu"]["min_p50_ms"], s["variants"]["cpu"]["max_p50_ms"]), (100, 102))
        self.assertEqual(s["variants"]["candidate"]["median_first_ms"], 164)
        self.assertAlmostEqual(s["paired"]["candidate_over_cpu"]["per_repeat"]["1"], 0.8)
        self.assertAlmostEqual(s["paired"]["candidate_over_cpu"]["max"], 85 / 101)
        self.assertAlmostEqual(s["paired"]["candidate_over_parent"]["median"], 82 / 96)
        self.assertIn("gate_passed: True", f7.format_table(a))

    def test_analysis_fail_ratio(self):
        res = self.results({("*", "cpu"): [100, 100, 100], ("*", "parent"): [95] * 3,
                            ("*", "candidate"): [80, 91, 80]})
        a = f7.analyze(res, 3)
        self.assertFalse(a["gate"]["primary"]["every_repeat_candidate_le_0_90_cpu"])
        self.assertTrue(a["gate"]["primary"]["max_candidate_p50_lt_min_cpu_p50"])
        self.assertFalse(a["gate_passed"])

    def test_analysis_fail_disjoint_range(self):
        # every ratio <= 0.90 but candidate max (90) is not below cpu min (92 * ...): cpu varies widely.
        res = self.results({("*", "cpu"): [90, 120, 150], ("*", "parent"): [95] * 3,
                            ("*", "candidate"): [80, 100, 120]})
        a = f7.analyze(res, 3)
        self.assertTrue(a["gate"]["primary"]["every_repeat_candidate_le_0_90_cpu"])
        self.assertFalse(a["gate"]["primary"]["max_candidate_p50_lt_min_cpu_p50"])
        self.assertFalse(a["gate_passed"])

    def test_controls_do_not_affect_gate(self):
        spec = {("*", "cpu"): [100] * 3, ("*", "parent"): [95] * 3, ("*", "candidate"): [80] * 3,
                ("batch64k", "candidate"): [500] * 3, ("project-output", "candidate"): [500] * 3}
        self.assertTrue(f7.analyze(self.results(spec), 3)["gate_passed"])

    def test_incomplete_gate_fails(self):
        res = self.results({("*", "cpu"): [100] * 3, ("*", "parent"): [95] * 3, ("*", "candidate"): [80] * 3})
        del res[("primary", 3, "candidate")]
        self.assertFalse(f7.analyze(res, 3)["gate_passed"])


if __name__ == "__main__":
    unittest.main()
