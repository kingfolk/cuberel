from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import sql_acceptance as acceptance
import sql_candidate_comparison as comparison
import sql_f6_comparison as f6
import validate_sql_f6_comparison as validator


def case(rows=1048576, batch=262144, nulls=20, workload="aggregate", name="primary"):
    return {"id": name, "workload": workload, "rows": rows, "pass_percent": 50,
            "null_percent": nulls, "batches": 1, "partitions": 1,
            "batch_sizes": [batch], "readback_modes": ["batched"],
            "shared_host_bytes": 268435456, "shared_device_bytes": 67108864}


class SqlF6ComparisonTests(unittest.TestCase):
    def test_literal_primary_and_scale_window_formulas(self):
        primary = f6.aggregate_budget(case(), "multirow")
        self.assertEqual((primary["allocation_calls"], primary["allocation_bytes"],
                          primary["launches"], primary["readback_calls"]), (52, 8700000, 8, 12))
        window = f6.aggregate_completion_budget(case(), "windowed")
        self.assertEqual((window["readback_calls"], window["readback_bytes"],
                          window["readback_buffers"], window["peak_requests"],
                          window["peak_device_bytes"]), (2, 144, 36, 2, 4350000))
        self.assertEqual(f6.completion_workspace_bytes(case()), 58731520)
        scale = case(rows=8388608, name="scale8m")
        scale_window = f6.aggregate_completion_budget(scale, "windowed")
        self.assertEqual(scale_window["readback_calls"], 16)
        self.assertEqual(f6.completion_workspace_bytes(scale), 58731520)
        self.assertEqual(127942424 + f6.completion_workspace_bytes(scale), 186673944)

    def test_primary_literal_host_peak(self):
        self.assertEqual(67387160 + f6.completion_workspace_bytes(case()), 126118680)

    def _rows(self, fixture=None, study="completion", host=True):
        fixture = fixture or case()
        variants = ["baseline-off", "candidate-off"]
        if host:
            variants += ["baseline-host", "candidate-host"]
        result = {variant: [{}] for variant in variants}
        mode = "per-batch" if study == "bitmap" else "windowed"
        for variant in variants:
            row = result[variant][0]
            is_candidate = variant.startswith("candidate")
            row.update(input_upload_mode="batched", input_validity_mode="compact",
                       aggregate_readback_mode="batched", aggregate_reduction_mode="multirow")
            if study != "bitmap":
                row["aggregate_completion_mode"] = mode if is_candidate else "per-batch"
            budget_mode = mode if is_candidate else "per-batch"
            expected = (f6.aggregate_completion_budget(fixture, budget_mode)
                        if fixture["workload"] == "aggregate" else f6.PROJECT_BUDGET)
            row.update({k: str(v) for k, v in expected.items()
                        if k in f6.REQUIRED_METRICS or k in f6.PROFILE_COUNTS})
            if fixture["null_percent"] == 0 and fixture["workload"] == "aggregate":
                row["upload_buffers"] = str(expected["n"] * 2)
            baseline_host = f6.F5_PEAK_HOST_BYTES[fixture["id"]]
            row["peak_host_bytes"] = str(baseline_host +
                                         (f6.completion_workspace_bytes(fixture)
                                          if is_candidate and budget_mode == "windowed"
                                          and fixture["workload"] == "aggregate" else 0))
            row["shared_host_limit_bytes"] = "268435456"
            row["shared_device_limit_bytes"] = "67108864"
            row["define_calls"] = "1"
            if variant.endswith("host"):
                n = fixture["rows"] // fixture["batch_sizes"][0]
                profile = {field: "1" for field in f6.PROFILE_BYTES + f6.PROFILE_COUNTS}
                profile.update(profile_validity_expand_ns="0", profile_validity_expand_bytes="0",
                               profile_validity_encode_bytes=str(f6.aggregate_budget(fixture, "multirow")["payload"] - 8 * fixture["rows"]),
                               profile_value_encode_bytes=str(8 * fixture["rows"]),
                               profile_graph_aggregate_partial=str(n),
                               profile_graph_aggregate_merge=str(n), profile_graph_other_kernels="0")
                row.update(profile)
            else:
                for field in acceptance.PROFILE_COLUMNS:
                    row[field] = ""
        return result

    def test_modes_and_explicit_cli_contract(self):
        for study in f6.STUDIES:
            f6.validate_workloads(self._rows(study=study), case(), study, True)
        with self.assertRaisesRegex(ValueError, "study"):
            f6.validate_workloads(self._rows(), case(), "window")
        base = {"backend": "metal", "path": "sql", "case": ("aggregate", 1048576, 50, 20, 1, 1),
                "batch_size": 262144, "readback_mode": "batched", "profiling_mode": "off",
                "input_upload_mode": "batched", "input_validity_mode": "compact"}
        argv = acceptance.build_command("sql_acceptance", base, 30)
        self.assertEqual(argv[-2:], ["--input-validity", "compact"])
        base["aggregate_reduction_mode"] = "multirow"
        argv = acceptance.build_command("sql_acceptance", base, 30)
        self.assertEqual(argv[-2:], ["--aggregate-reduction", "multirow"])
        self.assertNotIn("--aggregate-completion", argv)
        argv += ["--aggregate-completion", "per-batch"]
        self.assertEqual(argv[-2:], ["--aggregate-completion", "per-batch"])

    def test_rejects_malformed_mode_counters_profile_and_workspace(self):
        corruptions = (("aggregate_completion_mode", "per-batch"),
                       ("aggregate_reduction_mode", "pairwise"), ("launches", "9"),
                       ("readback_buffers", "35"), ("profile_graph_aggregate_partial", "3"),
                       ("peak_host_bytes", "126118679"))
        for field, value in corruptions:
            rows = self._rows()
            rows["candidate-host"][0][field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                f6.validate_workloads(rows, case(), "completion", True)

    def test_define_calls_are_validated_but_may_differ(self):
        rows = self._rows(host=False)
        rows["baseline-off"][0]["define_calls"] = "7"
        rows["candidate-off"][0]["define_calls"] = "13"
        f6.validate_workloads(rows, case(), "completion", False)

    def test_missing_or_wrong_profile_and_baseline_mode_rejected(self):
        rows = self._rows(study="same-binary")
        del rows["baseline-host"][0]["aggregate_completion_mode"]
        with self.assertRaisesRegex(RuntimeError, "baseline-host.*per-batch"):
            f6.validate_workloads(rows, case(), "same-binary", True)
        rows = self._rows()
        del rows["candidate-host"][0]["profile_graph_aggregate_partial"]
        with self.assertRaises(RuntimeError):
            f6.validate_workloads(rows, case(), "completion", True)

    def test_rejects_bad_command_hash_and_exit_records(self):
        expected = {"argv": ["runner", "--aggregate-completion", "windowed"],
                    "safe_environment": {"PATH": "/bin"}}
        validator.validate_command_record(expected, expected, "fixture")
        with self.assertRaisesRegex(ValueError, "command/environment mismatch"):
            validator.validate_command_record({**expected, "argv": ["runner"]}, expected, "fixture")
        validator.validate_sha256("a" * 64, "candidate")
        for malformed in ("", "A" * 64, "a" * 63, "g" * 64):
            with self.subTest(hash=malformed), self.assertRaisesRegex(ValueError, "SHA-256"):
                validator.validate_sha256(malformed, "candidate")
        validator.validate_exit_status({"exit_code": 0}, "fixture")
        for status in ({"exit_code": 1}, {"exit_code": None}, {"exit_code": 0, "extra": True}):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "failed process"):
                validator.validate_exit_status(status, "fixture")

    def test_manifest_shape_is_exactly_five_frozen_fixtures(self):
        fixtures = [case(name="primary"), case(rows=8388608, name="scale8m"),
                    case(batch=65536, name="batch64k"), case(nulls=0, name="no-null"),
                    case(rows=65536, batch=65536, workload="project", name="project-output")]
        f6.validate_manifest_cases(fixtures)
        with self.assertRaisesRegex(ValueError, "five frozen"):
            f6.validate_manifest_cases(fixtures[:-1])
        fixtures[0]["rows"] = 100
        with self.assertRaises(ValueError):
            f6.validate_manifest_cases(fixtures)


if __name__ == "__main__":
    unittest.main()
