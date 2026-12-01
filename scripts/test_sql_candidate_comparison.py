import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import sql_acceptance as acceptance
import sql_candidate_comparison as comparison
import test_sql_acceptance as acceptance_tests


class CandidateComparisonTests(unittest.TestCase):
    def test_variant_order_rotates_per_repeat(self):
        expected = ["cpu", "baseline-off", "candidate-off"]
        first = comparison.order_for(1, False)
        second = comparison.order_for(2, False)
        self.assertEqual(first, expected)
        self.assertEqual(second, ["baseline-off", "cpu", "candidate-off"])
        self.assertEqual(comparison.order_for(3, True),
                         ["candidate-off", "baseline-host", "candidate-host", "cpu", "baseline-off"])

    def test_five_repeats_counterbalance_baseline_and_candidate_order(self):
        orders = [comparison.order_for(repeat, True) for repeat in range(1, 6)]
        for suffix in ("off", "host"):
            baseline_first = sum(order.index("baseline-" + suffix) < order.index("candidate-" + suffix)
                                 for order in orders)
            self.assertEqual(baseline_first, 3)

    def test_workload_mismatch_is_rejected(self):
        rows = {"cpu": acceptance_tests.OutputValidationTests()._rows(backend="datafusion", mode=None),
                "baseline-off": acceptance_tests.OutputValidationTests()._rows(),
                "candidate-off": acceptance_tests.OutputValidationTests()._rows()}
        for variant_rows in rows.values():
            for row in variant_rows:
                for field in comparison.METAL_COUNTS:
                    row[field] = "7"
        rows["candidate-off"][1]["upload_bytes"] = "1"
        with self.assertRaisesRegex(RuntimeError, "upload_bytes differs"):
            comparison.validate_workloads(rows, "fixture", 1, False)

    def test_paired_percentages_are_quantiled_per_repeat(self):
        rows = []
        for repeat, baseline, candidate in ((1, 1, 2), (2, 100, 101)):
            rows += [
                {"case_id": "x", "repeat": repeat, "variant": "baseline-off",
                 "metrics": {"first_ms": baseline, "p50_ms": baseline, "p95_ms": baseline}},
                {"case_id": "x", "repeat": repeat, "variant": "candidate-off",
                 "metrics": {"first_ms": candidate, "p50_ms": candidate, "p95_ms": candidate}},
            ]
        result = comparison.summarize(rows, ["x"], 2)["cases"]["x"]
        paired = result["paired_percent"]["candidate-off_vs_baseline-off"]["p50_ms"]
        self.assertAlmostEqual(paired["process_values"][0], 100.0)
        self.assertAlmostEqual(paired["process_values"][1], 1.0)
        self.assertAlmostEqual(paired["median"], 50.5)
        self.assertNotAlmostEqual(paired["median"], 1.98, places=1)

    def test_missing_count_is_not_treated_as_equal(self):
        rows = {variant: [{field: "0" for field in comparison.METAL_COUNTS}]
                for variant in ("cpu", "baseline-off", "candidate-off")}
        del rows["baseline-off"][0]["readback_buffers"]
        del rows["candidate-off"][0]["readback_buffers"]
        with self.assertRaisesRegex(RuntimeError, "missing/noninteger readback_buffers"):
            comparison.validate_workloads(rows, "fixture", 1, False)

    def test_host_byte_counter_changes_are_rejected(self):
        rows = {variant: [{field: "0" for field in comparison.METAL_COUNTS}]
                for variant in comparison.order_for(1, True)}
        for variant in ("baseline-host", "candidate-host"):
            rows[variant][0].update({field: "0" for field in comparison.PROFILE_BYTES + comparison.PROFILE_COUNTS})
        rows["candidate-host"][0]["profile_value_encode_bytes"] = "4"
        with self.assertRaisesRegex(RuntimeError, "profile_value_encode_bytes differs"):
            comparison.validate_workloads(rows, "fixture", 1, True)

    def test_baseline_hash_mismatch_fails_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline"
            candidate = root / "candidate"
            baseline.write_bytes(b"baseline")
            candidate.write_bytes(b"candidate")
            identity = root / "identity.json"
            identity.write_text(json.dumps({"binaries": {"stock": {"sha256": "0" * 64}}}))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"version": 1, "description": "test", "cases": [
                acceptance_tests.valid_case(batch_sizes=[8192], readback_modes=["batched"])]}))
            output = root / "output"
            with self.assertRaises(SystemExit):
                comparison.main(["--baseline", str(baseline), "--candidate", str(candidate),
                                 "--baseline-identity", str(identity), "--manifest", str(manifest),
                                 "--out", str(output)])
            self.assertFalse(output.exists())


    def test_explicit_baseline_key_cannot_fall_back_to_stock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline, candidate = root / "baseline", root / "candidate"
            baseline.write_bytes(b"owned-input")
            candidate.write_bytes(b"bitmap")
            identity = root / "identity.json"
            identity.write_text(json.dumps({"binaries": {
                "stock": {"sha256": comparison.sha256(baseline)},
                "candidate": {"sha256": "0" * 64}}}))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"version": 1, "description": "test", "cases": [
                acceptance_tests.valid_case(batch_sizes=[8192], readback_modes=["batched"])]}))
            for key in ("candidate", "missing"):
                output = root / ("output-" + key)
                with self.subTest(key=key), self.assertRaises(SystemExit):
                    comparison.main(["--baseline", str(baseline), "--candidate", str(candidate),
                                     "--baseline-identity", str(identity), "--baseline-key", key,
                                     "--manifest", str(manifest), "--out", str(output)])
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
