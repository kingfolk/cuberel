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

    def _transport_rows(self, mode="batched"):
        rows = {v: [{f: "7" for f in comparison.METAL_COUNTS}]
                for v in comparison.order_for(1, True)}
        for v in ("baseline-off", "baseline-host"):
            rows[v][0].update(upload_calls="16", allocation_calls="148", max_request_device_bytes="4096")
        for v in ("candidate-off", "candidate-host"):
            rows[v][0].update(upload_calls="4" if mode == "batched" else "16",
                              allocation_calls="136" if mode == "batched" else "148",
                              upload_buffers="16", input_upload_mode=mode, max_request_device_bytes="4096")
        for v in ("baseline-host", "candidate-host"):
            rows[v][0].update({f: "0" for f in comparison.PROFILE_BYTES + comparison.PROFILE_COUNTS})
        case = dict(workload="aggregate", rows=1048576, batches=1, partitions=1,
                    batch_sizes=[262144])
        return rows, case

    def test_batched_transport_exact_counter_contract(self):
        rows, case = self._transport_rows()
        comparison.validate_workloads(rows, "fixture", 1, True, "batched", case)
        for field in ("upload_calls", "upload_buffers", "allocation_calls", "upload_bytes",
                      "allocation_bytes", "max_request_device_bytes", "input_upload_mode"):
            for corrupt in ("", "99"):
                with self.subTest(field=field, corrupt=corrupt):
                    changed, case = self._transport_rows()
                    changed["candidate-host"][0][field] = corrupt
                    with self.assertRaises(RuntimeError):
                        comparison.validate_workloads(changed, "fixture", 1, True, "batched", case)

    def test_explicit_separate_preserves_counts(self):
        rows, case = self._transport_rows("separate")
        comparison.validate_workloads(rows, "fixture", 1, True, "separate", case)
        rows["candidate-off"][0]["upload_buffers"] = "4"
        with self.assertRaisesRegex(RuntimeError, "upload_buffers"):
            comparison.validate_workloads(rows, "fixture", 1, True, "separate", case)

    def test_batched_projection_has_six_planes(self):
        rows, case = self._transport_rows()
        case.update(workload="project", rows=65536, batch_sizes=[65536])
        for v in ("baseline-off", "baseline-host"):
            rows[v][0].update(upload_calls="6", allocation_calls="20")
        for v in ("candidate-off", "candidate-host"):
            rows[v][0].update(upload_calls="1", allocation_calls="15", upload_buffers="6")
        comparison.validate_workloads(rows, "fixture", 1, True, "batched", case)

    def test_unaligned_or_multisource_batched_fixture_rejected(self):
        for change in (dict(rows=1048575), dict(partitions=2), dict(batches=2),
                       dict(batch_sizes=[8192])):
            rows, case = self._transport_rows()
            case.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                comparison.validate_workloads(rows, "fixture", 1, True, "batched", case)

    def _validity_rows(self, mode="compact", null_percent=20, project=False):
        rows = {v: [{f: "7" for f in comparison.METAL_COUNTS}]
                for v in comparison.order_for(1, True)}
        case = dict(workload="project" if project else "aggregate", rows=65536 if project else 1048576,
                    batches=1, partitions=1, batch_sizes=[65536 if project else 262144],
                    null_percent=null_percent, pass_percent=50)
        # Literal independent fixture budgets from the frozen F3 baseline.
        parent = dict(upload_calls="1" if project else "4", upload_buffers="6" if project else "16",
                      upload_bytes="1572864" if project else "16777216", allocation_calls="16" if project else "136",
                      allocation_bytes="4202628" if project else "17509552", input_upload_mode="batched",
                      max_request_device_bytes="4202628" if project else "4377388",
                      peak_device_bytes="4202628" if project else "4377388", peak_host_bytes="100000000")
        candidate = {**parent, "input_validity_mode": mode}
        if mode == "compact":
            if project:
                candidate.update(upload_buffers="5", upload_bytes="802816", allocation_bytes="3432580",
                                 max_request_device_bytes="3432580", peak_device_bytes="3432580")
            elif null_percent == 0:
                candidate.update(upload_buffers="8", upload_bytes="8388608", allocation_bytes="9120944",
                                 max_request_device_bytes="2280236", peak_device_bytes="2280236")
            else:
                candidate.update(upload_buffers="16", upload_bytes="8650752", allocation_bytes="9383088",
                                 max_request_device_bytes="2345772", peak_device_bytes="2345772")
        for v in ("baseline-off", "baseline-host"):
            rows[v][0].update(parent)
        for v in ("candidate-off", "candidate-host"):
            rows[v][0].update(candidate)
        for v in ("baseline-host", "candidate-host"):
            rows[v][0].update({f: "0" for f in comparison.PROFILE_BYTES + comparison.PROFILE_COUNTS})
            rows[v][0]["profile_value_encode_bytes"] = "786432" if project else "8388608"
            rows[v][0]["profile_validity_expand_bytes"] = ("524288" if project else "8388608") if null_percent else "0"
            rows[v][0]["profile_validity_encode_bytes"] = "786432" if project else "8388608"
            rows[v][0]["profile_validity_expand_ns"] = "123"
        if mode == "compact":
            rows["candidate-host"][0].update(profile_validity_expand_bytes="0", profile_validity_expand_ns="0",
                 profile_validity_encode_bytes="16384" if project else ("262144" if null_percent else "0"))
        return rows, case

    def test_compact_exact_payload_budget_and_profile_contract(self):
        for nulls, project in ((20, False), (0, False), (20, True)):
            rows, case = self._validity_rows(null_percent=nulls, project=project)
            comparison.validate_workloads(rows, "fixture", 1, True, "batched", case, "batched", "compact")
        for field in ("upload_calls", "upload_buffers", "upload_bytes", "allocation_calls", "allocation_bytes",
                      "max_request_device_bytes", "peak_device_bytes", "peak_host_bytes",
                      "profile_value_encode_bytes", "profile_validity_expand_bytes", "profile_validity_encode_bytes",
                      "profile_validity_expand_ns", "launches", "readback_buffers"):
            for value in ("", "999999"):
                rows, case = self._validity_rows()
                rows["candidate-host"][0][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(RuntimeError):
                    comparison.validate_workloads(rows, "fixture", 1, True, "batched", case, "batched", "compact")

    def test_dense_validity_control_and_legacy_parent_mode(self):
        rows, case = self._validity_rows(mode="dense")
        comparison.validate_workloads(rows, "fixture", 1, True, "batched", case, "batched", "dense")
        rows["baseline-off"][0]["input_validity_mode"] = "compact"
        with self.assertRaisesRegex(RuntimeError, "baseline input_validity_mode"):
            comparison.validate_workloads(rows, "fixture", 1, True, "batched", case, "batched", "dense")
        for baseline_mode in (None, "separate"):
            rows, case = self._validity_rows()
            with self.assertRaisesRegex(ValueError, "matched explicit batched"):
                comparison.validate_workloads(rows, "fixture", 1, True, "batched", case, baseline_mode, "compact")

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
