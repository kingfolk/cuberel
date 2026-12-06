from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import sql_acceptance as acceptance
import sql_candidate_comparison as comparison
import sql_reduction_comparison as reduction
import test_sql_acceptance as acceptance_tests


class SqlReductionComparisonTests(unittest.TestCase):
    def _case(self, rows=1048576, batch=262144, nulls=20, workload="aggregate"):
        return {"id": "fixture", "workload": workload, "rows": rows, "pass_percent": 50,
                "null_percent": nulls, "batches": 1, "partitions": 1,
                "batch_sizes": [batch], "readback_modes": ["batched"],
                "shared_host_bytes": 100000000, "shared_device_bytes": 100000000}

    def _rows(self, case=None, candidate_mode="multirow", include_host=True):
        case = case or self._case()
        variants = comparison.order_for(1, include_host)
        result = {variant: [{field: "0" for field in comparison.METAL_COUNTS +
                             reduction.REQUIRED_METRICS + reduction.PROFILE_BYTES + reduction.PROFILE_COUNTS}]
                  for variant in variants}
        for variant in variants:
            row = result[variant][0]
            mode = candidate_mode if variant.startswith("candidate") else "pairwise"
            if case["workload"] == "aggregate":
                budget = reduction.aggregate_budget(case, mode)
                if case["null_percent"] == 0:
                    budget["upload_buffers"] = budget["n"] * 2
            else:
                budget = dict(reduction.PROJECT_BUDGET)
            row.update({key: str(value) for key, value in budget.items()
                        if key in reduction.REQUIRED_METRICS or key in reduction.PROFILE_COUNTS})
            row.update(input_upload_mode="batched", input_validity_mode="compact",
                       aggregate_readback_mode="batched", peak_host_bytes="100000000",
                       shared_host_limit_bytes="100000000", shared_device_limit_bytes="100000000",
                       peak_requests="1", define_calls="1")
            if variant.startswith("baseline"):
                row["aggregate_reduction_mode"] = "pairwise"
            else:
                row["aggregate_reduction_mode"] = candidate_mode
            if variant.endswith("host"):
                if case["workload"] == "aggregate":
                    n = case["rows"] // case["batch_sizes"][0]
                    row.update(profile_value_encode_bytes=str(8 * case["rows"]),
                               profile_validity_expand_bytes="0", profile_validity_expand_ns="0",
                               profile_validity_encode_bytes=str(reduction.aggregate_budget(case, mode)["payload"]
                                                                  - 8 * case["rows"]),
                               profile_graph_aggregate_partial=str(n),
                               profile_graph_aggregate_merge=str(reduction.aggregate_budget(case, mode)[
                                   "profile_graph_aggregate_merge"]), profile_graph_other_kernels="0")
                else:
                    row.update(profile_value_encode_bytes="786432", profile_validity_expand_bytes="0",
                               profile_validity_expand_ns="0", profile_validity_encode_bytes="16384")
            else:
                for field in acceptance.PROFILE_COLUMNS:
                    row[field] = ""
        return result

    def test_off_profile_fields_are_unavailable_not_measured_zero(self):
        rows = self._rows()
        self.assertEqual(rows["baseline-off"][0]["profile_graph_aggregate_partial"], "")
        reduction.validate_workloads(rows, self._case(), "multirow", True)
        del rows["candidate-host"][0]["profile_graph_aggregate_partial"]
        with self.assertRaisesRegex(RuntimeError, "missing/noninteger profile_graph_aggregate_partial"):
            reduction.validate_workloads(rows, self._case(), "multirow", True)

    def test_literal_primary_multirow_budget(self):
        expected = {"payload": 8650752, "allocation_bytes": 8700000,
                    "max_request_device_bytes": 2175000, "allocation_calls": 52, "launches": 8}
        budget = reduction.aggregate_budget(self._case(), "multirow")
        for key, value in expected.items():
            self.assertEqual(budget[key], value)
        reduction.validate_workloads(self._rows(), self._case(), "multirow", True)

    def test_literal_primary_pairwise_budget(self):
        expected = {"payload": 8650752, "allocation_bytes": 9383088,
                    "max_request_device_bytes": 2345772, "allocation_calls": 136, "launches": 44}
        budget = reduction.aggregate_budget(self._case(), "pairwise")
        for key, value in expected.items():
            self.assertEqual(budget[key], value)
        reduction.validate_workloads(self._rows(candidate_mode="pairwise"), self._case(), "pairwise", True)

    def test_no_null_multirow_budget(self):
        budget = reduction.aggregate_budget(self._case(nulls=0), "multirow")
        self.assertEqual((budget["payload"], budget["allocation_bytes"],
                          budget["max_request_device_bytes"], budget["upload_buffers"]),
                         (8388608, 8437856, 2109464, 8))
        reduction.validate_workloads(self._rows(self._case(nulls=0)), self._case(nulls=0), "multirow", True)

    def test_64k_multirow_budget(self):
        budget = reduction.aggregate_budget(self._case(batch=65536), "multirow")
        self.assertEqual((budget["allocation_bytes"], budget["max_request_device_bytes"],
                          budget["allocation_calls"], budget["launches"]),
                         (8700288, 543768, 208, 32))
        case = self._case(batch=65536)
        reduction.validate_workloads(self._rows(case), case, "multirow", True)

    def test_projection_is_frozen_f4_compact_budget(self):
        case = self._case(rows=65536, batch=65536, workload="project")
        rows = self._rows(case)
        reduction.validate_workloads(rows, case, "multirow", True)
        for variant in rows:
            row = rows[variant][0]
            for field, expected in reduction.PROJECT_BUDGET.items():
                self.assertEqual(row[field], str(expected), field)

    def test_define_counts_are_validated_but_may_differ(self):
        rows = self._rows(include_host=False)
        rows["baseline-off"][0]["define_calls"] = "10"
        rows["candidate-off"][0]["define_calls"] = "17"
        reduction.validate_workloads(rows, self._case(), "multirow", False)

    def test_corrupt_resource_count_bitmap_profile_and_mode_rejected(self):
        case = self._case()
        corruptions = (("launches", "9"), ("count_reads", "1"),
                       ("allocation_bytes", "8700001"), ("upload_buffers", "15"),
                       ("profile_graph_aggregate_partial", "5"),
                       ("profile_validity_encode_bytes", "262145"),
                       ("aggregate_reduction_mode", "pairwise"))
        for field, value in corruptions:
            rows = self._rows(case)
            rows["candidate-host"][0][field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                reduction.validate_workloads(rows, case, "multirow", True)

    def test_noninteger_required_metric_rejected(self):
        rows = self._rows()
        del rows["baseline-off"][0]["readback_buffers"]
        with self.assertRaisesRegex(RuntimeError, "missing/noninteger readback_buffers"):
            reduction.validate_workloads(rows, self._case(), "multirow", True)

    def test_fixture_scope_is_bounded(self):
        for change in ({"rows": 0}, {"pass_percent": 49}, {"null_percent": 100},
                       {"partitions": 2}, {"batch_sizes": [8192]}, {"workload": "mixed"},
                       {"workload": "project"}):
            case = self._case()
            case.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                reduction.validate_fixture(case)

    def test_legacy_acceptance_command_is_unchanged_and_reduction_flag_is_opt_in(self):
        base = {"backend": "metal", "path": "sql", "case": ("aggregate", 1048576, 50, 20, 1, 1),
                "batch_size": 262144, "readback_mode": "batched", "profiling_mode": "off"}
        legacy = acceptance.build_command("sql_acceptance", base, 30)
        self.assertNotIn("--aggregate-reduction", legacy)
        opt_in = acceptance.build_command("sql_acceptance", {**base, "aggregate_reduction_mode": "multirow"}, 30)
        self.assertEqual(opt_in[-2:], ["--aggregate-reduction", "multirow"])
        with self.assertRaisesRegex(ValueError, "SQL device jobs"):
            acceptance.build_command("sql_acceptance", {**base, "backend": "datafusion",
                                                           "aggregate_reduction_mode": "multirow"}, 30)

    def test_requested_csv_mode_is_strict_and_device_only(self):
        helper = acceptance_tests.OutputValidationTests()
        rows, job = helper._rows(), helper._job()
        job["aggregate_reduction_mode"] = "multirow"
        for row in rows:
            row["aggregate_reduction_mode"] = "multirow"
        acceptance.validate_output(rows, job, 1)
        rows[1]["aggregate_reduction_mode"] = "pairwise"
        with self.assertRaisesRegex(RuntimeError, "aggregate_reduction_mode"):
            acceptance.validate_output(rows, job, 1)
        with self.assertRaisesRegex(ValueError, "SQL device jobs"):
            acceptance.validate_output(rows, {**job, "backend": "datafusion"}, 1)

    def test_legacy_baseline_mode_column_may_be_absent_but_if_present_is_pairwise(self):
        case = self._case()
        rows = self._rows(case)
        for variant in ("baseline-off", "baseline-host"):
            del rows[variant][0]["aggregate_reduction_mode"]
        reduction.validate_workloads(rows, case, "multirow", True)
        rows["baseline-host"][0]["aggregate_reduction_mode"] = "multirow"
        with self.assertRaisesRegex(RuntimeError, "baseline-host.*aggregate_reduction_mode"):
            reduction.validate_workloads(rows, case, "multirow", True)


if __name__ == "__main__":
    unittest.main()
