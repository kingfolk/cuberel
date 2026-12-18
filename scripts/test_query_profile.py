import copy
import unittest

from query_profile import render


def profile():
    return {
        "mode": "explain", "backend": None, "profiling": None,
        "planning_ns": 100, "collect_ns": None, "output_rows": None,
        "nodes": [{"name": "HashJoinExec", "id": "root", "placement": "cpu",
                   "reason": "host_budget_exceeded", "detail": {"required": 404},
                   "description": "<script>alert('unsafe')</script>", "metrics": []}],
        "decisions": {}, "shared_before": None, "shared_after": None,
        "trace": {"query_id": 1, "spans": [], "dropped": 0, "open_spans": 0}
    }


class Viewer(unittest.TestCase):
    def test_escape_and_compare(self):
        old = profile()
        new = copy.deepcopy(old)
        new["nodes"][0].update(name="CubeHashJoinExec", placement="device", reason="accepted")
        html = render(new, old)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("HashJoinExec → CubeHashJoinExec", html)
        self.assertIn("host_budget_exceeded", html)
        self.assertIn("Collect —", html)
        self.assertIn("No placement or plan changes.", render(old, old))

    def test_counter_and_real_intervals(self):
        doc = profile()
        doc["trace"]["spans"] = [
            {"start_ns": 10, "end_ns": 40, "fragment": None, "name": "first"},
            {"start_ns": 20, "end_ns": None, "fragment": None, "name": "unclosed"},
        ]
        doc["nodes"][0]["metrics"] = [
            {"name": "observed_launches", "partition": i, "labels": "", "unit": "count", "value": n}
            for i, n in enumerate([11, 26])]
        html = render(doc)
        self.assertIn("<span>37</span>", html)
        self.assertIn("— → 37", render(doc, profile()))
        self.assertIn("margin-left:25.00000%;width:75.00000%", html)
        self.assertNotIn("unclosed", html)
