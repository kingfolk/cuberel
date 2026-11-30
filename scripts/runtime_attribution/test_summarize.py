import unittest
from summarize import combined, hierarchy, paired


class QuantileContractTests(unittest.TestCase):
    def test_process_hierarchy_does_not_pool_queries(self):
        result = hierarchy({1:[0.,0.,100.],2:[1.,2.,100.],3:[3.,3.,100.]})
        self.assertEqual(result['process_values'],[0.,2.,3.])
        self.assertEqual(result['median'],2.)  # The pooled median would be 3.

    def test_ratios_are_paired_before_summarizing(self):
        result = paired({1:2.,2:100.,3:10.},{1:3.,2:90.,3:20.})
        self.assertAlmostEqual(result['median'],50.)
        with self.assertRaises(ValueError):
            paired({1:2.},{2:3.})

    def test_combines_components_within_query_before_quantiles(self):
        values = combined({1:1.,2:10.,3:10.},{1:10.,2:1.,3:10.})
        self.assertEqual(hierarchy({1:list(values.values())})['median'],11.)
        # Adding the separate component medians would incorrectly produce 20.
        with self.assertRaises(ValueError):
            combined({1:1.},{2:2.})


if __name__ == '__main__':
    unittest.main()
