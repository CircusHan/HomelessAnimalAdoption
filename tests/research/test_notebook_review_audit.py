"""Hand-computable review diagnostics, not mirrors of the trained model."""
import json
from pathlib import Path
import unittest

import numpy as np

from research.notebook_review_audit import horizon_diagnostic, coverage_summary, paired_cluster_comparison


class ReviewAuditTests(unittest.TestCase):
    def test_competing_and_exact_horizon_censor_are_known_negative(self):
        result = horizon_diagnostic([5, 10, 90, 120], [1, 2, 0, 1])
        self.assertEqual(result['adoption_by_90'], 1)
        self.assertEqual(result['competing_by_90'], 1)
        self.assertEqual(result['no_event_by_90'], 2)
        self.assertEqual(result['censored_before_90'], 0)
        self.assertEqual(result['known_90'], 4)
        self.assertEqual(result['g90_before'], 1)
        self.assertEqual(result['effective_n'], 4)
        self.assertTrue(result['weights_all_one'])

    def test_early_censor_is_not_negative_and_reduces_effective_sample_size(self):
        # At day 10 one of four at risk is censored: G(90-) = 3/4.
        result = horizon_diagnostic([10, 50, 60, 120], [0, 1, 2, 0])
        self.assertEqual(result['censored_before_90'], 1)
        self.assertEqual(result['known_90'], 3)
        self.assertAlmostEqual(result['g90_before'], .75)
        self.assertAlmostEqual(result['min_positive_weight'], 4 / 3)
        self.assertAlmostEqual(result['weight_sum'], 4)
        self.assertAlmostEqual(result['effective_n'], 3)
        self.assertFalse(result['weights_all_one'])
        self.assertEqual(sum(result[k] for k in ('adoption_by_90', 'competing_by_90', 'no_event_by_90', 'censored_before_90')), 4)

    def test_omitted_test_cohorts_count_in_coverage_denominator(self):
        result = coverage_summary(dict(test_seen=8, test_heldout=2, test_unseen_other=1, test_calibration_only=1, train=100))
        self.assertEqual(result['primary_test_n'], 10)
        self.assertEqual(result['omitted_test_n'], 2)
        self.assertEqual(result['eligible_test_window_n'], 12)
        self.assertAlmostEqual(result['coverage'], 10 / 12)

    def test_paired_difference_sign_and_largest_agency(self):
        y = np.array([0., 1., 0., 1.])
        pred = dict(perfect=y, wrong=1 - y)
        result = paired_cluster_comparison(['a', 'a', 'a', 'b'], y, np.ones(4), pred, 'perfect', 'wrong', repeats=30)
        self.assertEqual(result['delta'], -1)
        self.assertEqual(result['lo'], -1)
        self.assertEqual(result['hi'], -1)
        self.assertEqual(result['clusters'], 2)
        self.assertEqual(result['largest_cluster_fraction'], .75)
        self.assertTrue(result['posthoc'])

    def test_paired_bootstrap_reproducible_and_inputs_unchanged(self):
        y = np.array([0., 1., 0., 1.])
        pred = dict(a=np.array([.1, .6, .8, .9]), b=np.full(4, .5))
        args = (['a', 'a', 'b', 'c'], y, np.ones(4), pred, 'a', 'b')
        a = paired_cluster_comparison(*args, repeats=100, seed=3)
        b = paired_cluster_comparison(*args, repeats=100, seed=3)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a['delta'], np.mean((y - pred['a']) ** 2 - (y - pred['b']) ** 2))
        np.testing.assert_array_equal(y, [0., 1., 0., 1.])

    def test_frozen_public_supplement_accounts_for_all_rows_and_has_no_ids(self):
        path = Path(__file__).resolve().parents[2] / 'results/notebook_exploration_archive/science_review.json'
        if not path.exists():
            self.skipTest('Supplement not yet generated')
        value = json.loads(path.read_text())
        self.assertEqual(sum(x['n'] for x in value['split_accounting']), value['meta']['source_rows'])
        self.assertEqual(value['evaluation_coverage']['omitted_test_n'], 862)
        self.assertEqual(len(value['pairwise_comparisons']), 4)
        for row in value['horizon_diagnostics']:
            self.assertEqual(row['known_90'] + row['censored_before_90'], row['n'])
        self.assertTrue(all(x['passed'] for x in value['provenance']['checks']))
        def visit(x):
            if isinstance(x, dict):
                self.assertFalse({'animal_id', 'care_id', 'special_mark', 'raw_age', 'raw_weight'} & set(x))
                for v in x.values(): visit(v)
            elif isinstance(x, list):
                for v in x: visit(v)
        visit(value)


if __name__ == '__main__':
    unittest.main()
