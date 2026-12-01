import unittest

import numpy as np

from e2_analysis import FixedFrontier
from e2b_selective import choose, extended_matched, weight


class SelectiveGateTests(unittest.TestCase):
    def test_threshold_gate_leaves_common_queries_on_rf(self):
        score = np.array([.1, .79, .8, .95])
        np.testing.assert_array_equal(weight("G3", .5, .8, score, 4), [0, 0, .5, .5])

    def test_fixed_arm_ignores_score(self):
        np.testing.assert_array_equal(weight("G0", .3, -1, None, 3), [.3, .3, .3])

    def test_choice_can_keep_rf_and_respects_budget(self):
        rng = np.random.default_rng(3)
        y = rng.normal(size=200)
        rf = y + rng.normal(scale=.1, size=200)
        static = y + rng.normal(scale=2, size=200)   # worse everywhere
        phi = rng.uniform(size=200)
        chosen = choose(y, phi, rf, static, rng.uniform(size=200), "G3")
        for budget, (a, tau) in chosen.items():
            self.assertEqual(a, 0.0)

    def test_extended_match_falls_back_to_minimum_mae_fixed_point(self):
        y = np.array([0., 0.])
        phi = np.array([1., 0.])
        rf = np.array([1., 0.])
        static = np.array([0., 2.])
        curve = FixedFrontier(y, phi, rf, static)
        control, alpha, outside = extended_matched(curve, .5)
        self.assertTrue(outside)
        self.assertAlmostEqual(alpha, float(curve.alpha[curve.minimum]))
        control, alpha, outside = extended_matched(curve, 1.5)
        self.assertFalse(outside)
        self.assertAlmostEqual(alpha, .5)


if __name__ == "__main__":
    unittest.main()
