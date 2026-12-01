import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import e4_des_recommendation as e4
import e8_same_objective as e8


class SameObjectiveTests(unittest.TestCase):
    def test_regional_weights_solve_the_pooled_objective_with_fractional_penalty(self):
        # Unequal region sizes make an unscaled per-region penalty produce a different answer.
        bank = np.column_stack((np.full(8, .001), np.zeros(8)))
        region = np.repeat([0, 1], [2, 6])
        y = np.where(region == 0, .001, 0.)
        phi = np.ones(8)
        fixed, regional, info = e8.fit_stacks(bank, y, phi, 1., region)
        np.testing.assert_allclose(fixed, [.30, .70], atol=2e-6)
        np.testing.assert_allclose(regional, [[.90, .10], [.10, .90]], atol=2e-6)
        row_weights = regional[region]
        residual = y - (row_weights * bank).sum(axis=1)
        objective = phi @ residual**2 + e8.PENALTY * np.square(row_weights).sum(axis=1).mean()
        self.assertAlmostEqual(info["regional_oof_objective"], objective, places=16)
        self.assertLess(objective, info["fixed_oof_objective"])

    def test_single_region_uses_the_same_stack(self):
        train = pd.DataFrame({"x": [1.] * 8})
        test = pd.DataFrame({"x": [0., 2.]})
        history, query = e8.regions(train, test)
        np.testing.assert_array_equal(history, np.zeros(8, dtype=int))
        np.testing.assert_array_equal(query, np.zeros(2, dtype=int))
        y = np.arange(8.)
        bank = np.column_stack((y+1, y-2))
        fixed, regional, info = e8.fit_stacks(bank, y, np.ones(8), 1., history)
        np.testing.assert_array_equal(regional, np.tile(fixed, (2, 1)))
        self.assertEqual(info["regional_oof_objective"], info["fixed_oof_objective"])

    def test_region_of_a_query_is_invariant_to_other_test_queries(self):
        train = pd.DataFrame({"x": np.arange(8.)})
        one = pd.DataFrame({"x": [5.]})
        more = pd.DataFrame({"x": [5., -1500., -500., 1000.]})
        with threadpool_limits(1):
            h1, q1 = e8.regions(train, one)
            h2, q2 = e8.regions(train, more)
        np.testing.assert_array_equal(h1, h2)
        self.assertEqual(q1[0], q2[0])

    def test_archived_fold_parity_and_dynamic_prediction(self):
        dataset = "analcatdata_chlamydia"
        X, y, ids = e4.load_filtered(e4.DATA / f"{dataset}.csv")
        train, test = next(e4.splits(X, 5))
        with threadpool_limits(1):
            frame, info = e8.evaluate_fold(X, y, ids, train, test, "development", dataset, 0, 3)
        self.assertEqual(len(frame), len(test))
        self.assertEqual(len(info["oof_sha256"]), 64)
        self.assertLessEqual(info["max_fixed_prediction_parity_error"], 1e-10)
        self.assertLessEqual(info["regional_oof_objective"], info["fixed_oof_objective"] + 1e-12)
        self.assertGreaterEqual(int((frame[e8.REGIONAL] != frame[e8.FIXED]).sum()), 1)


if __name__ == "__main__":
    unittest.main()
