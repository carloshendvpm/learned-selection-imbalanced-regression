import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import e4_des_recommendation as e4
import e8_same_objective as e8
import e9_guarded_stacking as e9


class GuardedStackingTests(unittest.TestCase):
    def test_switch_requires_predicted_gain_above_margin(self):
        stable = e9.margin_decision([[100, 98], [100, 98], [100, 98]])
        self.assertTrue(stable["troca"])
        self.assertEqual(stable["ganho_previsto_pct"], 2.)
        self.assertEqual(stable["margem_pp"], 0.)
        unstable = e9.margin_decision([[100, 80], [100, 100], [100, 110]])
        self.assertLess(unstable["ganho_previsto_pct"], unstable["margem_pp"])
        self.assertFalse(unstable["troca"])
        self.assertFalse(e9.margin_decision([[100, 100]]*3)["troca"])

    def test_missing_positive_reference_keeps_fixed(self):
        gate = e9.margin_decision([[0, 0], [100, 10], [100, 10]])
        self.assertFalse(gate["troca"])
        self.assertIsNone(gate["margem_pp"])

    def test_calibration_stack_never_uses_held_block_targets_or_in_sample_components(self):
        groups = [np.arange(start, start+2) for start in (0, 2, 4)]
        regions = np.tile([0, 1], 3)
        y = np.arange(6.)
        # Each singleton bank predicts the other blocks with a distinct value.
        singleton = [np.full((6, 5), float(i)) for i in range(3)]
        for i, block in enumerate(groups):
            singleton[i][block] = np.nan
        shared = np.ones((6, 5))
        weights = np.full(5, .2)
        with patch.object(e8, "fit_stacks", return_value=(weights, np.tile(weights, (2, 1)), {})) as fit:
            e9.calibration_block_losses(y, regions, groups, 0, shared, singleton)
            bank, fitted_targets, *_ = fit.call_args.args
            np.testing.assert_array_equal(bank, np.repeat([[2.]*5, [1.]*5], [2, 2], axis=0))
            np.testing.assert_array_equal(fitted_targets, y[2:])

    def test_archived_fold_reuses_both_candidates_and_the_oof_hash(self):
        dataset = "analcatdata_chlamydia"
        X, y, ids = e4.load_filtered(e4.DATA / f"{dataset}.csv")
        train, test = next(e4.splits(X, 5))
        with threadpool_limits(1):
            frame, info = e9.evaluate_fold(X, y, ids, train, test, "development", dataset, 0)
        self.assertEqual(len(info["oof_sha256"]), 64)
        self.assertEqual(len(frame), len(test))
        np.testing.assert_array_equal(frame[e9.GUARDED], np.where(frame.troca, frame[e8.REGIONAL], frame[e8.FIXED]))


if __name__ == "__main__":
    unittest.main()
