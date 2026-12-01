import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import e4_des_recommendation as e4
import e4_meta as meta


class E4Tests(unittest.TestCase):
    def test_mutating_external_targets_does_not_change_choices_or_predictions(self):
        rng = np.random.default_rng(101)
        X = pd.DataFrame(rng.normal(size=(125, 4)))
        y = (3*X[0] + rng.exponential(size=len(X))).to_numpy()
        train, test = next(e4.splits(X, 5))
        other = y.copy()
        other[test] += 1e6
        with threadpool_limits(1):
            first, choices = e4.fold_predictions(X, y, np.arange(len(y)), train, test,
                                                 False, e4.POOLS, False)
            second, after = e4.fold_predictions(X, other, np.arange(len(y)), train, test,
                                                False, e4.POOLS, False)
        self.assertEqual(choices, after)
        np.testing.assert_array_equal(first[e4.pipeline_names(e4.POOLS)],
                                      second[e4.pipeline_names(e4.POOLS)])
        self.assertTrue(np.any(first.y != second.y))

    def test_single_member_and_stretch_identity(self):
        values = np.array([[4.], [8.], [2.]])
        error = np.array([[1.], [0.], [3.]])
        for prediction in e4.aggregate(values, error, error, 1e-12).values():
            np.testing.assert_array_equal(values[:, 0], prediction)
        np.testing.assert_array_equal(e4.stretch(values[:, 0], 100, 1), values[:, 0])

    def test_des_weights_normalized(self):
        err = np.array([[0., .25, 1.], [5., 7., 2.]])
        weighted = np.array([[0., .125, 10.], [3., .5, 1.]])
        for local in (err, weighted):
            weights = e4.inverse_weights(local, 1e-12)
            self.assertTrue(np.all(weights >= 0))
            np.testing.assert_allclose(weights.sum(axis=1), 1)

    def test_competence_excludes_query_and_breaks_ties_by_row(self):
        X = np.array([[0., 0.], [1., 0.], [1., 0.], [0., 1.], [0., 0.]])
        for jaccard in (False, True):
            neighbors = e4.neighbor_ids(X, X, jaccard, exclude=np.arange(len(X)), k=3)
            self.assertTrue(np.all(neighbors != np.arange(len(X))[:, None]))
            self.assertEqual(neighbors[0].tolist(), [4, 1, 2])

    def test_fixed_oracle_never_worse_than_another_fixed_member(self):
        pipelines = ["RF50|STATIC", "HET5|STATIC"]
        metrics = pd.DataFrame([
            dict(dataset="task", fold=i, pipeline=p, n=10, n_rare=2,
                 sera=score, abs_sum=score, square_sum=score, rare_abs_sum=score/2)
            for i, losses in enumerate([(3., 2.), (2., 4.)])
            for p, score in zip(pipelines, losses)
        ])
        picked = pd.DataFrame({"dataset": ["task", "task"], "fold": [0, 1],
                               **{m: [pipelines[0]]*2 for m in meta.METHODS
                                  if m not in {"ORACLE", "RANDOM"}}})
        result = meta.score_totals(metrics, picked, pipelines, {"family_map": {"task": "f"}, "examined": []})
        optimum = result.loc[result.method.eq("ORACLE"), "sera"].iat[0]
        self.assertEqual(optimum, 5.)
        self.assertLessEqual(optimum, meta.portfolio_sum(metrics).sera.min())

    def test_held_family_absent_from_meta_training(self):
        families = {"a":"same", "b":"same", "c":"other"}
        train = meta.train_names_for("same", families, list(families))
        self.assertEqual(train, ["c"])
        with patch.object(meta, "fit_meta") as fit, self.assertRaisesRegex(ValueError, "leakage"):
            meta.recommend(None, None, None, ["a", "c"], None, families, "same")
        fit.assert_not_called()

    def test_predictions_checkpoint_bytes_are_deterministic(self):
        data = pd.DataFrame({"x": [0.11, 1.122, -101.333], "y": [1, 2, 3]})
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp)/name for name in ("a.gz", "b.gz")]
            for p in paths:
                e4.write_predictions(p, data)
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())


    def test_meta_eval_publishes_ledger_and_summary(self):
        methods = ("META_PERF", "META_CLF", "META_PERF_12", "MAJORITY", "BEST_AVG", "RF")
        datasets = ["a", "b", "c"]
        pipelines = ["RF50|STATIC", "HET5|STATIC"]
        def simple_choices(train, test, losses, names, full, trimmed):
            return {m: np.zeros(len(test), dtype=int) for m in methods}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"audit.json").write_text(json.dumps({"complete": datasets}))
            pd.DataFrame([
                dict(dataset=ds, fold=f, pipeline=p, n=10, n_rare=2, sera=1+i,
                     abs_sum=1+i, rare_abs_sum=1+i, square_sum=1+i)
                for ds in datasets for f in range(5) for i,p in enumerate(pipelines)
            ]).to_csv(root/"base_metrics.csv", index=False)
            pd.DataFrame([{"dataset": ds, "fold": f, "n": f+20}
                          for ds in datasets for f in range(5)]).to_csv(root/"meta_features_by_fold.csv", index=False)
            fords = {"pipelines": pipelines, "family_map": {n:n for n in datasets},
                     "holdout": ["d"], "examined": ["a"]}
            with patch.object(meta, "fit_meta", side_effect=simple_choices), patch("builtins.print"):
                meta.evaluate(root, root, fords, 1)
            ledger = json.loads((root/"training_ledger.json").read_text())
            summary = json.loads((root/"summary.json").read_text())
            self.assertNotIn("a", ledger["a"])
            self.assertEqual(summary["evaluated_datasets"], 3)
            self.assertTrue((root/"base_metrics_by_dataset.csv").is_file())


if __name__ == "__main__":
    unittest.main()
