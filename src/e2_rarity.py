"""Nested rarity gate on the frozen V5 RF and static SERA ensemble."""

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from meta_des_v6 import (
    V5_HASH, PilotRelevance, atomic_json, check_partitions, digest, groups_for,
    load_dataset, read_fold, versions,
)

ARMS = ("G0", "G1", "G2", "G3")
BUDGETS = (1, 3, 5)
FIXED = tuple(np.linspace(0, 1, 21))
AMPLITUDES = (0.25, 0.5, 0.75, 1.0)
POWERS = (0.5, 1.0, 2.0, 4.0)
RARE = 0.8
SEED = 101
PRIMARY = ("G3", 3)
PILOT = ("a1", "cpu_small", "california")
PERMUTATIONS = 100


def frozen_relevance(metadata):
    points = [metadata["lower"], metadata["center"], metadata["upper"]]
    curve = PchipInterpolator(points, metadata["control_values"])
    return lambda y: np.clip(curve(np.clip(y, points[0], points[-1])), 0, 1)


def rarity(prediction, rel):
    center, lower, upper = rel.center, rel.lower, rel.upper
    below = (center - prediction) / (center - lower)
    above = (prediction - center) / (upper - center)
    return np.clip(np.where(prediction < center, below, above), 0, 1)


def meta_features(pool, rel):
    return np.column_stack(((pool - rel.center) / rel.scale, rarity(pool, rel),
                            pool.std(axis=1) / rel.scale))


def fit_classifier(features, rare):
    if np.unique(rare).size < 2:
        return float(rare.mean())
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)).fit(features, rare)


def probability(model, features):
    if isinstance(model, float):
        return np.full(len(features), model)
    return model.predict_proba(features)[:, 1]


def gate_scores(pool, rel, model):
    return np.column_stack((rarity(pool[:, 0], rel), rarity(pool.mean(axis=1), rel),
                            probability(model, meta_features(pool, rel))))


def inner_rarity(y, assignment, trace):
    """Fit the final classifier and produce honest meta-level OOF scores for E3."""
    training = np.empty((len(y), 9))
    labels = np.empty(len(y), dtype=bool)
    scores = np.empty((len(y), 3))
    phi = np.empty(len(y))
    anchor = np.empty(len(y))
    predictions = trace["train_P"]
    for fold, weights in enumerate(trace["anchor_weights"]):
        held = assignment == fold
        history = ~held
        rel = PilotRelevance(y[history])
        held_features = meta_features(predictions[held], rel)
        training[held] = held_features
        phi[held] = rel(y[held])
        labels[held] = phi[held] >= RARE
        bank = trace["historical_banks"][fold, history]
        model = fit_classifier(meta_features(bank, rel), rel(y[history]) >= RARE)
        scores[held] = gate_scores(predictions[held], rel, model)
        anchor[held] = (predictions[held] * weights).sum(axis=1)
    np.testing.assert_allclose(anchor, trace["train_anchor"], rtol=1e-10, atol=1e-12)
    return fit_classifier(training, labels), scores, phi, anchor


def mix(rf, static, weight):
    return (1 - weight) * rf + weight * static


def loss(y, phi, pred):
    err = pred - y
    return float(phi @ (err**2)), float(np.abs(err).sum())


def auc(labels, score):
    return float(roc_auc_score(labels, score)) if np.unique(labels).size == 2 else np.nan


def choose(y, phi, rf, static, score):
    options = [(a, 1.0) for a in FIXED] if score is None else [(0.0, 1.0)] + [
        (a, gamma) for a in AMPLITUDES for gamma in POWERS
    ]
    evaluated = []
    for a, gamma in options:
        value = a if score is None else a * score**gamma
        sera, absolute = loss(y, phi, mix(rf, static, value))
        evaluated.append((sera, a, gamma, absolute))
    zero = evaluated[0]
    return {
        budget: min((o for o in evaluated if o[3] <= zero[3] * (1 + budget / 100) + 1e-12),
                    key=lambda o: (o[0], o[1], o[2]))[1:3]
        for budget in BUDGETS
    }


def predict(y_selection, y_validation, assignment, trace, weights, relevance):
    """Generate test predictions without receiving external targets."""
    model, oof_scores, oof_phi, oof_static = inner_rarity(y_selection, assignment, trace)
    calibrated = {}
    out = {}
    selection_rel = SimpleNamespace(**relevance)
    phi_valid = frozen_relevance(relevance)(y_validation)
    valid_pool, test_pool = trace["validation_P"], trace["test_P"]
    valid_rf, test_rf = valid_pool[:, 0], test_pool[:, 0]
    valid_static = (valid_pool * weights).sum(axis=1)
    test_static = (test_pool * weights).sum(axis=1)
    val_scores = gate_scores(valid_pool, selection_rel, model)
    test_scores = gate_scores(test_pool, selection_rel, model)
    for idx, arm in enumerate(ARMS):
        val_score = None if idx == 0 else val_scores[:, idx - 1]
        selected = choose(y_validation, phi_valid, valid_rf, valid_static, val_score)
        for budget, (a, gamma) in selected.items():
            key = f"{arm}_{budget}"
            weight = np.full(len(test_rf), a) if idx == 0 else a * test_scores[:, idx - 1]**gamma
            out[key] = mix(test_rf, test_static, weight)
            calibrated[key] = {"a": a, "gamma": gamma}
    return out, calibrated, test_scores, test_rf, test_static, oof_scores, oof_phi, oof_static


def protocol(source, path, analysis_path):
    """Freeze design and code before launching any complete evaluation."""
    original = source / "protocol_before_execution.json"
    spec = {
        "status": "frozen exploratory E2 and E3 on development bases",
        "source_sha256": digest(original), "code_sha256": digest(__file__),
        "analysis_sha256": digest(analysis_path), "software": versions(),
        "source_seed": SEED, "bootstrap_family_seed": 20261125, "family_draws": 10000,
        "issues": ["The hypothesis was motivated by earlier analyses on these same 30 tasks."],
        "pilot": {"datasets": PILOT, "folds": 1, "purpose": "functional checks only"},
        "arms": ARMS, "budgets_pct_vs_RF": BUDGETS, "primary_arm_budget": PRIMARY,
        "fixed_amplitudes": FIXED, "gate_amplitudes": AMPLITUDES, "gate_gammas": POWERS,
        "score_threshold": RARE, "score_models": ["RF Tukey", "pool mean Tukey", "logistic rarity"],
        "classifier": {"fit": "standardize then logistic regression; C=1; constant for one class",
                       "inputs": "4 normalized predictions, 4 Tukey distances, pool spread"},
        "calibration": "V5 validation split, minimize SERA subject to MAE budget; include zero weight",
        "test": "sum raw SERA and absolute errors across five outer folds per task",
        "test_matched_fixed": "single continuous alpha per dataset on pooled external folds; "
                              "minimize SERA under gate test MAE; undefined if no feasible alpha",
        "holm": "two-sided paired Wilcoxon for all 9 gate-by-budget contrasts",
        "decision": {"min_median_gain_pct": 1, "min_wins": 20, "rope_pct": 0.5,
                     "min_posterior_superiority": 0.90, "family_ci_lower_strictly_positive": True,
                     "min_datasets_within_rf_mae_budget": 27},
        "bayesian_signed_rank": "Benavoli signed-rank, DP weight 1 pseudo-point at 0; 20000 draws",
        "permutation": {"draws": PERMUTATIONS, "seed": 20261125, "unit": "within external fold",
                        "pass_if": "absolute null median <= 0.5% and one-sided permutation p <= 0.05"},
        "auc_audit": {"max_test_minus_oof_median": 0.10, "flag_per_dataset_above": 0.10},
        "e3": {"meta_target": "G3 test-matched gain at +3%", "meta_validation": "leave one family out",
               "tree_max_depth": 2, "baseline": "median of training targets",
               "inputs": ["best OOF rarity AUC", "OOF static SERA gain vs RF", "OOF static MAE change vs RF",
                          "OOF rarity fraction", "OOF rare count", "task row count"]},
    }
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(spec)):
            raise ValueError("Existing frozen protocol differs. Use a separately named round.")
    else:
        atomic_json(path, spec)
    return spec


def run(source, output, freeze, pilot):
    import e2_analysis

    design = protocol(source, freeze, Path(e2_analysis.__file__))
    original = json.loads((source / "protocol_before_execution.json").read_text())
    if original["code_sha256"] != V5_HASH:
        raise ValueError("V5 protocol checksum does not match archived engine")
    selection = PILOT if pilot else original["datasets"]
    n_folds = 1 if pilot else 5
    source_data = source / "dataset_source"
    manifest = json.loads((source_data / "source_manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "run.json", {"protocol_sha256": digest(freeze), "datasets": selection,
                                     "mode": "functional pilot" if pilot else "full", "folds": n_folds})
    oof_rows, policies = [], []
    for dataset in selection:
        path = source_data / (dataset + ".csv")
        if digest(path) != manifest["sha256"][dataset]:
            raise ValueError(f"Dataset checksum mismatch: {dataset}")
        X, y, _ = load_dataset(path)
        groups = groups_for(X)
        for fold in range(n_folds):
            folder = source / dataset / "seed_101" / f"fold_{fold:03d}"
            splits, trace, weights = read_fold(folder)
            check_partitions(splits, groups)
            info = json.loads((folder / "result.json").read_text())
            relevance = info["relevance"]
            s, v, t = (splits[k] for k in ("selection", "validation", "test"))
            result = predict(y[s], y[v], splits["selection_assignment"], trace, weights, relevance)
            preds, choices, scores, rf, static, oof_scores, oof_phi, oof_static = result
            if pilot:
                mutated = y.copy()
                mutated[t] += 1e6
                replica = predict(mutated[s], mutated[v], splits["selection_assignment"], trace, weights, relevance)
                np.testing.assert_equal(choices, replica[1])
                for key in preds:
                    np.testing.assert_array_equal(preds[key], replica[0][key])
            phi_test = frozen_relevance(relevance)(y[t])
            archive = pd.read_csv(folder / "predictions.csv.gz")
            np.testing.assert_array_equal(t, archive.row_index)
            for got, column in ((rf, "rf_full"), (static, "static_sera_raw"), (phi_test, "phi"), (y[t], "y_true")):
                np.testing.assert_allclose(got, archive[column], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(mix(rf, static, 0), rf, rtol=0, atol=1e-12)
            np.testing.assert_allclose(mix(rf, static, 1), static, rtol=0, atol=1e-12)
            oracle = np.where(np.abs(y[t] - rf) <= np.abs(y[t] - static), rf, static)
            # Check the attainable loss for observations where the endpoints bracket y.
            continuous_oracle = np.clip(y[t], np.minimum(rf, static), np.maximum(rf, static))
            for pr in preds.values():
                if np.any(np.abs(pr-y[t]) + 1e-10 * np.maximum(1, np.abs(y[t])) < np.abs(continuous_oracle-y[t])):
                    raise ValueError("Prediction beats its pointwise continuous oracle.")
            frame = pd.DataFrame({"row": t, "y": y[t], "phi": phi_test, "rf": rf, "static": static,
                                  "oracle_binary": oracle, "oracle_continuous": continuous_oracle,
                                  **dict(zip(("score_G1", "score_G2", "score_G3"), scores.T)), **preds})
            with gzip.open(output / f"{dataset}_{fold}.csv.gz", "wt", encoding="utf-8") as fh:
                frame.to_csv(fh, index=False)
            policies.extend({"dataset": dataset, "fold": fold, "key": key, **params}
                            for key, params in choices.items())
            oof_rows.append(pd.DataFrame({"dataset": dataset, "fold": fold, "row": s, "y": y[s],
                                          "phi": oof_phi, "rf": trace["train_P"][:, 0],
                                          "static": oof_static,
                                          **dict(zip(("score_G1", "score_G2", "score_G3"), oof_scores.T))}))
        print(f"{dataset}: {n_folds} folds auditados", flush=True)
    oof = pd.concat(oof_rows, ignore_index=True)
    oof.to_csv(output / "oof.csv.gz", index=False)
    pd.DataFrame(policies).to_csv(output / "policies.csv", index=False)
    e2_analysis.analyze(output, selection, n_folds, manifest["family_map"], design)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, args.freeze, args.pilot)


if __name__ == "__main__":
    main()
