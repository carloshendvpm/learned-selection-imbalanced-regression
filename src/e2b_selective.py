"""E2b (post hoc, exploratory): selective threshold rarity gate.

Changes relative to the frozen E2, all motivated by the E2 review:
1. Gate weight is a * 1[score >= tau], so common queries keep the RF exactly.
2. Calibration pools the honest OOF selection rows with the validation rows,
   instead of the validation rows alone.
3. The matched comparison is extended: when no fixed mixture reaches the gate's
   test MAE, the control is the fixed mixture with the smallest attainable MAE
   (still favourable to the control). The registered E2 definition is kept as a
   separate column.
Same V5 archive, scores, budgets, criteria and placebo as E2. Nothing in E2 is edited.
"""

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from e2_rarity import (PILOT, RARE, SEED, auc, frozen_relevance, gate_scores, inner_rarity,
                       loss, mix)
from e2_analysis import FixedFrontier, bayes, e3 as registered_e3, family_interval, improvement, summarize, task_features
from meta_des_v6 import V5_HASH, atomic_json, check_partitions, digest, groups_for, load_dataset, read_fold, versions

ARMS = ("G0", "G1", "G2", "G3")
BUDGETS = (1, 3, 5)
FIXED = tuple(float(a) for a in np.round(np.linspace(0, 1, 21), 10))
AMPLITUDES = (0.25, 0.5, 0.75, 1.0)
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
PRIMARY = ("G3", 3)
PERMUTATIONS = 100
PERMUTATION_SEED = 20261126


def options(arm):
    if arm == "G0":
        return [(a, -1.0) for a in FIXED]
    return [(0.0, 1.0)] + [(a, t) for a in AMPLITUDES for t in THRESHOLDS]


def weight(arm, a, tau, score, n):
    if arm == "G0":
        return np.full(n, a)
    return a * (np.asarray(score) >= tau)


def choose(y, phi, rf, static, score, arm):
    """Minimise calibration SERA under each MAE budget relative to the RF."""
    rf_abs = loss(y, phi, rf)[1]
    evaluated = []
    for a, tau in options(arm):
        sera, absolute = loss(y, phi, mix(rf, static, weight(arm, a, tau, score, len(y))))
        evaluated.append((sera, a, -tau, absolute))
    chosen = {}
    for budget in BUDGETS:
        feasible = [o for o in evaluated if o[3] <= rf_abs * (1 + budget / 100) + 1e-12]
        best = min(feasible, key=lambda o: (o[0], o[1], o[2]))  # ties: smaller a, then higher tau
        chosen[budget] = (best[1], -best[2])
    return chosen


def predict(y_selection, y_validation, assignment, trace, weights, relevance):
    """Test predictions; external targets are never an input."""
    model, oof_scores, oof_phi, oof_static = inner_rarity(y_selection, assignment, trace)
    rel = frozen_relevance(relevance)
    frozen = SimpleNamespace(**relevance)
    valid_pool, test_pool = trace["validation_P"], trace["test_P"]
    valid_static = (valid_pool * weights).sum(axis=1)
    test_static = (test_pool * weights).sum(axis=1)
    cal_y = np.r_[y_selection, y_validation]
    cal_phi = rel(cal_y)
    cal_rf = np.r_[trace["train_P"][:, 0], valid_pool[:, 0]]
    cal_static = np.r_[oof_static, valid_static]
    cal_scores = np.vstack([oof_scores, gate_scores(valid_pool, frozen, model)])
    test_scores = gate_scores(test_pool, frozen, model)
    test_rf = test_pool[:, 0]
    out, calibrated = {}, {}
    for idx, arm in enumerate(ARMS):
        cal_score = None if idx == 0 else cal_scores[:, idx - 1]
        test_score = None if idx == 0 else test_scores[:, idx - 1]
        for budget, (a, tau) in choose(cal_y, cal_phi, cal_rf, cal_static, cal_score, arm).items():
            key = f"{arm}_{budget}"
            out[key] = mix(test_rf, test_static, weight(arm, a, tau, test_score, len(test_rf)))
            calibrated[key] = {"a": a, "tau": tau}
    return out, calibrated, test_scores, test_rf, test_static, oof_scores, oof_phi, oof_static


def protocol(path):
    spec = {
        "status": "E2b post hoc exploratory round on the 30 development bases; E2 remains the registered result",
        "motivation": ["E2 matched metric undefined in 11/30 bases where the gate left the fixed MAE range",
                       "E2 gate corrected 80% of queries against 7% rare; common-case MAE +1.45%",
                       "E2 calibration used only the validation split"],
        "code_sha256": digest(__file__), "e2_code_sha256": digest(Path("e2_rarity.py")),
        "e2_analysis_sha256": digest(Path("e2_analysis.py")), "software": versions(),
        "source_seed": SEED, "arms": ARMS, "budgets_pct_vs_RF": BUDGETS, "primary_arm_budget": PRIMARY,
        "fixed_amplitudes": FIXED, "gate_amplitudes": AMPLITUDES, "gate_thresholds": THRESHOLDS,
        "gate_form": "w = a * 1[score >= tau]; option a=0 keeps the RF",
        "scores": "identical to E2 (RF Tukey, pool-mean Tukey, logistic rarity from honest inner OOF)",
        "calibration": "selection OOF rows (honest inner scores, OOF RF and OOF static) plus validation rows; "
                       "phi from the frozen V5 relevance; minimise SERA under MAE budget vs RF; "
                       "ties -> smaller a, then higher tau",
        "matched_metric": "test-oracle fixed alpha with MAE <= gate MAE; if none, fixed alpha of minimum MAE",
        "decision": {"min_median_gain_pct": 1, "min_wins": 20, "rope_pct": 0.5, "min_posterior_superiority": 0.9,
                     "family_ci_lower_strictly_positive": True, "min_datasets_within_rf_mae_budget": 27},
        "permutation": {"draws": PERMUTATIONS, "seed": PERMUTATION_SEED, "unit": "within external fold",
                        "pass_if": "absolute null median <= 0.5% and one-sided permutation p <= 0.05"},
        "e3": "registered E3 procedure, now on all 30 bases with the extended matched gain",
    }
    spec = json.loads(json.dumps(spec))
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Existing E2b protocol differs. Use a separately named round.")
    else:
        atomic_json(path, spec)
    return spec


def extended_matched(curve, absolute):
    control, alpha = curve.matched(absolute)
    if np.isfinite(control):
        return control, alpha, False
    alpha = float(curve.alpha[curve.minimum])
    return float(curve.sera(alpha)), alpha, True


def detail_rows(dataset, df, arms, budgets, key_of, fixed_key_of):
    y, phi, rf, static = (df[c].to_numpy() for c in ("y", "phi", "rf", "static"))
    curve = FixedFrontier(y, phi, rf, static)
    rf_sera, rf_abs = loss(y, phi, rf)
    static_sera, static_abs = loss(y, phi, static)
    truth, common = phi >= RARE, phi < .2
    rows = []
    for budget in budgets:
        fix_sera, fix_abs = loss(y, phi, df[fixed_key_of(budget)].to_numpy())
        for arm in arms:
            prediction = df[key_of(arm, budget)].to_numpy()
            sera, absolute = loss(y, phi, prediction)
            registered, _ = curve.matched(absolute)
            control, alpha, outside = extended_matched(curve, absolute)
            tol_s, tol_a = max(1, fix_sera) * 1e-10, max(1, fix_abs) * 1e-10
            chosen = ~np.isclose(prediction, rf, rtol=1e-12, atol=1e-12)
            rows.append(dict(
                dataset=dataset, arm=arm, budget=budget, sera=sera, mae=absolute / len(y),
                matched_fixed_sera=control, matched_alpha=alpha, outside_fixed_mae_range=outside,
                matched_gain_registered_pct=improvement(sera, registered) if np.isfinite(registered) else np.nan,
                matched_gain_pct=improvement(sera, control),
                budget_met=absolute <= rf_abs * (1 + budget / 100) + 1e-10,
                sera_gain_vs_rf_pct=improvement(sera, rf_sera), mae_change_vs_rf_pct=-improvement(absolute, rf_abs),
                sera_gain_vs_static_pct=improvement(sera, static_sera),
                mae_change_vs_static_pct=-improvement(absolute, static_abs),
                mae_rare=np.abs(prediction[truth] - y[truth]).mean() if truth.any() else np.nan,
                common_mae_vs_rf_pct=-improvement(np.abs(prediction[common] - y[common]).sum(),
                                                  np.abs(rf[common] - y[common]).sum()),
                corrected_fraction=chosen.mean(), rare_fraction=truth.mean(),
                rare_share_of_corrected=truth[chosen].mean() if chosen.any() else np.nan,
                dominates_calibrated_fixed=(sera <= fix_sera + tol_s and absolute <= fix_abs + tol_a)
                and (sera < fix_sera - tol_s or absolute < fix_abs - tol_a),
                dominated_by_calibrated_fixed=(fix_sera <= sera + tol_s and fix_abs <= absolute + tol_a)
                and (fix_sera < sera - tol_s or fix_abs < absolute - tol_a)))
    return rows, curve


def analyze(output, datasets, n_folds, families, design, pilot_audit):
    policies = pd.read_csv(output / "policies.csv").set_index(["dataset", "key", "fold"])
    all_oof = pd.read_csv(output / "oof.csv.gz")
    rng = np.random.default_rng(PERMUTATION_SEED)
    detail, tasks, placebo, folds_out = [], [], [], []
    primary_key = f"{PRIMARY[0]}_{PRIMARY[1]}"
    for dataset in datasets:
        blocks = [pd.read_csv(output / f"{dataset}_{fold}.csv.gz", float_precision="round_trip") for fold in range(n_folds)]
        df = pd.concat(blocks, ignore_index=True)
        if df.row.duplicated().any():
            raise ValueError("Outer-test rows appear more than once.")
        rows, curve = detail_rows(dataset, df, ARMS, BUDGETS, lambda a, b: f"{a}_{b}", lambda b: f"G0_{b}")
        detail.extend(rows)
        truth = df.phi.to_numpy() >= RARE
        task = task_features(all_oof[all_oof.dataset.eq(dataset)], len(df))
        test_aucs = [auc(truth, df[f"score_G{i}"]) for i in (1, 2, 3)]
        task.update({"dataset": dataset, "test_rare": int(truth.sum()),
                     **{f"auc_test_G{i}": v for i, v in enumerate(test_aucs, 1)},
                     "auc_delta_G3": test_aucs[2] - task["auc_oof_G3"]})
        tasks.append(task)
        for j, block in enumerate(blocks):
            for budget in BUDGETS:
                for arm in ARMS:
                    sera, ab = loss(block.y.to_numpy(), block.phi.to_numpy(), block[f"{arm}_{budget}"].to_numpy())
                    folds_out.append({"dataset": dataset, "fold": j, "arm": arm, "budget": budget,
                                      "sera": sera, "mae": ab / len(block), "n": len(block)})
        for draw in range(PERMUTATIONS):
            sera = absolute = 0.
            for j, block in enumerate(blocks):
                p = policies.loc[(dataset, primary_key, j)]
                score = rng.permutation(block.score_G3.to_numpy())
                pred = mix(block.rf.to_numpy(), block.static.to_numpy(), p.a * (score >= p.tau))
                se, ab = loss(block.y.to_numpy(), block.phi.to_numpy(), pred)
                sera += se
                absolute += ab
            control, _, _ = extended_matched(curve, absolute)
            placebo.append({"dataset": dataset, "draw": draw, "matched_gain_pct": improvement(sera, control)})
    tasks = pd.DataFrame(tasks)
    detail = pd.DataFrame(detail)
    table = summarize(detail, families)
    table["outside_fixed_mae_range"] = [int(detail[(detail.arm == r.arm) & (detail.budget == r.budget)]
                                            .outside_fixed_mae_range.sum()) for r in table.itertuples()]
    table["median_registered_definition"] = [detail[(detail.arm == r.arm) & (detail.budget == r.budget)]
                                                 .matched_gain_registered_pct.median() for r in table.itertuples()]
    primary = table[(table.arm == PRIMARY[0]) & (table.budget == PRIMARY[1])].iloc[0]
    null = pd.DataFrame(placebo)
    null_medians = null.groupby("draw").matched_gain_pct.median()
    pperm = (1 + (null_medians >= primary.matched_gain_pct).sum()) / (1 + len(null_medians))
    null_median = float(null_medians.median())
    subset = detail[(detail.arm == PRIMARY[0]) & (detail.budget == PRIMARY[1])]
    criteria = {"practical_gain": bool(primary.matched_gain_pct >= 1), "wins": bool(primary.wins >= 20),
                "posterior": bool(primary.bayes_win >= .9), "positive_lower_ci": bool(primary.ci_low > 0),
                "mae_budget": bool(primary.budget_met >= 27),
                "placebo": bool(abs(null_median) <= .5 and pperm <= .05)}
    for name, data in (("e2b_test_by_fold", pd.DataFrame(folds_out)), ("e2b_by_dataset", detail),
                       ("e2b_comparisons", table), ("placebo_by_dataset", null)):
        data.to_csv(output / f"{name}.csv", index=False)
    meta = registered_e3(tasks, detail, families, output) if n_folds == 5 else {}
    audit = {"auc_test_minus_oof_G3_median": float(tasks.auc_delta_G3.median()),
             "flagged_datasets": tasks.loc[tasks.auc_delta_G3.gt(.10), "dataset"].tolist(),
             "all_folds_reconstructed": True, "endpoints_pass": True,
             "target_mutation_test": pilot_audit}
    atomic_json(output / "audit.json", audit)
    summary = {"round": "E2b post hoc exploratory", "test_folds": len(datasets) * n_folds,
               "evaluations": len(datasets) * n_folds * len(BUDGETS) * len(ARMS),
               "primary": json.loads(primary.to_json()), "criteria": criteria,
               "placebo": {"null_median": null_median, "p": float(pperm), "draws": int(len(null_medians))},
               "mechanism": {"common_mae_change_vs_rf_pct": float(subset.common_mae_vs_rf_pct.median()),
                             "corrected_fraction": float(subset.corrected_fraction.median()),
                             "rare_fraction": float(subset.rare_fraction.median()),
                             "rare_share_of_corrected": float(subset.rare_share_of_corrected.median()),
                             "test_auc_G3": float(tasks.auc_test_G3.median()),
                             "oof_auc_G3": float(tasks.auc_oof_G3.median())},
               "e3": json.loads(json.dumps(meta, default=float))}
    atomic_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    return summary


def e2_sensitivity(e2_dir, families, output):
    """Re-score the frozen E2 predictions with the extended matched metric (no refit)."""
    datasets = sorted({p.name.rsplit("_", 1)[0] for p in e2_dir.glob("*_[0-9].csv.gz")})
    rows = []
    for dataset in datasets:
        df = pd.concat([pd.read_csv(e2_dir / f"{dataset}_{f}.csv.gz", float_precision="round_trip")
                        for f in range(5)], ignore_index=True)
        r, _ = detail_rows(dataset, df, ARMS, BUDGETS, lambda a, b: f"{a}_{b}", lambda b: f"G0_{b}")
        rows.extend(r)
    detail = pd.DataFrame(rows)
    table = summarize(detail, families)
    table["outside_fixed_mae_range"] = [int(detail[(detail.arm == r.arm) & (detail.budget == r.budget)]
                                            .outside_fixed_mae_range.sum()) for r in table.itertuples()]
    table["median_registered_definition"] = [detail[(detail.arm == r.arm) & (detail.budget == r.budget)]
                                                 .matched_gain_registered_pct.median() for r in table.itertuples()]
    detail.to_csv(output / "e2_extended_by_dataset.csv", index=False)
    table.to_csv(output / "e2_extended_comparisons.csv", index=False)
    oof = pd.read_csv(e2_dir / "oof.csv.gz")
    tasks = pd.DataFrame([{**task_features(oof[oof.dataset.eq(d)], 0), "dataset": d} for d in datasets])
    sub = output / "e2_extended_e3"
    sub.mkdir(exist_ok=True)
    return table, registered_e3(tasks, detail, families, sub)


def run(source, output, freeze, pilot, e2_dir):
    design = protocol(freeze)
    original = json.loads((source / "protocol_before_execution.json").read_text())
    if original["code_sha256"] != V5_HASH:
        raise ValueError("V5 protocol checksum does not match archived engine")
    selection = PILOT if pilot else original["datasets"]
    n_folds = 1 if pilot else 5
    data = source / "dataset_source"
    manifest = json.loads((data / "source_manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "run.json", {"protocol_sha256": digest(freeze), "datasets": selection,
                                     "mode": "functional pilot" if pilot else "full", "folds": n_folds})
    oof_rows, policies, mutation = [], [], "not run in full mode; see validation/e2b_pilot/audit.json"
    for dataset in selection:
        path = data / (dataset + ".csv")
        if digest(path) != manifest["sha256"][dataset]:
            raise ValueError(f"Dataset checksum mismatch: {dataset}")
        X, y, _ = load_dataset(path)
        groups = groups_for(X)
        for fold in range(n_folds):
            folder = source / dataset / "seed_101" / f"fold_{fold:03d}"
            splits, trace, weights = read_fold(folder)
            check_partitions(splits, groups)
            relevance = json.loads((folder / "result.json").read_text())["relevance"]
            s, v, t = (splits[k] for k in ("selection", "validation", "test"))
            preds, choices, scores, rf, static, oof_scores, oof_phi, oof_static = predict(
                y[s], y[v], splits["selection_assignment"], trace, weights, relevance)
            if pilot:
                mutated = y.copy()
                mutated[t] += 1e6
                replica = predict(mutated[s], mutated[v], splits["selection_assignment"], trace, weights, relevance)
                np.testing.assert_equal(choices, replica[1])
                for key in preds:
                    np.testing.assert_array_equal(preds[key], replica[0][key])
                mutation = "passed: predictions and choices invariant to +1e6 on external targets"
            phi_test = frozen_relevance(relevance)(y[t])
            archive = pd.read_csv(folder / "predictions.csv.gz")
            np.testing.assert_array_equal(t, archive.row_index)
            for got, column in ((rf, "rf_full"), (static, "static_sera_raw"), (phi_test, "phi"), (y[t], "y_true")):
                np.testing.assert_allclose(got, archive[column], rtol=1e-10, atol=1e-12)
            for key, (a, tau) in ((k, (c["a"], c["tau"])) for k, c in choices.items()):
                if not key.startswith("G0"):
                    common = scores[:, int(key[1]) - 1] < tau
                    np.testing.assert_array_equal(preds[key][common], rf[common])
            frame = pd.DataFrame({"row": t, "y": y[t], "phi": phi_test, "rf": rf, "static": static,
                                  **dict(zip(("score_G1", "score_G2", "score_G3"), scores.T)), **preds})
            with gzip.open(output / f"{dataset}_{fold}.csv.gz", "wt", encoding="utf-8") as fh:
                frame.to_csv(fh, index=False)
            policies.extend({"dataset": dataset, "fold": fold, "key": k, **c} for k, c in choices.items())
            oof_rows.append(pd.DataFrame({"dataset": dataset, "fold": fold, "row": s, "y": y[s], "phi": oof_phi,
                                          "rf": trace["train_P"][:, 0], "static": oof_static,
                                          **dict(zip(("score_G1", "score_G2", "score_G3"), oof_scores.T))}))
        print(f"{dataset}: {n_folds} folds", flush=True)
    pd.concat(oof_rows, ignore_index=True).to_csv(output / "oof.csv.gz", index=False)
    pd.DataFrame(policies).to_csv(output / "policies.csv", index=False)
    if not pilot:
        pilot_audit = json.loads(Path("validation/e2b_pilot/audit.json").read_text())["target_mutation_test"]
        if not pilot_audit.startswith("passed"):
            raise ValueError("Pilot mutation test did not pass")
        mutation = pilot_audit + " (pilot)"
    summary = analyze(output, selection, n_folds, manifest["family_map"], design, mutation)
    if not pilot and e2_dir is not None:
        table, meta = e2_sensitivity(e2_dir, manifest["family_map"], output)
        print(table.to_string())
        print(json.dumps(meta, default=float, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--e2", type=Path, default=None)
    parser.add_argument("--pilot", action="store_true")
    a = parser.parse_args()
    run(a.source, a.output, a.freeze, a.pilot, a.e2)


if __name__ == "__main__":
    main()
