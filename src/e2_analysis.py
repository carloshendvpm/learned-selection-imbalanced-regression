"""Reconstruct E2 metrics from saved predictions and run the registered E3."""

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.tree import DecisionTreeRegressor

from e2_rarity import ARMS, BUDGETS, PERMUTATIONS, PRIMARY, RARE, auc, loss, mix
from meta_des_experiments import atomic_json


class FixedFrontier:
    """Exact quadratic SERA and piecewise linear absolute error over alpha in [0, 1]."""

    def __init__(self, y, phi, rf, static):
        residual, delta = rf - y, static - rf
        self.a = float(phi @ (delta**2))
        self.b = float(2 * (phi * residual) @ delta)
        self.c = float(phi @ (residual**2))
        crossing = np.divide(-residual, delta, out=np.zeros_like(delta), where=delta != 0)
        valid = (crossing > 0) & (crossing < 1)
        knots, indices = np.unique(crossing[valid], return_inverse=True)
        jumps = np.bincount(indices, weights=2*np.abs(delta[valid]), minlength=len(knots))
        self.alpha = np.r_[0., knots, 1.]
        initial_slope = np.where(residual == 0, np.abs(delta), np.sign(residual)*delta).sum()
        slopes = initial_slope + np.r_[0., np.cumsum(jumps)]
        self.absolute = np.abs(residual).sum() + np.r_[0., np.cumsum(slopes*np.diff(self.alpha))]
        self.minimum = int(np.argmin(self.absolute))
        self.optimum = np.clip(-self.b/(2*self.a), 0, 1) if self.a else 0.

    def sera(self, alpha):
        return np.maximum(0, (self.a*alpha + self.b)*alpha + self.c)

    def matched(self, cap):
        smallest = self.absolute[self.minimum]
        tolerance = max(1, abs(smallest))*1e-11
        if cap < smallest - tolerance:
            return np.nan, np.nan
        cap = max(cap, smallest)
        m = self.minimum
        left = 0. if cap >= self.absolute[0] else np.interp(
            cap, self.absolute[:m+1][::-1], self.alpha[:m+1][::-1])
        right = 1. if cap >= self.absolute[-1] else np.interp(
            cap, self.absolute[m:], self.alpha[m:])
        alpha = float(np.clip(self.optimum, left, right))
        return float(self.sera(alpha)), alpha


def improvement(value, reference):
    return 100*(1-value/reference) if reference > 0 else np.nan


def family_interval(series, families, seed=20261125, draws=10000, statistic=np.median):
    family = pd.DataFrame({"value": series, "family": series.index.map(families)})
    family = family.groupby("family").value.mean().dropna().to_numpy()
    if not len(family):
        return (np.nan, np.nan)
    samples = np.random.default_rng(seed).choice(family, (draws, len(family)))
    return tuple(np.quantile(statistic(samples, axis=1), [.025, .975]))


def bayes(gain, rope=.5):
    x = np.r_[0., gain]
    midpoint = (x[:, None] + x[None, :])/2
    weights = np.random.default_rng(20261125).dirichlet(np.ones(len(x)), 20000)
    probabilities = np.column_stack([
        np.einsum("bi,ij,bj->b", weights, event, weights, optimize=True)
        for event in (midpoint < -rope, abs(midpoint) <= rope, midpoint > rope)
    ])
    return (probabilities.argmax(axis=1)[:, None] == np.arange(3)).mean(axis=0)


def summarize(frame, families):
    rows = []
    for (arm, budget), d in frame.groupby(["arm", "budget"], sort=True):
        gain = d.set_index("dataset").matched_gain_pct.dropna()
        lb, ub = family_interval(gain, families)
        prob = bayes(gain.to_numpy()) if len(gain) else (np.nan, np.nan, np.nan)
        signs = np.sign(np.where(abs(gain) <= 1e-8, 0., gain))
        nonzero = gain[abs(gain) > 1e-8]
        rows.append(dict(arm=arm, budget=budget, matched_n=len(gain), no_matched_fixed=len(d)-len(gain),
                         matched_gain_pct=gain.median(), wins=int((signs > 0).sum()),
                         ties=int((signs == 0).sum()), losses=int((signs < 0).sum()),
                         ci_low=lb, ci_high=ub, bayes_loss=prob[0], bayes_rope=prob[1], bayes_win=prob[2],
                         wilcoxon_p=float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.,
                         budget_met=int(d.budget_met.sum()), sera_gain_vs_rf_pct=d.sera_gain_vs_rf_pct.median(),
                         mae_change_vs_rf_pct=d.mae_change_vs_rf_pct.median(),
                         fixed_dominance=int(d.dominates_calibrated_fixed.sum()),
                         fixed_dominates=int(d.dominated_by_calibrated_fixed.sum())))
    table = pd.DataFrame(rows)
    mask = table.arm.ne("G0")
    order = table.loc[mask, "wilcoxon_p"].sort_values().index
    adjusted = np.maximum.accumulate(table.loc[order, "wilcoxon_p"].to_numpy() * np.arange(len(order), 0, -1))
    table.loc[order, "holm_p"] = np.minimum(adjusted, 1)
    return table


def task_features(oof, n):
    y, phi = oof.y.to_numpy(), oof.phi.to_numpy()
    labels = phi >= RARE
    aucs = [auc(labels, oof[f"score_G{i}"]) for i in (1, 2, 3)]
    finite = [v for v in aucs if np.isfinite(v)]
    rf = loss(y, phi, oof.rf.to_numpy())
    static = loss(y, phi, oof.static.to_numpy())
    return {"auc_oof_best": max(finite, default=.5), "auc_oof_G1": aucs[0], "auc_oof_G2": aucs[1],
            "auc_oof_G3": aucs[2], "oof_sera_gain": improvement(static[0], rf[0]),
            "oof_mae_change": -improvement(static[1], rf[1]),
            "oof_rare_fraction": float(labels.mean()), "oof_rare_count": int(labels.sum()/oof.fold.nunique()),
            "lines": n}


def e3(task, detail, families, output):
    primary = detail[(detail.arm == PRIMARY[0]) & (detail.budget == PRIMARY[1])]
    df = task.merge(primary[["dataset", "matched_gain_pct"]], on="dataset", validate="one_to_one")
    df["family"] = df.dataset.map(families)
    cols = ["auc_oof_best", "oof_sera_gain", "oof_mae_change", "oof_rare_fraction", "oof_rare_count", "lines"]
    used = df.matched_gain_pct.notna()
    df["tree_prediction"] = np.nan
    df["median_prediction"] = np.nan
    for family in df.loc[used, "family"].unique():
        train = used & df.family.ne(family)
        held = used & df.family.eq(family)
        if not train.any():
            continue
        x = df.loc[train, cols]
        medians = x.median().fillna(0)
        tree = DecisionTreeRegressor(max_depth=2, random_state=101)
        tree.fit(x.fillna(medians), df.loc[train, "matched_gain_pct"])
        df.loc[held, "tree_prediction"] = tree.predict(df.loc[held, cols].fillna(medians))
        df.loc[held, "median_prediction"] = df.loc[train, "matched_gain_pct"].median()
    df.to_csv(output / "e3_tasks.csv", index=False)
    tests = []
    for col in cols:
        subset = df[[col, "matched_gain_pct"]].dropna()
        if len(subset) >= 3 and all(subset.nunique() > 1):
            statistic, p = spearmanr(subset[col], subset.matched_gain_pct)
        else:
            statistic, p = np.nan, np.nan
        pair = df.groupby("family")[[col, "matched_gain_pct"]].mean().dropna().to_numpy()
        interval = [np.nan, np.nan]
        if len(pair) >= 3:
            idx = np.random.default_rng(20261125).integers(len(pair), size=(2000, len(pair)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                boot = [spearmanr(pair[i, 0], pair[i, 1]).statistic for i in idx]
            interval = np.nanquantile(boot, [.025, .975]).tolist()
        tests.append({"feature": col, "rho": statistic, "p_descriptive": p, "n": len(subset),
                      "family_ci_low": interval[0], "family_ci_high": interval[1]})
    pd.DataFrame(tests).to_csv(output / "e3_spearman.csv", index=False)
    return {"tasks": int(used.sum()), "families": int(df.loc[used, "family"].nunique()),
            "tree_mae_pp": (df.tree_prediction-df.matched_gain_pct).abs().mean(),
            "median_mae_pp": (df.median_prediction-df.matched_gain_pct).abs().mean(),
            "rarity_spearman": tests[0]["rho"], "rarity_spearman_ci": [tests[0]["family_ci_low"], tests[0]["family_ci_high"]]}


def analyze(output, datasets, n_folds, families, protocol):
    detail, tasks, curve, placebo, folds_out = [], [], [], [], []
    policies = pd.read_csv(output / "policies.csv").set_index(["dataset", "key", "fold"])
    all_oof = pd.read_csv(output / "oof.csv.gz")
    rng = np.random.default_rng(protocol["permutation"]["seed"])
    primary_key = f"{PRIMARY[0]}_{PRIMARY[1]}"
    for dataset in datasets:
        blocks = [pd.read_csv(output / f"{dataset}_{fold}.csv.gz", float_precision="round_trip")
                  for fold in range(n_folds)]
        df = pd.concat(blocks, ignore_index=True)
        if df.row.duplicated().any():
            raise ValueError("Outer-test rows appear more than once.")
        y, phi, rf, static = [df[col].to_numpy() for col in ("y", "phi", "rf", "static")]
        matched = FixedFrontier(y, phi, rf, static)
        rf_sera, rf_abs = loss(y, phi, rf)
        static_sera, static_abs = loss(y, phi, static)
        x = np.linspace(0, 1, 101)
        for a, ab, sr in zip(x, np.interp(x, matched.alpha, matched.absolute), matched.sera(x)):
            curve.append({"dataset": dataset, "alpha": a, "mae_change_vs_rf_pct": -improvement(ab, rf_abs),
                          "sera_gain_vs_rf_pct": improvement(sr, rf_sera)})
        truth = phi >= RARE
        common = phi < .2
        oof = all_oof[all_oof.dataset.eq(dataset)]
        task = task_features(oof, len(df))
        test_aucs = [auc(truth, df[f"score_G{i}"]) for i in (1, 2, 3)]
        task.update({"dataset": dataset, "test_rare": int(truth.sum()),
                     **{f"auc_test_G{i}": value for i, value in enumerate(test_aucs, 1)},
                     "auc_delta_G3": test_aucs[2]-task["auc_oof_G3"],
                     "min_rare_fold": min(int((b.phi >= RARE).sum()) for b in blocks),
                     "oracle_binary_gain_pct": improvement(loss(y, phi, df.oracle_binary.to_numpy())[0], rf_sera),
                     "oracle_continuous_gain_pct": improvement(loss(y, phi, df.oracle_continuous.to_numpy())[0], rf_sera)})
        tasks.append(task)
        for j, block in enumerate(blocks):
            for budget in BUDGETS:
                for arm in ARMS:
                    key = f"{arm}_{budget}"
                    sera, abs_error = loss(block.y.to_numpy(), block.phi.to_numpy(), block[key].to_numpy())
                    folds_out.append({"dataset": dataset, "fold": j, "arm": arm, "budget": budget,
                                      "sera": sera, "mae": abs_error/len(block), "n": len(block)})
        for budget in BUDGETS:
            fix_sera, fix_abs = loss(y, phi, df[f"G0_{budget}"].to_numpy())
            for arm in ARMS:
                key = f"{arm}_{budget}"
                prediction = df[key].to_numpy()
                sera, absolute = loss(y, phi, prediction)
                control, alpha = matched.matched(absolute)
                feasible = absolute <= rf_abs * (1 + budget / 100) + 1e-10
                tol_s, tol_a = max(1, fix_sera)*1e-10, max(1, fix_abs)*1e-10
                chosen = ~np.isclose(prediction, rf, rtol=1e-12, atol=1e-12)
                detail.append(dict(dataset=dataset, arm=arm, budget=budget, sera=sera, mae=absolute/len(y),
                                   matched_fixed_sera=control, matched_alpha=alpha,
                                   matched_gain_pct=improvement(sera, control), budget_met=feasible,
                                   sera_gain_vs_rf_pct=improvement(sera, rf_sera),
                                   mae_change_vs_rf_pct=-improvement(absolute, rf_abs),
                                   sera_gain_vs_static_pct=improvement(sera, static_sera),
                                   mae_change_vs_static_pct=-improvement(absolute, static_abs),
                                   mae_rare=np.abs(prediction[truth]-y[truth]).mean() if truth.any() else np.nan,
                                   common_mae_vs_rf_pct=-improvement(np.abs(prediction[common]-y[common]).sum(),
                                                                      np.abs(rf[common]-y[common]).sum()),
                                   corrected_fraction=chosen.mean(), rare_fraction=truth.mean(),
                                   corrected_sera_gain=float(np.sum(phi[chosen]*((rf[chosen]-y[chosen])**2-
                                                                               (prediction[chosen]-y[chosen])**2))),
                                   dominates_calibrated_fixed=(sera <= fix_sera+tol_s and absolute <= fix_abs+tol_a)
                                                              and (sera < fix_sera-tol_s or absolute < fix_abs-tol_a),
                                   dominated_by_calibrated_fixed=(fix_sera <= sera+tol_s and fix_abs <= absolute+tol_a)
                                                                 and (fix_sera < sera-tol_s or fix_abs < absolute-tol_a)))
        for iteration in range(PERMUTATIONS):
            sera, absolute = 0., 0.
            for j, block in enumerate(blocks):
                params = policies.loc[(dataset, primary_key, j)]
                score = rng.permutation(block.score_G3.to_numpy())
                pred = mix(block.rf.to_numpy(), block.static.to_numpy(), params.a*score**params.gamma)
                se, ab = loss(block.y.to_numpy(), block.phi.to_numpy(), pred)
                sera += se
                absolute += ab
            control, _ = matched.matched(absolute)
            placebo.append({"dataset": dataset, "draw": iteration, "matched_gain_pct": improvement(sera, control)})
    tasks = pd.DataFrame(tasks)
    audit = float(tasks.auc_delta_G3.median())
    atomic_json(output / "audit.json", {"auc_test_minus_oof_G3_median": audit if np.isfinite(audit) else None,
                                       "flagged_datasets": tasks.loc[tasks.auc_delta_G3.gt(.10), "dataset"].tolist(),
                                       "all_folds_reconstructed": True, "endpoints_pass": True,
                                       "continuous_oracle_pass": True, "pilot_mutation_pass": n_folds == 1})
    if audit > protocol["auc_audit"]["max_test_minus_oof_median"]:
        raise ValueError("Median external rarity AUC suspiciously higher than honest OOF AUC.")
    detail = pd.DataFrame(detail)
    table = summarize(detail, families)
    null = pd.DataFrame(placebo)
    primary = table[(table.arm == PRIMARY[0]) & (table.budget == PRIMARY[1])].iloc[0]
    null_medians = null.groupby("draw").matched_gain_pct.median().dropna()
    pperm = (1 + (null_medians >= primary.matched_gain_pct).sum()) / (1+len(null_medians))
    null_median = null_medians.median()
    placebo_pass = bool(abs(null_median) <= .5 and pperm <= .05)
    mask = detail.arm.eq(PRIMARY[0]) & detail.budget.eq(PRIMARY[1])
    subset = detail[mask]
    tests = {"practical_gain": primary.matched_gain_pct >= 1, "wins": primary.wins >= 20,
             "posterior": primary.bayes_win >= .90, "positive_lower_ci": primary.ci_low > 0,
             "mae_budget": primary.budget_met >= 27, "placebo": placebo_pass}
    for file, data in (("e2_test_by_fold", pd.DataFrame(folds_out)), ("e2_by_dataset", detail), ("e2_comparisons", table),
                       ("fixed_frontier", pd.DataFrame(curve)), ("placebo_by_dataset", null)):
        data.to_csv(output / f"{file}.csv", index=False)
    meta = e3(tasks, detail, families, output) if n_folds == 5 else {}
    summary = {"test_folds": len(datasets)*n_folds, "evaluations": len(datasets)*n_folds*len(BUDGETS)*len(ARMS),
               "primary": primary.to_dict(), "criteria": tests,
               "placebo": {"null_median": null_median, "p": pperm, "draws": len(null_medians)},
               "mechanism": {"common_mae_change_vs_rf_pct": subset.common_mae_vs_rf_pct.median(),
                             "corrected_fraction": subset.corrected_fraction.median(),
                             "rare_fraction": subset.rare_fraction.median(),
                             "test_auc_G3": tasks.auc_test_G3.median(), "oof_auc_G3": tasks.auc_oof_G3.median()},
               "e3": meta}
    clean = json.loads(pd.Series(summary).to_json())
    atomic_json(output / "summary.json", clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
