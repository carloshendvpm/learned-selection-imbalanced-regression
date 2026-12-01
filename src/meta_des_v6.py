"""Selective prediction correction under an empirical MAE budget.

Reuse the frozen V5 expert predictions and double-exclusion history banks.
All fitting and calibration take place within the outer training split.
"""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from meta_des_experiments import PilotRelevance, atomic_json, evaluate, load_dataset
from meta_des_v4 import groups_for, versions
from meta_des_v5 import CODE_HASH as V5_HASH, digest


STATIC = "static_sera_raw"
FIXED = "fixed_budget"
SERA = "selective_sera"
JOINT = "selective_budget"
METHODS = (STATIC, "fixed_matched", FIXED, SERA, JOINT, "dynamic_correction",
           "rf_full", "oracle_matched")
FEATURES = ("anchor_location", "predicted_relevance", "signed_shift", "absolute_shift",
            "expert_spread", "neighbor_distance", "local_sera_gain", "local_mae_cost",
            "local_gain_spread")


@dataclass(frozen=True)
class Protocol:
    intensity: float = 0.5
    mae_budget: float = 0.01
    ridge_penalty_per_row: float = 0.05
    fixed_grid: tuple = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
    cost_grid: tuple = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    practical_gain_pct: float = 2.0
    effect_model: str = "direct"


def effects(y, anchor, corrected, relevance):
    """Positive benefit reduces weighted squared loss, positive cost raises MAE."""
    before = np.abs(anchor - y) / relevance.scale
    after = np.abs(corrected - y) / relevance.scale
    return relevance(y) * (before**2 - after**2), after - before


def effect_rates(y, anchor, corrected, relevance):
    """Factor the two effects by the signed and absolute proposed shift."""
    residual = (y - anchor) / relevance.scale
    shift = (corrected - anchor) / relevance.scale
    numerator = shift - 2 * residual
    denominator = np.abs(residual - shift) + np.abs(residual)
    cost_rate = np.divide(np.sign(shift) * numerator, denominator,
                          out=np.zeros_like(shift), where=denominator > 0)
    return -relevance(y) * numerator, np.clip(cost_rate, -1, 1)


def expected_effects(model, features, protocol):
    prediction = model.predict(features)
    if protocol.effect_model == "factorized":
        shift = features[:, FEATURES.index("signed_shift")]
        benefit_rate, cost_rate = prediction.T
        return np.column_stack((shift * benefit_rate, np.abs(shift) * np.clip(cost_rate, -1, 1)))
    return prediction


def context(pool, bank, history_y, neighbors, distance, weights, relevance, intensity):
    anchor = pool @ weights
    shift = intensity * (pool[:, 3] - anchor)
    corrected = anchor + shift
    local_pool = bank[neighbors]
    local_anchor = local_pool @ weights
    local_corrected = local_anchor + intensity * (local_pool[..., 3] - local_anchor)
    benefit, cost = effects(history_y[neighbors], local_anchor, local_corrected, relevance)
    proximity = 1.0 / (1.0 + distance)
    proximity /= proximity.sum(axis=1, keepdims=True)
    local_gain = (proximity * benefit).sum(axis=1)
    features = np.column_stack((
        (anchor - relevance.center) / relevance.scale,
        relevance(anchor),
        shift / relevance.scale,
        np.abs(shift) / relevance.scale,
        pool.std(axis=1) / relevance.scale,
        (proximity * distance).sum(axis=1),
        local_gain,
        (proximity * cost).sum(axis=1),
        np.sqrt((proximity * (benefit - local_gain[:, None])**2).sum(axis=1)),
    ))
    if not np.isfinite(features).all():
        raise ValueError("Non-finite paired meta-features.")
    return anchor, corrected, features


def fit_meta(y, assignment, trace, protocol):
    """Each meta-row uses a bank, anchor and relevance fitted without its fold."""
    features = np.empty((len(y), len(FEATURES)))
    targets = np.empty((len(y), 2))
    neighbors = trace["train_neighbor_ids"]
    target_function = effect_rates if protocol.effect_model == "factorized" else effects
    for fold, weights in enumerate(trace["anchor_weights"]):
        held = assignment == fold
        if not held.any() or np.any(assignment[neighbors[held]] == fold):
            raise ValueError("Invalid meta-fold or neighbor from the held-out fold.")
        relevance = PilotRelevance(y[~held])
        anchor, corrected, features[held] = context(
            trace["train_P"][held], trace["historical_banks"][fold], y,
            neighbors[held], trace["train_distances"][held], weights, relevance, protocol.intensity,
        )
        np.testing.assert_allclose(anchor, trace["train_anchor"][held], rtol=1e-10, atol=1e-12)
        targets[held] = np.column_stack(target_function(y[held], anchor, corrected, relevance))
    if not np.array_equal(np.unique(assignment), np.arange(len(trace["anchor_weights"]))):
        raise ValueError("The assignment does not match the cached honest banks.")
    model = make_pipeline(StandardScaler(), Ridge(alpha=len(y) * protocol.ridge_penalty_per_row))
    return model.fit(features, targets)


def calibration_score(y, anchor, prediction, relevance, budget):
    gain, cost = effects(y, anchor, prediction, relevance)
    anchor_mae = np.mean(np.abs(y - anchor)) / relevance.scale
    mean_cost = float(cost.mean())
    return {
        "gain": float(gain.mean()),
        "mae_change_pct": float(100 * mean_cost / anchor_mae) if anchor_mae else None,
        "feasible": bool(mean_cost <= anchor_mae * (budget + 1e-10)),
    }


def best_policy(options, y, anchor, relevance, budget, enforce_budget=True):
    """The first option is no correction. Ties keep the simpler earlier choice."""
    best = None
    for parameter, prediction in options:
        score = calibration_score(y, anchor, prediction, relevance, budget)
        if enforce_budget and not score["feasible"]:
            continue
        if best is None or score["gain"] > best["gain"] + 1e-12:
            best = {"parameter": parameter, **score}
    if best is None:
        raise ValueError("Missing feasible no-correction option.")
    return best


def apply_policy(anchor, corrected, effects_prediction, penalty):
    if penalty is None:
        return anchor
    benefit, cost = effects_prediction.T
    return np.where(benefit - penalty * cost > 0, corrected, anchor)


def fit_and_predict(y, splits, trace, weights, protocol):
    selection, validation, outer_train = (splits[key] for key in ("selection", "validation", "outer_train"))
    target = y[selection]
    relevance = PilotRelevance(target)
    model = fit_meta(target, splits["selection_assignment"], trace, protocol)
    va, vc, vz = context(
        trace["validation_P"], trace["train_P"], target, trace["validation_neighbor_ids"],
        trace["validation_distances"], weights, relevance, protocol.intensity,
    )
    validation_effects = expected_effects(model, vz, protocol)
    no_correction = [(None, va)]
    raw_options = [(lam, apply_policy(va, vc, validation_effects, lam)) for lam in protocol.cost_grid]
    fixed_options = [(alpha, va + alpha * (trace["validation_P"][:, 3] - va))
                     for alpha in protocol.fixed_grid]
    chosen = {
        SERA: best_policy(no_correction + raw_options[:1], y[validation], va, relevance,
                          protocol.mae_budget, enforce_budget=False),
        JOINT: best_policy(no_correction + raw_options, y[validation], va, relevance, protocol.mae_budget),
        FIXED: best_policy(fixed_options, y[validation], va, relevance, protocol.mae_budget),
    }
    outer_y = y[outer_train]
    test_pool = trace["test_P"]
    ta, tc, tz = context(
        test_pool, trace["final_bank"], outer_y, trace["test_neighbor_ids"], trace["test_distances"],
        weights, PilotRelevance(outer_y), protocol.intensity,
    )
    test_effects = expected_effects(model, tz, protocol)
    predictions = {STATIC: ta, "fixed_matched": tc,
                   FIXED: ta + chosen[FIXED]["parameter"] * (test_pool[:, 3] - ta)}
    predictions.update({method: apply_policy(ta, tc, test_effects, chosen[method]["parameter"])
                        for method in (SERA, JOINT)})
    return predictions, chosen, relevance


def read_fold(folder):
    with np.load(folder / "traces.npz") as data:
        names = ("train_P", "train_anchor", "anchor_weights", "historical_banks", "validation_P",
                 "test_P", "final_bank")
        names += tuple(f"{split}_{feature}"
                       for split in ("train", "validation", "test")
                       for feature in ("neighbor_ids", "distances"))
        trace = {name: data[name] for name in names}
    with np.load(folder / "splits.npz") as data:
        splits = {name: data[name] for name in
                  ("selection", "validation", "outer_train", "test", "selection_assignment")}
    weights = np.asarray(json.loads((folder / "result.json").read_text())["static_weights"])
    return splits, trace, weights


def check_partitions(splits, groups):
    selection, validation, train, test = (splits[key] for key in
                                         ("selection", "validation", "outer_train", "test"))
    np.testing.assert_array_equal(np.sort(np.concatenate((selection, validation))), np.sort(train))
    np.testing.assert_array_equal(np.sort(np.concatenate((train, test))), np.arange(len(groups)))
    for left, right in ((train, test), (selection, validation)):
        if np.intersect1d(groups[left], groups[right]).size:
            raise ValueError("A predictor group was split across partitions.")
    assignment = splits["selection_assignment"]
    group_folds = np.unique(np.column_stack((groups[selection], assignment)), axis=0)
    if len(group_folds) != len(np.unique(groups[selection])):
        raise ValueError("A predictor group was split across meta-folds.")


def evaluate_fold(folder, splits, trace, weights, y, protocol, rare_threshold):
    predictions, chosen, relevance = fit_and_predict(y, splits, trace, weights, protocol)
    test = splits["test"]
    evaluation_y = y[test]
    archived = pd.read_csv(folder / "predictions.csv.gz", float_precision="round_trip")
    np.testing.assert_array_equal(archived.row_index, test)
    np.testing.assert_allclose(archived.y_true, evaluation_y, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(archived.phi, relevance(evaluation_y), rtol=1e-10, atol=1e-12)
    anchor = predictions[STATIC]
    np.testing.assert_allclose(archived[STATIC], anchor, rtol=1e-10, atol=1e-12)
    predictions.update({name: archived[name].to_numpy() for name in ("dynamic_correction", "rf_full")})
    corrected = predictions["fixed_matched"]
    gain, _ = effects(evaluation_y, anchor, corrected, relevance)
    predictions["oracle_matched"] = np.where(gain > 0, corrected, anchor)
    anchor_mae = evaluate(evaluation_y, anchor, relevance, rare_threshold)["mae"]
    rows = []
    for name in METHODS:
        prediction = predictions[name]
        score = evaluate(evaluation_y, prediction, relevance, rare_threshold)
        choice = chosen.get(name, {})
        rows.append({"method": name, **score, "changed_fraction": float(np.mean(prediction != anchor)),
                     "test_mae_budget_violation": score["mae"] > anchor_mae * (1 + protocol.mae_budget + 1e-10),
                     "calibration_parameter": choice.get("parameter"),
                     "calibration_gain": choice.get("gain"),
                     "calibration_mae_change_pct": choice.get("mae_change_pct"),
                     "calibration_budget_met": choice.get("feasible")})
    return rows


def comparisons(results, families, protocol):
    columns = ["sera_scaled", "mae", "mae_rare", "changed_fraction", "test_mae_budget_violation"]
    grouped = results.groupby(["dataset", "method"])[columns].mean()
    wide = grouped.unstack("method")
    anchor_mae = wide["mae"][STATIC]
    details = []
    for candidate, baseline in ((JOINT, FIXED), (JOINT, STATIC), (JOINT, SERA),
                                (JOINT, "fixed_matched"), (JOINT, "dynamic_correction"),
                                (JOINT, "rf_full"), (FIXED, STATIC), (SERA, STATIC),
                                ("oracle_matched", STATIC)):
        previous = wide["sera_scaled"][baseline]
        current = wide["sera_scaled"][candidate]
        tied = np.isclose(previous, current, rtol=1e-10, atol=1e-12)
        delta = (previous - current).mask(tied, 0.0)
        rare_ref = wide["mae_rare"][baseline].replace(0, np.nan)
        mae = wide["mae"][candidate]
        budget_met = mae <= anchor_mae * (1 + protocol.mae_budget + 1e-10)
        gain_pct = 100 * delta / previous.replace(0, np.nan)
        details.append(pd.DataFrame({
            "dataset": wide.index, "family": wide.index.map(families), "method": candidate,
            "baseline": baseline, "sera_gain_pct": gain_pct, "wins_sera": delta > 0,
            "ties_sera": tied, "mae_budget_met": budget_met,
            "mae_change_vs_anchor_pct": 100 * (mae - anchor_mae) / anchor_mae.replace(0, np.nan),
            "rare_mae_change_pct": 100 * (wide["mae_rare"][candidate] - rare_ref) / rare_ref,
            "changed_fraction": wide["changed_fraction"][candidate],
            "budget_violation_fraction": wide["test_mae_budget_violation"][candidate],
        }).reset_index(drop=True))
    detail = pd.concat(details, ignore_index=True)
    estimates = []
    rng = np.random.default_rng(101)
    for (method, baseline), frame in detail.groupby(["method", "baseline"], sort=False):
        family_gain = frame.groupby("family")["sera_gain_pct"].mean().dropna().to_numpy()
        if family_gain.size:
            medians = np.median(rng.choice(family_gain, (4000, len(family_gain)), replace=True), axis=1)
            lower, upper = np.quantile(medians, (0.025, 0.975))
        else:
            lower = upper = np.nan
        estimates.append({
            "method": method, "baseline": baseline, "datasets": len(frame), "families_with_gain": len(family_gain),
            "wins": int(frame.wins_sera.sum()), "ties": int(frame.ties_sera.sum()),
            "losses": int((~frame.wins_sera & ~frame.ties_sera).sum()),
            "median_sera_gain_pct": frame.sera_gain_pct.median(),
            "median_family_gain_pct": np.median(family_gain) if family_gain.size else np.nan,
            "family_bootstrap_95_lower_pct": lower, "family_bootstrap_95_upper_pct": upper,
            "median_mae_change_vs_anchor_pct": frame.mae_change_vs_anchor_pct.median(),
            "median_rare_mae_change_pct": frame.rare_mae_change_pct.median(),
            "datasets_meeting_mae_budget": int(frame.mae_budget_met.sum()),
            "wins_meeting_mae_budget": int((frame.wins_sera & frame.mae_budget_met).sum()),
            "practical_wins_meeting_mae_budget": int(((frame.sera_gain_pct >= protocol.practical_gain_pct) &
                                                       frame.mae_budget_met).sum()),
            "mean_test_budget_violation_fraction": frame.budget_violation_fraction.mean(),
            "mean_changed_fraction": frame.changed_fraction.mean(),
        })
    return grouped.reset_index(), detail, pd.DataFrame(estimates)


def run(source, output, protocol, datasets=None, max_folds=None):
    source_protocol_path = source / "protocol_before_execution.json"
    source_protocol = json.loads(source_protocol_path.read_text())
    if source_protocol["code_sha256"] != V5_HASH:
        raise ValueError("V5 source protocol does not match the archived code.")
    source_config = source_protocol["source_config"]
    if source_config["outer_seeds"] != [101]:
        raise ValueError("Expected the frozen V5 archive with outer seed 101.")
    all_datasets = source_protocol["datasets"]
    datasets = all_datasets if datasets is None else datasets
    if len(set(datasets)) != len(datasets) or set(datasets) - set(all_datasets):
        raise ValueError("Datasets must be unique and present in the V5 source protocol.")
    n_folds = source_config["n_splits"]
    if max_folds is not None:
        if not 1 <= max_folds <= n_folds:
            raise ValueError(f"max-folds must be between 1 and {n_folds}.")
        n_folds = max_folds
    source_data = source / "dataset_source"
    manifest_path = source_data / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "protocol_before_execution.json", {
        "version": "v6.1" if protocol.effect_model == "factorized" else "v6.0",
        "code_sha256": digest(__file__), "source_protocol_sha256": digest(source_protocol_path),
        "dataset_manifest_sha256": digest(manifest_path), "versions": versions(), "datasets": datasets,
        "seed": 101, "folds_per_dataset": n_folds, "methods": METHODS, "features": FEATURES,
        "primary_comparison": [JOINT, FIXED], "parameters": asdict(protocol),
        "status": "exploratory reanalysis of datasets previously used to develop V5",
    })
    rows = []
    for dataset in datasets:
        file = source_data / f"{dataset}.csv"
        if digest(file) != manifest["sha256"][dataset]:
            raise ValueError(f"Dataset checksum mismatch: {dataset}")
        X, y, _ = load_dataset(file)
        groups = groups_for(X)
        for fold in range(n_folds):
            folder = source / dataset / "seed_101" / f"fold_{fold:03d}"
            splits, trace, weights = read_fold(folder)
            check_partitions(splits, groups)
            rows.extend({"dataset": dataset, "fold": fold, **row}
                        for row in evaluate_fold(folder, splits, trace, weights, y, protocol,
                                                 source_config["relevance_threshold"]))
        print(f"{dataset}: {n_folds} folds avaliados", flush=True)
    results = pd.DataFrame(rows)
    metrics, details, estimates = comparisons(results, manifest["family_map"], protocol)
    for filename, table in (("metrics_by_fold", results), ("metrics_by_dataset", metrics),
                            ("comparisons_by_dataset", details), ("comparisons", estimates)):
        table.to_csv(output / f"{filename}.csv", index=False)
    primary = estimates.iloc[0]
    summary = {
        "datasets": len(datasets), "folds": n_folds * len(datasets), "evaluations": len(results),
        "primary": json.loads(primary.to_json()), "source_audit": "partition, labels, relevance and static prediction",
    }
    atomic_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Full V5 archive with traces.npz.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--datasets", nargs="+", help="Optional functional subset.")
    parser.add_argument("--max-folds", type=int, help="Optional functional fold limit.")
    parser.add_argument("--effect-model", choices=("direct", "factorized"), default="direct")
    args = parser.parse_args()
    run(args.source, args.output, Protocol(effect_model=args.effect_model), args.datasets, args.max_folds)


if __name__ == "__main__":
    main()
