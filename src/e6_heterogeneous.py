"""E6 base-level fits and invalidation checks against the frozen E4 folds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

import e4_des_recommendation as e4
from e4_meta import basic_features, portfolio_sum

ROOT = Path(__file__).resolve().parent
E4_ARCHIVE = ROOT / "results/e4_2026-11-26_r2"
E4_PROTOCOL = ROOT / "validation/e4_r2_protocol_before_run.json"
PLAN = ROOT / "docs/PROMPT_CODEX_E6_HETEROGENEO.md"
PROTOCOL = ROOT / "validation/e6_protocol_before_run.json"
CODE = ("e6_heterogeneous.py", "e6_meta.py", "tests/test_e6.py",
        "e4_des_recommendation.py", "e4_meta.py", "e2_analysis.py")
HET = "HET5"
HOMOGENEOUS = ("RF50", "BAG50")
OOB_METHODS = ("DRS", "DESW", "DESWPHI")
BASE_PARITY = ("HET5|STATIC", "HET5|DESWPHI")
LEGACY_MARKERS = ("oracle_headroom_RF50", "oracle_headroom_BAG50")
STACKS = ("STACK_MSE", "STACK_SERA")
STRETCHED = ("STACK_SERA", "DESWPHI_PRIOR", "DESWPHI")
NEW_HET = (*STACKS, "DESWPHI_PRIOR", *(f"{method}_STRETCH" for method in STRETCHED))
NEW_PIPELINES = (*(f"{HET}|{method}" for method in NEW_HET),
                 *(f"{pool}|{method}_OOB" for pool in HOMOGENEOUS for method in OOB_METHODS))
RF = "RF50|STATIC"
MAE_CAP = 1.03
SOLVER_TOL = 1e-12
PARITY_TOL = 1e-10
HOLDOUT_LABEL = "segunda leitura, não independente"


def stack_weights(oof, y, relevance_weight, scale):
    # Center around y before scaling, using the simplex constraint sum(w) = 1.
    residuals = (oof - y[:, None]) / scale
    gram = residuals.T @ (residuals * relevance_weight[:, None])
    gram += 1e-6 * np.eye(oof.shape[1])
    # Scale the entire objective, including its penalty, without changing the optimum.
    gram /= max(1., float(np.abs(gram).max()))
    n = oof.shape[1]

    def objective(w):
        product = gram @ w
        return float(w @ product), 2 * product

    fit = minimize(objective, np.full(n, 1 / n), jac=True, method="SLSQP",
                   bounds=[(0., 1.)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                 "jac": lambda w: np.ones_like(w)}],
                   options={"ftol": SOLVER_TOL, "maxiter": 1000})
    if not fit.success or not np.isfinite(fit.x).all() or (fit.x < 0).any() or abs(fit.x.sum()-1) > 1e-10:
        raise ValueError(f"Invalid SLSQP stack solution: {fit.message}")
    return fit.x


def prior_weights(prior, local_phi_error, epsilon):
    weights = prior / (local_phi_error + epsilon)
    weights /= weights.sum(axis=1, keepdims=True)
    assert_simplex(weights)
    return weights


def assert_simplex(weights):
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Nonfinite or negative ensemble weights.")
    np.testing.assert_allclose(weights.sum(axis=-1), 1, rtol=0, atol=PARITY_TOL)


def oob_bank(pool, model, raw, y):
    """Finite entries represent predictions only from that tree's OOB rows."""
    raw = raw.astype(np.float32)
    samples = model.estimators_samples_
    features = model.estimators_features_ if pool == "BAG50" else [slice(None)] * len(samples)
    abs_error = np.full((len(y), len(samples)), np.nan)
    for m, (tree, bootstrap, cols) in enumerate(zip(model.estimators_, samples, features, strict=True)):
        oob = np.ones(len(y), dtype=bool)
        oob[bootstrap] = False
        if not oob.any():
            raise ValueError(f"{pool} tree {m} has no OOB observations.")
        prediction = tree.predict(raw[oob][:, cols], check_input=False)
        abs_error[oob, m] = np.abs(y[oob] - prediction)
        if not np.array_equal(np.isfinite(abs_error[:, m]), oob):
            raise ValueError(f"{pool} tree {m} has invalid OOB provenance.")
    return abs_error


def oob_local(bank, phi, neighbors):
    weights = 1 + 4 * phi
    local = bank[neighbors]
    present = np.isfinite(local)
    count = present.sum(axis=1)
    empty = count == 0
    absolute = np.nan_to_num(local, nan=0.)
    error = np.divide(absolute.sum(axis=1), count,
                      out=np.broadcast_to(np.nanmean(bank, axis=0), count.shape).copy(),
                      where=~empty)
    weight_sum = (present * weights[neighbors, None]).sum(axis=1)
    global_phi = np.nansum(bank * weights[:, None], axis=0) / (np.isfinite(bank).T @ weights)
    weighted = np.divide((absolute * weights[neighbors, None]).sum(axis=1), weight_sum,
                         out=np.broadcast_to(global_phi, count.shape).copy(), where=~empty)
    return error, weighted, empty.any(axis=1)


def train_predict(X_train, y_train, X_test, jaccard, legacy_markers):
    """No external targets enter this function or any fitted quantity."""
    relevance = e4.PilotRelevance(y_train)
    phi = relevance(y_train)
    epsilon = 1e-12 * relevance.scale
    bank = np.empty((len(y_train), 5))
    for fit, held in e4.splits(X_train, 3):
        imp, scale, raw, scaled = e4.fit_preprocess(X_train.iloc[fit])
        query = imp.transform(X_train.iloc[held])
        models = e4.pools_fit(raw, scaled, y_train[fit], (HET,), False, jaccard)
        bank[held] = e4.members_predict(models, query, scale.transform(query))[HET]

    imp, scale, raw, scaled = e4.fit_preprocess(X_train)
    query = imp.transform(X_test)
    query_scaled = scale.transform(query)
    models = e4.pools_fit(raw, scaled, y_train, e4.POOLS, False, jaccard)
    members = e4.members_predict(models, query, query_scaled)
    history, query_features = (raw, query) if jaccard else (scaled, query_scaled)
    test_neighbors = e4.neighbor_ids(history, query_features, jaccard)
    row_ids = np.arange(len(history))
    train_neighbors = e4.neighbor_ids(history, history, jaccard, exclude=row_ids)
    if (train_neighbors == row_ids[:, None]).any():
        raise ValueError("The training competence region contains its query row.")
    local_train = e4.local_errors(bank, y_train, phi, train_neighbors)
    local_test = e4.local_errors(bank, y_train, phi, test_neighbors)

    static = {name: stack_weights(bank, y_train, weight, relevance.scale)
              for name, weight in zip(STACKS, (np.ones_like(phi), phi), strict=True)}
    assert_simplex(np.stack(list(static.values())))
    prior = static["STACK_SERA"]
    pred = members[HET]
    fitted = {name: pred @ weight for name, weight in static.items()}
    fitted["DESWPHI_PRIOR"] = (pred * prior_weights(prior, local_test[1], epsilon)).sum(axis=1)
    aggregate_test = e4.aggregate(pred, *local_test, epsilon)
    fitted.update(STATIC=aggregate_test["STATIC"], DESWPHI=aggregate_test["DESWPHI"])
    oof = {
        "STACK_SERA": bank @ prior,
        "DESWPHI_PRIOR": (bank * prior_weights(prior, local_train[1], epsilon)).sum(axis=1),
        "DESWPHI": e4.aggregate(bank, *local_train, epsilon)["DESWPHI"],
    }
    stretch_k = {}
    for method in STRETCHED:
        name = f"{method}_STRETCH"
        k = e4.stretch_fit(y_train, oof[method], phi, relevance.center)
        fitted[name] = e4.stretch(fitted[method], relevance.center, k)
        stretch_k[f"{HET}|{name}"] = float(k)

    prediction = {f"{HET}|{name}": values for name, values in fitted.items()}
    fallback = {}
    for pool in HOMOGENEOUS:
        error_bank = oob_bank(pool, models[pool], raw, y_train)
        error, weighted, any_fallback = oob_local(error_bank, phi, test_neighbors)
        aggregated = e4.aggregate(members[pool], error, weighted, epsilon)
        prediction.update({f"{pool}|{name}_OOB": aggregated[name] for name in OOB_METHODS})
        fallback[pool] = {"queries": len(query), "queries_using_global": int(any_fallback.sum()),
                          "fraction": float(any_fallback.mean())}

    # Preserve the E4 feature groups. The two legacy homogeneous headroom markers were
    # computed from training-only E4 OOF arrays that the new OOB methods do not use.
    static_k = e4.stretch_fit(y_train, bank.mean(axis=1), phi, relevance.center)
    features = {**basic_features(scaled, y_train, phi, e4.group_ids(X_train)),
                **e4.markers({HET: bank}, y_train, phi, relevance, local_train, {HET: static_k}),
                **legacy_markers}
    info = {"weights": {f"{HET}|{name}": weight.tolist() for name, weight in static.items()},
            "stretch": stretch_k, "oob_fallback": fallback,
            "meta_features": {key: float(value) if value is not None and np.isfinite(value) else None
                              for key, value in features.items()},
            "relevance": relevance.metadata(), "n_train": len(y_train)}
    return prediction, info, relevance


def fold_predictions(X, y, ids, train, test, jaccard, legacy_markers):
    prediction, info, relevance = train_predict(X.iloc[train], y[train], X.iloc[test],
                                                jaccard, legacy_markers)
    frame = pd.DataFrame({"row": ids[test], "y": y[test], "phi": relevance(y[test]), **prediction})
    return frame, info


def assert_e4_parity(frame, archived, label):
    for col in ("row", "y", "phi"):
        np.testing.assert_array_equal(frame[col], archived[col], err_msg=f"{label}: E4 {col} mismatch")
    errors = {}
    for col in BASE_PARITY:
        if not np.isfinite(frame[col]).all():
            raise ValueError(f"{label}: nonfinite {col}")
        error = float(np.max(np.abs(frame[col] - archived[col])))
        if error > PARITY_TOL:
            raise ValueError(f"{label}: {col} differs from E4 by {error:.17g} (> {PARITY_TOL})")
        errors[col] = error
    return errors


def archive_for(phase):
    return E4_ARCHIVE / "holdout" if phase == "holdout" else E4_ARCHIVE


def fold_paths(directory, dataset, fold):
    key = f"{dataset}_{fold}"
    return directory / f"{key}.csv.gz", directory / f"{key}_choices.json"


def source_metrics(paths, frame, archived, info, spec, dataset, fold):
    label = f"{dataset}/{fold}"
    parity = assert_e4_parity(frame, archived, label)
    archived_features = info["e4_features"]
    features = info["meta_features"]
    if features.keys() != archived_features.keys():
        raise ValueError(f"{label}: E4 meta-feature schema mismatch.")
    for key, value in archived_features.items():
        found = features[key]
        if value is None or found is None:
            if value != found:
                raise ValueError(f"{label}: E4 missingness differs for {key}.")
        else:
            np.testing.assert_allclose(found, value, rtol=1e-10, atol=1e-10,
                                       err_msg=f"{label}: E4 meta-feature {key}")
    # Use the exact archived E4 feature values in the meta-model.
    info["meta_features"] = archived_features
    archive_pred, archive_choices = paths
    info.update(dataset=dataset, fold=fold, e4_parity_max_absolute=parity,
                e4_prediction_sha256=e4.sha(archive_pred), e4_choices_sha256=e4.sha(archive_choices))
    merged = archived.copy()
    for pipeline in spec["pipelines"]:
        if pipeline in frame:
            merged[pipeline] = frame[pipeline].to_numpy()
    if list(merged) != ["row", "y", "phi", *spec["pipelines"]] or not np.isfinite(merged.to_numpy()).all():
        raise ValueError(f"{label}: unexpected E6 prediction portfolio.")
    return merged


def measure_fold(dataset, fold, frame, pipelines):
    y, phi = frame.y.to_numpy(dtype=float), frame.phi.to_numpy(dtype=float)
    return [dict(dataset=dataset, fold=fold, pipeline=p,
                 **e4.measure(frame[p].to_numpy(dtype=float), y, phi)) for p in pipelines]


def run_dataset(row, output, spec, phase, fold_count):
    dataset = row.dataset
    path = e4.DATA / f"{dataset}.csv"
    if e4.sha(path) != row.sha256:
        raise ValueError(f"{dataset}: frozen data checksum differs.")
    X, y, ids = e4.load_filtered(path)
    scores, elapsed = [], []
    for fold, (train, test) in enumerate(e4.splits(X, spec["outer_splits"])):
        if fold == fold_count:
            break
        start = time.thread_time()
        archived = fold_paths(archive_for(phase) / "base", dataset, fold)
        archive_meta = json.loads(archived[1].read_text())
        if archive_meta["prediction_sha256"] != e4.sha(archived[0]):
            raise ValueError(f"{dataset}/{fold}: E4 prediction checksum mismatch.")
        old_features = archive_meta["meta_features"]
        legacy = {key: old_features[key] for key in LEGACY_MARKERS}
        frame, info = fold_predictions(X, y, ids, train, test, dataset.startswith("QSAR-TID-"), legacy)
        info["e4_features"] = old_features
        prior = pd.read_csv(archived[0], float_precision="round_trip")
        merged = source_metrics(archived, frame, prior, info, spec, dataset, fold)
        del info["e4_features"]
        pred_path, info_path = fold_paths(output / "base", dataset, fold)
        e4.write_predictions(pred_path, merged)
        info["prediction_sha256"] = e4.sha(pred_path)
        e4.atomic_json(info_path, info)
        scores.extend(measure_fold(dataset, fold, merged, spec["pipelines"]))
        elapsed.append(time.thread_time() - start)
    return scores, {"dataset": dataset, "folds": len(elapsed), "cpu_seconds": sum(elapsed)}


def audit_base(output, names, fold_count, spec, phase):
    stored = pd.read_csv(output / "base_metrics.csv", float_precision="round_trip")
    recomputed, features, fallback = [], [], []
    max_errors = dict.fromkeys(BASE_PARITY, 0.)
    row_counts = e4.input_tables().set_index("dataset").n
    for dataset in names:
        seen = set()
        for fold in range(fold_count):
            new_pred, new_choices = fold_paths(output / "base", dataset, fold)
            old_pred, old_choices = fold_paths(archive_for(phase) / "base", dataset, fold)
            info = json.loads(new_choices.read_text())
            if (info["prediction_sha256"], info["e4_prediction_sha256"], info["e4_choices_sha256"]) != (
                    e4.sha(new_pred), e4.sha(old_pred), e4.sha(old_choices)):
                raise ValueError(f"{dataset}/{fold}: failed archive provenance audit.")
            if (info["dataset"], info["fold"]) != (dataset, fold):
                raise ValueError(f"{dataset}/{fold}: fold identity changed.")
            frame = pd.read_csv(new_pred, float_precision="round_trip")
            archived = pd.read_csv(old_pred, float_precision="round_trip")
            if list(frame) != ["row", "y", "phi", *spec["pipelines"]] or not np.isfinite(frame.to_numpy()).all():
                raise ValueError(f"{dataset}/{fold}: invalid saved predictions.")
            # Check preserved original pipelines too, other than the explicit recalculations.
            preserved = [p for p in spec["e4_pipelines"] if p not in BASE_PARITY]
            np.testing.assert_array_equal(frame[preserved], archived[preserved])
            errors = assert_e4_parity(frame, archived, f"{dataset}/{fold}")
            for p in BASE_PARITY:
                max_errors[p] = max(max_errors[p], errors[p])
            count = len(frame)
            row_set = set(frame.row)
            if len(row_set) != count or seen.intersection(row_set):
                raise ValueError(f"{dataset}/{fold}: repeated external row.")
            seen.update(row_set)
            recomputed.extend(measure_fold(dataset, fold, frame, spec["pipelines"]))
            features.append({"dataset": dataset, "fold": fold, **info["meta_features"]})
            assert_simplex(np.array(list(info["weights"].values())))
            for pool, stat in info["oob_fallback"].items():
                if stat["queries"] != count or not 0 <= stat["queries_using_global"] <= count:
                    raise ValueError(f"{dataset}/{fold}: inconsistent OOB fallback accounting.")
                fallback.append(dict(dataset=dataset, fold=fold, pool=pool, **stat))
        if fold_count == 5 and len(seen) != row_counts.loc[dataset]:
            raise ValueError(f"{dataset}: incomplete external coverage.")
    rebuilt = pd.DataFrame(recomputed)
    pd.testing.assert_frame_equal(stored, rebuilt, check_dtype=False, rtol=1e-12, atol=1e-12)
    portfolio_sum(rebuilt).to_csv(output / "base_metrics_by_dataset.csv", index=False)
    pd.DataFrame(features).to_csv(output / "meta_features_by_fold.csv", index=False)
    pd.DataFrame(fallback).to_csv(output / "oob_fallback_by_fold.csv", index=False)
    result = {"metrics_reconstruction": True, "same_test_rows_targets_and_relevance_as_e4": True,
              "prediction_and_archive_hashes_match": True, "max_e4_prediction_abs_difference": max_errors,
              "datasets": len(names), "folds": len(features), "pipeline_folds": len(recomputed)}
    e4.atomic_json(output / "audit.json", result)
    return result


def run_base(output, spec, phase, jobs):
    start = time.perf_counter()
    names = spec[{"pilot": "pilot_tasks", "development": "development", "holdout": "holdout"}[phase]]
    fold_count = 1 if phase == "pilot" else spec["outer_splits"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "base").mkdir()
    e4.atomic_json(output / "run_protocol.json", {"protocol_sha256": spec["protocol_sha256"],
                                                   "phase": phase, "datasets": names, "folds": fold_count})
    records = e4.input_tables().set_index("dataset", drop=False).loc[names]
    records = records.assign(work=records.n * np.sqrt(records.p)).sort_values("work", ascending=False, kind="stable")
    results = {}
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = {executor.submit(run_dataset, row, output, spec, phase, fold_count): row.dataset
                   for row in records.itertuples(index=False)}
        for future in as_completed(futures):
            try:
                scores, result = future.result()
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                e4.atomic_json(output / "invalidation.json", {"dataset": futures[future],
                                                               "phase": phase, "error": repr(exc)})
                raise
            results[result["dataset"]] = (scores, result)
            print(f"{phase}: {len(results)}/{len(names)} bases · {result['dataset']}", flush=True)
    pd.DataFrame([score for name in names for score in results[name][0]]).to_csv(
        output / "base_metrics.csv", index=False)
    audit_base(output, names, fold_count, spec, phase)
    return {"phase": phase, "workers": jobs, "wall_seconds": time.perf_counter() - start,
            "tasks": [results[name][1] for name in names]}


def protocol_payload():
    original = e4.check_protocol(E4_PROTOCOL)
    plan = PLAN.read_text()
    section = lambda n: plan.split(f"## {n}. ", 1)[1].split(f"## {n+1}. ", 1)[0].strip()
    return {
        "experiment": "E6", "status": "pós-hoc e exploratório",
        "motivation": section(1),
        "sections_3_to_6": {str(n): section(n) for n in range(3, 7)},
        "plan_sha256": e4.sha(PLAN), "e4_protocol_sha256": e4.sha(E4_PROTOCOL),
        "code_sha256": {name: e4.sha(ROOT / name) for name in CODE},
        "versions": e4.versions(), "seed": original["seed"], "outer_splits": original["outer_splits"],
        "inner_ooF_splits": original["inner_ooF_splits"],
        "development": original["development"], "holdout": original["holdout"],
        "family_map": original["family_map"],
        "examined": [name for name in original["development"] if name in original["examined"]],
        "pilot_tasks": original["pilot_tasks"], "e4_pipelines": original["pipelines"],
        "pipelines": [*original["pipelines"], *NEW_PIPELINES],
        "holdout_label": HOLDOUT_LABEL,
        "implementation": {
            "weights": "Member order exactly as in E4; centered residuals divided by relevance scale. "
                       "Divide the entire penalized objective by max(1, max absolute Gram entry); "
                       "analytic gradient, SLSQP ftol=1e-12, maxiter=1000.",
            "oob": "Global fallback uses the mean for the same tree and error weighting as the local rule. "
                   "Count a query once per pool if any tree requires fallback.",
            "e4_features": "Recheck archived E4 features and use exact cached values; the two legacy "
                           "homogeneous OOF headroom markers are retained directly from E4.",
            "best_avg_c": "Average a pipeline's relative regret only in training datasets where it is "
                          "admissible; exclude pipelines never admissible. Tie by portfolio order.",
            "meta_targets": "Log SERA over best admissible SERA in each training task; fit all pipeline "
                            "targets on all training tasks and use predicted feasibility at decision time. "
                            "For zero denominators use E4's relative loss floor solely when fitting log targets.",
            "analysis": "Report all, not examined, <=500, >500. Positive SERA gains and negative MAE "
                        "changes indicate improvement. Weak Pareto dominance requires at least one "
                        "strict improvement with E4 numerical tie tolerances. Holm adjusts the six "
                        "descriptive SERA Wilcoxon tests within each cohort/subset.",
            "he6_3": "Flag rescued separately for each same-pool STATIC or E4-version comparison "
                     "when median SERA gain >0 and median MAE change <=0.",
        },
    }


def load_protocol(path):
    actual = json.loads(path.read_text())
    if actual != protocol_payload():
        raise ValueError("Frozen E6 protocol, code, inputs, or versions differ.")
    return {**actual, "protocol_sha256": e4.sha(path)}


def compare_pilots(first, second):
    def files(directory):
        return {str(p.relative_to(directory)): e4.sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    hashes = files(first)
    if not hashes or hashes != files(second):
        raise ValueError("The two E6 pilots differ byte for byte.")
    return hashes


def run_pilots(output, spec, jobs):
    output.mkdir(parents=True, exist_ok=False)
    first = run_base(output / "pilot_a", spec, "pilot", jobs)
    second = run_base(output / "pilot_b", spec, "pilot", jobs)
    try:
        hashes = compare_pilots(output / "pilot_a", output / "pilot_b")
    except Exception as exc:
        e4.atomic_json(output / "pilot_invalidation.json", {"error": repr(exc)})
        raise
    e4_pilot = json.loads((E4_ARCHIVE / "pilot_a_timing.json").read_text())
    e4_dev = json.loads((E4_ARCHIVE / "base_timing.json").read_text())
    ratio = sum(t["cpu_seconds"] for t in first["tasks"]) / sum(t["cpu_seconds"] for t in e4_pilot["tasks"])
    e4.atomic_json(output / "pilot_verification.json", {
        "same_files": hashes, "first": first, "second": second,
        "e4_pilot_relative_cpu": ratio, "estimated_development_base_seconds": e4_dev["wall_seconds"] * ratio,
        "estimated_development_workers": e4_dev["workers"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["register", "pilot", "development", "holdout"])
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    if args.stage == "register":
        if args.protocol.exists():
            load_protocol(args.protocol)
        else:
            e4.atomic_json(args.protocol, protocol_payload())
        return
    if args.output is None or args.jobs < 1:
        parser.error("Specify --output and a positive --jobs value.")
    spec = load_protocol(args.protocol)
    output = args.output
    if args.stage == "pilot":
        run_pilots(output, spec, args.jobs)
    elif args.stage == "development":
        if not (output / "pilot_verification.json").is_file():
            parser.error("A verified pilot is required before development.")
        e4.atomic_json(output / "development_timing.json",
                       run_base(output / "development", spec, args.stage, args.jobs))
    else:
        if not (output / "development" / "analysis_summary.json").is_file():
            parser.error("Audited development meta-analysis is required before holdout.")
        e4.atomic_json(output / "holdout_timing.json",
                       run_base(output / "holdout", spec, args.stage, args.jobs))


if __name__ == "__main__":
    main()
