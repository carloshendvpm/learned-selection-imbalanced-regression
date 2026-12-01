"""Fit and audit the E7 relevance-region experts on the archived E4 splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

import e4_des_recommendation as e4
from e4_des_recommendation import (RARE, SEED, fit_preprocess, input_tables, inverse_weights,
                                   local_errors, members_predict, neighbor_ids, pools_fit, splits)
from e4_meta import portfolio_sum
from e6_heterogeneous import (E4_ARCHIVE, E4_PROTOCOL, assert_simplex, fold_paths, stack_weights)
from meta_des_experiments import PilotRelevance, atomic_json

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "docs/PROMPT_CODEX_E7_ESPECIALISTAS_RELEVANCIA.md"
PROTOCOL = ROOT / "validation/e7_protocol_before_run.json"
E6_ARCHIVE = ROOT / "results/e6_2026-11-26"
E6_PROTOCOL = ROOT / "validation/e6_protocol_before_run.json"
CODE = ("e7_relevance_experts.py", "e7_analysis.py", "tests/test_e7.py", "e4_des_recommendation.py",
        "e4_meta.py", "e6_heterogeneous.py", "e6_meta.py", "meta_des_experiments.py", "e2_analysis.py")
PRE_RUN_INVALIDATION = ROOT / "validation/e7_pre_run_invalidation.json"
HELD_LABEL = "leitura parcialmente independente"
POOL_NAMES = ("EXPM", "EXPP")
REGIONS = ("baixo", "centro", "alto")
HET_MEMBERS = ("RF", "ExtraTrees", "HistGradientBoosting", "KNN", "Ridge")
MASS_RULES = ("PI_KNN", "Z_KNN", "PI_RF", "Z_RF")
EXPERT_RULES = (*MASS_RULES, "ROUTE", "STACK_SERA", "DESWPHI", "MEAN")
ARCHIVED = ("HET5|STACK_SERA", "HET5|STRETCH")
BASELINES = ("RF", "RF_PHI", "RF_W", "REBAGG_B", *ARCHIVED)
PIPELINES = (*BASELINES, *(f"{pool}|{rule}" for pool in POOL_NAMES for rule in EXPERT_RULES))
TOL = 1e-10


def masks(y, phi, center):
    return np.column_stack((phi * (y < center), 1 - phi, phi * (y > center)))


def competence(history, query, jaccard, exclude=None):
    idx = neighbor_ids(history, query, jaccard=jaccard, exclude=exclude, k=7)
    if exclude is not None and (idx == exclude[:, None]).any():
        raise ValueError("A training query appeared in its own competence region.")
    return idx


def forest():
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=1)


def fit_weighted(raw, y, weight):
    positive = weight > 0
    if not positive.any():
        raise ValueError("A weighted forest has no positive training rows.")
    selected = weight[positive]
    # Explicit unit weights would switch scikit-learn to a different bootstrap sampler.
    sample_weight = None if np.all(selected == 1.) else selected
    return forest().fit(raw[positive], y[positive], sample_weight=sample_weight)


def expert_predictions(raw, y, weights, query, active):
    return np.column_stack([fit_weighted(raw, y, weights[:, j]).predict(query) for j in active])


def rebagg(raw, y, phi, query):
    rare = np.flatnonzero(phi >= RARE)
    normal = np.flatnonzero(phi < RARE)
    if not len(rare) or not len(normal):
        raise ValueError("REBAGG_B requires both rare and normal training rows.")
    rng = np.random.default_rng(SEED)
    members = []
    for _ in range(50):
        selected = np.r_[rng.choice(rare, len(y) // 2, replace=True),
                         rng.choice(normal, len(y) // 2, replace=True)]
        tree = DecisionTreeRegressor(min_samples_leaf=2, random_state=SEED)
        members.append(tree.fit(raw[selected], y[selected]).predict(query))
    return np.column_stack(members).mean(axis=1)


def normalized_mixture(members, score, rf):
    if not np.isfinite(score).all() or (score < 0).any():
        raise ValueError("Invalid relevance mass scores.")
    total = score.sum(axis=1)
    fallback = total == 0
    weights = np.divide(score, total[:, None], out=np.zeros_like(score), where=~fallback[:, None])
    # Treat the global RF as a fallback member for the simplex check.
    assert_simplex(np.column_stack((weights, fallback)))
    prediction = np.einsum("ij,ij->i", members, weights)
    prediction[fallback] = rf[fallback]
    return prediction, weights, fallback


def summarize_weights(weights, indexes):
    summary = {REGIONS[j]: {"mean": float(weights[:, k].mean()), "sd": float(weights[:, k].std())}
               for k, j in enumerate(indexes)}
    return summary


def mass_rf(raw, query, targets, required):
    """Fit one scalar mass regressor per region and reuse it across expert pools."""
    estimates = np.zeros((len(query), len(REGIONS)))
    for j in required:
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=SEED, n_jobs=1)
        estimates[:, j] = model.fit(raw, targets[:, j]).predict(query).clip(min=0.)
    return estimates


def train_predict(X_train, y, X_test, jaccard):
    """Keep all modeling and weighting independent of external outcomes."""
    relevance = PilotRelevance(y)
    phi = relevance(y)
    h = masks(y, phi, relevance.center)
    assert_simplex(h)
    z = phi[:, None] * h
    pool_weights = dict(zip(POOL_NAMES, (h, z), strict=True))
    support = {pool: (weight >= .05).sum(axis=0) for pool, weight in pool_weights.items()}
    active = {pool: np.flatnonzero(count >= 5) for pool, count in support.items()}
    if not all(len(a) for a in active.values()):
        raise ValueError(f"An external expert pool is empty: {support}")

    imp, scale, raw, scaled = fit_preprocess(X_train)
    query = imp.transform(X_test)
    query_scaled = scale.transform(query)
    fitted = pools_fit(raw, scaled, y, ("HET5",), False, jaccard)
    het = members_predict(fitted, query, query_scaled)["HET5"]
    rf = het[:, HET_MEMBERS.index("RF")]
    pred = {"RF": rf, "RF_PHI": fit_weighted(raw, y, phi).predict(query),
            "RF_W": fit_weighted(raw, y, 1 + 4 * phi).predict(query),
            "REBAGG_B": rebagg(raw, y, phi, query)}
    members = {"HET5": het}
    history, points = (raw, query) if jaccard else (scaled, query_scaled)
    neighbors = competence(history, points, jaccard)
    required = sorted({j for indices in active.values() for j in indices})
    scores = {"PI_KNN": h[neighbors].mean(axis=1), "Z_KNN": z[neighbors].mean(axis=1),
              "PI_RF": mass_rf(raw, query, h, required), "Z_RF": mass_rf(raw, query, z, required)}
    banks = {pool: np.empty((len(y), len(indices))) for pool, indices in active.items()}
    filled = np.zeros(len(y), dtype=bool)
    for fit, held in splits(X_train, 3):
        inner_imp, _, inner_raw, _ = fit_preprocess(X_train.iloc[fit])
        inner_query = inner_imp.transform(X_train.iloc[held])
        for pool, indices in active.items():
            banks[pool][held] = expert_predictions(inner_raw, y[fit], pool_weights[pool][fit],
                                                   inner_query, indices)
        if filled[held].any():
            raise ValueError("An inner OOF row was written more than once.")
        filled[held] = True
    if not filled.all():
        raise ValueError("The inner OOF banks are incomplete.")

    dynamic, stack, fallback = {}, {}, {}
    for pool, indices in active.items():
        pool_predictions = expert_predictions(raw, y, pool_weights[pool], query, indices)
        members[pool] = pool_predictions
        for rule, score in scores.items():
            key = f"{pool}|{rule}"
            guess, weights, use_rf = normalized_mixture(pool_predictions, score[:, indices], rf)
            pred[key] = guess
            dynamic[key] = summarize_weights(weights, indices)
            fallback[key] = {"queries": len(rf), "count": int(use_rf.sum()), "fraction": float(use_rf.mean())}
        routes = masks(rf, relevance(rf), relevance.center)[:, indices].argmax(axis=1)
        pred[f"{pool}|ROUTE"] = pool_predictions[np.arange(len(rf)), routes]
        stacking = stack_weights(banks[pool], y, phi, relevance.scale)
        assert_simplex(stacking)
        pred[f"{pool}|STACK_SERA"] = pool_predictions @ stacking
        stack[pool] = {REGIONS[j]: float(w) for j, w in zip(indices, stacking, strict=True)}
        _, error = local_errors(banks[pool], y, phi, neighbors)
        des = inverse_weights(error, 1e-12 * relevance.scale)
        assert_simplex(des)
        pred[f"{pool}|DESWPHI"] = (pool_predictions * des).sum(axis=1)
        dynamic[f"{pool}|DESWPHI"] = summarize_weights(des, indices)
        pred[f"{pool}|MEAN"] = pool_predictions.mean(axis=1)

    if any(not np.isfinite(x).all() for x in (*pred.values(), *members.values())):
        raise ValueError("Nonfinite pipeline or expert predictions.")
    info = {"n_train": len(y), "relevance": relevance.metadata(),
            "expert_support": {pool: dict(zip(REGIONS, map(int, count), strict=True))
                               for pool, count in support.items()},
            "active_experts": {pool: [REGIONS[j] for j in indices] for pool, indices in active.items()},
            "weights_by_query_summary": dynamic, "stacking_weights": stack, "fallback": fallback}
    return pred, members, info, relevance


def fold_predictions(X, y, ids, train, test, jaccard, cached):
    pred, members, info, relevance = train_predict(X.iloc[train], y[train], X.iloc[test], jaccard)
    raw_members = {}
    for pool, values in members.items():
        names = HET_MEMBERS if pool == "HET5" else info["active_experts"][pool]
        raw_members.update({f"member:{pool}:{name}": col
                            for name, col in zip(names, values.T, strict=True)})
    pred.update({name: cached[name].to_numpy(dtype=float) for name in ARCHIVED})
    if not all(np.isfinite(col).all() for col in pred.values()):
        raise ValueError("Nonfinite pipeline predictions.")
    frame = pd.DataFrame({"row": ids[test], "y": y[test], "phi": relevance(y[test]),
                          **{name: pred[name] for name in PIPELINES}, **raw_members})
    return frame, info


def oracle_bounds(members, y, phi):
    hard = float(phi @ ((members - y[:, None]) ** 2).min(axis=1))
    convex = e4.sera(y, np.clip(y, members.min(axis=1), members.max(axis=1)), phi)
    if not (np.isfinite(hard) and np.isfinite(convex)) or convex > hard + TOL * max(1., hard):
        raise ValueError(f"Oracle bound inversion: L_conv={convex:.17g}, L_hard={hard:.17g}.")
    return hard, convex


def archives(phase, dataset, fold):
    e4_root = E4_ARCHIVE / "holdout" if phase == "holdout" else E4_ARCHIVE
    e6_root = E6_ARCHIVE / ("holdout" if phase == "holdout" else "development")
    return (fold_paths(e4_root / "base", dataset, fold), fold_paths(e6_root / "base", dataset, fold))


def read_archive(paths, columns):
    pred, choices = paths
    saved = json.loads(choices.read_text())
    digest = e4.sha(pred)
    if saved["prediction_sha256"] != digest:
        raise ValueError(f"Invalid input provenance: {pred}.")
    return pd.read_csv(pred, usecols=columns, float_precision="round_trip"), digest


def parity(frame, old4, old6):
    for col in ("row", "y", "phi"):
        np.testing.assert_array_equal(frame[col], old4[col], err_msg=f"Mismatch with E4 {col}")
        np.testing.assert_array_equal(frame[col], old6[col], err_msg=f"Mismatch with E6 {col}")
    for col in ARCHIVED:
        np.testing.assert_array_equal(frame[col], old6[col], err_msg=f"Mismatch with E6 {col}")


def measure(frame, dataset, fold, info):
    y, phi = frame.y.to_numpy(dtype=float), frame.phi.to_numpy(dtype=float)
    scores = [dict(dataset=dataset, fold=fold, pipeline=name,
                   **e4.measure(frame[name].to_numpy(dtype=float), y, phi)) for name in PIPELINES]
    bounds = []
    for pool in ("HET5", *POOL_NAMES):
        members = HET_MEMBERS if pool == "HET5" else info["active_experts"][pool]
        names = [f"member:{pool}:{m}" for m in members]
        hard, convex = oracle_bounds(frame[names].to_numpy(dtype=float), y, phi)
        stack_name = f"{pool}|STACK_SERA"
        stack_sera = e4.sera(y, frame[stack_name].to_numpy(dtype=float), phi)
        bounds.append(dict(dataset=dataset, fold=fold, pool=pool, l_hard=hard,
                           l_conv=convex, stack_sera=stack_sera))
    return scores, bounds


def run_dataset(dataset, digest, output, phase, fold_count):
    start = time.process_time()
    source = e4.DATA / f"{dataset}.csv"
    if e4.sha(source) != digest:
        raise ValueError(f"Frozen input hash differs: {dataset}.")
    X, y, ids = e4.load_filtered(source)
    scores, bounds = [], []
    with threadpool_limits(1):
        for fold, (train, test) in enumerate(splits(X, 5)):
            if fold == fold_count:
                break
            e4_paths, e6_paths = archives(phase, dataset, fold)
            old4, h4 = read_archive(e4_paths, ["row", "y", "phi"])
            old6, h6 = read_archive(e6_paths, ["row", "y", "phi", *ARCHIVED])
            for frame in (old4, old6):
                np.testing.assert_array_equal(ids[test], frame.row, err_msg=f"{dataset}/{fold} row mismatch")
                np.testing.assert_array_equal(y[test], frame.y, err_msg=f"{dataset}/{fold} target mismatch")
            frame, info = fold_predictions(X, y, ids, train, test, dataset.startswith("QSAR-TID-"), old6)
            parity(frame, old4, old6)
            measures, oracle = measure(frame, dataset, fold, info)
            scores.extend(measures)
            bounds.extend(oracle)
            pred_path, info_path = fold_paths(output / "base", dataset, fold)
            e4.write_predictions(pred_path, frame)
            atomic_json(info_path, {**info, "dataset": dataset, "fold": fold,
                                    "prediction_sha256": e4.sha(pred_path), "e4_sha256": h4, "e6_sha256": h6})
    return scores, bounds, time.process_time() - start


def validate_choices(info, query_count):
    for pool, active in info["active_experts"].items():
        eligible = [j for j in REGIONS if info["expert_support"][pool][j] >= 5]
        if not active or active != eligible:
            raise ValueError("Expert support does not match the recorded pool.")
        assert_simplex(np.array([info["stacking_weights"][pool][j] for j in active]))
        for rule in MASS_RULES:
            label = f"{pool}|{rule}"
            fb = info["fallback"][label]
            if fb["queries"] != query_count or not 0 <= fb["count"] <= query_count:
                raise ValueError("Invalid fallback counts.")
            np.testing.assert_allclose(fb["fraction"], fb["count"] / query_count, rtol=0, atol=TOL)
            w = info["weights_by_query_summary"][label]
            if set(w) != set(active) or any(v["mean"] < 0 or v["sd"] < 0 for v in w.values()):
                raise ValueError("Invalid weight summary.")
            np.testing.assert_allclose(sum(v["mean"] for v in w.values()) + fb["fraction"],
                                       1, rtol=0, atol=TOL)


def audit_base(output, names, phase, fold_count, manifest):
    metrics = pd.read_csv(output / "base_metrics.csv", float_precision="round_trip")
    oracle = pd.read_csv(output / "oracle_bounds.csv", float_precision="round_trip")
    rebuilt, bounds, fallback, discard = [], [], [], []
    for dataset in names:
        seen = set()
        for fold in range(fold_count):
            pred_path, info_path = fold_paths(output / "base", dataset, fold)
            info = json.loads(info_path.read_text())
            if info["prediction_sha256"] != e4.sha(pred_path) or (info["dataset"], info["fold"]) != (dataset, fold):
                raise ValueError(f"Saved E7 fold provenance differs: {dataset}/{fold}.")
            frame = pd.read_csv(pred_path, float_precision="round_trip")
            e4_paths, e6_paths = archives(phase, dataset, fold)
            old4, h4 = read_archive(e4_paths, ["row", "y", "phi"])
            old6, h6 = read_archive(e6_paths, ["row", "y", "phi", *ARCHIVED])
            if (info["e4_sha256"], info["e6_sha256"]) != (h4, h6):
                raise ValueError("Examined E4 or E6 archives changed.")
            parity(frame, old4, old6)
            member_cols = [f"member:{pool}:{name}" for pool, names_p in
                           {"HET5": HET_MEMBERS, **info["active_experts"]}.items() for name in names_p]
            if list(frame) != ["row", "y", "phi", *PIPELINES, *member_cols] or not np.isfinite(frame.to_numpy()).all():
                raise ValueError("Saved E7 predictions are nonfinite or incomplete.")
            ids = set(frame.row)
            if len(ids) != len(frame) or seen.intersection(ids):
                raise ValueError(f"Repeated E7 external row: {dataset}/{fold}.")
            seen.update(ids)
            validate_choices(info, len(frame))
            m, o = measure(frame, dataset, fold, info)
            rebuilt.extend(m)
            bounds.extend(o)
            fallback.extend(dict(dataset=dataset, fold=fold, pipeline=p, **row)
                            for p, row in info["fallback"].items())
            discard.extend(dict(dataset=dataset, fold=fold, pool=pool, region=j,
                                support=count, discarded=j not in info["active_experts"][pool])
                           for pool, supports in info["expert_support"].items()
                           for j, count in supports.items())
        if fold_count == 5 and len(seen) != manifest.at[dataset, "n"]:
            raise ValueError(f"Incomplete E7 row coverage: {dataset}.")
    rebuilt = pd.DataFrame(rebuilt)
    pd.testing.assert_frame_equal(metrics, rebuilt, check_dtype=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(oracle, pd.DataFrame(bounds), check_dtype=False, rtol=1e-12, atol=1e-12)
    portfolio_sum(rebuilt).to_csv(output / "base_metrics_by_dataset.csv", index=False)
    pd.DataFrame(fallback).to_csv(output / "fallback_by_fold.csv", index=False)
    pd.DataFrame(discard).to_csv(output / "expert_support_by_fold.csv", index=False)
    atomic_json(output / "audit.json", {"datasets": len(names), "folds": len(names) * fold_count,
        "pipeline_folds_reconstructed": len(rebuilt), "oracle_pool_folds_reconstructed": len(bounds),
        "same_e4_e6_rows_targets_and_relevance": True, "same_archived_e6_predictions": True,
        "oracle_order_verified": True, "all_predictions_finite": True, "weights_verified": True})


def cohort_names(spec, phase):
    names = spec[{"pilot": "pilot_tasks", "development": "development", "holdout": "holdout"}[phase]]
    if len(names) != len(set(names)) or (phase != "holdout" and set(names) & set(spec["holdout"])):
        raise ValueError("Development or pilot contains a reserved or repeated dataset.")
    return names


def run_base(output, spec, phase, jobs):
    names = cohort_names(spec, phase)
    nfolds = 1 if phase == "pilot" else 5
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    (output / "base").mkdir()
    atomic_json(output / "run_protocol.json", {"protocol_sha256": spec["protocol_sha256"],
                                               "phase": phase, "datasets": names, "folds": nfolds})
    manifest = input_tables().set_index("dataset")
    rows = manifest.loc[names].copy()
    order = (rows.n * np.sqrt(rows.p)).sort_values(ascending=False, kind="stable").index
    results = {}
    with ProcessPoolExecutor(max_workers=min(jobs, len(names))) as executor:
        tasks = {executor.submit(run_dataset, ds, rows.at[ds, "sha256"], output, phase, nfolds): ds
                 for ds in order}
        for future in as_completed(tasks):
            ds = tasks[future]
            try:
                results[ds] = future.result()
            except Exception as exc:
                for pending in tasks:
                    pending.cancel()
                atomic_json(output / "invalidation.json", {"phase": phase, "dataset": ds, "error": repr(exc)})
                raise
            print(f"{phase}: {len(results)}/{len(names)} bases · {ds}", flush=True)
    pd.DataFrame([row for ds in names for row in results[ds][0]]).to_csv(output / "base_metrics.csv", index=False)
    pd.DataFrame([row for ds in names for row in results[ds][1]]).to_csv(output / "oracle_bounds.csv", index=False)
    try:
        audit_base(output, names, phase, nfolds, manifest)
    except Exception as exc:
        atomic_json(output / "invalidation.json", {"phase": phase, "stage": "audit", "error": repr(exc)})
        raise
    return {"phase": phase, "workers": min(jobs, len(names)), "wall_seconds": time.perf_counter() - start,
            "tasks": [{"dataset": ds, "cpu_seconds": results[ds][2]} for ds in names]}


def protocol_payload():
    e4_spec = e4.check_protocol(E4_PROTOCOL)
    e6_spec = json.loads(E6_PROTOCOL.read_text())
    if e6_spec["e4_protocol_sha256"] != e4.sha(E4_PROTOCOL):
        raise ValueError("E6 used another E4 protocol.")
    for key in ("development", "holdout", "family_map", "pilot_tasks", "seed", "outer_splits", "inner_ooF_splits"):
        if e6_spec[key] != e4_spec[key]:
            raise ValueError(f"E4 and E6 protocol mismatch in {key}.")
    plan = PLAN.read_text()

    def section(n):
        return plan.split(f"## {n}. ", 1)[1].split(f"## {n + 1}. ", 1)[0].strip()

    return {
        "experiment": "E7", "status": "pós-hoc e exploratório",
        "sections_1_3_4_5": {str(n): section(n) for n in (1, 3, 4, 5)},
        "plan_sha256": e4.sha(PLAN), "e4_protocol_sha256": e4.sha(E4_PROTOCOL),
        "e6_protocol_sha256": e4.sha(E6_PROTOCOL),
        "code_sha256": {name: e4.sha(ROOT / name) for name in CODE},
        "pre_run_invalidation_sha256": e4.sha(PRE_RUN_INVALIDATION),
        "versions": e4.versions(),
        **{k: e6_spec[k] for k in ("family_map", "development", "holdout", "examined",
                                   "pilot_tasks", "seed", "outer_splits", "inner_ooF_splits")},
        "pipelines": list(PIPELINES), "holdout_label": HELD_LABEL,
        "implementation": {
            "unit_weights": "Authorized before registration and pilot after the RF parity check failed. "
                            "After filtering zero-weight rows, pass sample_weight=None for exact unit weights "
                            "to reproduce the unweighted scikit-learn bootstrap.",
            "support": "Select active experts once per outer training fold from count(weight >= .05) >= 5. "
                       "Use those expert identities across all three inner fits, each on its own positive-weight rows. "
                       "An empty positive-weight subset in any active inner fit is an invalidation.",
            "rf_mass": "One scalar RF for each target family and region, shared across pools that use that region.",
            "fallback": "For zero mass, expert weights are zero and the global RF has weight one. "
                        "Weight summaries include zeros in these queries. ROUTE maximizes masks among active experts.",
            "rebagg": "Each bag draws floor(n/2) with replacement from each training stratum, with PCG64 "
                      "seeded by SEED and trees all seeded with SEED.",
            "analysis": "Raw median SERA and MAE for HE7-2. Two Holm families of six paired Wilcoxon "
                        "tests, one per metric. Secondary portfolio Holm uses SERA gain across its 35 pairs. "
                        "Pair dominance uses E4 numerical tie tolerances and weak Pareto dominance.",
            "he7_3": "Bayes ROPE of 0.5% classifies the comparison by the highest posterior category. "
                     "Break ties in favor of equivalence and then Z_RF.",
            "decision": "On all development datasets, SEGUIR-DES if every HE7-1 clause passes and "
                        "the posterior category is Z_KNN; SEGUIR-agregação if HE7-1 passes otherwise. "
                        "TROCA if all three SERA comparisons meet P and IC thresholds and median MAE "
                        "ratio exceeds 1.03. PARAR otherwise. Holdout does not set the decision.",
        },
    }


def load_protocol(path):
    actual = json.loads(path.read_text())
    if actual != protocol_payload():
        raise ValueError("Frozen E7 protocol, input, runtime or code differs.")
    return {**actual, "protocol_sha256": e4.sha(path)}


def match_pilots(first, second):
    def hashes(root):
        return {str(f.relative_to(root)): e4.sha(f) for f in sorted(root.rglob("*")) if f.is_file()}

    a = hashes(first)
    if not a or a != hashes(second):
        raise ValueError("E7 pilots have different files or hashes.")
    return a


def run_pilots(output, spec, jobs):
    output.mkdir(parents=True, exist_ok=False)
    a = run_base(output / "pilot_a", spec, "pilot", jobs)
    b = run_base(output / "pilot_b", spec, "pilot", jobs)
    try:
        hashes = match_pilots(output / "pilot_a", output / "pilot_b")
    except Exception as exc:
        atomic_json(output / "pilot_invalidation.json", {"error": repr(exc)})
        raise
    old_dev = json.loads((E6_ARCHIVE / "development_timing.json").read_text())
    old_pilot = json.loads((E6_ARCHIVE / "pilot_verification.json").read_text())["second"]
    ratio = sum(r["cpu_seconds"] for r in a["tasks"]) / sum(r["cpu_seconds"] for r in old_pilot["tasks"])
    estimated_cpu = sum(r["cpu_seconds"] for r in old_dev["tasks"]) * ratio
    atomic_json(output / "pilot_verification.json", {
        "first": a, "second": b, "same_files": hashes,
        "estimated_development_cpu_seconds": estimated_cpu,
        "estimated_development_wall_seconds": old_dev["wall_seconds"] * ratio,
        "estimated_development_method": "E6 full development wall time scaled by E7/E6 matched pilot CPU.",
    })


def check_development_registration(output, spec):
    receipt = json.loads((output / "development_registration.json").read_text())
    if receipt["protocol_sha256"] != spec["protocol_sha256"]:
        raise ValueError("Development registration uses a different protocol.")
    for name, digest in receipt["file_sha256"].items():
        if e4.sha(output / name) != digest:
            raise ValueError(f"Registered development artifact changed: {name}")
    return receipt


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
            atomic_json(args.protocol, protocol_payload())
        return
    if args.output is None or args.jobs < 1:
        parser.error("Specify --output and a positive --jobs.")
    spec = load_protocol(args.protocol)
    if args.stage == "pilot":
        run_pilots(args.output, spec, args.jobs)
    else:
        if args.stage == "holdout":
            check_development_registration(args.output, spec)
        else:
            pilot = json.loads((args.output / "pilot_verification.json").read_text())
            if pilot["same_files"] != match_pilots(args.output / "pilot_a", args.output / "pilot_b"):
                raise ValueError("Verified pilot files changed.")
        timing = run_base(args.output / args.stage, spec, args.stage, args.jobs)
        atomic_json(args.output / f"{args.stage}_timing.json", timing)


if __name__ == "__main__":
    main()
