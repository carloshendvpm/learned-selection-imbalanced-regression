"""Out-of-fold DES regression portfolio and dataset preparation for E4."""

import argparse
import gzip
import hashlib
import io
import json
import time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from joblib import Parallel, delayed, cpu_count
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    BaggingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from meta_des_experiments import PilotRelevance, atomic_json, load_dataset, versions
from meta_des_v4 import groups_for
from run_ijcnn_replication import checked_cohort

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/meta_ir"
MANIFEST = ROOT / "validation/e4_dataset_manifest.csv"
FAMILIES = ROOT / "validation/e4_family_map.csv"
PROTOCOL = ROOT / "validation/e4_protocol_before_run.json"
SEED = 101
RARE = .8
POOLS = ("RF50", "BAG50", "HET5")
AGGREGATIONS = ("STATIC", "DRS", "DEST", "DESW", "DESWPHI")
CODE = ("e4_des_recommendation.py", "e4_meta.py", "tests/test_e4.py")
REUSED = ("meta_des_experiments.py", "meta_des_v4.py", "e2_analysis.py", "run_ijcnn_replication.py")


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def known_family(name):
    low = name.lower()
    for prefix, label in (("qsar-tid-", "QSAR"), ("fri_c", "friedman"), ("kdd_coil_", "kdd_coil"),
                          ("chscase_census", "chscase_census"), ("analcatdata_apnea", "analcatdata_apnea"),
                          ("sleuth_", "sleuth")):
        if low.startswith(prefix):
            return label
    if low in {f"a{i}" for i in range(1, 8)}:
        return "algae"
    if low in {"cpu", "cpu_act", "cpu_small", "machinecpu"}:
        return "cpu"
    return name


def load_filtered(path):
    """Reuse the loader, handling the requested nonfinite-target filter first."""
    raw = pd.read_csv(path, na_values=["?", "NA", "NaN"])
    target = pd.to_numeric(raw.iloc[:, 0], errors="raise").to_numpy(dtype=float)
    kept = np.isfinite(target)
    if kept.all() and len(target) >= 20 and np.unique(target).size >= 2:
        X, y, _ = load_dataset(path)
    else:
        X = raw.iloc[kept, 1:].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
        y = target[kept]
    return X, y, np.flatnonzero(kept)


def eligibility(y):
    if len(y) < 100:
        return "fewer_than_100_finite_targets", None
    if np.unique(y).size < 2:
        return "constant_target", 0
    rare = int(np.count_nonzero(PilotRelevance(y)(y) >= RARE))
    return ("eligible" if rare >= 5 else "fewer_than_5_rare"), rare


def prepare(snapshot):
    ijcnn = json.loads((ROOT / "validation/ijcnn_protocol_before_new_data.json").read_text())
    roster = checked_cohort(ijcnn, ROOT / "validation/ijcnn_roster.csv", snapshot)
    frozen_rows = roster.set_index("dataset").n.to_dict()
    developed = set(pd.read_csv(ROOT / "datasets_inventory.csv").dataset)
    DATA.mkdir(parents=True, exist_ok=True)
    records, family_rows, key_owner, parent = [], [], {}, {}

    def canonical(family):
        while family in parent:
            family = parent[family]
        return family

    with ZipFile(snapshot) as archive:
        members = sorted(name for name in archive.namelist()
                         if PurePosixPath(name).parent.name == "data" and name.endswith(".csv"))
        if len(members) != 218 or len({PurePosixPath(n).stem for n in members}) != 218:
            raise ValueError("Unexpected content in the frozen Meta-IR archive.")
        for name in members:
            key = PurePosixPath(name).stem
            raw = archive.read(name)
            path = DATA / f"{key}.csv"
            digest = hashlib.sha256(raw).hexdigest()
            if path.exists():
                if sha(path) != digest:
                    raise ValueError(f"Existing dataset differs from source: {key}")
            else:
                path.write_bytes(raw)
            # Holdout predictors are touched only for the preregistered identity check.
            header = pd.read_csv(io.BytesIO(raw), nrows=0).columns
            X = pd.read_csv(io.BytesIO(raw), usecols=list(header[1:]))
            ordered = X.sort_index(axis=1).copy()
            ordered.columns = range(ordered.shape[1])
            hashed = pd.util.hash_pandas_object(ordered, index=False).to_numpy(dtype="<u8")
            fingerprint = hashlib.sha256(str(ordered.shape).encode() + np.sort(hashed).tobytes()).hexdigest()
            family = known_family(key)
            previous = key_owner.setdefault(fingerprint, family)
            a, b = sorted((canonical(family), canonical(previous)))
            if a != b:
                parent[b] = a
            family_rows.append(dict(dataset=key, family=family, predictor_sha256=fingerprint))
            if key in frozen_rows:
                status, n, rare = "reserved_holdout", frozen_rows[key], None
            else:
                _, y, _ = load_filtered(path)
                status, rare = eligibility(y)
                n = len(y)
            records.append(dict(dataset=key, sha256=digest, n=n, p=X.shape[1], rare=rare,
                                examined=key in developed, holdout=key in frozen_rows,
                                status=status, rows_source=len(X)))
    manifest = pd.DataFrame(records).sort_values("dataset")
    family_map = pd.DataFrame(family_rows).sort_values("dataset")
    family_map["family"] = family_map.family.map(canonical)
    if set(manifest[manifest.holdout].dataset) != set(frozen_rows):
        raise ValueError("Missing reserved datasets.")
    manifest.to_csv(MANIFEST, index=False)
    family_map.to_csv(FAMILIES, index=False)
    print(manifest.groupby("status").size().to_string(), flush=True)


def group_ids(X):
    if np.isfinite(X.to_numpy(dtype=float)).all():
        return groups_for(X)
    return groups_for(X.apply(lambda column: pd.factorize(column)[0]))


def splits(X, folds):
    return GroupKFold(n_splits=folds, shuffle=True, random_state=SEED).split(X, groups=group_ids(X))


def fit_preprocess(X):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(X)
    raw = imputer.transform(X)
    scale = StandardScaler().fit(raw)
    return imputer, scale, raw, scale.transform(raw)


class BinaryKNN:
    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X):
        return self.y[neighbor_ids(self.X, X, jaccard=True, k=10)].mean(axis=1)


def pools_fit(raw, scaled, y, pools, reduced, jaccard):
    fitted = {}
    if "RF50" in pools:
        fitted["RF50"] = RandomForestRegressor(n_estimators=50, min_samples_leaf=2,
                                              random_state=SEED, n_jobs=1).fit(raw, y)
    if "BAG50" in pools:
        fitted["BAG50"] = BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=2),
                                          n_estimators=50, random_state=SEED, n_jobs=1).fit(raw, y)
    configs = [
        (RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1), False),
        (ExtraTreesRegressor(n_estimators=100, random_state=SEED, n_jobs=1), False),
        (BinaryKNN(), False) if jaccard else (KNeighborsRegressor(n_neighbors=10, n_jobs=1), True),
        (Ridge(alpha=1, random_state=SEED), True),
    ]
    if not reduced:
        configs.insert(2, (HistGradientBoostingRegressor(random_state=SEED), False))
    fitted["HET5"] = [(model.fit(scaled if scale else raw, y), scale) for model, scale in configs]
    return fitted


def members_predict(models, raw, scaled):
    result = {}
    raw_tree = raw.astype(np.float32)
    for name, model in models.items():
        if name == "RF50":
            pred = [tree.predict(raw_tree, check_input=False) for tree in model.estimators_]
        elif name == "BAG50":
            pred = [tree.predict(raw_tree[:, cols], check_input=False)
                    for tree, cols in zip(model.estimators_, model.estimators_features_, strict=True)]
        else:
            pred = [learner.predict(scaled if scale else raw) for learner, scale in model]
        result[name] = np.column_stack(pred)
    return result


def neighbor_ids(history, query, jaccard=False, exclude=None, k=7):
    """Exact stable ordering by computed distance and training-row order."""
    ids = np.empty((len(query), k), dtype=np.int64)
    if len(history)-(exclude is not None) < k:
        raise ValueError("Insufficient rows for the competence region.")
    if jaccard:
        if not all(np.isin(values, (0, 1)).all() for values in (history, query)):
            raise ValueError("QSAR features are not binary after imputation.")
        history, query = history.astype(np.float32), query.astype(np.float32)
        norm_h = history.sum(axis=1)
    else:
        norm_h = np.einsum("ij,ij->i", history, history)
    for start in range(0, len(query), 128):
        q = query[start:start+128]
        pair = q @ history.T
        if jaccard:
            union = q.sum(axis=1)[:, None] + norm_h - pair
            d = np.divide(union-pair, union, out=np.zeros_like(pair), where=union > 0)
        else:
            d = np.maximum(0, np.einsum("ij,ij->i", q, q)[:, None] + norm_h - 2*pair)
        if exclude is not None:
            d[np.arange(len(q)), exclude[start:start+len(q)]] = np.inf
        ids[start:start+len(q)] = np.argsort(d, kind="stable", axis=1)[:, :k]
    return ids


def local_errors(oof, y, phi, ids):
    error = np.abs(y[:, None]-oof)[ids]
    weights = 1+4*phi[ids]
    return error.mean(axis=1), (error*weights[..., None]).sum(axis=1)/weights.sum(axis=1)[:, None]


def inverse_weights(error, epsilon):
    inverse = 1/(error+epsilon)
    return inverse/inverse.sum(axis=1, keepdims=True)


def aggregate(pred, error, weighted, epsilon):
    nearest = error.argmin(axis=1)
    selected = error <= 1.2*error.min(axis=1, keepdims=True)
    return {"STATIC": pred.mean(axis=1), "DRS": pred[np.arange(len(pred)), nearest],
            "DEST": (pred*selected).sum(axis=1)/selected.sum(axis=1),
            "DESW": (pred*inverse_weights(error, epsilon)).sum(axis=1),
            "DESWPHI": (pred*inverse_weights(weighted, epsilon)).sum(axis=1)}


def stretch(pred, center, k):
    return pred.copy() if k == 1 else center+k*(pred-center)


def sera(y, pred, phi):
    return float(np.sum(phi*(y-pred)**2))


def stretch_fit(y, static, phi, center):
    max_mae = 1.03*np.mean(np.abs(y-static))
    winner = (sera(y, static, phi), 1.)
    for step in range(1, 101):
        k = 1+step/50
        candidate = stretch(static, center, k)
        if np.mean(np.abs(y-candidate)) <= max_mae:
            winner = min(winner, (sera(y, candidate, phi), k))
    return winner[1]


def ratio(a, b):
    return a/b if b else None


def markers(oof, y, phi, relevance, local, ks):
    het = oof["HET5"]
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef((het-y[:, None]).T)[np.triu_indices(het.shape[1], 1)]
    corr = corr[np.isfinite(corr)]
    out = {"resid_corr_mean": float(corr.mean()) if len(corr) else None,
           "resid_corr_min": float(corr.min()) if len(corr) else None}
    for label, oof_pool in oof.items():
        loss = phi[:, None]*(y[:, None]-oof_pool)**2
        value = ratio(float(loss.min(axis=1).sum()), sera(y, oof_pool.mean(axis=1), phi))
        out[f"oracle_headroom_{label}"] = None if value is None else 1-value
    static = het.mean(axis=1)
    offset = static-relevance.center
    distance = np.abs(offset)/np.where(offset < 0, relevance.center-relevance.lower,
                                      relevance.upper-relevance.center)
    rare = phi >= RARE
    base = sera(y, static, phi)
    error, weighted = local
    mean = error.mean(axis=1)
    dispersion = np.divide(error.std(axis=1), mean, out=np.zeros_like(mean), where=mean > 0)
    out.update(rarity_auc=float(roc_auc_score(rare, distance)) if rare.any() and (~rare).any() else None,
               static_vs_best_member=ratio(base, float((phi[:, None]*(y[:, None]-het)**2).sum(axis=0).min())),
               local_competence_dispersion=float(dispersion.mean()), stretch_k_HET5=ks["HET5"])
    for agg, prediction in aggregate(het, error, weighted, 1e-12*relevance.scale).items():
        if agg != "STATIC":
            value = ratio(sera(y, prediction, phi), base)
            out[f"des_landmark_{agg}"] = None if value is None else 1-value
    return out


def train_predict(X_train, y_train, X_test, jaccard, pools, reduced=False):
    """Predictions, hyperparameters and features receive only training labels."""
    from e4_meta import basic_features

    relevance = PilotRelevance(y_train)
    phi_train = relevance(y_train)
    bank = {label: np.empty((len(y_train), (4 if reduced else 5) if label == "HET5" else 50))
            for label in pools}
    for fit, held in splits(X_train, 3):
        imp, scale, rt, zt = fit_preprocess(X_train.iloc[fit])
        q = imp.transform(X_train.iloc[held])
        pred = members_predict(pools_fit(rt, zt, y_train[fit], pools, reduced, jaccard), q, scale.transform(q))
        for label in pools:
            bank[label][held] = pred[label]
    imp, scale, raw, scaled = fit_preprocess(X_train)
    query = imp.transform(X_test)
    query_scaled = scale.transform(query)
    pred = members_predict(pools_fit(raw, scaled, y_train, pools, reduced, jaccard), query, query_scaled)
    history_features, query_features = (raw, query) if jaccard else (scaled, query_scaled)
    test_neighbors = neighbor_ids(history_features, query_features, jaccard)
    train_neighbors = neighbor_ids(history_features, history_features, jaccard, exclude=np.arange(len(y_train)))
    results, ks = {}, {}
    for label in pools:
        ks[label] = stretch_fit(y_train, bank[label].mean(axis=1), phi_train, relevance.center)
        errors = local_errors(bank[label], y_train, phi_train, test_neighbors)
        for agg, value in aggregate(pred[label], *errors, 1e-12*relevance.scale).items():
            results[f"{label}|{agg}"] = value
        key = f"{label}|STATIC"
        results[f"{label}|STRETCH"] = stretch(results[key], relevance.center, ks[label])
    local = local_errors(bank["HET5"], y_train, phi_train, train_neighbors)
    features = {**basic_features(scaled, y_train, phi_train, group_ids(X_train)),
                **markers(bank, y_train, phi_train, relevance, local, ks)}
    return results, ks, features, relevance


def pipeline_names(pools):
    return [f"{pool}|{agg}" for pool in pools for agg in (*AGGREGATIONS, "STRETCH")]


def fold_predictions(X, y, row_ids, train, test, jaccard, pools, reduced):
    prediction, ks, attrs, relevance = train_predict(X.iloc[train], y[train], X.iloc[test],
                                                     jaccard, pools, reduced)
    attrs = {name: None if value is None or not np.isfinite(value) else float(value)
             for name, value in attrs.items()}
    external = pd.DataFrame({"row": row_ids[test], "y": y[test], "phi": relevance(y[test]), **prediction})
    return external, {"stretch": ks, "meta_features": attrs, "n_train": len(train),
                      "relevance": relevance.metadata()}


def input_tables():
    manifest = pd.read_csv(MANIFEST)
    return manifest.merge(pd.read_csv(FAMILIES), on="dataset", validate="one_to_one")


def freeze(path, cut, estimate):
    data = input_tables()
    held = data[data.holdout]
    eligible = data[data.status.eq("eligible")]
    development = eligible if cut == 0 else eligible[eligible.family.ne("QSAR")]
    # The held-out QSAR tasks remain in the cohort and are budgeted separately.
    pools = list(POOLS) if cut < 2 else [p for p in POOLS if p != "BAG50"]
    if cut and estimate is None:
        raise ValueError("A predefined cut requires a recorded pilot estimate.")
    ijcnn = json.loads((ROOT / "validation/ijcnn_protocol_before_new_data.json").read_text())
    spec = {
        "version": "E4", "code_sha256": {name: sha(ROOT/name) for name in (*CODE, *REUSED)},
        "versions": versions(), "manifest_sha256": sha(MANIFEST), "family_map_sha256": sha(FAMILIES),
        "source": ijcnn["cohort"], "dataset_filters": {"finite_target_rows": 100, "minimum_rare": 5,
                                                      "rare_threshold": RARE, "first_column_is_target": True},
        "eligibility_status_counts": data.status.value_counts().to_dict(),
        "development": development.dataset.tolist(), "eligible_development_all": eligible.dataset.tolist(),
        "holdout": held.dataset.tolist(), "family_map": data.set_index("dataset").family.to_dict(),
        "holdout_isolation": "No targets or metrics inspected before its stage. Predictor fingerprints only.",
        "examined": data[data.examined].dataset.tolist(), "cut": cut, "pilot_estimate": estimate,
        "pools": pools, "reduced_het5": cut >= 3, "pipelines": pipeline_names(pools),
        "seed": SEED, "outer_splits": 5, "inner_ooF_splits": 3, "folds": "shuffled GroupKFold",
        "preprocessing": "median then StandardScaler on each fitting partition; trees use unscaled values",
        "pool_spec": {"RF50": "RandomForestRegressor 50 leaf=2; individual trees",
                      "BAG50": "BaggingRegressor 50 DecisionTreeRegressor leaf=2; feature masks respected",
                      "HET5": "RF100, ExtraTrees100, HistGradientBoosting default, kNN10, Ridge alpha=1"},
        "competence": {"neighbors": 7, "distance": "scaled Euclidean; QSAR binary Jaccard for region and kNN learner",
                       "tie": "original row order for distance, member index for competence",
                       "self_excluded_from_training_regions": True,
                       "local_error": "absolute mean; relevance weights 1+4*phi",
                       "DEST": "error <= 1.2*min", "weight_epsilon": "1e-12*relevance.scale"},
        "stretch": {"grid": [1, 3, .02], "fit": "STATIC OOF SERA with MAE <= 1.03*baseline",
                    "tie": "smallest k"},
        "base_metrics": "Sum raw SERA, AE, rare AE and squared errors across folds; derive MAE and RMSE from sums",
        "features": {
            "1": "n,p,log_n,p_over_n,rare_fraction,skewness,excess_kurtosis,iqr_over_sd,relevance_mean,duplicate_fraction",
            "2": "C1 and C2 absolute Spearman max/mean, L1 MAE and L2 MSE of in-sample OLS on standardized y, "
                 "S1 standardized target gap on scaled-X Euclidean MST of deterministic <=2000 rows, T2=p/n",
            "3": "HET5 residual correlations, OOF member-oracle headroom for all pools, rarity AUC, "
                 "OOF static/single-best SERA, local competence dispersion and DES landmarks, HET5 stretch k"},
        "meta": {"fit_examples": "mean of 5 training-only feature vectors of each other-family dataset",
                 "test_examples": "recommend separately from each test task's fold training features",
                 "META_CLF": "RF 500 min leaf 2, predicts winning pipeline",
                 "META_PERF": "one RF300 min leaf 2 per pipeline, log SERA regret",
                 "ablation": "same regressors with groups 1+2",
                 "baselines": ["MAJORITY", "BEST_AVG", "RF", "RANDOM", "ORACLE"],
                 "missing_features": "training-fold median, all-missing columns map to zero",
                 "zero_sera": "absolute gains/regrets with zero denominators are undefined unless both zero; "
                              "log meta-target floor max(1e-300,1e-12*max pipeline SERA)",
                 "tie": "portfolio declaration order; RANDOM hits are analytical expectations",
                 "BEST_AVG": "smallest mean ratio regret on training datasets; same fitting-only floor",
                 "accuracy": "fraction of fold recommendations matching the dataset-level best or top 3"},
        "hypotheses": {"H1": "most-common pipeline is best in fewer than 50% of development datasets",
                       "H2": "META_PERF vs BEST_AVG median SERA gain >=1%; Benavoli P(win)>=0.90; family CI low >0",
                       "H3": "full versus groups 1+2 median decrease in oracle-relative regret >0; "
                             "Benavoli P(win)>=0.90 with ROPE 0.5 points of regret"},
        "statistics": {"rope_pct": .5, "bootstrap": "e2_analysis.family_interval",
                       "secondary_holm": "Wilcoxon for META_PERF vs MAJORITY/RF and META_CLF vs BEST_AVG/MAJORITY/RF",
                       "tie_rtol": 1e-10, "tie_atol": 1e-12,
                       "subsets": ["all", "not_examined", "examined"]},
        "reserved_stage": "run once after development/audit; train on all development tasks "
                          "and disclose overlap of family labels with the held-out tasks",
        "prespecified_cuts": ["remove QSAR from development", "remove BAG50",
                              "remove HistGradientBoosting from HET5"],
        "pilot_tasks": pilot_tasks(eligible), "cpu_budget_hours": 8,
    }
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Existing E4 protocol differs. Freeze to a separately named protocol.")
    else:
        atomic_json(path, spec)


def check_protocol(path):
    spec = json.loads(path.read_text())
    for name, expected in spec["code_sha256"].items():
        if sha(ROOT/name) != expected:
            raise ValueError(f"Frozen E4 code checksum differs: {name}")
    if sha(MANIFEST) != spec["manifest_sha256"] or sha(FAMILIES) != spec["family_map_sha256"]:
        raise ValueError("Frozen E4 input metadata checksum differs.")
    if versions() != spec["versions"]:
        raise ValueError("Numerical environment differs from frozen E4 protocol.")
    return spec


def pilot_tasks(eligible):
    ordered = eligible.sort_values(["n", "dataset"])
    return ordered.iloc[np.linspace(0, len(ordered)-1, 5).round().astype(int)].dataset.tolist()


def write_predictions(path, frame):
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as file, gzip.GzipFile(fileobj=file, filename="", mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as writer:
            frame.to_csv(writer, index=False, float_format="%.17g", lineterminator="\n")
    temporary.replace(path)


def run_dataset(row, output, spec, nsplits):
    path = DATA/f"{row.dataset}.csv"
    result = {"dataset": row.dataset, "folds": [], "failures": [], "cpu_seconds": 0.0}
    if sha(path) != row.sha256:
        raise ValueError(f"Dataset digest differs: {row.dataset}")
    try:
        X, y, ids = load_filtered(path)
        if row.holdout and eligibility(y)[0] != "eligible":
            raise ValueError("Reserved dataset failed the preregistered eligibility filter.")
        partitions = list(splits(X, 5))[:nsplits]
    except Exception as error:
        result["failures"].append({"dataset": row.dataset, "fold": None, "reason": str(error)})
        return result
    for fold, (train, test) in enumerate(partitions):
        start = time.thread_time()
        key = output/"base"/f"{row.dataset}_{fold}"
        pred = key.with_suffix(".csv.gz")
        choices = key.with_name(f"{key.name}_choices.json")
        try:
            if choices.exists():
                if not pred.exists() or json.loads(choices.read_text())["prediction_sha256"] != sha(pred):
                    raise ValueError(f"Invalid checkpoint for {row.dataset}/{fold}")
            else:
                frame, info = fold_predictions(X, y, ids, train, test, row.dataset.startswith("QSAR-TID-"),
                                                spec["pools"], spec["reduced_het5"])
                write_predictions(pred, frame)
                info.update(prediction_sha256=sha(pred), dataset=row.dataset, fold=fold)
                atomic_json(choices, info)
            result["folds"].append(fold)
        except Exception as error:
            result["failures"].append({"dataset": row.dataset, "fold": fold, "reason": str(error)})
        result["cpu_seconds"] += time.thread_time()-start
    return result


def measure(prediction, y, phi):
    error = prediction-y
    absolute = np.abs(error)
    rare = phi >= RARE
    n_rare = int(rare.sum())
    ae, se, rare_ae = float(absolute.sum()), float(np.dot(error, error)), float(absolute[rare].sum())
    return {"sera": float(phi @ error**2), "mae": ae/len(y), "mae_rare": rare_ae/n_rare if n_rare else None,
            "rmse": float(np.sqrt(se/len(y))), "n": len(y), "n_rare": n_rare,
            "abs_sum": ae, "rare_abs_sum": rare_ae, "square_sum": se}


def audit_base(output, dataset_names, fold_count, spec):
    metrics, features, complete, partial = [], [], [], []
    manifest = input_tables().set_index("dataset")
    for dataset in dataset_names:
        seen = []
        for fold in range(fold_count):
            key = output/"base"/f"{dataset}_{fold}"
            pred = key.with_suffix(".csv.gz")
            choices = key.with_name(f"{key.name}_choices.json")
            if not choices.exists():
                continue
            report = json.loads(choices.read_text())
            if report["prediction_sha256"] != sha(pred) or report["dataset"] != dataset or report["fold"] != fold:
                raise ValueError(f"Checkpoint provenance failure: {dataset}/{fold}")
            df = pd.read_csv(pred, float_precision="round_trip")
            if list(df) != ["row", "y", "phi", *spec["pipelines"]] or not np.isfinite(df.to_numpy()).all():
                raise ValueError(f"Invalid test predictions at {dataset}/{fold}")
            if not df.phi.between(0, 1).all():
                raise ValueError(f"Invalid relevance at {dataset}/{fold}")
            seen.extend(df.row.tolist())
            y, phi = df.y.to_numpy(), df.phi.to_numpy()
            for pipeline in spec["pipelines"]:
                metrics.append({"dataset": dataset, "fold": fold, "pipeline": pipeline,
                                **measure(df[pipeline].to_numpy(), y, phi)})
            features.append({"dataset": dataset, "fold": fold, **report["meta_features"]})
        if len(seen) != len(set(seen)):
            raise ValueError(f"Repeated test row for {dataset}.")
        if sum(row["dataset"] == dataset for row in features) == fold_count:
            if fold_count == 5 and len(seen) != manifest.at[dataset, "n"]:
                raise ValueError(f"External coverage mismatch for {dataset}.")
            complete.append(dataset)
        else:
            partial.append(dataset)
    pd.DataFrame(metrics).to_csv(output/"base_metrics.csv", index=False)
    pd.DataFrame(features).to_csv(output/"meta_features_by_fold.csv", index=False)
    atomic_json(output/"audit.json", {"complete": complete, "incomplete": partial,
                                      "reconstructed_pipeline_folds": len(metrics),
                                      "test_row_uniqueness": True, "prediction_hashes_match": True})
    return complete


def run_base(output, protocol_path, phase, jobs):
    spec = check_protocol(protocol_path)
    names = spec["pilot_tasks" if phase == "pilot" else "holdout" if phase == "holdout" else "development"]
    nfolds = 1 if phase == "pilot" else 5
    output.mkdir(parents=True, exist_ok=True)
    (output/"base").mkdir(exist_ok=True)
    registration_path = output/"run_protocol.json"
    registration = {"sha256": sha(protocol_path), "phase": phase, "datasets": names, "folds": nfolds}
    if registration_path.exists() and json.loads(registration_path.read_text()) != registration:
        raise ValueError("Incompatible progress or protocol; use another output.")
    if phase == "holdout" and (output/"audit.json").exists():
        raise ValueError("The reserved cohort was already evaluated.")
    atomic_json(registration_path, registration)
    start = time.perf_counter()
    records = input_tables().set_index("dataset", drop=False).loc[names]
    records = records.assign(work=records.n*np.sqrt(records.p)).sort_values("work", ascending=False, kind="stable")
    durations, failures = [], []
    with threadpool_limits(limits=1):
        generator = Parallel(n_jobs=jobs, prefer="threads", return_as="generator_unordered")(
            delayed(run_dataset)(row, output, spec, nfolds)
            for row in records.itertuples(index=False)
        )
        for status in generator:
            durations.append({"dataset": status["dataset"], "cpu_seconds": status["cpu_seconds"]})
            failures.extend(status["failures"])
            atomic_json(output/"failures.json", sorted(failures, key=lambda f: (f["dataset"], str(f["fold"]))))
            print(f"{phase}: {status['dataset']} {len(status['folds'])}/{nfolds} folds", flush=True)
    complete = audit_base(output, names, nfolds, spec)
    return {"phase": phase, "workers": jobs, "wall_seconds": time.perf_counter()-start,
            "datasets_completed": len(complete), "datasets_scheduled": len(names),
            "tasks": sorted(durations, key=lambda d: d["dataset"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--snapshot", type=Path, required=True)
    register = sub.add_parser("freeze")
    register.add_argument("--protocol", type=Path, default=PROTOCOL)
    register.add_argument("--cut", type=int, choices=(0, 1, 2, 3), default=0)
    register.add_argument("--pilot-estimate", type=Path)
    base = sub.add_parser("base")
    base.add_argument("--protocol", type=Path, default=PROTOCOL)
    base.add_argument("--output", type=Path, required=True)
    base.add_argument("--timing", type=Path, required=True)
    base.add_argument("--phase", choices=("pilot", "development"), required=True)
    base.add_argument("--jobs", type=int, default=max(1, cpu_count()-1))
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.snapshot)
    elif args.step == "freeze":
        estimate = json.loads(args.pilot_estimate.read_text()) if args.pilot_estimate else None
        freeze(args.protocol, args.cut, estimate)
    else:
        atomic_json(args.timing, run_base(args.output, args.protocol, args.phase, args.jobs))


if __name__ == "__main__":
    main()
