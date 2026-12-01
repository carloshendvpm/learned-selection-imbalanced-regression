"""Avaliação exploratória instrumentada de META-DES adaptado à regressão."""

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import time
import traceback

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedKFold
from sklearn.tree import DecisionTreeRegressor

import meta_des_experiments as base

METHODS = ["pool_mean", "single_best_val", "local_mae", "meta_uniform_fixed",
           "meta_relevance_fixed", "meta_relevance_tuned", "meta_error_topk",
           "meta_error_weighted", "bagging_full", "rf_full", "rf_relevance_full"]
META_METHODS = ["meta_uniform_fixed", "meta_relevance_fixed", "meta_relevance_tuned",
                "meta_error_topk", "meta_error_weighted"]
ORACLES = ["oracle_single", "oracle_convex"]
CODE_HASH = hashlib.sha256(Path(__file__).read_bytes() + Path(base.__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class V2Config(base.Config):
    n_splits: int = 5
    n_repeats: int = 1
    seed: int = 20261120
    meta_trees: int = 50
    rf_trees: int = 100
    thresholds: tuple = (0.2, 0.35, 0.5, 0.65, 0.8)
    topk: tuple = (1, 3, 5, 10, 30)
    inverse_error_epsilon: float = 0.05

    def __post_init__(self):
        super().__post_init__()
        if self.rf_trees < 1 or self.inverse_error_epsilon <= 0:
            raise ValueError("Número de árvores e epsilon devem ser positivos.")
        if not self.thresholds or any(not 0 <= t <= 1 for t in self.thresholds):
            raise ValueError("Grid de probabilidades inválido.")
        if not self.topk or any(k < 1 or int(k) != k for k in self.topk):
            raise ValueError("Grid de tamanhos de seleção inválido.")


def protocol(config):
    return {
        "version": "v2.0", "source_commit": base.SOURCE_COMMIT, "code_sha256": CODE_HASH,
        "config": asdict(config), "datasets": base.DATASETS, "methods": METHODS,
        "primary_metric": "sera_scaled", "secondary_metrics": ["mae", "rmse", "mae_rare"],
        "inner_partitions": {"pool": 0.45, "dsel": 0.20, "meta": 0.20, "validation": 0.15},
        "inner_selection": "SERA com relevância congelada; MAE normalizado se toda relevância de validação for zero",
        "decision_rule": {"minimum_datasets_won_vs_pool": 18, "minimum_median_relative_sera_gain": 0.02,
                          "maximum_median_relative_rare_mae_degradation": 0.0},
        "decision_rule_status": "Limiar prático exploratório definido antes da execução v2; não é padrão científico universal.",
        "scope": "Viabilidade neste benchmark. Dados já examinados na v1; não é confirmação independente nem alegação de estado da arte.",
        "oracle_warning": "Diagnósticos usam y de teste depois da predição. Não são métodos utilizáveis; oracle_single não limita todas as combinações; oracle_convex é limite de erro para combinações convexas do pool.",
        "baseline_fairness": "Seletores compartilham o mesmo pool. Baselines full usam todo o treino externo e parâmetros fixos, incluindo os exemplos reservados internamente pelos seletores.",
        "representation": "Mesma representação numérica dos CSVs da v1; sem inferir categorias a partir de códigos numéricos.",
        "not_included": ["SMOGN", "F1 por utilidade", "relevância automática ajustada IRon", "busca de todos os hiperparâmetros"],
    }


def partition_training(indices, seed):
    shuffled = np.random.default_rng(seed).permutation(indices)
    n = len(indices)
    sizes = [max(2, int(n * fraction)) for fraction in (0.45, 0.20, 0.20)]
    if sum(sizes) > n - 2:
        raise ValueError("Poucos exemplos para as quatro partições internas.")
    blocks = np.split(shuffled, np.cumsum(sizes))
    return {name: np.sort(block) for name, block in zip(["pool", "dsel", "meta", "validation"], blocks)}


def selection_from_probability(predictions, probability, threshold):
    selected = probability >= threshold
    fallback = ~selected.any(axis=1)
    used = selected.copy()
    used[fallback] = True
    weights = used / used.sum(axis=1, keepdims=True)
    return (predictions * weights).sum(axis=1), selected, fallback, weights


def topk_selection(predictions, predicted_error, k):
    k = min(int(k), predictions.shape[1])
    order = np.argsort(predicted_error, axis=1, kind="stable")
    mask = np.zeros(predictions.shape, dtype=bool)
    np.put_along_axis(mask, order[:, :k], True, axis=1)
    weights = mask / k
    return (predictions * weights).sum(axis=1), mask, np.zeros(len(predictions), bool), weights


class InstrumentedSelector:
    """fit usa apenas os quatro blocos internos; predict_trace recebe apenas X."""

    def __init__(self, config, seed):
        self.config, self.seed = config, seed

    def features(self, X):
        batches = list(self.pool.feature_batches(X))
        return tuple(np.concatenate([b[i] for b in batches]) for i in range(3))

    def fit(self, X_pool, y_pool, X_dsel, y_dsel, X_meta, y_meta, X_validation, y_validation):
        c = self.config
        self.timings = {}
        started = time.perf_counter()
        self.pool = base.DynamicRegression(c, self.seed).fit_pool(X_pool, y_pool, X_dsel, y_dsel)
        self.timings["pool_fit"] = time.perf_counter() - started
        self.relevance = self.pool.relevance
        started = time.perf_counter()
        features, predictions, _ = self.features(X_meta)
        self.timings["meta_features"] = time.perf_counter() - started
        self.n_features = features.shape[-1]
        flat = features.reshape(-1, self.n_features)
        error = np.abs(predictions - np.asarray(y_meta)[:, None]) / self.relevance.scale
        labels = (error <= c.competence_tau).astype(int).ravel()
        weights = np.repeat(1 + c.relevance_lambda * self.relevance(y_meta), c.pool_size)
        self.classifiers = {}
        for name, sample_weight in [("uniform", None), ("relevance", weights)]:
            started = time.perf_counter()
            classifier = RandomForestClassifier(n_estimators=c.meta_trees, max_depth=8,
                                                min_samples_leaf=c.meta_min_leaf,
                                                random_state=self.seed, n_jobs=c.n_jobs)
            classifier.fit(flat, labels, sample_weight=sample_weight)
            self.classifiers[name] = classifier
            self.timings[f"classifier_{name}_fit"] = time.perf_counter() - started
        started = time.perf_counter()
        self.error_regressor = RandomForestRegressor(n_estimators=c.meta_trees, max_depth=8,
                                                     min_samples_leaf=c.meta_min_leaf,
                                                     random_state=self.seed, n_jobs=c.n_jobs)
        self.error_regressor.fit(flat, error.ravel(), sample_weight=weights)
        self.timings["error_regressor_fit"] = time.perf_counter() - started
        self.meta_positive_fraction = float(labels.mean())
        validation = self.predict_trace(X_validation, use_defaults=True)
        phi = self.relevance(y_validation)
        self.validation_metric = "sera_scaled" if phi.sum() > 1e-12 else "mae_normalized_zero_relevance"
        def score(pred):
            errors = (np.asarray(pred) - y_validation) / self.relevance.scale
            return float(np.mean(phi * errors**2)) if phi.sum() > 1e-12 else float(np.mean(np.abs(errors)))
        threshold_scores = []
        for threshold in c.thresholds:
            pred, *_ = selection_from_probability(validation["pool"], validation["probability_relevance"], threshold)
            threshold_scores.append({"value": threshold, "score": score(pred)})
        self.chosen_threshold = min(threshold_scores, key=lambda r: (r["score"], abs(r["value"] - 0.5), r["value"]))["value"]
        k_scores = []
        for k in sorted(set(min(k, c.pool_size) for k in c.topk)):
            pred, *_ = topk_selection(validation["pool"], validation["predicted_error"], k)
            k_scores.append({"value": k, "score": score(pred)})
        self.chosen_k = min(k_scores, key=lambda r: (r["score"], -r["value"]))["value"]
        per_model_scores = [score(validation["pool"][:, i]) for i in range(c.pool_size)]
        self.best_index = int(np.argmin(per_model_scores))
        self.validation_choices = {"criterion": self.validation_metric, "threshold_grid": threshold_scores,
                                   "topk_grid": k_scores, "chosen_threshold": self.chosen_threshold,
                                   "chosen_k": self.chosen_k, "best_member": self.best_index,
                                   "validation_n": len(y_validation), "validation_rare": int((phi >= c.relevance_threshold).sum())}
        self.validation_trace = self.predict_trace(X_validation)
        return self

    def predict_trace(self, X, use_defaults=False):
        started = time.perf_counter()
        features, pool, local_mae = self.features(X)
        flat = features.reshape(-1, features.shape[-1])
        probabilities = {name: base.DynamicRegression.competent_probability(model, flat).reshape(pool.shape)
                         for name, model in self.classifiers.items()}
        error = np.maximum(self.error_regressor.predict(flat).reshape(pool.shape), 0)
        predictions = {"pool_mean": pool.mean(axis=1),
                       "single_best_val": pool[:, 0 if use_defaults else self.best_index],
                       "local_mae": pool[np.arange(len(pool)), local_mae.argmin(axis=1)]}
        masks, fallbacks, weights = {}, {}, {}
        choices = [("meta_uniform_fixed", probabilities["uniform"], 0.5),
                   ("meta_relevance_fixed", probabilities["relevance"], 0.5),
                   ("meta_relevance_tuned", probabilities["relevance"], 0.5 if use_defaults else self.chosen_threshold)]
        for name, probability, threshold in choices:
            predictions[name], masks[name], fallbacks[name], weights[name] = selection_from_probability(pool, probability, threshold)
        predictions["meta_error_topk"], masks["meta_error_topk"], fallbacks["meta_error_topk"], weights["meta_error_topk"] = topk_selection(pool, error, self.config.pool_size if use_defaults else self.chosen_k)
        w = 1 / (self.config.inverse_error_epsilon + error)
        w /= w.sum(axis=1, keepdims=True)
        weights["meta_error_weighted"] = w
        masks["meta_error_weighted"] = w > 0
        fallbacks["meta_error_weighted"] = np.zeros(len(pool), dtype=bool)
        predictions["meta_error_weighted"] = (pool * w).sum(axis=1)
        if not all(np.isfinite(p).all() for p in predictions.values()):
            raise ValueError("Predições não finitas.")
        return {"predictions": predictions, "pool": pool, "probability_uniform": probabilities["uniform"],
                "probability_relevance": probabilities["relevance"], "predicted_error": error,
                "masks": masks, "fallbacks": fallbacks, "weights": weights,
                "seconds": time.perf_counter() - started}


def competence_diagnostics(y, trace, relevance, config):
    errors = np.abs(trace["pool"] - np.asarray(y)[:, None]) / relevance.scale
    truth = errors <= config.competence_tau
    rare = relevance(y) >= config.relevance_threshold
    rows = []
    for group, query_mask in [("all", np.ones(len(y), bool)), ("rare", rare), ("ordinary", ~rare)]:
        for method, probability in [("meta_uniform_fixed", trace["probability_uniform"]),
                                    ("meta_relevance_fixed", trace["probability_relevance"]),
                                    ("meta_relevance_tuned", trace["probability_relevance"])]:
            actual = truth[query_mask].ravel()
            selected = trace["masks"][method][query_mask].ravel()
            proba = probability[query_mask].ravel()
            true_positive = int((actual & selected).sum())
            pred_positive, actual_positive = int(selected.sum()), int(actual.sum())
            no_competent = ~truth[query_mask].any(axis=1)
            any_selected = trace["masks"][method][query_mask].any(axis=1)
            rows.append({"group": group, "method": method, "n_queries": int(query_mask.sum()),
                         "n_pairs": len(actual), "true_positive": true_positive,
                         "predicted_positive": pred_positive, "actual_positive": actual_positive,
                         "precision": true_positive / pred_positive if pred_positive else None,
                         "recall": true_positive / actual_positive if actual_positive else None,
                         "brier": float(np.mean((proba - actual)**2)) if len(actual) else None,
                         "roc_auc": float(roc_auc_score(actual, proba)) if len(np.unique(actual)) == 2 else None,
                         "no_competent_queries": int(no_competent.sum()),
                         "selected_with_no_competent": int((any_selected & no_competent).sum()),
                         "fallback_despite_competent": int((~any_selected & ~no_competent).sum())})
    return truth, rows


def trace_frame(indices, y, trace, relevance, config):
    frame = pd.DataFrame({"row_index": indices, "y_true": y, "phi": relevance(y), **trace["predictions"]})
    truth, _ = competence_diagnostics(y, trace, relevance, config)
    frame["n_true_competent"] = truth.sum(axis=1)
    frame["oracle_single"] = trace["pool"][np.arange(len(y)), np.abs(trace["pool"] - y[:, None]).argmin(axis=1)]
    frame["oracle_convex"] = np.clip(y, trace["pool"].min(axis=1), trace["pool"].max(axis=1))
    for method in META_METHODS:
        frame[f"fallback__{method}"] = trace["fallbacks"][method]
        frame[f"n_selected_before__{method}"] = trace["masks"][method].sum(axis=1)
        frame[f"effective_members__{method}"] = 1 / np.sum(trace["weights"][method]**2, axis=1)
    return frame


def save_trace(folder, name, frame, trace):
    temporary = folder / f"{name}.tmp.csv.gz"
    frame.to_csv(temporary, index=False, compression="gzip")
    temporary.replace(folder / f"{name}.csv.gz")
    arrays = {"pool_predictions": trace["pool"], "probability_uniform": trace["probability_uniform"],
              "probability_relevance": trace["probability_relevance"], "predicted_error": trace["predicted_error"]}
    for method in META_METHODS:
        arrays[f"mask__{method}"] = trace["masks"][method]
        arrays[f"weights__{method}"] = trace["weights"][method]
    np.savez_compressed(folder / f"{name}_arrays.npz", **arrays)


def full_training_baselines(X_train, y_train, X_test, relevance, config, seed):
    prep = base.fit_preprocessor(X_train)
    X, test = prep.transform(X_train), prep.transform(X_test)
    rng = np.random.default_rng(seed)
    predictions, times = {}, {}
    started = time.perf_counter()
    pool = []
    for _ in range(config.pool_size):
        ids = rng.integers(0, len(y_train), len(y_train))
        tree = DecisionTreeRegressor(max_depth=config.tree_depth, min_samples_leaf=config.tree_min_leaf,
                                     random_state=int(rng.integers(0, 2**31 - 1)))
        tree.fit(X[ids], y_train[ids])
        pool.append(tree.predict(test))
    predictions["bagging_full"] = np.mean(pool, axis=0)
    times["bagging_full_fit_predict"] = time.perf_counter() - started
    for name, weights in [("rf_full", None), ("rf_relevance_full", 1 + config.relevance_lambda * relevance(y_train))]:
        started = time.perf_counter()
        model = RandomForestRegressor(n_estimators=config.rf_trees, min_samples_leaf=2,
                                       random_state=seed, n_jobs=config.n_jobs)
        model.fit(X, y_train, sample_weight=weights)
        predictions[name] = model.predict(test)
        times[f"{name}_fit_predict"] = time.perf_counter() - started
    return predictions, times


def run_fold(X, y, outer_train, test_ids, config, fold):
    started = time.perf_counter()
    parts = partition_training(outer_train, config.seed + 1000 + fold)
    parts["test"] = np.sort(test_ids)
    union = np.concatenate(list(parts.values()))
    if len(union) != len(y) or not np.array_equal(np.sort(union), np.arange(len(y))):
        raise ValueError("Partições sobrepostas ou incompletas.")
    p, d, m, v, t = [parts[name] for name in ["pool", "dsel", "meta", "validation", "test"]]
    selector = InstrumentedSelector(config, config.seed + fold).fit(X.iloc[p], y[p], X.iloc[d], y[d],
                  X.iloc[m], y[m], X.iloc[v], y[v])
    trace = selector.predict_trace(X.iloc[t])
    baselines, baseline_times = full_training_baselines(X.iloc[outer_train], y[outer_train], X.iloc[t],
                                                       selector.relevance, config, config.seed + fold)
    trace["predictions"].update(baselines)
    test_frame = trace_frame(t, y[t], trace, selector.relevance, config)
    validation_frame = trace_frame(v, y[v], selector.validation_trace, selector.relevance, config)
    _, diagnostics = competence_diagnostics(y[t], trace, selector.relevance, config)
    metrics = {name: base.evaluate(y[t], test_frame[name].to_numpy(), selector.relevance, config.relevance_threshold)
               for name in METHODS}
    oracle_metrics = {name: base.evaluate(y[t], test_frame[name].to_numpy(), selector.relevance, config.relevance_threshold)
                      for name in ORACLES}
    report = {"fold": fold, "repeat": fold // config.n_splits, "split": fold % config.n_splits,
              "metrics": metrics, "oracle_metrics": oracle_metrics, "competence": diagnostics,
              "selection": {method: {"fallback_fraction": float(trace["fallbacks"][method].mean()),
                                      "mean_selected_before": float(trace["masks"][method].sum(axis=1).mean()),
                                      "mean_effective_members": float((1 / np.sum(trace["weights"][method]**2, axis=1)).mean())}
                            for method in META_METHODS},
              "validation_choices": selector.validation_choices, "relevance": selector.relevance.metadata(),
              "sizes": {name: len(ids) for name, ids in parts.items()},
              "rare_counts": {name: int((selector.relevance(y[ids]) >= config.relevance_threshold).sum()) for name, ids in parts.items()},
              "meta_positive_fraction": selector.meta_positive_fraction,
              "timings": {**selector.timings, **baseline_times, "shared_meta_test_predict": trace["seconds"]},
              "seconds_total": time.perf_counter() - started}
    return report, test_frame, validation_frame, trace, selector.validation_trace, parts


def write_summaries(output, results, diagnostics, oracles):
    results.to_csv(output / "results_current.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "competence_current.csv", index=False)
    pd.DataFrame(oracles).to_csv(output / "oracles_current.csv", index=False)
    if results.empty:
        return
    by_dataset = results.groupby(["dataset", "method"])[["sera_scaled", "mae", "mae_rare", "rmse"]].mean()
    by_dataset.to_csv(output / "metrics_by_dataset.csv")
    wide = by_dataset.sera_scaled.unstack().reindex(columns=METHODS).dropna()
    ranks = wide.rank(axis=1).mean().sort_values()
    ranks.rename("mean_rank").to_csv(output / "ranks_current.csv")
    if len(wide) < 2:
        return
    comparisons = []
    for method in METHODS:
        if not method.startswith("meta_"):
            continue
        candidate = wide[method]
        for baseline in ["pool_mean", "bagging_full", "rf_full", "rf_relevance_full"]:
            reference = wide[baseline]
            diff = candidate - reference
            relative = (reference - candidate) / reference.replace(0, np.nan)
            pvalue = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue) if not np.allclose(diff, 0, rtol=0, atol=1e-14) else 1.0
            rare = by_dataset.mae_rare.unstack()
            rare_relative = (rare[method] - rare[baseline]) / rare[baseline].replace(0, np.nan)
            comparisons.append({"method": method, "baseline": baseline, "datasets": len(wide),
                                "wins": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
                                "losses": int((diff > 0).sum()), "median_relative_sera_gain": float(relative.median()),
                                "median_relative_rare_mae_degradation": float(rare_relative.median()),
                                "wilcoxon_two_sided_p": pvalue})
    comparison = pd.DataFrame(comparisons)
    order = np.argsort(comparison.wilcoxon_two_sided_p.to_numpy())
    adjusted = np.maximum.accumulate((len(order) - np.arange(len(order))) * comparison.wilcoxon_two_sided_p.to_numpy()[order])
    holm = np.empty(len(order)); holm[order] = np.minimum(adjusted, 1)
    comparison["holm_p_all_comparisons"] = holm
    comparison.to_csv(output / "comparisons_current.csv", index=False)
    friedman = friedmanchisquare(*[wide[name].to_numpy() for name in METHODS])
    base.atomic_json(output / "statistics_current.json", {"datasets": len(wide),
        "friedman_statistic": float(friedman.statistic) if np.isfinite(friedman.statistic) else None,
        "friedman_p": float(friedman.pvalue) if np.isfinite(friedman.pvalue) else None,
        "warning": "Exploratório; datasets podem ser relacionados e já foram examinados na v1. Folds não são unidades independentes."})


def run_suite(paths, output_dir, config, max_folds=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frozen = protocol(config)
    frozen["versions"] = base.versions()
    frozen["selected_datasets"] = [Path(p).stem for p in paths]
    base.atomic_json(output / "protocol_current.json", frozen)
    rows, diagnostics, oracles, failures = [], [], [], []
    for path in paths:
        path = Path(path)
        X, y, target = base.load_dataset(path)
        info = {"protocol": frozen, "dataset": path.stem, "target": target,
                "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        # selected_datasets não altera um fold: permite retomar a mesma configuração de piloto para todas as bases.
        hash_info = json.loads(json.dumps(info)); hash_info["protocol"].pop("selected_datasets")
        run_id = hashlib.sha256(json.dumps(hash_info, sort_keys=True).encode()).hexdigest()[:16]
        destination = output / path.stem / run_id
        base.atomic_json(destination / "run.json", info)
        outer = RepeatedKFold(n_splits=config.n_splits, n_repeats=config.n_repeats, random_state=config.seed)
        for fold, (train, test) in enumerate(outer.split(X)):
            if max_folds is not None and fold >= max_folds:
                break
            folder = destination / f"fold_{fold:03d}"
            marker = folder / "result.json"
            required = ["test.csv.gz", "validation.csv.gz", "test_arrays.npz", "validation_arrays.npz", "splits.npz"]
            try:
                if marker.exists() and all((folder / name).exists() for name in required):
                    report = json.loads(marker.read_text()); status = "retomado"
                else:
                    report, test_frame, val_frame, trace, val_trace, parts = run_fold(X, y, train, test, config, fold)
                    folder.mkdir(parents=True, exist_ok=True)
                    save_trace(folder, "test", test_frame, trace)
                    save_trace(folder, "validation", val_frame, val_trace)
                    np.savez_compressed(folder / "splits.npz", **parts)
                    base.atomic_json(marker, report); status = "calculado"
                for method, metrics in report["metrics"].items():
                    rows.append({"dataset": path.stem, "run_id": run_id, "fold": fold, "method": method, **metrics})
                for item in report["competence"]:
                    diagnostics.append({"dataset": path.stem, "fold": fold, **item})
                for name, metrics in report["oracle_metrics"].items():
                    oracles.append({"dataset": path.stem, "fold": fold, "method": name, **metrics})
                print(f"{path.stem}: fold {fold+1}/{config.n_splits*config.n_repeats} {status}", flush=True)
            except Exception as exc:
                failure = {"dataset": path.stem, "fold": fold, "error": str(exc), "traceback": traceback.format_exc()}
                failures.append(failure); base.atomic_json(folder / "error.json", failure)
                print(f"FALHA {path.stem} fold {fold}: {exc}", flush=True)
        # Consolidados após cada dataset, além dos checkpoints de cada fold.
        write_summaries(output, pd.DataFrame(rows), diagnostics, oracles)
        base.atomic_json(output / "failures_current.json", failures)
    print(f"Concluídos: {len(rows)//len(METHODS)} folds; falhas: {len(failures)}.", flush=True)
    return pd.DataFrame(rows), failures
