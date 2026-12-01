"""Piloto de seleção dinâmica para regressão; adaptação proposta, não META-DES oficial."""

from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import platform
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.interpolate import PchipInterpolator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SOURCE_COMMIT = "6b8a5ccebd2621f1e9ef622f873e5b41a76c3a39"
SOURCE_URL = "https://github.com/JusciAvelino/imbalancedRegression"
DATASETS = (
    "a1 a2 a3 a7 abalone acceleration airfoild analcatdata_apnea3 "
    "available_power boston california cocomo_numeric compactiv concreteStrength "
    "cpu_small debutanizer forestFires fuel_consumption_country heat kdd_coil_1 "
    "lungcancer_shedden maximal_torque meta mortgage pdgfr sensory space_ga "
    "treasury triazines wine_quality"
).split()
METHODS = ["single_best", "pool_mean", "local_mae", "meta_uniform", "meta_relevance"]
ENGINE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if "__file__" in globals() else "embedded"


@dataclass(frozen=True)
class Config:
    n_splits: int = 3
    n_repeats: int = 1
    seed: int = 42
    pool_size: int = 30
    tree_depth: int = 6
    tree_min_leaf: int = 2
    k: int = 7
    kp: int = 5
    competence_tau: float = 0.2
    selection_threshold: float = 0.5
    relevance_lambda: float = 4.0
    relevance_threshold: float = 0.8
    relevance_tail: str = "both"
    meta_trees: int = 100
    meta_min_leaf: int = 5
    batch_size: int = 256
    n_jobs: int = 2

    def __post_init__(self):
        if self.n_splits < 2 or self.n_repeats < 1 or self.pool_size < 1:
            raise ValueError("Folds >= 2, repetições >= 1 e pool >= 1 são necessários.")
        if min(self.k, self.kp, self.batch_size, self.meta_trees) < 1:
            raise ValueError("k, kp, batch_size e meta_trees precisam ser positivos.")
        if self.competence_tau <= 0 or self.relevance_lambda < 0:
            raise ValueError("tau deve ser positivo e lambda não negativo.")
        if not 0 < self.relevance_threshold <= 1 or not 0 <= self.selection_threshold <= 1:
            raise ValueError("Limiares fora do intervalo permitido.")
        if self.relevance_tail not in {"both", "high", "low"}:
            raise ValueError("relevance_tail: both, high ou low.")


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def fetch_datasets(directory, names=None):
    """Baixa somente CSVs da versão fixa. Não executa código do repositório."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = DATASETS if names is None else names
    if not set(names).issubset(DATASETS):
        raise ValueError("Dataset desconhecido.")
    stamp = directory / "source.json"
    if stamp.exists() and json.loads(stamp.read_text())["commit"] != SOURCE_COMMIT:
        raise ValueError("A pasta contém outra versão da fonte. Escolha uma nova pasta.")
    existing = json.loads(stamp.read_text()).get("sha256", {}) if stamp.exists() else {}
    for name in names:
        path = directory / f"{name}.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if name not in existing or digest != existing[name]:
            url = f"https://raw.githubusercontent.com/JusciAvelino/imbalancedRegression/{SOURCE_COMMIT}/data/{name}.csv"
            with urlopen(url, timeout=120) as response:
                content = response.read()
            temporary = path.with_suffix(".csv.tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
            existing[name] = hashlib.sha256(content).hexdigest()
        atomic_json(stamp, {"url": SOURCE_URL, "commit": SOURCE_COMMIT, "sha256": existing})
    return [directory / f"{name}.csv" for name in names]


def load_dataset(path):
    frame = pd.read_csv(path, na_values=["?", "NA", "NaN"])
    if len(frame.columns) < 2:
        raise ValueError("O CSV precisa conter alvo e preditores.")
    target = frame.columns[0]  # Convenção confirmada no notebook da fonte.
    y = pd.to_numeric(frame[target], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Alvo ausente ou infinito: defina uma regra de tratamento antes do experimento.")
    X = frame.iloc[:, 1:].copy().replace([np.inf, -np.inf], np.nan)
    if len(y) < 20 or np.unique(y).size < 2:
        raise ValueError("São necessárias >= 20 amostras e variação no alvo.")
    return X, y, target


def inventory(paths):
    rows = []
    for path in paths:
        X, y, target = load_dataset(path)
        rows.append({"dataset": Path(path).stem, "n": len(y), "p": X.shape[1],
                     "target": target, "missing_X": int(X.isna().sum().sum()),
                     "text_columns": int(len(X.select_dtypes(exclude="number").columns)),
                     "y_min": float(y.min()), "y_max": float(y.max())})
    return pd.DataFrame(rows)


class PilotRelevance:
    """Relevância exploratória: PCHIP mediana=0, cercas de Tukey=1.

    Não reproduz a função automática ajustada do IRon nem assegura os mesmos
    nRare do artigo. Parâmetros são ajustados exclusivamente no treino do pool.
    """

    def __init__(self, y_train, tail="both"):
        self.tail = tail
        q1, median, q3 = np.quantile(y_train, [0.25, 0.5, 0.75])
        spread = q3 - q1
        self.scale = float(spread if spread > 0 else np.std(y_train))
        if self.scale <= 0 or not np.isfinite(self.scale):
            raise ValueError("Treino do pool sem variação no alvo.")
        self.center = float(median)
        self.lower = float(q1 - 1.5 * spread if spread > 0 else median - 1.5 * self.scale)
        self.upper = float(q3 + 1.5 * spread if spread > 0 else median + 1.5 * self.scale)
        self.values = [float(tail in {"both", "low"}), 0.0, float(tail in {"both", "high"})]
        self.curve = PchipInterpolator([self.lower, self.center, self.upper], self.values, extrapolate=False)

    def __call__(self, y):
        return np.clip(self.curve(np.clip(np.asarray(y), self.lower, self.upper)), 0, 1)

    def metadata(self):
        return {"method": "pilot_tukey_pchip", "tail": self.tail, "lower": self.lower,
                "center": self.center, "upper": self.upper, "scale": self.scale,
                "control_values": self.values}


def fit_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(with_mean=False)), numeric))
    if categorical:
        transformers.append(("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=True)), categorical))
    return ColumnTransformer(transformers, sparse_threshold=1.0).fit(X)


def inner_partition(outer_train, seed):
    """50% pool, 25% DSEL, 25% meta, sem consultar os alvos."""
    pool, remaining = train_test_split(outer_train, test_size=0.5, random_state=seed)
    dsel, meta = train_test_split(remaining, test_size=0.5, random_state=seed + 1)
    return {"pool": np.sort(pool), "dsel": np.sort(dsel), "meta": np.sort(meta)}


class DynamicRegression:
    def __init__(self, config, seed):
        self.config, self.seed = config, seed

    def fit_pool(self, X, y, X_dsel, y_dsel):
        c = self.config
        self.relevance = PilotRelevance(y, c.relevance_tail)
        self.preprocessor = fit_preprocessor(X)
        X_train = self.preprocessor.transform(X)
        self.X_dsel = self.preprocessor.transform(X_dsel)
        rng = np.random.default_rng(self.seed)
        self.pool = []
        for _ in range(c.pool_size):
            rows = rng.integers(0, len(y), len(y))
            tree = DecisionTreeRegressor(max_depth=c.tree_depth, min_samples_leaf=c.tree_min_leaf,
                                         random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X_train[rows], y[rows])
            self.pool.append(tree)
        self.P_dsel = self.pool_predictions(self.X_dsel)
        self.errors = self.P_dsel - np.asarray(y_dsel)[:, None]
        self.best = int(np.abs(self.errors).mean(axis=0).argmin())
        self.k = min(c.k, len(y_dsel))
        self.kp = min(c.kp, len(y_dsel))
        self.feature_neighbors = NearestNeighbors(n_neighbors=self.k, algorithm="brute", n_jobs=c.n_jobs).fit(self.X_dsel)
        self.output_neighbors = NearestNeighbors(n_neighbors=self.kp, algorithm="brute", n_jobs=c.n_jobs).fit(
            self.P_dsel / self.relevance.scale)
        return self

    def pool_predictions(self, X_transformed):
        return np.column_stack([model.predict(X_transformed) for model in self.pool])

    def feature_batches(self, X):
        """Inferência aceita X: não acessa y da consulta nem erros da consulta."""
        c, r = self.config, self.relevance
        for start in range(0, len(X), c.batch_size):
            transformed = self.preprocessor.transform(X.iloc[start:start + c.batch_size])
            predictions = self.pool_predictions(transformed)
            distances, neighbors = self.feature_neighbors.kneighbors(transformed)
            output_ids = self.output_neighbors.kneighbors(predictions / r.scale, return_distance=False)
            local_signed = self.errors[neighbors] / r.scale  # (amostra, vizinho, regressor)
            local_abs = np.abs(local_signed)
            decision_abs = np.abs(self.errors[output_ids]) / r.scale
            mean_prediction = predictions.mean(axis=1, keepdims=True)
            features = np.concatenate([
                local_abs.transpose(0, 2, 1),  # f1 proposta: erros de cada vizinho
                (local_abs <= c.competence_tau).transpose(0, 2, 1).astype(float),  # f2 proposta: tolerância
                local_abs.mean(axis=1)[..., None],
                local_signed.mean(axis=1)[..., None],
                local_abs.std(axis=1)[..., None],  # f3 proposta: estatísticas locais
                decision_abs.transpose(0, 2, 1),  # f4 proposta: erros nos perfis semelhantes
                (np.abs(predictions - mean_prediction) / r.scale)[..., None],  # f5: concordância (proxy)
                ((predictions - r.center) / r.scale)[..., None],
            ], axis=2).astype(np.float32)
            if not np.isfinite(features).all():
                raise ValueError("Meta-features não finitas.")
            yield features, predictions, local_abs.mean(axis=1)

    def fit_meta(self, X_meta, y_meta):
        c = self.config
        batches = list(self.feature_batches(X_meta))
        features = np.concatenate([b[0] for b in batches])
        predictions = np.concatenate([b[1] for b in batches])
        labels = (np.abs(predictions - np.asarray(y_meta)[:, None]) / self.relevance.scale <= c.competence_tau).astype(int)
        flat_features = features.reshape(-1, features.shape[-1])
        weights = np.repeat(1.0 + c.relevance_lambda * self.relevance(y_meta), c.pool_size)
        self.meta_models = {}
        for name, sample_weight in [("meta_uniform", None), ("meta_relevance", weights)]:
            model = RandomForestClassifier(n_estimators=c.meta_trees, max_depth=8,
                                           min_samples_leaf=c.meta_min_leaf,
                                           random_state=self.seed, n_jobs=c.n_jobs)
            model.fit(flat_features, labels.ravel(), sample_weight=sample_weight)
            self.meta_models[name] = model
        self.meta_prevalence = float(labels.mean())
        self.meta_rare_count = int((self.relevance(y_meta) >= c.relevance_threshold).sum())
        if labels.min() == labels.max():
            warnings.warn("Meta-rótulos com uma única classe: seletor constante neste fold.")
        return self

    @staticmethod
    def competent_probability(model, features):
        columns = np.flatnonzero(model.classes_ == 1)
        if len(columns) == 0:
            return np.zeros(len(features))
        return model.predict_proba(features)[:, columns[0]]

    @staticmethod
    def combine(predictions, probabilities, threshold):
        selected = probabilities >= threshold
        empty = ~selected.any(axis=1)
        selected[empty] = True
        combined = (predictions * selected).sum(axis=1) / selected.sum(axis=1)
        return combined, selected.sum(axis=1), empty

    def predict(self, X):
        chunks = {name: [] for name in METHODS}
        selected_counts = {name: [] for name in self.meta_models}
        fallbacks = {name: [] for name in self.meta_models}
        for features, predictions, local_mae in self.feature_batches(X):
            chunks["single_best"].append(predictions[:, self.best])
            chunks["pool_mean"].append(predictions.mean(axis=1))
            chunks["local_mae"].append(predictions[np.arange(len(predictions)), local_mae.argmin(axis=1)])
            for name, model in self.meta_models.items():
                probabilities = self.competent_probability(model, features.reshape(-1, features.shape[-1])).reshape(predictions.shape)
                combined, count, fallback = self.combine(predictions, probabilities, self.config.selection_threshold)
                chunks[name].append(combined)
                selected_counts[name].append(count)
                fallbacks[name].append(fallback)
        diagnostics = {name: {"mean_selected": float(np.concatenate(selected_counts[name]).mean()),
                              "fallback_fraction": float(np.concatenate(fallbacks[name]).mean())}
                       for name in self.meta_models}
        return {name: np.concatenate(parts) for name, parts in chunks.items()}, diagnostics


def evaluate(y, prediction, relevance, threshold):
    error = np.asarray(prediction) - np.asarray(y)
    phi = relevance(y)
    rare = phi >= threshold
    # Integral contínua exata de sum_{phi_i >= t} erro_i², t em [0,1].
    sera = float(np.sum(phi * error**2))
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error**2))),
            "mae_rare": float(np.abs(error[rare]).mean()) if rare.any() else None,
            "rmse_rare": float(np.sqrt(np.mean(error[rare]**2))) if rare.any() else None,
            "sera": sera, "sera_per_sample": sera / len(y),
            "sera_scaled": sera / (len(y) * relevance.scale**2),
            "n_test": int(len(y)), "n_rare_test": int(rare.sum())}


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__}


def run_fold(X, y, outer_train, test, config, fold):
    start = time.perf_counter()
    parts = inner_partition(outer_train, config.seed + 1000 + fold)
    parts["test"] = np.sort(test)
    concatenated = np.concatenate(list(parts.values()))
    if len(np.unique(concatenated)) != len(y) or len(concatenated) != len(y):
        raise AssertionError("Divisões se sobrepõem ou não cobrem os dados.")
    p, d, m, t = [parts[name] for name in ["pool", "dsel", "meta", "test"]]
    model = DynamicRegression(config, config.seed + fold).fit_pool(X.iloc[p], y[p], X.iloc[d], y[d])
    model.fit_meta(X.iloc[m], y[m])
    predictions, diagnostics = model.predict(X.iloc[t])
    metrics = {name: evaluate(y[t], pred, model.relevance, config.relevance_threshold)
               for name, pred in predictions.items()}
    notes = []
    rare_counts = {name: int((model.relevance(y[indices]) >= config.relevance_threshold).sum())
                   for name, indices in parts.items()}
    for name, count in rare_counts.items():
        if count < 5:
            notes.append(f"{name}: apenas {count} casos relevantes pela função do piloto.")
    if model.meta_prevalence in (0, 1):
        notes.append("Meta-rótulos constantes: seleção degenerada neste fold.")
    report = {"fold": fold, "repeat": fold // config.n_splits, "split": fold % config.n_splits,
              "metrics": metrics, "diagnostics": diagnostics, "notes": notes,
              "sizes": {name: len(indices) for name, indices in parts.items()},
              "rare_counts": rare_counts, "relevance": model.relevance.metadata(),
              "meta_positive_fraction": model.meta_prevalence, "single_best_index": model.best,
              "k_effective": model.k, "kp_effective": model.kp,
              "seconds_total": float(time.perf_counter() - start)}
    frame = pd.DataFrame({"row_index": t, "y_true": y[t], "phi": model.relevance(y[t]), **predictions})
    return report, frame, parts


def run_suite(paths, output_dir, config, max_folds=None):
    """Retoma somente folds completos da mesma configuração, código e dados."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    failures, rows = [], []
    for path in paths:
        path = Path(path)
        X, y, target = load_dataset(path)
        run_info = {"config": asdict(config), "engine_sha256": ENGINE_SHA, "versions": versions(),
                    "source_commit": SOURCE_COMMIT, "dataset": path.stem,
                    "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "target": target}
        run_id = hashlib.sha256(json.dumps(run_info, sort_keys=True).encode()).hexdigest()[:16]
        destination = output_dir / path.stem / run_id
        atomic_json(destination / "run.json", run_info)
        outer = RepeatedKFold(n_splits=config.n_splits, n_repeats=config.n_repeats, random_state=config.seed)
        for fold, (outer_train, test) in enumerate(outer.split(X)):
            if max_folds is not None and fold >= max_folds:
                break
            folder = destination / f"fold_{fold:03d}"
            completed = folder / "result.json"
            try:
                if completed.exists() and (folder / "predictions.csv.gz").exists() and (folder / "splits.npz").exists():
                    report = json.loads(completed.read_text())
                    status = "retomado"
                else:
                    report, predictions, parts = run_fold(X, y, outer_train, test, config, fold)
                    folder.mkdir(parents=True, exist_ok=True)
                    temporary = folder / "predictions.tmp.csv.gz"
                    predictions.to_csv(temporary, index=False, compression="gzip")
                    temporary.replace(folder / "predictions.csv.gz")
                    np.savez_compressed(folder / "splits.npz", **parts)
                    atomic_json(completed, report)  # Marcador de conclusão gravado por último.
                    status = "calculado"
                for method, metrics in report["metrics"].items():
                    rows.append({"dataset": path.stem, "run_id": run_id, "fold": fold,
                                 "repeat": report["repeat"], "split": report["split"],
                                 "method": method, **metrics})
                print(f"{path.stem}: fold {fold + 1}/{config.n_splits * config.n_repeats} {status}", flush=True)
            except Exception as exc:
                failure = {"dataset": path.stem, "run_id": run_id, "fold": fold,
                           "error": str(exc), "traceback": traceback.format_exc()}
                failures.append(failure)
                atomic_json(folder / "error.json", failure)
                print(f"FALHA {path.stem}, fold {fold}: {exc}", flush=True)
    result = pd.DataFrame(rows)
    # Consolidado desta chamada; registros imutáveis por fold permanecem na pasta.
    if not result.empty:
        result.to_csv(output_dir / "results_current.csv", index=False)
    atomic_json(output_dir / "failures_current.json", failures)
    print(f"Concluídos: {len(result) // len(METHODS)} folds; falhas: {len(failures)}.")
    return result, failures


def summarize(result, metric="sera_scaled"):
    if result.empty:
        raise ValueError("Nenhum fold concluído.")
    # Só compara folds que contêm todos os métodos e a métrica para todos eles.
    wide = result.pivot(index=["dataset", "fold"], columns="method", values=metric).reindex(columns=METHODS).dropna()
    if wide.empty:
        return pd.DataFrame(), pd.DataFrame()
    by_dataset = wide.groupby("dataset").mean()
    ranks = by_dataset.rank(axis=1, method="average", ascending=True)
    summary = pd.DataFrame({"mean_rank": ranks.mean(), "datasets": ranks.count()}).sort_values("mean_rank")
    return by_dataset, summary
