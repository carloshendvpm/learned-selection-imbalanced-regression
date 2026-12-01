"""Frozen-base experiment: stable neighbors and a four-parameter correction gate.

Only meta-models are fitted. V4.1 expert predictions and honest historical banks
are reused byte-for-byte; the original engine and results remain unchanged.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import math
import time
import traceback

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

import meta_des_v4 as v4

SOURCE_HASH = '02d69f726e4642216f156a2312f3a6be690eea7b293e81bf0a5dcde480a8f8fa'
SOURCE_ARCHIVE_HASH = '4024b8000d58e4da5c24c44ee63201f0125d637cb76c097e34ff059f7dc1dee6'
EXPERTS = v4.EXPERTS
METHODS = EXPERTS + ['pool_mean', 'single_best_val', 'static_sera_raw', 'static_guarded',
                     'dynamic_v4_1', 'dynamic_full_stable', 'dynamic_correction']
CORRECTION_FEATURES = ['historical_rf_to_wercs_gain', 'historical_gain_spread',
                       'query_wercs_static_disagreement']
CODE_HASH = hashlib.sha256(Path(__file__).read_bytes() + Path(v4.__file__).read_bytes()
                           + Path(v4.base.__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class V5Config:
    penalties: tuple = (.01, .1, 1.)
    alphas: tuple = (.5, 1.)
    correction_prior: float = .1
    distance_decimals: int = 12
    query_chunk: int = 64
    max_iter: int = 300

    def __post_init__(self):
        if not self.penalties or any(p <= 0 for p in self.penalties):
            raise ValueError('Positive penalties required.')
        if not self.alphas or any(not 0 < a <= 1 for a in self.alphas):
            raise ValueError('Alphas must be in (0,1]; the static alternative is explicit.')
        if not 0 < self.correction_prior < 1 or not 0 <= self.distance_decimals <= 14:
            raise ValueError('Invalid prior/distance quantization.')
        if self.query_chunk < 1 or self.max_iter < 1:
            raise ValueError('Positive sizes required.')


def protocol(config):
    return {'version': 'v5.0', 'code_sha256': CODE_HASH, 'config': asdict(config),
        'source_v4_code_sha256': SOURCE_HASH, 'source_archive_sha256': SOURCE_ARCHIVE_HASH,
        'methods': METHODS, 'primary_candidate': 'dynamic_correction',
        'primary_reference': 'static_sera_raw', 'primary_metric': 'sera_scaled',
        'scope': 'Exploratory follow-up on the same previously examined 30 datasets, seed 101. Not independent confirmation.',
        'cached_bases': 'No new RF fits. Reuse V4.1 P, honest double-exclusion historical banks, final OOF bank, splits and relevance. Baseline predictions are identical.',
        'neighbors': 'Finite numeric predictors; centered population standardization using math.fsum. Squared distances accumulated feature by feature without BLAS, rounded to 12 decimals; ties ordered by original source row ID. Quantized distances also determine proximity weights.',
        'full_gate_control': 'V4.1 36-parameter gate refitted with stable neighbors, same train/validation split, loss, penalties, alpha grid and RF/static alternatives. Legacy V4.1 predictions remain a separate method.',
        'correction_gate': 'Four parameters (intercept + three features), logistic gate with prior 0.1. Prediction f_static + alpha*g(z)*(f_WERCS-f_static); same three penalties and two alphas as full gate. RF/static alternatives identical.',
        'training_anchor': 'For each meta-query fold q, static weights fitted on historical bank H excluding q and labels y_H only. Query static anchor uses those weights and held-out expert predictions. Historical gain features compare RF to WERCS, not an in-sample fitted static residual.',
        'correction_features': CORRECTION_FEATURES,
        'ablation_scope': 'Correction changes the gate parameterization, three features and cross-fitted training anchor jointly. It does not isolate parameter count from feature design.',
        'historical_gain': 'phi_H(y_h)*[(P_RF-y_h)^2-(P_WERCS-y_h)^2]/scale_H^2; proximity mean and standard deviation. Third feature is abs(P_WERCS-query_static_anchor)/scale_H. No true query target or true query relevance enters features.',
        'selection': 'Same V4.1 selection subset A and 20% group-held-out V. Gates fitted on A; parameters/alpha selected on V only. No new inner CV in this ablation, to isolate the gate.',
        'final_anchor': 'Static weights fitted on V4.1 A OOF predictions are kept for validation/test, as in the static control. Cross-fitted training anchors differ; this distribution shift is explicit.',
        'relevance': 'Same exploratory PCHIP, same selection-fit evaluation relevance as V4.1; not IRon equivalence. Feature relevance fitted only on each history.',
        'loss': 'Same SERA-only objective plus L2. No additional global-error constraint in this ablation; global MAE/RMSE and rare MAE are reported.',
        'future_changes_not_in_this_round': ['Repeated inner CV', 'New expert families', 'Global-error constraints', 'IRon reference relevance'],
        'practical_screen': {'wins_vs_static_raw': 18, 'median_sera_gain_vs_static_pct': 2.,
            'median_rare_mae_degradation_max_pct': 0., 'median_sera_gain_vs_rf_positive': True,
            'note': 'Exploratory practical threshold, distinct from Holm significance; stronger static reference than V4.1.'}}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stable_neighbors(X_history, X_query, k, config):
    """Return distances and history positions with an explicit, stable tie rule."""
    h = X_history.to_numpy(dtype=float)
    q = X_query.to_numpy(dtype=float)
    ids = X_history.index.to_numpy(dtype=np.int64)
    if not len(h) or h.shape[1] != q.shape[1] or not np.isfinite(h).all() or not np.isfinite(q).all():
        raise ValueError('Finite numeric history/query with matching columns required.')
    if len(np.unique(ids)) != len(ids) or k < 1:
        raise ValueError('Unique original history row IDs and positive k required.')
    center = np.array([math.fsum(h[:, j]) / len(h) for j in range(h.shape[1])])
    scale = np.array([math.sqrt(math.fsum((h[:, j] - center[j]) ** 2) / len(h))
                      for j in range(h.shape[1])])
    scale = np.where(scale > 1e-12, scale, 1.)
    h, q = (h - center) / scale, (q - center) / scale
    k = min(k, len(h))
    positions = np.empty((len(q), k), dtype=np.int64)
    distances = np.empty((len(q), k), dtype=float)
    for start in range(0, len(q), config.query_chunk):
        stop = min(start + config.query_chunk, len(q))
        sq = np.zeros((stop - start, len(h)))
        for j in range(h.shape[1]):
            delta = q[start:stop, j, None] - h[None, :, j]
            sq += delta * delta
        sq = np.round(sq, config.distance_decimals)
        for local, row in enumerate(sq):
            boundary = np.partition(row, k - 1)[k - 1]
            nearer = np.flatnonzero(row < boundary)
            tied = np.flatnonzero(row == boundary)
            tied = tied[np.argsort(ids[tied], kind='stable')]
            chosen = np.r_[nearer, tied[:k - len(nearer)]]
            chosen = chosen[np.lexsort((ids[chosen], row[chosen]))]
            positions[start + local] = chosen
            distances[start + local] = np.sqrt(row[chosen])
    return distances, positions


def features(Xh, yh, bank, Xq, P, anchor, relevance, source_config, config):
    distances, ids = stable_neighbors(Xh, Xq, source_config.neighbors, config)
    proximity = 1 / (1 + distances)
    proximity /= proximity.sum(axis=1, keepdims=True)
    errors = (bank - yh[:, None]) / relevance.scale
    local = errors[ids]
    weighted = relevance(yh)[ids] * proximity
    total = weighted.sum(axis=1, keepdims=True)
    risk_weights = np.divide(weighted, total, out=proximity.copy(), where=total > 1e-12)
    average = P.mean(axis=1, keepdims=True)
    full = np.stack([
        (np.abs(local) * proximity[:, :, None]).sum(axis=1),
        (local ** 2 * proximity[:, :, None]).sum(axis=1),
        (local ** 2 * risk_weights[:, :, None]).sum(axis=1),
        (local * proximity[:, :, None]).sum(axis=1),
        (P - average) / relevance.scale,
        np.broadcast_to(P.std(axis=1, keepdims=True) / relevance.scale, P.shape),
        (P - relevance.center) / relevance.scale,
        np.broadcast_to((distances * proximity).sum(axis=1, keepdims=True), P.shape)], axis=2)
    gain = relevance(yh) * (errors[:, 0] ** 2 - errors[:, 3] ** 2)
    local_gain = gain[ids]
    gain_mean = (local_gain * proximity).sum(axis=1)
    gain_sd = np.sqrt(((local_gain - gain_mean[:, None]) ** 2 * proximity).sum(axis=1))
    correction = np.column_stack([gain_mean, gain_sd, np.abs(P[:, 3] - anchor) / relevance.scale])
    if not np.isfinite(full).all() or not np.isfinite(correction).all():
        raise ValueError('Non-finite meta-features.')
    return {'full': full, 'correction': correction, 'neighbor_ids': ids, 'distances': distances}


def training_features(X, y, P, banks, assignment, source_config, config, anchor_weights=None):
    n = len(y)
    result = {'full': np.empty((n, 4, 8)), 'correction': np.empty((n, 3)),
              'anchor': np.empty(n), 'anchor_weights': np.empty((source_config.crossfit_splits, 4)),
              'neighbor_ids': np.empty((n, min(source_config.neighbors, min(np.sum(assignment != q)
                    for q in range(source_config.crossfit_splits)))), dtype=np.int64),
              'distances': np.empty((n, min(source_config.neighbors, min(np.sum(assignment != q)
                    for q in range(source_config.crossfit_splits)))))}
    # Equal k is guaranteed by the registered datasets; reject very small histories.
    if result['neighbor_ids'].shape[1] != source_config.neighbors:
        raise ValueError('Insufficient history for registered k.')
    for q in range(source_config.crossfit_splits):
        h, held = np.flatnonzero(assignment != q), np.flatnonzero(assignment == q)
        relevance = v4.base.PilotRelevance(y[h])
        w = v4.static_weights(banks[q, h], y[h], relevance)[0] if anchor_weights is None else anchor_weights[q]
        anchor = P[held] @ w
        built = features(X.iloc[h], y[h], banks[q, h], X.iloc[held], P[held], anchor,
                         relevance, source_config, config)
        result['anchor_weights'][q] = w
        result['anchor'][held] = anchor
        for key in ['full', 'correction', 'distances']:
            result[key][held] = built[key]
        result['neighbor_ids'][held] = h[built['neighbor_ids']]
    return result


def correction_objective(params, z, anchor, delta, y, phi, prior_logit, penalty, normalizer):
    gate = expit(prior_logit + params[0] + z @ params[1:])
    error = anchor + gate * delta - y
    loss = np.mean(phi * error ** 2) / normalizer + penalty * np.dot(params, params)
    d = 2 * phi * error * delta * gate * (1 - gate) / len(y) / normalizer
    gradient = np.r_[d.sum(), z.T @ d] + 2 * penalty * params
    return float(loss), gradient


class CorrectionGate:
    def __init__(self, penalty):
        self.penalty = penalty

    def transform(self, z):
        return np.clip((z - self.mean) / self.sd, -5, 5)

    def fit(self, z, anchor, specialist, y, relevance, config):
        self.mean, self.sd = z.mean(axis=0), z.std(axis=0)
        self.sd = np.where(self.sd > 1e-8, self.sd, 1.)
        self.prior_logit = float(np.log(config.correction_prior / (1 - config.correction_prior)))
        target, reference = (y - relevance.center) / relevance.scale, (anchor - relevance.center) / relevance.scale
        delta = (specialist - anchor) / relevance.scale
        phi, loss_name = v4.selection_weights(y, relevance)
        normalizer = max(float(np.mean(phi * (reference - target) ** 2)), 1e-8)
        fitted = minimize(correction_objective, np.zeros(z.shape[1] + 1),
            args=(self.transform(z), reference, delta, target, phi, self.prior_logit, self.penalty, normalizer),
            jac=True, method='L-BFGS-B', options={'maxiter': config.max_iter, 'ftol': 1e-11, 'gtol': 1e-7})
        if not fitted.success or not np.isfinite(fitted.x).all():
            raise ValueError('Correction gate optimization failed: ' + str(fitted.message))
        self.params = fitted.x
        self.info = {'params': self.params.tolist(), 'mean': self.mean.tolist(), 'sd': self.sd.tolist(),
            'prior_logit': self.prior_logit, 'penalty': self.penalty, 'loss_name': loss_name,
            'iterations': int(fitted.nit), 'objective': float(fitted.fun), 'success': bool(fitted.success)}
        return self

    def strength(self, z):
        return expit(self.prior_logit + self.params[0] + self.transform(z) @ self.params[1:])


def fit_gates(training, P, y, relevance, static, source_config, config):
    # This function has no validation or test labels in its interface.
    full, correction = {}, {}
    for penalty in config.penalties:
        full[penalty] = v4.SeraGate(penalty).fit(training['full'], P, y, relevance, static, source_config)
        correction[penalty] = CorrectionGate(penalty).fit(training['correction'], training['anchor'],
            P[:, 3], y, relevance, config)
    return {'dynamic_full_stable': full, 'dynamic_correction': correction}


def candidate_weights(name, candidate, built, P, static, gates):
    n = len(P)
    if candidate['kind'] == 'rf':
        w = np.zeros_like(P); w[:, 0] = 1
        return w
    if candidate['kind'] == 'static':
        return np.broadcast_to(static, P.shape).copy()
    model = gates[name][candidate['penalty']]
    alpha = candidate['alpha']
    if name == 'dynamic_full_stable':
        return (1 - alpha) * static + alpha * model.weights(built['full'])
    strength = alpha * model.strength(built['correction'])
    w = (1 - strength[:, None]) * static
    w[:, 3] += strength
    return w


def select(gates, built, P, y, relevance, static, config):
    choices, all_candidates = {}, {}
    for name in gates:
        candidates = [{'kind': 'rf'}, {'kind': 'static'}]
        candidates += [{'kind': 'dynamic', 'penalty': p, 'alpha': alpha}
                       for p in config.penalties for alpha in config.alphas]
        for row in candidates:
            w = candidate_weights(name, row, built, P, static, gates)
            row['score'] = v4.score(y, (P * w).sum(axis=1), relevance)
        choices[name] = dict(v4.choose(candidates))
        all_candidates[name] = candidates
    return choices, all_candidates


def build_fold(X, y, source_folder, source_config, config):
    """Fit from outer training only; read external y only after predictions exist."""
    source_folder = Path(source_folder)
    report0 = json.loads((source_folder / 'result.json').read_text())
    with np.load(source_folder / 'splits.npz') as s:
        splits = {k: s[k].copy() for k in s.files}
    with np.load(source_folder / 'trace_arrays.npz') as s:
        source = {k: s[k].copy() for k in ['train_P', 'historical_banks', 'validation_P', 'test_P', 'final_bank']}
    a, validation, train, test = [splits[k] for k in ['selection', 'validation', 'outer_train', 'test']]
    relevance = v4.base.PilotRelevance(y[a])
    static = np.asarray(report0['static_weights'])
    training = training_features(X.iloc[a], y[a], source['train_P'], source['historical_banks'],
        splits['selection_assignment'], source_config, config)
    gates = fit_gates(training, source['train_P'], y[a], relevance, static, source_config, config)
    vb = features(X.iloc[a], y[a], source['train_P'], X.iloc[validation], source['validation_P'],
        source['validation_P'] @ static, relevance, source_config, config)
    choices, candidates = select(gates, vb, source['validation_P'], y[validation], relevance, static, config)
    # No external target was consulted in the steps above.
    tb = features(X.iloc[train], y[train], source['final_bank'], X.iloc[test], source['test_P'],
        source['test_P'] @ static, v4.base.PilotRelevance(y[train]), source_config, config)
    old = pd.read_csv(source_folder / 'predictions.csv.gz', float_precision='round_trip')
    np.testing.assert_array_equal(old.row_index, test)
    predictions = {name: old[name].to_numpy() for name in v4.METHODS if name != 'dynamic_sera_hardness'}
    predictions['dynamic_v4_1'] = predictions.pop('dynamic_sera')
    weights = {}
    for name, choice in choices.items():
        weights[name] = candidate_weights(name, choice, tb, source['test_P'], static, gates)
        predictions[name] = (source['test_P'] * weights[name]).sum(axis=1)
    frame = pd.DataFrame({'row_index': test, 'y_true': y[test], 'phi': relevance(y[test]), **predictions})
    metrics = {name: v4.base.evaluate(y[test], frame[name].to_numpy(), relevance,
                                     source_config.relevance_threshold) for name in METHODS}
    arrays = dict(source)
    arrays.update({'train_anchor': training['anchor'], 'anchor_weights': training['anchor_weights']})
    for prefix, built in [('train', training), ('validation', vb), ('test', tb)]:
        for key in ['full', 'correction', 'neighbor_ids', 'distances']:
            arrays[prefix + '_' + key] = built[key]
    arrays.update({'weights__' + name: w for name, w in weights.items()})
    report = {'static_weights': static.tolist(), 'choices': choices, 'candidates': candidates,
        'gates': {name: {str(p): model.info for p, model in models.items()} for name, models in gates.items()},
        'metrics': metrics, 'relevance': relevance.metadata(), 'source_metrics': report0['metrics'],
        'rare_test': int((frame.phi >= source_config.relevance_threshold).sum()),
        'rare_validation': int((relevance(y[validation]) >= source_config.relevance_threshold).sum()),
        'source_files_sha256': {n: digest(source_folder / n)
            for n in ['result.json', 'predictions.csv.gz', 'splits.npz', 'trace_arrays.npz']}}
    return report, frame, arrays, splits


def run_suite(source_root, output_root, config, datasets=None, max_folds=None):
    source_root, output_root = Path(source_root), Path(output_root)
    original = json.loads((source_root / 'protocol_before_execution.json').read_text())
    assert original['code_sha256'] == SOURCE_HASH == v4.CODE_HASH
    assert original['config']['outer_seeds'] == [101]
    datasets = original['datasets'] if datasets is None else list(datasets)
    source_config = v4.V4Config(**original['config'])
    frozen = {**protocol(config), 'versions': v4.versions(), 'datasets': datasets,
              'source_config': original['config'], 'source_protocol_sha256': digest(source_root / 'protocol_before_execution.json')}
    output_root.mkdir(parents=True, exist_ok=True)
    marker = output_root / 'protocol_before_execution.json'
    if marker.exists():
        assert json.loads(marker.read_text()) == json.loads(json.dumps(frozen)), 'Different protocol; use another output folder.'
    else:
        v4.base.atomic_json(marker, frozen)
    rows, failures = [], []
    for dataset in datasets:
        path = source_root / 'dataset_source' / (dataset + '.csv')
        X, y, _ = v4.base.load_dataset(path)
        runs = list((source_root / dataset).glob('*/run.json'))
        assert len(runs) == 1
        info = json.loads(runs[0].read_text())
        assert digest(path) == info['source_sha256']
        for folder in sorted(runs[0].parent.glob('seed_101/fold_*')):
            fold = int(folder.name.split('_')[1])
            if max_folds is not None and fold >= max_folds:
                continue
            destination = output_root / dataset / 'seed_101' / folder.name
            try:
                result_path = destination / 'result.json'
                required = ['predictions.csv.gz', 'traces.npz', 'splits.npz']
                if result_path.exists() and all((destination / n).exists() for n in required):
                    result = json.loads(result_path.read_text())
                    assert result['code_sha256'] == CODE_HASH
                    for n, h in result['source_files_sha256'].items():
                        assert digest(folder / n) == h
                    status = 'resumed'
                else:
                    start = time.perf_counter()
                    result, frame, arrays, splits = build_fold(X, y, folder, source_config, config)
                    result.update(code_sha256=CODE_HASH, seconds=time.perf_counter() - start)
                    destination.mkdir(parents=True, exist_ok=True)
                    frame.to_csv(destination / 'predictions.csv.gz', index=False, compression='gzip')
                    np.savez_compressed(destination / 'traces.npz', **arrays)
                    np.savez_compressed(destination / 'splits.npz', **splits)
                    v4.base.atomic_json(result_path, result)
                    status = 'computed'
                for name, values in result['metrics'].items():
                    rows.append({'dataset': dataset, 'seed': 101, 'fold': fold, 'method': name, **values})
                print(f'{dataset} | fold {fold + 1}/5: {status}', flush=True)
            except Exception as error:
                failures.append({'dataset': dataset, 'fold': fold, 'error': str(error), 'traceback': traceback.format_exc()})
                v4.base.atomic_json(destination / 'error.json', failures[-1])
                print(f'FAIL {dataset}: {error}', flush=True)
            pd.DataFrame(rows).to_csv(output_root / 'results_current.csv', index=False)
            v4.base.atomic_json(output_root / 'failures_current.json', failures)
    return pd.DataFrame(rows), failures
