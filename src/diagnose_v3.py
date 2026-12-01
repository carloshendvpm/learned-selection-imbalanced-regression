"""Diagnóstico pós-hoc de limites convexos; lê checkpoints, sem ajustar modelos."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


def diagnose(root, require_complete=True):
    root = Path(root)
    protocol = json.loads((root / 'protocol_before_execution.json').read_text())
    expected = (len(protocol['selected_datasets']) * protocol['config']['n_splits']
                * len(protocol['config']['outer_seeds']))
    results = pd.read_csv(root / 'results_current.csv')
    rows = []
    for dataset, run_id, seed, fold in results[
        ['dataset', 'run_id', 'seed', 'fold']
    ].drop_duplicates().itertuples(index=False, name=None):
        folder = root / dataset / run_id / f'seed_{seed}' / f'fold_{fold:03d}'
        report = json.loads((folder / 'result.json').read_text())
        frame = pd.read_csv(folder / 'test.csv.gz')
        with np.load(folder / 'test_arrays.npz') as arrays:
            pool = arrays['pool_predictions']
        y, phi = frame.y_true.to_numpy(), frame.phi.to_numpy()
        assert len(pool) == len(y) == report['sizes']['test']
        scale = float(report['relevance']['scale'])
        assert scale > 0 and np.isfinite(pool).all()
        assert ((phi >= 0) & (phi <= 1)).all()
        lower, upper = pool.min(axis=1), pool.max(axis=1)
        convex = np.clip(y, lower, upper)
        np.testing.assert_allclose(convex, frame.oracle_convex, rtol=1e-10, atol=1e-8)
        nearest = pool[np.arange(len(y)), np.abs(pool - y[:, None]).argmin(axis=1)]
        rare = phi >= protocol['config']['relevance_threshold']
        outside = (y < lower) | (y > upper)
        sera = lambda pred: float(np.mean(phi * ((pred - y) / scale) ** 2))
        row = {'dataset': dataset, 'seed': int(seed), 'fold': int(fold),
               'n_test': len(y), 'n_rare': int(rare.sum()),
               'outside_pool_fraction': float(outside.mean()),
               'rare_outside_pool_fraction': float(outside[rare].mean()) if rare.any() else np.nan,
               'oracle_convex': sera(convex), 'oracle_member': sera(nearest)}
        for method in protocol['methods']:
            row[method] = sera(frame[method].to_numpy())
            np.testing.assert_allclose(row[method], report['metrics'][method]['sera_scaled'],
                                       rtol=1e-8, atol=1e-8)
        for method in ['pool_mean', 'local_mean_selection', 'local_sera_shrink',
                       'static_sera_stack', 'meta_relevance_fixed', 'meta_relevance_tuned']:
            pred = frame[method].to_numpy()
            assert np.all(pred >= lower - 1e-7 * np.maximum(1, np.abs(lower)))
            assert np.all(pred <= upper + 1e-7 * np.maximum(1, np.abs(upper)))
            assert row[method] >= row['oracle_convex'] - 1e-8
        assert row['oracle_member'] >= row['oracle_convex'] - 1e-8
        rows.append(row)
    folds = pd.DataFrame(rows)
    if require_complete:
        assert len(folds) == expected
    assert not folds.duplicated(['dataset', 'seed', 'fold']).any()
    numeric = folds.select_dtypes('number').columns.difference(['seed', 'fold'])
    # Igual peso por semente dentro de cada base; folds não são réplicas independentes.
    seeds = folds.groupby(['dataset', 'seed'])[numeric].mean().reset_index()
    datasets = seeds.groupby('dataset')[numeric].mean()
    comparisons = []
    for reference in ['rf_pool', 'rf_relevance_pool', 'rf_full', 'rf_relevance_full']:
        for oracle in ['oracle_convex', 'oracle_member']:
            delta = datasets[oracle] - datasets[reference]
            tied = np.isclose(datasets[oracle], datasets[reference], rtol=1e-10, atol=1e-12)
            comparisons.append({'oracle': oracle, 'reference': reference,
                                'oracle_wins': int(((delta < 0) & ~tied).sum()),
                                'ties': int(tied.sum()),
                                'oracle_losses': int(((delta > 0) & ~tied).sum())})
    gaps = []
    available = datasets.pool_mean - datasets.oracle_convex
    for method in ['meta_relevance_tuned', 'local_sera_shrink', 'static_sera_stack']:
        captured = (datasets.pool_mean - datasets[method]) / available.where(available > 1e-12)
        gaps.append({'method': method, 'datasets_with_available_gap': int(captured.notna().sum()),
                     'median_fraction_oracle_gap_captured': float(captured.median())})
    summary = {'post_hoc': True, 'training_performed': False,
               'folds': len(folds), 'expected_folds': expected,
               'complete': len(folds) == expected, 'datasets': len(datasets),
               'original_engine_sha256': protocol['code_sha256'],
               'diagnostic_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'oracle_comparisons': comparisons, 'gap_captured': gaps,
               'median_dataset_fraction_targets_outside_pool': float(datasets.outside_pool_fraction.median()),
               'median_dataset_fraction_rare_targets_outside_pool': float(datasets.rare_outside_pool_fraction.median()),
               'limits': 'Oráculos usam y de teste e não são métodos executáveis. Limite apenas para pesos convexos do pool congelado; não cobre pesos negativos, correção de viés ou novos regressores. Diagnóstico descritivo pós-hoc, sem novos testes de hipótese.'}
    output = root / 'posthoc_oracle'
    output.mkdir(exist_ok=True)
    folds.to_csv(output / 'folds.csv', index=False)
    seeds.to_csv(output / 'by_dataset_seed.csv', index=False)
    datasets.to_csv(output / 'by_dataset.csv')
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    diagnose(sys.argv[1])
