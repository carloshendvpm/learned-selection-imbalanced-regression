"""Verify frozen V4.1 predictions and report cross-platform neighbor sensitivity.

No regressor is fitted. The original strict auditor remains unchanged.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

import analyze_v4 as analysis
import meta_des_v4 as v4


def verify(root, output):
    root = Path(root)
    protocol = json.loads((root / 'protocol_before_execution.json').read_text())
    assert protocol['code_sha256'] == v4.CODE_HASH
    assert analysis.ANALYSIS_HASH == json.loads((root / 'summary_current.json').read_text())['analysis_sha256']
    config = v4.V4Config(**protocol['config'])
    rows, feature_checks, differences = [], 0, []

    def check_features(label, Xh, yh, bank, Xq, predictions, relevance, saved):
        nonlocal feature_checks
        feature_checks += 1
        rebuilt = v4.meta_features(Xh, yh, bank, Xq, predictions, relevance, config)
        close = np.isclose(saved, rebuilt, rtol=1e-10, atol=1e-9)
        bad = np.flatnonzero(~close.all(axis=(1, 2)))
        if not len(bad):
            return
        prep = v4.base.fit_preprocessor(Xh)
        history, query = prep.transform(Xh), prep.transform(Xq)
        k = min(config.neighbors, len(history))
        boundary_tied = np.zeros(len(bad), dtype=bool)
        if len(history) > k:
            distances, _ = NearestNeighbors(n_neighbors=k + 1).fit(history).kneighbors(query[bad])
            boundary_tied = np.isclose(distances[:, k - 1], distances[:, k], rtol=1e-10, atol=1e-10)
        # Descriptive diagnostic only: the strict original tolerance above is
        # retained. This threshold never changes an audit verdict or a score.
        larger = np.abs(saved[bad] - rebuilt[bad]).max(axis=(1, 2)) > 1e-6
        # Query predictions, pool spread, relative position and mean distance
        # should be invariant even when equally distant neighbors change.
        invariant = bool(close[:, :, [4, 5, 6, 7]].all())
        differences.append({'call': label, 'rows': int(len(bad)),
                            'all_at_tied_k_boundary': bool(boundary_tied.all()),
                            'invariant_features_match': invariant,
                            'max_invariant_absolute_difference': float(np.abs(saved[:, :, [4, 5, 6, 7]] - rebuilt[:, :, [4, 5, 6, 7]]).max()),
                            'rows_above_1e_6': int(larger.sum()),
                            'rows_above_1e_6_all_at_tied_boundary': bool(boundary_tied[larger].all()),
                            'max_absolute_difference': float(np.abs(saved - rebuilt).max())})

    for dataset in protocol['datasets']:
        source = root / 'dataset_source' / (dataset + '.csv')
        X, y, _ = v4.base.load_dataset(source)
        groups = v4.groups_for(X)
        runs = list((root / dataset).glob('*/run.json'))
        assert len(runs) == 1
        run = runs[0].parent
        info = json.loads(runs[0].read_text())
        assert hashlib.sha256(source.read_bytes()).hexdigest() == info['source_sha256']
        for seed in config.outer_seeds:
            outer = GroupKFold(n_splits=config.n_splits, shuffle=True, random_state=seed)
            for fold, (train, test) in enumerate(outer.split(X, groups=groups)):
                folder = run / f'seed_{seed}' / f'fold_{fold:03d}'
                report = json.loads((folder / 'result.json').read_text())
                frame = pd.read_csv(folder / 'predictions.csv.gz')
                with np.load(folder / 'splits.npz') as splits, np.load(folder / 'trace_arrays.npz') as arrays:
                    np.testing.assert_array_equal(splits['outer_train'], train)
                    np.testing.assert_array_equal(splits['test'], test)
                    sa, sv = next(GroupShuffleSplit(n_splits=1, test_size=config.validation_fraction,
                        random_state=seed + 1000 + fold).split(X.iloc[train], groups=groups[train]))
                    selection, validation = train[np.sort(sa)], train[np.sort(sv)]
                    np.testing.assert_array_equal(splits['selection'], selection)
                    np.testing.assert_array_equal(splits['validation'], validation)
                    for left, right in [(train, test), (selection, validation)]:
                        assert not np.intersect1d(groups[left], groups[right]).size
                    assignment = v4.fold_ids(X.iloc[selection], config, seed + 1100 + fold)
                    np.testing.assert_array_equal(splits['selection_assignment'], assignment)
                    np.testing.assert_array_equal(splits['final_assignment'],
                        v4.fold_ids(X.iloc[train], config, seed + 1300 + fold))
                    relevance = v4.base.PilotRelevance(y[selection])
                    np.testing.assert_array_equal(frame.row_index, test)
                    np.testing.assert_allclose(frame.y_true, y[test], rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(frame.phi, relevance(y[test]), rtol=1e-12, atol=1e-12)
                    label = f'{dataset}/seed_{seed}/fold_{fold}'
                    for q in range(config.crossfit_splits):
                        h, t = np.flatnonzero(assignment != q), np.flatnonzero(assignment == q)
                        check_features(label + f'/train_{q}', X.iloc[selection[h]], y[selection[h]],
                            arrays['historical_banks'][q, h], X.iloc[selection[t]], arrays['train_P'][t],
                            v4.base.PilotRelevance(y[selection[h]]), arrays['train_z'][t])
                    check_features(label + '/validation', X.iloc[selection], y[selection], arrays['train_P'],
                        X.iloc[validation], arrays['validation_P'], relevance, arrays['validation_z'])
                    check_features(label + '/test', X.iloc[train], y[train], arrays['final_bank'], X.iloc[test],
                        arrays['test_P'], v4.base.PilotRelevance(y[train]), arrays['test_z'])
                    for name in ['dynamic_sera', 'dynamic_sera_hardness']:
                        assert v4.choose(report['candidates'][name]) == report['choices'][name]
                        for candidate in report['candidates'][name]:
                            w = analysis.selected_weights(candidate, arrays['validation_z'], report, name)
                            score = v4.score(y[validation], (arrays['validation_P'] * w).sum(axis=1), relevance)
                            np.testing.assert_allclose(score, candidate['score'], rtol=1e-8, atol=1e-9)
                        w = analysis.selected_weights(report['choices'][name], arrays['test_z'], report, name)
                        np.testing.assert_allclose(w, arrays['weights__' + name], rtol=1e-10, atol=1e-10)
                    for name in ['pool_mean', 'single_best_val', 'static_sera_raw', 'static_guarded',
                                 'dynamic_sera', 'dynamic_sera_hardness']:
                        w = arrays['weights__' + name]
                        assert (w >= 0).all()
                        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-10)
                        np.testing.assert_allclose((arrays['test_P'] * w).sum(axis=1), frame[name], rtol=1e-10, atol=1e-8)
                    for j, name in enumerate(v4.EXPERTS):
                        np.testing.assert_allclose(arrays['test_P'][:, j], frame[name], rtol=1e-10, atol=1e-8)
                    for name in v4.METHODS:
                        measured = v4.base.evaluate(y[test], frame[name].to_numpy(), relevance, config.relevance_threshold)
                        for key, value in measured.items():
                            stored = report['metrics'][name][key]
                            if value is None:
                                assert stored is None
                            else:
                                np.testing.assert_allclose(value, stored, rtol=1e-8, atol=1e-8)
                        # Independent analytic SERA identity, using frozen phi and scale.
                        sera = np.mean(frame.phi.to_numpy() * ((frame[name].to_numpy() - y[test]) / relevance.scale) ** 2)
                        np.testing.assert_allclose(sera, measured['sera_scaled'], rtol=1e-10, atol=1e-10)
                        rows.append({'dataset': dataset, 'seed': seed, 'method': name, 'fold': fold, **measured})
        print('Verified', dataset, flush=True)
    results = pd.DataFrame(rows)
    stored = pd.read_csv(root / 'results_current.csv')
    keys = ['dataset', 'seed', 'fold', 'method']
    for metric in ['sera_scaled', 'mae', 'mae_rare', 'rmse']:
        np.testing.assert_allclose(results.sort_values(keys)[metric], stored.sort_values(keys)[metric],
                                   rtol=1e-8, atol=1e-8, equal_nan=True)
    grouped = results.groupby(['dataset', 'method'])[['sera_scaled', 'mae', 'mae_rare', 'rmse']].mean().reset_index()
    expected = len(protocol['datasets']) * len(config.outer_seeds) * config.n_splits
    assert len(results) == expected * len(v4.METHODS)
    result = {'folds': expected, 'evaluations': len(results), 'predictions_weights_metrics_splits_match': True,
              'feature_calls': feature_checks, 'strict_feature_reconstruction_matches': not differences,
              'feature_calls_with_differences': len(differences),
              'different_query_rows_across_calls': sum(d['rows'] for d in differences),
              'all_differences_at_tied_neighbor_boundary': all(d['all_at_tied_k_boundary'] for d in differences),
              'all_invariant_features_match': all(d['invariant_features_match'] for d in differences),
              'diagnostic_absolute_difference_threshold': 1e-6,
              'query_rows_above_1e_6': sum(d['rows_above_1e_6'] for d in differences),
              'rows_above_1e_6_all_at_tied_boundary': all(d['rows_above_1e_6_all_at_tied_boundary'] for d in differences),
              'max_invariant_absolute_difference': max((d['max_invariant_absolute_difference'] for d in differences), default=0.),
              'differences': differences, 'cloud_versions': protocol['versions'],
              'local_versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                                 'sklearn': sklearn.__version__, 'scipy': scipy.__version__},
              'scope': 'No refit. Stored features used for weight/choice/prediction verification. Neighbor reconstruction differences reported, never suppressed.'}
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'differences'}, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive_directory')
    parser.add_argument('output_json')
    args = parser.parse_args()
    verify(args.archive_directory, args.output_json)
