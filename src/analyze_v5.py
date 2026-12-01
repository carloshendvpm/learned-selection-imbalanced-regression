"""Strict trace audit and preregistered paired comparisons for V5."""
from pathlib import Path
import hashlib
import html
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import analyze_v4
import meta_des_v5 as v5

PAIRS = [('dynamic_correction', 'static_sera_raw'),
         ('dynamic_correction', 'dynamic_full_stable'),
         ('dynamic_correction', 'rf_full'),
         ('dynamic_correction', 'pool_mean'),
         ('dynamic_correction', 'single_best_val'),
         ('dynamic_full_stable', 'static_sera_raw'),
         ('dynamic_full_stable', 'dynamic_v4_1'),
         ('static_sera_raw', 'pool_mean')]
ANALYSIS_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def reconstructed_weights(name, candidate, built, P, report):
    static = np.asarray(report['static_weights'])
    if candidate['kind'] == 'rf':
        w = np.zeros_like(P); w[:, 0] = 1
        return w
    if candidate['kind'] == 'static':
        return np.broadcast_to(static, P.shape).copy()
    info = report['gates'][name][str(candidate['penalty'])]
    if name == 'dynamic_full_stable':
        conditional = analyze_v4.gate_weights(built['full'], info)
        return (1 - candidate['alpha']) * static + candidate['alpha'] * conditional
    z = np.clip((built['correction'] - np.asarray(info['mean'])) / np.asarray(info['sd']), -5, 5)
    params = np.asarray(info['params'])
    strength = candidate['alpha'] * expit(info['prior_logit'] + params[0] + z @ params[1:])
    weights = (1 - strength[:, None]) * static
    weights[:, 3] += strength
    return weights


def audit(root, source_root, require_complete=True):
    root, source_root = Path(root), Path(source_root)
    protocol = json.loads((root / 'protocol_before_execution.json').read_text())
    assert protocol['code_sha256'] == v5.CODE_HASH
    assert protocol['source_protocol_sha256'] == v5.digest(source_root / 'protocol_before_execution.json')
    config = v5.V5Config(**protocol['config'])
    sc = v5.v4.V4Config(**protocol['source_config'])
    results = pd.read_csv(root / 'results_current.csv')
    checked, choices = [], []
    for dataset in protocol['datasets']:
        source = source_root / 'dataset_source' / (dataset + '.csv')
        X, y, _ = v5.v4.base.load_dataset(source)
        groups = v5.v4.groups_for(X)
        runs = list((source_root / dataset).glob('*/run.json'))
        assert len(runs) == 1
        source_run = runs[0].parent
        assert v5.digest(source) == json.loads(runs[0].read_text())['source_sha256']
        outer = GroupKFold(n_splits=sc.n_splits, shuffle=True, random_state=101)
        for fold, (train, test) in enumerate(outer.split(X, groups=groups)):
            folder = root / dataset / 'seed_101' / f'fold_{fold:03d}'
            if not (folder / 'result.json').exists():
                continue
            original = source_run / 'seed_101' / f'fold_{fold:03d}'
            report = json.loads((folder / 'result.json').read_text())
            assert report['code_sha256'] == v5.CODE_HASH
            for n, digest in report['source_files_sha256'].items():
                assert v5.digest(original / n) == digest
            frame = pd.read_csv(folder / 'predictions.csv.gz', float_precision='round_trip')
            old = pd.read_csv(original / 'predictions.csv.gz', float_precision='round_trip')
            report0 = json.loads((original / 'result.json').read_text())
            with np.load(folder / 'splits.npz') as s, np.load(folder / 'traces.npz') as a, np.load(original / 'trace_arrays.npz') as a0:
                np.testing.assert_array_equal(s['outer_train'], train)
                np.testing.assert_array_equal(s['test'], test)
                ia, iv = next(GroupShuffleSplit(n_splits=1, test_size=sc.validation_fraction,
                    random_state=1101 + fold).split(X.iloc[train], groups=groups[train]))
                selection, validation = train[np.sort(ia)], train[np.sort(iv)]
                np.testing.assert_array_equal(s['selection'], selection)
                np.testing.assert_array_equal(s['validation'], validation)
                for left, right in [(train, test), (selection, validation)]:
                    assert not np.intersect1d(groups[left], groups[right]).size
                assignment = v5.v4.fold_ids(X.iloc[selection], sc, 1201 + fold)
                np.testing.assert_array_equal(s['selection_assignment'], assignment)
                np.testing.assert_array_equal(s['final_assignment'], v5.v4.fold_ids(X.iloc[train], sc, 1401 + fold))
                for name in ['train_P', 'validation_P', 'test_P', 'historical_banks', 'final_bank']:
                    np.testing.assert_array_equal(a[name], a0[name])
                np.testing.assert_array_equal(report['static_weights'], report0['static_weights'])
                np.testing.assert_allclose(a['anchor_weights'].sum(axis=1), 1, atol=1e-10)
                assert (a['anchor_weights'] >= 0).all()
                # Reconstruct features with preserved fitted static parameters;
                # auditing does not refit any optimizer, gate or base regressor.
                training = v5.training_features(X.iloc[selection], y[selection], a['train_P'], a['historical_banks'],
                    assignment, sc, config, anchor_weights=a['anchor_weights'])
                for name in ['full', 'correction', 'distances', 'neighbor_ids']:
                    np.testing.assert_allclose(training[name], a['train_' + name], rtol=1e-10, atol=1e-9)
                np.testing.assert_allclose(training['anchor'], a['train_anchor'], rtol=1e-10, atol=1e-9)
                relevance = v5.v4.base.PilotRelevance(y[selection])
                static = np.asarray(report['static_weights'])
                built = {}
                for label, h, q, bank, rel in [
                    ('validation', selection, validation, a['train_P'], relevance),
                    ('test', train, test, a['final_bank'], v5.v4.base.PilotRelevance(y[train]))]:
                    P = a[label + '_P']
                    built[label] = v5.features(X.iloc[h], y[h], bank, X.iloc[q], P, P @ static, rel, sc, config)
                    for name in ['full', 'correction', 'distances', 'neighbor_ids']:
                        np.testing.assert_allclose(built[label][name], a[label + '_' + name], rtol=1e-10, atol=1e-9)
                np.testing.assert_array_equal(frame.row_index, test)
                np.testing.assert_allclose(frame.y_true, y[test], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(frame.phi, relevance(y[test]), rtol=1e-12, atol=1e-12)
                for name in v5.METHODS:
                    if name not in ['dynamic_full_stable', 'dynamic_correction']:
                        old_name = 'dynamic_sera' if name == 'dynamic_v4_1' else name
                        np.testing.assert_array_equal(frame[name], old[old_name])
                for name in ['dynamic_full_stable', 'dynamic_correction']:
                    assert v5.v4.choose(report['candidates'][name]) == report['choices'][name]
                    for candidate in report['candidates'][name]:
                        w = reconstructed_weights(name, candidate, built['validation'], a['validation_P'], report)
                        score = v5.v4.score(y[validation], (a['validation_P'] * w).sum(axis=1), relevance)
                        np.testing.assert_allclose(score, candidate['score'], rtol=1e-8, atol=1e-9)
                    w = reconstructed_weights(name, report['choices'][name], built['test'], a['test_P'], report)
                    assert (w >= 0).all()
                    np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-10)
                    np.testing.assert_allclose(w, a['weights__' + name], rtol=1e-10, atol=1e-10)
                    np.testing.assert_allclose((a['test_P'] * w).sum(axis=1), frame[name], rtol=1e-10, atol=1e-8)
                    choices.append({'dataset': dataset, 'seed': 101, 'fold': fold, 'method': name, **report['choices'][name]})
                for name in v5.METHODS:
                    measured = v5.v4.base.evaluate(y[test], frame[name].to_numpy(), relevance, sc.relevance_threshold)
                    for key, value in measured.items():
                        stored = report['metrics'][name][key]
                        if value is None:
                            assert stored is None
                        else:
                            np.testing.assert_allclose(value, stored, rtol=1e-8, atol=1e-8)
            checked.append({'dataset': dataset, 'fold': fold, 'valid': True, 'seconds': report['seconds'],
                            'rare_test': report['rare_test'], 'rare_validation': report['rare_validation']})
    expected = len(protocol['datasets']) * sc.n_splits
    if require_complete:
        assert len(checked) == expected, 'Incomplete round.'
    assert len(results) == len(checked) * len(v5.METHODS)
    pd.DataFrame(checked).to_csv(root / 'independent_audit.csv', index=False)
    pd.DataFrame(choices).to_csv(root / 'validation_choices.csv', index=False)
    return pd.DataFrame(checked)


def compare(grouped, unit):
    wide = grouped.pivot(index='dataset', columns='method', values='sera_scaled')
    rare = grouped.pivot(index='dataset', columns='method', values='mae_rare')
    mae = grouped.pivot(index='dataset', columns='method', values='mae')
    rows = []
    for method, baseline in PAIRS:
        a, b = wide[method], wide[baseline]
        delta = a - b
        ties = np.isclose(a, b, rtol=1e-10, atol=1e-12)
        delta = delta.mask(ties, 0.)
        rows.append({'unit': unit, 'method': method, 'baseline': baseline, 'n_units': len(wide),
            'wins': int((delta < 0).sum()), 'ties': int(ties.sum()), 'losses': int((delta > 0).sum()),
            'median_sera_gain_pct': float(((b - a) / b.replace(0, np.nan) * 100).median()),
            'median_rare_mae_degradation_pct': float(((rare[method] - rare[baseline]) / rare[baseline].replace(0, np.nan) * 100).median()),
            'median_global_mae_degradation_pct': float(((mae[method] - mae[baseline]) / mae[baseline].replace(0, np.nan) * 100).median()),
            'wilcoxon_p': float(wilcoxon(delta, zero_method='wilcox').pvalue) if (delta != 0).any() else 1.})
    return pd.DataFrame(rows)


def analyze(root, source_root, require_complete=True, emit=True):
    root, source_root = Path(root), Path(source_root)
    audited = audit(root, source_root, require_complete)
    protocol = json.loads((root / 'protocol_before_execution.json').read_text())
    results = pd.read_csv(root / 'results_current.csv')
    grouped = results.groupby(['dataset', 'method'])[['sera_scaled', 'mae', 'mae_rare', 'rmse']].mean().reset_index()
    grouped.to_csv(root / 'metrics_by_dataset.csv', index=False)
    family = grouped.copy()
    mapping = json.loads((source_root / 'dataset_source' / 'source_manifest.json').read_text())['family_map']
    family['dataset'] = family.dataset.map(mapping)
    assert family.dataset.notna().all()
    family = family.groupby(['dataset', 'method'])[['sera_scaled', 'mae', 'mae_rare', 'rmse']].mean().reset_index()
    comparisons = pd.concat([compare(grouped, 'dataset'), compare(family, 'exact_value_family')], ignore_index=True)
    p = comparisons.wilcoxon_p.to_numpy()
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    comparisons['holm_p_all_16'] = adjusted
    comparisons.to_csv(root / 'comparisons_current.csv', index=False)
    primary = comparisons.query("unit=='dataset' and method=='dynamic_correction' and baseline=='static_sera_raw'").iloc[0].to_dict()
    reference = comparisons.query("unit=='dataset' and method=='dynamic_correction' and baseline=='rf_full'").iloc[0].to_dict()
    simpler = comparisons.query("unit=='dataset' and method=='dynamic_correction' and baseline=='dynamic_full_stable'").iloc[0].to_dict()
    criterion = protocol['practical_screen']
    screen = (primary['wins'] >= criterion['wins_vs_static_raw'] and
              primary['median_sera_gain_pct'] >= criterion['median_sera_gain_vs_static_pct'] and
              primary['median_rare_mae_degradation_pct'] <= criterion['median_rare_mae_degradation_max_pct'] and
              reference['median_sera_gain_pct'] > 0)
    summary = {'completed_folds': len(audited), 'expected_folds': len(protocol['datasets']) * protocol['source_config']['n_splits'],
        'datasets': int(results.dataset.nunique()), 'evaluations': len(results),
        'failures': len(json.loads((root / 'failures_current.json').read_text())),
        'audited': True, 'primary_comparison': primary, 'reference_rf': reference, 'simplification_comparison': simpler,
        'practical_screen_passed': bool(screen), 'seconds_meta_only': float(audited.seconds.sum()),
        'new_base_regressor_fits': 0, 'exact_value_families': int(family.dataset.nunique()),
        'folds_without_rare': int((audited.rare_test == 0).sum()),
        'validation_without_rare': int((audited.rare_validation == 0).sum()),
        'code_sha256': v5.CODE_HASH, 'analysis_sha256': ANALYSIS_HASH,
        'scope': 'Exploratory cached-base follow-up; same previously seen datasets and one seed.'}
    summary['complete'] = summary['completed_folds'] == summary['expected_folds']
    v5.v4.base.atomic_json(root / 'summary_current.json', summary)
    ranks = grouped.pivot(index='dataset', columns='method', values='sera_scaled').rank(axis=1).mean().sort_values()
    ranks.rename('mean_rank').to_csv(root / 'ranks_current.csv')
    fig, ax = plt.subplots(figsize=(10, 6))
    ranks.sort_values(ascending=False).plot.barh(ax=ax, color='#236b7a')
    ax.set_xlabel('Rank médio de SERA por base; menor é melhor')
    fig.tight_layout(); fig.savefig(root / 'ranks_v5.png', dpi=160); plt.close(fig)
    body = '<h1>V5: correção dinâmica de uma combinação estática</h1>'
    body += '<p>Quatro parâmetros no gate de correção, contra 36 no controle completo. Os especialistas, predições, splits e relevância de avaliação são idênticos aos da V4.1. Vizinhos estáveis são usados pelos dois novos gates. Nenhuma RF foi reajustada. A avaliação é exploratória, nas mesmas bases já vistas.</p>'
    body += '<pre>' + html.escape(json.dumps(summary, ensure_ascii=False, indent=2)) + '</pre>'
    body += '<h2>Comparações predefinidas</h2><p>Ganho positivo em SERA favorece candidato; degradação positiva em MAE indica piora. Holm nas 16 comparações; folds não são unidades independentes.</p>'
    body += comparisons.to_html(index=False, border=0, float_format=lambda v: f'{v:.5g}')
    body += '<h2>Escolhas na validação</h2>' + pd.read_csv(root / 'validation_choices.csv').groupby(['method', 'kind']).size().rename('folds').reset_index().to_html(index=False, border=0)
    body += '<h2>Limites</h2><p>Uma semente; bases previamente examinadas. Relevância PCHIP exploratória, sem equivalência IRon. Validação interna única de 20% mantida; custo de escolha e instabilidade continuam. A correção muda conjuntamente parametrização, features e âncora de treino; não isola o efeito do número de parâmetros. Âncoras estáticas de meta-treino são cross-fitted; no teste usa-se o estático ajustado em A, com mudança de tamanho. A geometria numérica mudou para eliminar empates implícitos; o gate completo com a mesma geometria controla essa mudança. Não foram adicionados novos especialistas, restrição de MAE geral ou busca posterior em teste. Ausência de significância não demonstra equivalência.</p>'
    body += '<img style="max-width:100%" alt="Ranks de SERA" src="ranks_v5.png">'
    (root / 'relatorio_v5.html').write_text('<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>Experimentos V5</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:35px auto;padding:20px;color:#173347}table{display:block;overflow:auto;border-collapse:collapse;font-size:12px}td,th{padding:7px;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}</style>' + body + '</html>', encoding='utf-8')
    if emit:
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        print(comparisons.to_csv(index=False), flush=True)
    return summary


if __name__ == '__main__':
    import sys
    analyze(sys.argv[1], sys.argv[2])
