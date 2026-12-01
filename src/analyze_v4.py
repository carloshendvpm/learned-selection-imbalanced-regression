"""Auditoria sem refit e comparações pré-especificadas da V4."""
from pathlib import Path
import base64
import hashlib
import html
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import meta_des_v4 as v4

PAIRS = [('dynamic_sera', 'static_guarded'), ('dynamic_sera', 'rf_full'),
         ('dynamic_sera', 'single_best_val'), ('dynamic_sera_hardness', 'dynamic_sera'),
         ('dynamic_sera_hardness', 'static_guarded'), ('dynamic_sera_hardness', 'rf_full'),
         ('static_guarded', 'rf_full'), ('static_guarded', 'pool_mean')]
ANALYSIS_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def gate_weights(z, info):
    # Reconstrução direta dos coeficientes, independente da classe treinada.
    mean, sd = np.array(info['mean']), np.array(info['sd'])
    inputs = np.clip((z[:, :, :len(mean)]-mean)/sd, -5, 5)
    params, initial = np.array(info['params']), np.array(info['initial_logits'])
    M = len(initial)
    score = initial+params[:M]+(inputs*params[M:].reshape(M, -1)[None, :, :]).sum(axis=2)
    unscaled = np.exp(score-score.max(axis=1, keepdims=True))
    return unscaled/unscaled.sum(axis=1, keepdims=True)


def selected_weights(choice, z, report, name):
    n, M, _ = z.shape
    if choice['kind'] == 'rf':
        w = np.zeros((n, M)); w[:, 0] = 1
        return w
    static = np.broadcast_to(report['static_weights'], (n, M)).copy()
    if choice['kind'] == 'static':
        return static
    dynamic = gate_weights(z, report['gates'][name][str(choice['penalty'])])
    return (1-choice['alpha'])*static+choice['alpha']*dynamic


def audit(root, data_dir, require_complete=True):
    root, data_dir = Path(root), Path(data_dir)
    protocol = json.loads((root/'protocol_before_execution.json').read_text())
    assert protocol['code_sha256'] == v4.CODE_HASH, 'Código de ajuste diverge do protocolo.'
    c = v4.V4Config(**protocol['config'])
    results = pd.read_csv(root/'results_current.csv')
    records, choices = [], []
    for dataset, run_id in results[['dataset','run_id']].drop_duplicates().itertuples(index=False):
        source = data_dir/(dataset+'.csv')
        run = root/dataset/run_id
        info = json.loads((run/'run.json').read_text())
        assert hashlib.sha256(source.read_bytes()).hexdigest() == info['source_sha256']
        X, y, _ = v4.base.load_dataset(source)
        groups = v4.groups_for(X)
        for seed in c.outer_seeds:
            for fold, (train, test) in enumerate(GroupKFold(n_splits=c.n_splits, shuffle=True,
                                                random_state=seed).split(X, groups=groups)):
                folder = run/f'seed_{seed}'/f'fold_{fold:03d}'
                if not (folder/'result.json').exists():
                    continue
                report = json.loads((folder/'result.json').read_text())
                frame = pd.read_csv(folder/'predictions.csv.gz')
                model_seed = seed+1000+fold
                with np.load(folder/'splits.npz') as splits, np.load(folder/'trace_arrays.npz') as a:
                    np.testing.assert_array_equal(splits['outer_train'], train)
                    np.testing.assert_array_equal(splits['test'], test)
                    sa, sv = next(GroupShuffleSplit(n_splits=1, test_size=c.validation_fraction,
                            random_state=model_seed).split(X.iloc[train], groups=groups[train]))
                    selection, validation = train[np.sort(sa)], train[np.sort(sv)]
                    np.testing.assert_array_equal(splits['selection'], selection)
                    np.testing.assert_array_equal(splits['validation'], validation)
                    for left, right in [(train,test),(selection,validation)]:
                        assert not np.intersect1d(groups[left], groups[right]).size
                    assignment = v4.fold_ids(X.iloc[selection], c, model_seed+100)
                    np.testing.assert_array_equal(splits['selection_assignment'], assignment)
                    np.testing.assert_array_equal(splits['final_assignment'], v4.fold_ids(X.iloc[train], c, model_seed+300))
                    relevance = v4.base.PilotRelevance(y[selection])
                    np.testing.assert_array_equal(frame.row_index, test)
                    np.testing.assert_allclose(frame.y_true, y[test], rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(frame.phi, relevance(y[test]), rtol=1e-12, atol=1e-12)
                    for q in range(c.crossfit_splits):
                        history = np.flatnonzero(assignment != q)
                        query = np.flatnonzero(assignment == q)
                        rel_history = v4.base.PilotRelevance(y[selection[history]])
                        expected_z = v4.meta_features(X.iloc[selection[history]], y[selection[history]],
                            a['historical_banks'][q, history], X.iloc[selection[query]],
                            a['train_P'][query], rel_history, c)
                        np.testing.assert_allclose(a['train_z'][query], expected_z, rtol=1e-10, atol=1e-9)
                    expected_val = v4.meta_features(X.iloc[selection], y[selection], a['train_P'],
                        X.iloc[validation], a['validation_P'], relevance, c)
                    np.testing.assert_allclose(expected_val, a['validation_z'], rtol=1e-10, atol=1e-9)
                    final_rel = v4.base.PilotRelevance(y[train])
                    expected_test = v4.meta_features(X.iloc[train], y[train], a['final_bank'],
                        X.iloc[test], a['test_P'], final_rel, c)
                    np.testing.assert_allclose(expected_test, a['test_z'], rtol=1e-10, atol=1e-9)
                    for name in ['dynamic_sera', 'dynamic_sera_hardness']:
                        candidates = report['candidates'][name]
                        np.testing.assert_equal(v4.choose(candidates), report['choices'][name])
                        for candidate in candidates:
                            w = selected_weights(candidate, a['validation_z'], report, name)
                            s = v4.score(y[validation], (a['validation_P']*w).sum(axis=1), relevance)
                            np.testing.assert_allclose(s, candidate['score'], rtol=1e-8, atol=1e-9)
                        expected_w = selected_weights(report['choices'][name], a['test_z'], report, name)
                        np.testing.assert_allclose(expected_w, a['weights__'+name], rtol=1e-10, atol=1e-10)
                        choices.append({'dataset':dataset,'seed':seed,'fold':fold,'method':name,**report['choices'][name]})
                    names = ['pool_mean','single_best_val','static_sera_raw','static_guarded','dynamic_sera','dynamic_sera_hardness']
                    for name in names:
                        w = a['weights__'+name]
                        assert (w >= 0).all()
                        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-10)
                        np.testing.assert_allclose((a['test_P']*w).sum(axis=1), frame[name], rtol=1e-10, atol=1e-8)
                    for j, name in enumerate(v4.EXPERTS):
                        np.testing.assert_allclose(a['test_P'][:,j], frame[name], rtol=1e-10, atol=1e-8)
                    reference_scores = [{'kind':'rf','score':v4.score(y[validation],a['validation_P'][:,0],relevance)},
                        {'kind':'static','score':v4.score(y[validation],a['validation_P']@np.array(report['static_weights']),relevance)}]
                    assert v4.choose(reference_scores)['kind'] == report['static_choice']['kind']
                    best = int(np.argmin([v4.score(y[validation],a['validation_P'][:,j],relevance) for j in range(len(v4.EXPERTS))]))
                    assert best == report['best_expert']
                    for name in v4.METHODS:
                        metrics = v4.base.evaluate(y[test], frame[name].to_numpy(), relevance, c.relevance_threshold)
                        for key, value in metrics.items():
                            stored = report['metrics'][name][key]
                            if value is None:
                                assert stored is None
                            else:
                                np.testing.assert_allclose(value, stored, rtol=1e-8, atol=1e-8)
                records.append({'dataset':dataset,'seed':seed,'fold':fold,'rare_test':report['rare_test'],
                    'rare_validation':report['rare_validation'],'seconds':report['seconds'],'valid':True})
    expected = len(protocol['datasets'])*len(c.outer_seeds)*c.n_splits
    if require_complete:
        assert len(records) == expected, 'Rodada incompleta.'
    assert len(results) == len(records)*len(v4.METHODS)
    pd.DataFrame(records).to_csv(root/'independent_audit.csv',index=False)
    pd.DataFrame(choices).to_csv(root/'validation_choices.csv',index=False)
    return pd.DataFrame(records)


def comparisons(grouped, unit):
    wide = grouped.pivot(index='dataset', columns='method', values='sera_scaled')
    rare = grouped.pivot(index='dataset', columns='method', values='mae_rare')
    rows = []
    for method, reference in PAIRS:
        candidate, baseline = wide[method], wide[reference]
        delta = candidate-baseline
        tied = np.isclose(candidate, baseline, rtol=1e-10, atol=1e-12)
        delta = delta.mask(tied, 0.)
        gain = (baseline-candidate)/baseline.replace(0,np.nan)*100
        rare_change = (rare[method]-rare[reference])/rare[reference].replace(0,np.nan)*100
        p = float(wilcoxon(delta, zero_method='wilcox').pvalue) if (delta != 0).any() else 1.
        rows.append({'unit':unit,'method':method,'baseline':reference,'n_units':len(wide),
                     'wins':int((delta < 0).sum()),'ties':int(tied.sum()),'losses':int((delta > 0).sum()),
                     'median_sera_gain_pct':float(gain.median()),'median_rare_mae_degradation_pct':float(rare_change.median()),
                     'sera_gain_units':int(gain.notna().sum()),
                     'rare_mae_units':int(rare_change.notna().sum()),'wilcoxon_p':p})
    return pd.DataFrame(rows)


def analyze(root, data_dir, require_complete=True):
    root, data_dir = Path(root), Path(data_dir)
    checked = audit(root, data_dir, require_complete)
    results = pd.read_csv(root/'results_current.csv')
    by_seed = results.groupby(['dataset','seed','method'])[['sera_scaled','mae','mae_rare','rmse']].mean().reset_index()
    by_seed.to_csv(root/'metrics_by_dataset_seed.csv',index=False)
    grouped = by_seed.groupby(['dataset','method'])[['sera_scaled','mae','mae_rare','rmse']].mean().reset_index()
    grouped.to_csv(root/'metrics_by_dataset.csv',index=False)
    family_map = json.loads((data_dir/'source_manifest.json').read_text())['family_map']
    family = grouped.copy(); family['dataset'] = family.dataset.map(family_map)
    family = family.groupby(['dataset','method'])[['sera_scaled','mae','mae_rare','rmse']].mean().reset_index()
    table = pd.concat([comparisons(grouped,'dataset'), comparisons(family,'exact_value_family')],ignore_index=True)
    p = table.wilcoxon_p.to_numpy(); order = np.argsort(p); adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    table['holm_p_all_16'] = adjusted; table.to_csv(root/'comparisons_current.csv',index=False)
    primary = table.query("unit=='dataset' and method=='dynamic_sera' and baseline=='static_guarded'").iloc[0].to_dict()
    rf = table.query("unit=='dataset' and method=='dynamic_sera' and baseline=='rf_full'").iloc[0].to_dict()
    protocol = json.loads((root/'protocol_before_execution.json').read_text())
    criterion = protocol['practical_screen']
    practical = (primary['wins'] >= criterion['wins_vs_static_guarded'] and
                 primary['median_sera_gain_pct'] >= criterion['median_sera_gain_vs_static_pct'] and
                 primary['median_rare_mae_degradation_pct'] <= criterion['median_rare_mae_degradation_max_pct'] and
                 rf['median_sera_gain_pct'] > 0)
    summary = {'completed_folds':len(checked),'expected_folds':len(protocol['datasets'])*len(protocol['config']['outer_seeds'])*protocol['config']['n_splits'],
               'datasets':int(results.dataset.nunique()),'seeds':protocol['config']['outer_seeds'],
               'evaluations':len(results),'failures':len(json.loads((root/'failures_current.json').read_text())),
               'audited':True,'primary_comparison':primary,'reference_rf':rf,
               'practical_screen_passed':bool(practical),'exact_value_families':len(family.dataset.unique()),
               'folds_without_rare':int((checked.rare_test==0).sum()),
               'validation_without_rare':int((checked.rare_validation==0).sum()),
               'seconds':float(checked.seconds.sum()),'code_sha256':protocol['code_sha256'],
               'analysis_sha256':ANALYSIS_HASH,
               'scope':'Exploratório, mesmas bases. Significância corrigida e critério prático são reportados separadamente.'}
    summary['complete'] = summary['completed_folds'] == summary['expected_folds']
    v4.base.atomic_json(root/'summary_current.json', summary)
    wide = grouped.pivot(index='dataset',columns='method',values='sera_scaled')
    ranks = wide.rank(axis=1).mean().sort_values()
    ranks.rename('mean_rank').to_csv(root/'ranks_current.csv')
    fig, ax = plt.subplots(figsize=(9,5)); ranks.sort_values(ascending=False).plot.barh(ax=ax,color='#236b7a')
    ax.set_xlabel('Rank médio de SERA por base; menor é melhor'); fig.tight_layout()
    fig.savefig(root/'ranks_v4.png',dpi=160); plt.close(fig)
    img = base64.b64encode((root/'ranks_v4.png').read_bytes()).decode()
    body = '<h1>V4: pesos dinâmicos orientados por SERA</h1>'
    body += '<p>Especialistas fortes e idênticos para controles estáticos e dinâmicos. Predições de meta-treino OOF; históricos excluem tanto o fold consultado quanto o fold histórico. Seleção interna separada; refit dos especialistas em todo treino externo. A relevância exploratória foi preservada entre todos os métodos, sem alegar reprodução IRon.</p>'
    body += '<pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'
    body += '<h2>Comparações predefinidas</h2><p>Ganho positivo favorece candidato. Folds não são unidades independentes. Holm nas 16 comparações; famílias constituem sensibilidade mínima.</p>'
    body += table.to_html(index=False,border=0,float_format=lambda x:f'{x:.5g}')
    body += '<h2>Escolhas na validação</h2>'+pd.read_csv(root/'validation_choices.csv').groupby(['method','kind']).size().rename('folds').reset_index().to_html(index=False,border=0)
    body += '<h2>Limites</h2><p>Mesmas bases já examinadas, uma semente nesta primeira rodada. OOF/refit alteram tamanhos de treino dos modelos; o gate é ajustado nos 80% internos, com regularização escolhida nos 20% restantes. RF faz parte do pool, mas isso não garante ausência de piora em teste. Quatro especialistas e cross-fitting custam mais que um RF. Categorias numéricas preservadas; sem geração sintética. A ablação de dificuldade não reproduz InHaR. Nenhuma afirmação de novidade ou superioridade é automática.</p>'
    body += '<img alt="Ranks médios por base" style="max-width:100%" src="data:image/png;base64,'+img+'">'
    (root/'relatorio_v4.html').write_text('<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>Experimentos V4</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:35px auto;padding:20px;color:#173347}table{display:block;overflow:auto;border-collapse:collapse;font-size:12px}td,th{padding:7px;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}</style>'+body+'</html>',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print(table.to_csv(index=False),flush=True)
    return summary


if __name__ == '__main__':
    import sys
    analyze(sys.argv[1], sys.argv[2])
