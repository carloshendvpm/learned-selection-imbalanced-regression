"""Relatório de viabilidade; não altera treinamento nem escolhe hiperparâmetros."""
from pathlib import Path
import base64
import hashlib
import html
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import meta_des_v2 as v2


def analyze(output_dir):
    root = Path(output_dir)
    metrics = pd.read_csv(root / 'results_current.csv')
    grouped = metrics.groupby(['dataset', 'method'])[['sera_scaled', 'mae', 'mae_rare']].mean()
    wide = grouped.sera_scaled.unstack().reindex(columns=v2.METHODS)
    comparison = pd.read_csv(root / 'comparisons_current.csv')
    competence = pd.read_csv(root / 'competence_current.csv')
    protocol = json.loads((root / 'protocol_current.json').read_text())
    expected = len(protocol['selected_datasets']) * protocol['config']['n_splits'] * protocol['config']['n_repeats']
    reports, choices, audits = [], [], []
    queries = []
    for dataset, run_id in metrics[['dataset', 'run_id']].drop_duplicates().itertuples(index=False):
        for fold in sorted(metrics.loc[metrics.dataset == dataset, 'fold'].unique()):
            folder = root / dataset / run_id / f'fold_{fold:03d}'
            report = json.loads((folder / 'result.json').read_text())
            reports.append(report)
            choices.append({'dataset': dataset, 'fold': int(fold), **report['validation_choices']})
            frame = pd.read_csv(folder / 'test.csv.gz')
            arrays = np.load(folder / 'test_arrays.npz')
            parts = np.load(folder / 'splits.npz')
            all_ids = np.concatenate([parts[name] for name in parts.files])
            assert np.array_equal(np.sort(all_ids), np.arange(len(all_ids))), 'Partições inválidas'
            np.testing.assert_array_equal(frame.row_index, parts['test'])
            for method in v2.META_METHODS:
                weights = arrays[f'weights__{method}']; mask = arrays[f'mask__{method}']
                np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12)
                np.testing.assert_allclose((weights * arrays['pool_predictions']).sum(axis=1), frame[method], rtol=1e-10, atol=1e-8)
                np.testing.assert_array_equal(~mask.any(axis=1), frame[f'fallback__{method}'])
                np.testing.assert_array_equal(mask.sum(axis=1), frame[f'n_selected_before__{method}'])
            rare = frame.phi >= protocol['config']['relevance_threshold']
            oracle_error = np.abs(frame.oracle_convex - frame.y_true)
            for method in ['pool_mean', 'single_best_val', 'local_mae'] + v2.META_METHODS:
                assert (oracle_error <= np.abs(frame[method] - frame.y_true) + 1e-7).all(), 'Limite convexo violado'
            frame['dataset'] = dataset; frame['fold'] = int(fold); queries.append(frame)
            audits.append({'dataset':dataset, 'fold':int(fold), 'n':len(frame), 'n_rare':int(rare.sum()), 'valid':True})
    query = pd.concat(queries, ignore_index=True)
    audit = pd.DataFrame(audits); audit.to_csv(root / 'audit_v2.csv', index=False)
    pd.DataFrame(choices).to_json(root / 'validation_choices.json', orient='records', indent=2)
    oracles = pd.read_csv(root / 'oracles_current.csv').groupby(['dataset','method']).sera_scaled.mean().unstack()
    potential = pd.DataFrame({'pool': wide.pool_mean, 'oracle_single': oracles.oracle_single, 'oracle_convex':oracles.oracle_convex})
    potential['convex_relative_improvement_bound'] = 1 - potential.oracle_convex / potential.pool.replace(0, np.nan)
    potential['single_relative_gain'] = 1 - potential.oracle_single / potential.pool.replace(0, np.nan)
    potential.to_csv(root / 'oracle_potential.csv')
    selection = []
    for group, mask in [('all',np.ones(len(query),bool)), ('rare',query.phi >= protocol['config']['relevance_threshold'])]:
        selected = query.loc[mask]
        for method in v2.META_METHODS:
            selection.append({'group':group,'method':method,'n_queries':len(selected),
                'fallback_fraction':float(selected[f'fallback__{method}'].mean()),
                'mean_selected_before':float(selected[f'n_selected_before__{method}'].mean()),
                'mean_effective_members':float(selected[f'effective_members__{method}'].mean()),
                'fraction_no_competent':float((selected.n_true_competent == 0).mean())})
    selection = pd.DataFrame(selection); selection.to_csv(root / 'selection_summary.csv',index=False)
    rare = query.phi >= protocol['config']['relevance_threshold']
    rule = protocol['decision_rule']
    decisions = comparison[comparison.baseline == 'pool_mean'].copy()
    decisions['passes_exploratory_rule'] = ((decisions.wins >= rule['minimum_datasets_won_vs_pool']) &
        (decisions.median_relative_sera_gain >= rule['minimum_median_relative_sera_gain']) &
        (decisions.median_relative_rare_mae_degradation <= rule['maximum_median_relative_rare_mae_degradation']))
    decisions.to_csv(root / 'viability_rule.csv',index=False)
    summary = {'datasets':int(metrics.dataset.nunique()), 'completed_folds':int(len(audit)), 'expected_folds':expected,
        'metric_evaluations':len(metrics), 'query_evaluations':len(query), 'rare_query_evaluations':int(rare.sum()),
        'folds_without_rare':int((audit.n_rare==0).sum()), 'folds_fewer_than_five_rare':int((audit.n_rare<5).sum()),
        'rare_fraction_no_competent':float((query.loc[rare,'n_true_competent']==0).mean()),
        'median_convex_relative_improvement_bound':float(potential.convex_relative_improvement_bound.median()),
        'methods_passing_rule':decisions.loc[decisions.passes_exploratory_rule,'method'].tolist(),
        'total_fold_seconds':float(sum(r['seconds_total'] for r in reports)), 'protocol_code_sha256':protocol['code_sha256'],
        'audited':True, 'complete':len(audit)==expected,
        'warning':'Exploratório. Variantes avaliadas em conjunto; escolher a melhor após o teste não equivale a um novo resultado confirmatório. O oracle usa y e não é implementável.'}
    v2.base.atomic_json(root / 'viability_summary.json',summary)
    plt.rcParams.update({'font.size':10})
    fig, ax = plt.subplots(figsize=(10,5))
    wide.rank(axis=1).mean().sort_values(ascending=False).plot.barh(ax=ax, color='#2166ac')
    ax.set_xlabel('Rank médio de SERA (menor é melhor)'); ax.set_title(f'{summary["datasets"]} datasets, {summary["completed_folds"]} folds')
    fig.tight_layout(); fig.savefig(root/'ranks_v2.png',dpi=160); plt.close(fig)
    def table(frame): return frame.to_html(index=False, border=0, float_format=lambda x:f'{x:.5g}', escape=True)
    body = f'<h1>META-DES para regressão desbalanceada: viabilidade</h1><p>{summary["datasets"]} datasets; {summary["completed_folds"]}/{expected} folds; {len(metrics)} avaliações de métodos. Auditoria de pesos, fallback, partições e limite convexo concluída.</p>'
    body += '<p>Protocolo v2 exploratório: 5 folds, semente nova, quatro partições internas; escolha de limiar e K somente em validação. As 30 bases já foram examinadas na v1. Baselines full usam todo o treino externo; seletores dividem-no em pool/DSEL/meta/validação. Não é reprodução oficial de META-DES nem comparação com estado da arte.</p>'
    body += '<h2>Resultado do critério definido antes da execução</h2><p>Exige vencer o pool em pelo menos 18/30 bases, ganho mediano relativo de SERA de pelo menos 2%, sem piora mediana de MAE nos raros. O limiar é uma decisão prática exploratória, não um teste científico universal.</p>'+table(decisions)
    body += '<h2>Comparação com referências</h2><p>Ganhos positivos de SERA favorecem o seletor; degradação positiva de MAE raro o desfavorece. Wilcoxon usa datasets, não folds; correção de Holm nas 20 comparações. Bases relacionadas e seleção entre variantes limitam a inferência.</p>'+table(comparison)
    body += '<h2>Seleção e cobertura</h2>'+table(selection)
    body += f'<p>Consultas raras sem nenhum regressor competente (tolerância normalizada fixa): {summary["rare_fraction_no_competent"]:.1%}. Folds sem raros: {summary["folds_without_rare"]}; com menos de cinco: {summary["folds_fewer_than_five_rare"]}. Estas são contagens de avaliações em CV, não novas amostras independentes.</p>'
    body += '<h2>Potencial do pool</h2><p>Oracle_single escolhe o membro mais próximo de y; oracle_convex projeta y no intervalo das predições do pool, limitando o erro de combinações convexas. Ambos usam y de teste apenas para diagnóstico. Não entram no ranking.</p>'+table(potential.reset_index())
    body += '<h2>Protocolo e limites</h2><p>Relevância PCHIP exploratória ajustada apenas no pool. Ausência de raros gera MAE raro ausente, não zero. SMOGN, F1 por utilidade, relevância IRon e busca abrangente não foram incluídos. Relatar todas as variantes e uma eventual conclusão negativa.</p><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'
    encoded=base64.b64encode((root/'ranks_v2.png').read_bytes()).decode()
    body += f'<img style="max-width:100%" src="data:image/png;base64,{encoded}">'
    (root/'relatorio_viabilidade.html').write_text('<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>Viabilidade META-DES regressão</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#163044}table{font-size:12px;border-collapse:collapse;display:block;overflow:auto}td,th{padding:7px;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}h2{margin-top:32px}</style>'+body+'</html>',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary

if __name__=='__main__':
    import sys
    analyze(sys.argv[1])
