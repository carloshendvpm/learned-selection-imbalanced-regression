"""Síntese científica e sensibilidade; não altera modelos nem escolhas de validação."""
from pathlib import Path
import json
import html
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata
import meta_des_v2 as v2

RTOL, ATOL = 1e-10, 1e-12


def comparisons(results):
    grouped=results.groupby(['dataset','method'])[['sera_scaled','mae','mae_rare']].mean()
    wide=grouped.sera_scaled.unstack().reindex(columns=v2.METHODS).dropna()
    rare=grouped.mae_rare.unstack()
    rows=[]
    for method in v2.META_METHODS:
        for baseline in ['pool_mean','bagging_full','rf_full','rf_relevance_full']:
            candidate,reference=wide[method],wide[baseline]
            tied=np.isclose(candidate,reference,rtol=RTOL,atol=ATOL)
            diff=(candidate-reference).mask(tied,0.)
            relative=(reference-candidate)/reference.replace(0,np.nan)
            rarediff=(rare[method]-rare[baseline])/rare[baseline].replace(0,np.nan)
            p=float(wilcoxon(diff,zero_method='wilcox',alternative='two-sided').pvalue) if (diff!=0).any() else 1.
            rows.append({'method':method,'baseline':baseline,'datasets':len(wide),'wins':int((diff<0).sum()),'ties':int(tied.sum()),'losses':int((diff>0).sum()),'median_sera_gain_pct':float(relative.median()*100),'median_rare_mae_degradation_pct':float(rarediff.median()*100),'wilcoxon_p':p})
    rows=pd.DataFrame(rows); order=np.argsort(rows.wilcoxon_p.to_numpy())
    holm=np.empty(len(order)); holm[order]=np.minimum(np.maximum.accumulate((len(order)-np.arange(len(order)))*rows.wilcoxon_p.to_numpy()[order]),1)
    rows['holm_p']=holm
    return rows,grouped


def postprocess(root):
    root=Path(root); results=pd.read_csv(root/'results_current.csv')
    corrected=pd.read_csv(root/'sensitivity_uci_airfoil/results_current.csv')
    fixed=corrected.copy();fixed['dataset']='airfoild'
    variants={'original_30':results, 'without_airfoild_29':results[results.dataset!='airfoild'],
              'canonical_airfoil_30':pd.concat([results[results.dataset!='airfoild'],fixed],ignore_index=True)}
    destination=root/'scientific_summary';destination.mkdir(exist_ok=True)
    tables={}; groups={}
    for name,frame in variants.items():
        table,group=comparisons(frame);table.to_csv(destination/(name+'_comparisons.csv'),index=False)
        group.to_csv(destination/(name+'_metrics.csv'));tables[name]=table;groups[name]=group
    summary=json.loads((root/'viability_summary.json').read_text())
    original=tables['original_30']; chosen=original[original.baseline=='pool_mean'].copy()
    rule=json.loads((root/'protocol_current.json').read_text())['decision_rule']
    chosen['passes_rule']=(chosen.wins>=rule['minimum_datasets_won_vs_pool']) & (chosen.median_sera_gain_pct>=100*rule['minimum_median_relative_sera_gain']) & (chosen.median_rare_mae_degradation_pct<=100*rule['maximum_median_relative_rare_mae_degradation'])
    chosen.to_csv(destination/'decision_rule_numeric_ties.csv',index=False)
    summary['methods_passing_rule_with_numeric_ties']=chosen.loc[chosen.passes_rule,'method'].tolist()
    summary['numeric_tie_rtol']=RTOL;summary['numeric_tie_atol']=ATOL
    v2.base.atomic_json(destination/'summary.json',summary)
    competent=pd.read_csv(root/'competence_current.csv')
    order_rows=[]; choices=[]
    for dataset,run_id,fold in results[['dataset','run_id','fold']].drop_duplicates().itertuples(index=False):
        folder=root/dataset/run_id/f'fold_{fold:03d}'
        frame=pd.read_csv(folder/'test.csv.gz'); arrays=np.load(folder/'test_arrays.npz')
        actual=np.abs(arrays['pool_predictions']-frame.y_true.to_numpy()[:,None])
        a=rankdata(actual,axis=1); b=rankdata(arrays['predicted_error'],axis=1)
        a-=a.mean(axis=1,keepdims=True); b-=b.mean(axis=1,keepdims=True)
        denominator=np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
        correlation=np.divide((a*b).sum(axis=1),denominator,out=np.full(len(a),np.nan),where=denominator>0)
        for group,mask in [('all',np.ones(len(a),bool)),('rare',frame.phi>=.8),('ordinary',frame.phi<.8)]:
            valid=correlation[np.asarray(mask)&np.isfinite(correlation)]
            order_rows.append({'dataset':dataset,'fold':int(fold),'group':group,'n_valid':len(valid),
                               'mean_within_query_spearman':float(valid.mean()) if len(valid) else None})
        report=json.loads((folder/'result.json').read_text())
        c=report['validation_choices']; choices.append({'dataset':dataset,'fold':int(fold),'threshold':c['chosen_threshold'],
            'k':c['chosen_k'],'validation_n':c['validation_n'],'validation_rare':c['validation_rare']})
    ordering=pd.DataFrame(order_rows);ordering.to_csv(destination/'error_ordering_by_fold.csv',index=False)
    choices=pd.DataFrame(choices);choices.to_csv(destination/'validation_choices_compact.csv',index=False)
    pooled=[]
    for (group,method),frame in competent.groupby(['group','method']):
        total=frame[['n_queries','n_pairs','true_positive','predicted_positive','actual_positive','no_competent_queries','selected_with_no_competent','fallback_despite_competent']].sum()
        pooled.append({'group':group,'method':method,'n_queries':int(total.n_queries),
                      'precision':float(total.true_positive/total.predicted_positive) if total.predicted_positive else None,
                      'recall':float(total.true_positive/total.actual_positive) if total.actual_positive else None,
                      'brier':float(np.average(frame.loc[frame.n_pairs>0,'brier'],weights=frame.loc[frame.n_pairs>0,'n_pairs'])),
                      'fraction_no_competent':float(total.no_competent_queries/total.n_queries),
                      'fraction_fallback_despite_competent':float(total.fallback_despite_competent/total.n_queries)})
    pooled=pd.DataFrame(pooled);pooled.to_csv(destination/'competence_pooled.csv',index=False)
    def table(frame):return frame.to_html(index=False,border=0,float_format=lambda x:f'{x:.5g}')
    body='<h1>Faz sentido adaptar META-DES para regressão desbalanceada?</h1>'
    body+=f'<p>Rodada concluída: 30 datasets, 150 folds externos, 11 métodos e {summary["metric_evaluations"]} avaliações. Mais 5 folds no Airfoil original da UCI. Todos os métodos, alvos de competência, pesos e grades foram congelados antes dos ajustes. Limiar e K são escolhidos na validação interna.</p>'
    if summary['methods_passing_rule_with_numeric_ties']:
        body+='<p><strong>Há sinal exploratório favorável frente à média do pool</strong> nas variantes: '+html.escape(', '.join(summary['methods_passing_rule_with_numeric_ties']))+'. Isso não demonstra superioridade sobre Random Forest nem valida uma formulação universal.</p>'
    else:
        body+='<p><strong>A adaptação avaliada não atingiu o critério prático de viabilidade frente à média do pool.</strong> Isso é evidência sobre esta formulação e este benchmark, não uma prova de impossibilidade de seleção dinâmica para regressão.</p>'
    body+='<h2>Critério definido antes da execução</h2><p>Vencer a média do pool em pelo menos 18 das 30 bases, ganho mediano relativo de SERA de pelo menos 2% e ausência de piora mediana de MAE nos raros. Este é um critério prático exploratório, não um padrão científico universal. Empates numéricos usam isclose com rtol=1e-10, atol=1e-12 para impedir que arredondamentos de fallback contem como vitória. Essa correção é apenas de análise; predições e ajustes permanecem congelados.</p>'+table(chosen)
    body+='<h2>Comparação principal: 30 CSVs originais</h2><p>Ganho positivo de SERA favorece o seletor; degradação positiva de MAE raro o desfavorece. Wilcoxon usa datasets como unidade e Holm corrige as 20 comparações nesta análise. Os folds não são unidades independentes. A inspeção prévia dos dados e bases relacionadas tornam os testes exploratórios.</p>'+table(original)
    audit=json.loads((root/'uci_airfoil_audit.json').read_text())
    body+=f'<h2>Integridade de Airfoil e análise de sensibilidade</h2><p>Os cinco preditores coincidem linha a linha com a fonte UCI. Na cópia do benchmark, {audit["target_ratio_1000"]} alvos foram multiplicados por 1.000 e {audit["target_ratio_1"]} mantêm o valor da fonte. Isto é uma mistura de escalas verificável, não apenas uma cauda rara. A discrepância foi encontrada antes de examinar as comparações finais. <a href="https://archive.ics.uci.edu/dataset/291/airfoil%2Bself-noise">Fonte UCI</a>. Arquivo original e hash acompanham o pacote.</p>'
    body+='<p>As tabelas seguintes são sensibilidades declaradas por integridade. A primeira remove somente essa base. A segunda substitui somente os resultados dessa base por cinco novos folds, com os mesmos parâmetros, sobre os alvos originais da UCI. Não são confirmações independentes.</p>'
    for name,title in [('without_airfoild_29','29 bases sem Airfoil'),('canonical_airfoil_30','30 bases com Airfoil canônico')]:
        body+='<h3>'+title+'</h3>'+table(tables[name])
    body+='<h2>O seletor reconhece competência?</h2><p>Precisão/recall referem-se à tolerância absoluta normalizada de 0,2. Brier é calculado nos pares consulta–regressor. As métricas agregadas por consulta podem ser dominadas pelas bases maiores; consultar também os resultados por dataset. “Sem competente” refere-se à tolerância definida e não implica ausência de ganho possível por combinação.</p>'+table(pooled)
    order_summary=[]
    for group,frame in ordering.groupby('group'):
        valid=frame[frame.n_valid>0]
        order_summary.append({'group':group,'valid_queries':int(valid.n_valid.sum()),
            'weighted_mean_within_query_spearman':float(np.average(valid.mean_within_query_spearman,weights=valid.n_valid)) if len(valid) else None})
    body+='<h3>Ordenação pelo meta-regressor</h3><p>Correlação de Spearman entre erros previstos e erros reais, calculada entre os membros do pool dentro de cada consulta. Correlação positiva indica ordenação útil; zero sugere ausência de ordenação. Consultas com uma das ordenações constante não entram nesta média; a cobertura é explícita.</p>'+table(pd.DataFrame(order_summary))
    body+='<h3>Escolhas feitas na validação</h3>'+table(choices.groupby('k').size().rename('folds').reset_index())+table(choices.groupby('threshold').size().rename('folds').reset_index())
    body+=f'<p>Nas {summary["rare_query_evaluations"]} avaliações raras, {summary["rare_fraction_no_competent"]:.1%} não têm membro competente segundo essa tolerância. Há {summary["folds_without_rare"]} folds sem raros e {summary["folds_fewer_than_five_rare"]} com menos de cinco. MAE raro ausente é mantido ausente.</p>'
    body+='<h2>Limites da conclusão</h2><p>Trata-se de adaptação proposta, não implementação oficial de META-DES para regressão. Meta-features, função de relevância e tolerância são hipóteses desta implementação. O pool usa 45% do treino externo; 20% são DSEL, 20% meta-treino e o restante validação. Bagging/RF full usam todo o treino externo com parâmetros fixos e constituem referências práticas com maior orçamento de dados. Todos os seletores compartilham o mesmo pool. Não foram incluídos SMOGN, F1 por utilidade, relevância IRon nem busca abrangente. Selecionar a melhor variante após o teste exige validação futura em novos dados.</p>'
    body+='<p>Os oracles do relatório técnico usam y de teste apenas depois da predição, para medir potencial do pool; não são alternativas utilizáveis. As métricas publicadas são médias dos folds por dataset. A qualidade das outras 29 bases não foi integralmente validada contra todas as fontes originais.</p>'
    body+='<h2>Posicionamento da ideia</h2><p>A seleção dinâmica para regressão já possui precedentes: <a href="https://www.sciencedirect.com/science/article/pii/S0020025520307192">MINE (Moura, Cavalcanti e Oliveira, 2021)</a> combina medidas locais para selecionar/combinar regressores. Um <a href="https://www.crc.business-school.ed.ac.uk/sites/crc/files/2025-03/Novel-Dynamic-Ensemble-Learning-Framework-Combat-Dataset-Shift-Case-Loss-Given-Default.pdf">working paper de Zhang, Andreeva e Dong (2025)</a> descreve META-DESR para mudança de distribuição em regressão. Assim, a simples migração para alvo contínuo não estabelece novidade. A possível contribuição deste projeto precisa ser delimitada no tratamento do desbalanceamento, na competência sensível à relevância e em sua validação experimental. Esta consulta não é uma revisão exaustiva de originalidade.</p>'
    body+='<p><a href="../relatorio_viabilidade.html">Relatório técnico, potencial oracle, fallback e ranking bruto</a>. As tabelas desta síntese incorporam tolerância numérica para empates; a versão bruta permanece preservada.</p>'
    (destination/'conclusao.html').write_text('<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>Viabilidade META-DES para regressão</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#173247}table{display:block;overflow:auto;border-collapse:collapse;font-size:12px}th,td{padding:7px;border-bottom:1px solid #ddd}h2{margin-top:35px}</style>'+body+'</html>',encoding='utf-8')
    print(chosen.to_string(index=False))
    print('\nSensibilidade 29 bases vs pool:')
    print(tables['without_airfoild_29'].query("baseline=='pool_mean'").to_string(index=False))
    print('\n30 bases com UCI vs pool:')
    print(tables['canonical_airfoil_30'].query("baseline=='pool_mean'").to_string(index=False))
    return tables

if __name__=='__main__':
    import sys
    postprocess(sys.argv[1])
