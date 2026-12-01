"""Auditoria e análise pareada da v3; nenhum ajuste de predição ou parâmetro."""
from pathlib import Path
import base64,html,json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import meta_des_v3 as v3

CANDIDATES=['meta_relevance_tuned','local_sera_shrink','static_sera_stack']
REFERENCES=['pool_mean','rf_pool','rf_relevance_pool','bagging_full','rf_full','rf_relevance_full','rf_wercs_full','rf_smoter_full']


def compare(frame,unit):
    grouped=frame.groupby(['dataset','method'])[['sera_scaled','mae','mae_rare']].mean()
    wide=grouped.sera_scaled.unstack();rare=grouped.mae_rare.unstack();rows=[]
    for method in CANDIDATES:
        for baseline in REFERENCES:
            values=wide[[method,baseline]].dropna();candidate,reference=values[method],values[baseline]
            diff=candidate-reference;tied=np.isclose(candidate,reference,rtol=1e-10,atol=1e-12);diff=diff.mask(tied,0.)
            relative=(reference-candidate)/reference.replace(0,np.nan)*100
            rare_delta=(rare[method]-rare[baseline])/rare[baseline].replace(0,np.nan)*100
            p=float(wilcoxon(diff,alternative='two-sided',zero_method='wilcox').pvalue) if (diff!=0).any() else 1.
            rows.append({'unit':unit,'method':method,'baseline':baseline,'n_units':len(values),'wins':int((diff<0).sum()),
                         'ties':int(tied.sum()),'losses':int((diff>0).sum()),'median_sera_gain_pct':float(relative.median()),
                         'median_rare_mae_degradation_pct':float(rare_delta.median()),'wilcoxon_p':p})
    return pd.DataFrame(rows)


def audit(root,data_dir):
    root,data_dir=Path(root),Path(data_dir);result=pd.read_csv(root/'results_current.csv');rows=[];choices=[];competence=[]
    for dataset,run_id in result[['dataset','run_id']].drop_duplicates().itertuples(index=False):
        X,y,_=v3.base.load_dataset(data_dir/(dataset+'.csv'))
        groups=v3.predictor_groups(X)
        run=root/dataset/run_id;info=json.loads((run/'run.json').read_text());config=info['protocol']['config']
        import hashlib
        assert hashlib.sha256((data_dir/(dataset+'.csv')).read_bytes()).hexdigest()==info['source_sha256']
        for seed in sorted(result.loc[result.dataset==dataset,'seed'].unique()):
            for fold,(train,test) in enumerate(GroupKFold(n_splits=config['n_splits'],shuffle=True,random_state=int(seed)).split(X,groups=groups)):
                folder=run/f'seed_{seed}'/f'fold_{fold:03d}'
                if not (folder/'result.json').exists():continue
                report=json.loads((folder/'result.json').read_text());parts=np.load(folder/'splits.npz')
                expected=v3.grouped_partition(train,groups,int(seed)+1000+fold)
                for name,ids in expected.items():np.testing.assert_array_equal(parts[name],ids)
                np.testing.assert_array_equal(parts['test'],test)
                roles=parts.files
                for i,name in enumerate(roles):
                    for other in roles[i+1:]:assert not np.intersect1d(groups[parts[name]],groups[parts[other]]).size,'Mesmo X em papéis distintos.'
                rel=v3.base.PilotRelevance(y[parts['pool']],config['relevance_tail'])
                for role in ['test','validation']:
                    frame=pd.read_csv(folder/(role+'.csv.gz'));arrays=np.load(folder/(role+'_arrays.npz'))
                    np.testing.assert_array_equal(frame.row_index,parts[role]);np.testing.assert_allclose(frame.y_true,y[parts[role]],rtol=1e-12,atol=1e-12)
                    np.testing.assert_allclose(frame.phi,rel(y[parts[role]]),rtol=1e-12,atol=1e-12)
                    for method in v3.WEIGHT_METHODS:
                        w=arrays['weights__'+method]
                        assert (w>=0).all();np.testing.assert_allclose(w.sum(axis=1),1,atol=1e-10)
                        np.testing.assert_allclose((w*arrays['pool_predictions']).sum(axis=1),frame[method],rtol=1e-9,atol=1e-7)
                    for name,t in [('meta_relevance_fixed',.5),('meta_relevance_tuned',report['choices']['threshold'])]:
                        pred,mask,fallback,w=v3.previous.selection_from_probability(arrays['pool_predictions'],arrays['probability_relevance'],t)
                        np.testing.assert_array_equal(mask,arrays['mask__'+name]);np.testing.assert_array_equal(fallback,frame['fallback__'+name])
                    expected_w=report['choices']['alpha']*arrays['local_weights']+(1-report['choices']['alpha'])/config['pool_size']
                    np.testing.assert_allclose(expected_w,arrays['weights__local_sera_shrink'])
                    if role=='test':
                        for method in v3.METHODS:
                            metrics=v3.base.evaluate(frame.y_true.to_numpy(),frame[method].to_numpy(),rel,config['relevance_threshold'])
                            for key,value in metrics.items():
                                stored=report['metrics'][method][key]
                                if value is None:assert stored is None
                                else:np.testing.assert_allclose(value,stored,rtol=1e-9,atol=1e-8)
                    else:
                        score=lambda pred:v3.validation_score(frame.y_true.to_numpy(),pred,rel)
                        grid=[{'value':t,'score':score(v3.previous.selection_from_probability(arrays['pool_predictions'],arrays['probability_relevance'],t)[0])} for t in config['thresholds']]
                        assert v3.choose_grid(grid,lambda t:(abs(t-.5),t))==report['choices']['threshold']
                        grid=[{'value':a,'score':score((arrays['pool_predictions']*(a*arrays['local_weights']+(1-a)/config['pool_size'])).sum(axis=1))} for a in config['alphas']]
                        assert v3.choose_grid(grid,lambda a:a)==report['choices']['alpha']
                choices.append({'dataset':dataset,'seed':int(seed),'fold':fold,'threshold':report['choices']['threshold'],
                                'alpha':report['choices']['alpha'],'stack_penalty':report['choices']['stack_penalty'],
                                'rare_validation':report['choices']['rare_validation']})
                for item in report['competence']:competence.append({'dataset':dataset,'seed':int(seed),'fold':fold,**item})
                rows.append({'dataset':dataset,'seed':int(seed),'fold':fold,'rare_test':report['rare_counts']['test'],
                             'seconds':report['timings']['total'],'valid':True})
    pd.DataFrame(rows).to_csv(root/'independent_audit.csv',index=False)
    pd.DataFrame(choices).to_csv(root/'validation_choices.csv',index=False)
    pd.DataFrame(competence).to_csv(root/'competence_current.csv',index=False)
    print(f'AUDITORIA: {len(rows)} folds sem divergências.',flush=True)
    return pd.DataFrame(rows)


def analyze(root,data_dir):
    root,data_dir=Path(root),Path(data_dir)
    result=pd.read_csv(root/'results_current.csv');checked=audit(root,data_dir)
    protocol=json.loads((root/'protocol_before_execution.json').read_text())
    sources=json.loads((data_dir/'source_manifest.json').read_text());family=sources['family_map']
    expected=len(protocol['selected_datasets'])*len(protocol['config']['outer_seeds'])*protocol['config']['n_splits']
    assert len(checked)==expected,'Folds ausentes; conclusão não pode ser marcada como completa.'
    assert len(result)==expected*len(v3.METHODS)
    by_seed=result.groupby(['dataset','seed','method'])[['sera_scaled','mae','mae_rare','rmse']].mean().reset_index()
    by_seed.to_csv(root/'metrics_by_dataset_seed.csv',index=False)
    grouped=by_seed.groupby(['dataset','method'])[['sera_scaled','mae','mae_rare','rmse']].mean().reset_index()
    grouped.to_csv(root/'metrics_by_dataset.csv',index=False)
    wide=grouped.pivot(index='dataset',columns='method',values='sera_scaled').reindex(columns=v3.METHODS)
    wide.rank(axis=1).mean().sort_values().rename('mean_rank').to_csv(root/'ranks_current.csv')
    families=grouped.copy();families['dataset']=families.dataset.map(family)
    # Igual peso de cada dataset dentro da família identificada; depois igual peso de cada família.
    comparison=pd.concat([compare(grouped,'dataset'),compare(families,'exact_value_family')],ignore_index=True)
    order=np.argsort(comparison.wilcoxon_p.to_numpy());p=comparison.wilcoxon_p.to_numpy()
    adjusted=np.empty(len(p));adjusted[order]=np.minimum(np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]),1)
    comparison['holm_p_all_48']=adjusted;comparison.to_csv(root/'comparisons_current.csv',index=False)
    per_seed=[]
    for seed,frame in by_seed.groupby('seed'):
        table=compare(frame,'dataset');table['seed']=int(seed);per_seed.append(table)
    per_seed=pd.concat(per_seed,ignore_index=True);per_seed.to_csv(root/'comparisons_by_seed.csv',index=False)
    primary=comparison.query("unit=='dataset' and method=='meta_relevance_tuned' and baseline=='rf_relevance_pool'").iloc[0]
    baseline_pool=comparison.query("unit=='dataset' and method=='meta_relevance_tuned' and baseline=='pool_mean'").iloc[0]
    summary={'completed_folds':int(len(checked)),'expected_folds':expected,'datasets':int(result.dataset.nunique()),
             'seeds':protocol['config']['outer_seeds'],'metric_evaluations':len(result),'failures':0,
             'exact_value_families':len(set(family.values())),'dependency_groups':sources['exact_value_dependency_groups'],
             'primary_comparison':primary.to_dict(),'reference_pool_comparison':baseline_pool.to_dict(),
             'folds_without_rare':int((checked.rare_test==0).sum()),'folds_fewer_than_five_rare':int((checked.rare_test<5).sum()),
             'total_fold_seconds':float(checked.seconds.sum()),'code_sha256':protocol['code_sha256'],'audited':True,'complete':True,
             'scope':'Exploratório; mesmas bases examinadas antes. Sementes não são novas amostras independentes; agrupamento de família é mínimo e não garante independência.'}
    # Conversão dos escalares pandas/numpy para JSON nativo.
    for key in ['primary_comparison','reference_pool_comparison']:
        summary[key]={k:v.item() if isinstance(v,np.generic) else v for k,v in summary[key].items()}
    v3.base.atomic_json(root/'summary_current.json',summary)
    fig,ax=plt.subplots(figsize=(10,5.5))
    wide.rank(axis=1).mean().sort_values(ascending=False).plot.barh(ax=ax,color='#216879')
    ax.set_xlabel('Rank médio de SERA por dataset; menor é melhor')
    ax.set_title(f'V3: {len(wide)} datasets, {len(protocol["config"]["outer_seeds"])} sementes e {len(checked)} folds')
    fig.tight_layout();fig.savefig(root/'ranks_v3.png',dpi=160);plt.close(fig)
    def table(f):return f.to_html(index=False,border=0,float_format=lambda x:f'{x:.5g}')
    image=base64.b64encode((root/'ranks_v3.png').read_bytes()).decode()
    body='<h1>META-DES para regressão desbalanceada — rodada v3</h1>'
    body+=f'<p>Execução concluída e auditada: {len(checked)} folds, {len(result)} avaliações, três sementes, 30 bases com Airfoil canônico UCI. Grupos de preditores idênticos ficam disjuntos entre teste e treino e entre pool, DSEL, meta-treino e validação. Nenhum alvo de teste foi usado para ajustar pesos, relevância ou reamostragem.</p>'
    body+='<h2>Comparação primária com o mesmo orçamento de treino</h2>'+table(pd.DataFrame([primary]))
    body+='<p>A referência rf_relevance_pool usa os mesmos exemplos e preprocessador do pool. RF possui 100 árvores, enquanto o pool tem 30 árvores de profundidade 6. Esse controle iguala dados, não arquitetura nem custo. pool_mean controla também os mesmos regressores.</p>'+table(pd.DataFrame([baseline_pool]))
    body+='<h2>Todas as comparações predefinidas</h2><p>Ganho positivo de SERA favorece o candidato; piora positiva de MAE raro o desfavorece. Agregação primeiro por dataset/semente e depois por dataset. Holm nas 48 comparações por dataset/família; não usa folds como unidades independentes. Agrupar preditores idênticos é uma sensibilidade mínima, não garantia de independência.</p>'+table(comparison)
    body+='<h2>Robustez por semente</h2>'+table(per_seed.query("method=='meta_relevance_tuned' and baseline in ['pool_mean','rf_relevance_pool','rf_full']"))
    sampling=pd.read_csv(root/'resampling_current.csv')
    body+='<h2>Aplicabilidade da reamostragem</h2><p>WERCS e SMOTER resreg 0.2 recebem a relevância congelada no pool e atuam somente no treino externo. SMOTER usa adaptador numérico declarado para preservar combinações convexas dos alvos quando preditores são idênticos. Condições sem possibilidade de interpolação usam identidade com motivo explícito, conforme protocolo; não são falhas ocultadas.</p>'+table(sampling.groupby(['method','identity'],dropna=False).size().rename('folds').reset_index())
    body+='<h2>Comparação com a v2 e limites</h2><p>A v3 conserva o meta-classificador por relevância e acrescenta controles de orçamento, reamostragem, seleção local por SERA e pesos convexos globais. Airfoil usa o alvo original da UCI. Diferenças entre versões também incluem sementes e dados; atribuir efeito do seletor deve usar os controles internos desta rodada. Não afirmar estado da arte: MINE completo, SMOGN, IRon, F1 por utilidade, cross-fitting e novas bases não fazem parte desta execução.</p>'
    body+='<p>local_mean_selection segue a regra de limiar médio de MAE local documentada em <a href="https://github.com/lperezgodoy/DESReg">DESReg</a>; implementação própria. Reamostragem usa <a href="https://github.com/jafetgado/resreg">resreg</a>. Fonte dos dados: <a href="https://github.com/JusciAvelino/imbalancedRegression">benchmark</a> e <a href="https://archive.ics.uci.edu/dataset/291/airfoil%2Bself-noise">Airfoil UCI</a>.</p>'
    body+=f'<img style="max-width:100%" alt="Ranks médios de SERA" src="data:image/png;base64,{image}">'
    body+='<pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'
    (root/'relatorio_v3.html').write_text('<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Experimentos v3</title><style>body{font:16px/1.6 system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#173346}table{display:block;overflow:auto;border-collapse:collapse;font-size:12px}td,th{padding:7px;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}h2{margin-top:36px}</style>'+body+'</html>',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary

if __name__=='__main__':
    import sys
    analyze(sys.argv[1],sys.argv[2])
