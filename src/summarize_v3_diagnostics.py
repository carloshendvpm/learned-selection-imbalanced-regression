"""Publica diagnóstico descritivo dos checkpoints V3 já calculados, sem treinamento."""
from pathlib import Path
import hashlib
import html
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def summarize(root):
    root = Path(root)
    review = root / 'review'
    oracle = root / 'posthoc_oracle'
    summary = json.loads((oracle / 'summary.json').read_text())
    assert summary['complete'] and summary['folds'] == 450
    assert not summary['training_performed']
    code_hash = hashlib.sha256(b''.join((review / n).read_bytes() for n in
        ['meta_des_v3.py', 'meta_des_experiments.py', 'meta_des_v2.py'])).hexdigest()
    assert code_hash == summary['original_engine_sha256']
    frame = pd.read_csv(oracle / 'by_dataset.csv').set_index('dataset')
    assert len(frame) == 30
    competence = pd.read_csv(review / 'competence_current.csv')
    totals = competence.groupby(['dataset', 'group', 'method']).sum(numeric_only=True)
    totals['fallback_fraction'] = totals.fallback_queries / totals.n_queries
    totals['no_competent_fraction'] = totals.no_competent_queries / totals.n_queries
    totals['precision_from_counts'] = totals.true_positive / totals.predicted_positive.replace(0, float('nan'))
    totals['recall_from_counts'] = totals.true_positive / totals.actual_positive.replace(0, float('nan'))
    totals.to_csv(oracle / 'competence_by_dataset.csv')
    choices = pd.read_csv(review / 'validation_choices.csv')
    rare_meta = totals.xs(('rare', 'meta_relevance_tuned'), level=('group', 'method'))
    extra = {
        'account_verified_in_browser': '[conta removida]',
        'colab_saved_copy': '[archived Colab link omitted]',
        'datasets_where_oracle_member_loses_rf_full': frame.index[frame.oracle_member > frame.rf_full].tolist(),
        'median_dataset_rare_fallback_fraction': float(rare_meta.fallback_fraction.median()),
        'median_dataset_rare_no_competent_fraction': float(rare_meta.no_competent_fraction.median()),
        'validation_folds_without_rare': int((choices.rare_validation == 0).sum()),
        'validation_folds_fewer_than_five_rare': int((choices.rare_validation < 5).sum()),
        'description': 'Pós-hoc, sem ajuste de modelos, parâmetros ou novos testes de hipótese.'}
    (oracle / 'delivery_summary.json').write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding='utf-8')
    gaps = pd.DataFrame(summary['gap_captured'])
    labels = ['META-DES adaptado', 'Combinação local SERA', 'Combinação global SERA']
    fig, ax = plt.subplots(figsize=(8, 3.7))
    values = gaps.median_fraction_oracle_gap_captured.to_numpy() * 100
    ax.barh(labels, values, color=['#ad4c42', '#246b7c', '#246b7c'])
    ax.axvline(0, color='#444', linewidth=.8)
    ax.set_xlim(-3, 7)
    for i, value in enumerate(values):
        ax.text(value + .12 if value >= 0 else value - .12, i,
                f'{value:.2f}%', va='center', ha='left' if value >= 0 else 'right')
    ax.set_xlabel('Fração da melhoria possível até o oráculo convexo (%)')
    ax.set_title('V3: mediana por base; análise pós-hoc de 450 folds')
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(oracle / 'oracle_gap.png', dpi=170)
    fig.savefig(oracle / 'oracle_gap.pdf')
    plt.close(fig)
    def table(data):
        return data.to_html(index=False, border=0, float_format=lambda x: f'{x:.5g}')
    body = '<h1>META-DES para regressão desbalanceada: diagnóstico V3</h1>'
    body += '<p>21/11/2026 · 30 bases, três sementes, 450 folds, 6.750 avaliações. Esta etapa apenas lê resultados existentes. Fonte e arquivos conferidos por SHA256.</p>'
    body += '<h2>O conjunto contém melhores predições, mas o seletor não as identifica</h2>'
    body += '<p>O oráculo que escolhe o melhor membro para cada consulta supera RF com treino completo em 29/30 bases; a exceção é cocomo_numeric. Tanto esse oráculo quanto o limite convexo superam RF treinado nos mesmos exemplos do pool em 30/30 bases. Isso mostra espaço retrospectivo no pool, mas não prova que seja possível aprendê-lo sem conhecer o alvo.</p>'
    body += '<p>O oráculo convexo é clip(y, mínimo do pool, máximo do pool). Como depende do alvo de teste, não pode ser usado para previsão, seleção de hiperparâmetros ou alegação de desempenho alcançável. O diagnóstico cobre apenas o pool congelado e combinações com pesos não negativos que somam um.</p>'
    body += '<h2>Quanto da melhoria possível foi capturado?</h2>'
    body += '<p>Por base: (SERA da média − SERA do método) / (SERA da média − SERA do oráculo convexo); depois mediana entre bases. Valores negativos indicam piora em relação à média. As três sementes são agregadas dentro de cada base; folds não são tratados como réplicas independentes.</p>'
    body += '<img style="max-width:100%" alt="Fração da melhoria até o oráculo" src="posthoc_oracle/oracle_gap.png">'
    body += table(gaps)
    body += '<h2>Extremos continuam difíceis</h2>'
    body += f'<p>Na mediana por base, {100*summary["median_dataset_fraction_rare_targets_outside_pool"]:.2f}% dos alvos raros ficam fora do intervalo de predições do pool. Nesses casos, nenhuma combinação convexa pode atingir o alvo exato. Isso não significa que ela necessariamente perde para RF. {extra["validation_folds_without_rare"]}/450 folds de validação não têm raros e {extra["validation_folds_fewer_than_five_rare"]}/450 têm menos de cinco raros.</p>'
    body += '<p>A ausência de membro individual competente não implica ausência de uma boa combinação: erros opostos podem se compensar. A regra binária de competência e a SERA avaliam objetivos distintos; estes dados não isolam causalmente a razão da falha.</p>'
    body += '<h2>Referências e estabilidade</h2>'
    body += '<p>WERCS+RF tem o melhor rank médio descritivo (2,47), seguido de SMOTER+RF (2,83) e RF (3,10). Rank sozinho não demonstra superioridade estatística. As combinações local e global melhoram a média em todas as sementes na mediana, mas a comparação agregada com correção de Holm não confirma esses ganhos (p=0,157). O META-DES apresenta ganhos medianos próximos de zero e troca de sinal entre sementes.</p>'
    body += table(pd.read_csv(review / 'comparisons_by_seed.csv').query("baseline == 'pool_mean'")[['seed','method','wins','median_sera_gain_pct']])
    body += '<h2>Leitura para pesquisa</h2><p>A adaptação atual não demonstra vantagem. A próxima hipótese investigável é estimar perda contínua e combinar regressores visando o erro do conjunto, em vez de apenas classificar competência individual. Cross-fitting e controles de arquitetura/orçamento devem preceder uma nova comparação. Isso é uma proposta motivada pelos dados já vistos, a ser avaliada de modo exploratório e confirmada em novas bases.</p>'
    body += '<p>Um artigo de avaliação/diagnóstico é compatível com os resultados. Um artigo que afirme superioridade do método proposto não é sustentado. Permanecem limites de relevância PCHIP exploratória, dependências entre bases, escassez de raros e códigos categóricos tratados como numéricos.</p>'
    body += '<h2>Artefatos</h2><p><a href="review/relatorio_v3.html">Relatório completo da rodada</a> · <a href="posthoc_oracle/by_dataset.csv">Oráculos por base</a> · <a href="posthoc_oracle/summary.json">Resumo do diagnóstico</a></p>'
    body += '<p>O pacote de revisão preserva os 450 relatórios, divisões e tabelas. O arquivo de 353 MiB com todos os registros por consulta não foi baixado e continua sujeito à duração da VM do Colab. O diagnóstico novo e seu código foram baixados e verificados.</p>'
    body += '<details><summary>Proveniência</summary><pre>' + html.escape(json.dumps(summary, ensure_ascii=False, indent=2)) + '</pre></details>'
    (root / 'DIAGNOSTICO_V3.html').write_text('<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Diagnóstico V3</title><style>body{font:16px/1.6 system-ui;max-width:1050px;margin:35px auto;padding:20px;color:#183344}table{border-collapse:collapse;display:block;overflow:auto;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}h2{margin-top:32px}</style>' + body + '</html>', encoding='utf-8')
    return extra


if __name__ == '__main__':
    print(json.dumps(summarize(sys.argv[1]), ensure_ascii=False, indent=2))
