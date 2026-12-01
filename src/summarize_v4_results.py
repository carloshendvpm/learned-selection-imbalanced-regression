"""Build the Portuguese reading guide from the frozen V4.1 archive."""
import html
import json
from pathlib import Path

import pandas as pd


def build(directory):
    directory = Path(directory)
    review = directory / 'review'
    summary = json.loads((review / 'summary_current.json').read_text())
    local = json.loads((directory / 'local_verification.json').read_text())
    metrics = pd.read_csv(review / 'metrics_by_dataset.csv')
    comparisons = pd.read_csv(review / 'comparisons_current.csv')
    choices = pd.read_csv(review / 'validation_choices.csv')
    labels = {'rf_full': 'RF original', 'static_guarded': 'Estático com opção RF (controle primário)',
              'static_sera_raw': 'Estático sem opção RF', 'pool_mean': 'Média dos quatro especialistas',
              'rf_wercs_full': 'RF com WERCS', 'single_best_val': 'Especialista escolhido na validação'}
    tables = {name: metrics.pivot(index='dataset', columns='method', values=name)
              for name in ['sera_scaled', 'mae', 'mae_rare', 'rmse']}
    rows = []
    for baseline, label in labels.items():
        target, reference = tables['sera_scaled']['dynamic_sera'], tables['sera_scaled'][baseline]
        row = {'Controle': label, 'Vitórias SERA': f'{int((target < reference).sum())}/30',
               'Redução mediana SERA (%)': float(((reference-target)/reference*100).median())}
        for name, label_metric in [('mae_rare', 'Redução mediana MAE raro (%)'), ('mae', 'Redução mediana MAE geral (%)')]:
            candidate, ref = tables[name]['dynamic_sera'], tables[name][baseline]
            row[label_metric] = float(((ref-candidate)/ref*100).median())
        rows.append(row)
    descriptive = pd.DataFrame(rows)
    descriptive.to_csv(directory / 'controles_descritivos.csv', index=False)
    body = '''<h1>V4.1: pesos dinâmicos para regressão desbalanceada</h1>
<p class="lead">Sinal exploratório favorável contra RF, com contribuição adicional pequena dos pesos dinâmicos. A superioridade ainda não foi demonstrada.</p>
<p>Rodada de 21/11/2026: <strong>30 bases, 5 folds por base, semente 101, 10 métodos, 150 folds e 1.500 avaliações; zero falhas de execução.</strong> As bases são as mesmas já examinadas nas versões anteriores. As vitórias abaixo usam a SERA média dos folds de cada base. As porcentagens são medianas das mudanças relativas entre bases.</p>
<h2>O que mudou</h2>
<p>Quatro especialistas RF de 100 árvores: original, ponderado por relevância, RO e WERCS. Um gate linear com softmax aprende pesos condicionais minimizando a SERA da previsão agregada. Predições de meta-treino são fora da amostra; os históricos excluem tanto o fold da consulta quanto o histórico. Validação interna escolhe regularização, mistura com pesos estáticos e a opção RF. Os especialistas finais são reajustados em todo o treino externo. Não é reprodução literal do META-DES original nem da função de relevância do IRon.</p>
<h2>Comparação principal predefinida</h2>
<p>Contra <code>static_guarded</code>, o candidato <code>dynamic_sera</code> vence em <strong>22/30 bases</strong> e reduz a SERA em mediana <strong>1,16%</strong>. O MAE raro cai 0,57% em mediana. Wilcoxon nominal: 0,0293; após Holm nas 16 comparações: <strong>0,3812</strong>. O critério prático prévio exigia ganho mediano ≥2%, além de outros requisitos; <strong>a triagem não foi atingida</strong>.</p>
<p>Contra RF, vence em <strong>23/30 bases</strong>, com redução mediana de <strong>7,88% na SERA e 10,79% no MAE raro</strong>; Holm = 0,1395. Há custo na precisão geral: o MAE aumenta em 29/30 bases, com aumento mediano de <strong>5,60%</strong>, e o RMSE aumenta em 27/30 bases, com aumento mediano de 4,26%.</p>
<h2>Controles que limitam a conclusão</h2>
<p>O ganho mediano sobre pesos estáticos sem a opção RF é somente <strong>0,25%</strong>, com 16/30 vitórias; sobre a média dos especialistas, 0,96%, com 18/30. São análises descritivas posteriores, sem novos testes confirmatórios. A seleção de segurança do controle estático perdeu para a média em 20/30 bases. Assim, a vantagem sobre <code>static_guarded</code> não demonstra vantagem relevante sobre todas as combinações estáticas.</p>
<p>A variante com dificuldade histórica venceu a variante simples em 15/30 bases e teve ganho mediano de SERA −0,035%. Não há evidência nesta rodada de benefício adicional dessa ablação. O menor rank médio foi de <code>dynamic_sera</code> (4,10), seguido de estático sem opção RF (4,32); ranks não demonstram significância.</p>
<p>Valores positivos na tabela representam redução do erro; valores negativos indicam aumento. Não foram acrescentados p-valores às comparações posteriores.</p>'''
    body += descriptive.to_html(index=False, border=0, float_format=lambda x: f'{x:.2f}')
    body += '''<h2>Auditoria e reprodutibilidade</h2>
<p>A auditoria estrita no Colab reconstruiu as features, pesos, escolhas e métricas dos 150 folds e passou. Os ZIPs originais e o notebook executado foram baixados; seus SHA-256 foram conferidos. A verificação adicional no Mac confirmou os splits, a separação de grupos, os pesos reconstruídos com as features preservadas, as escolhas dinâmicas, as previsões e as métricas de todas as 1.500 avaliações. A SERA foi também recalculada por sua identidade analítica a partir de phi e dos erros.</p>
<p><strong>A reconstrução estrita de todas as meta-features no Mac não passou.</strong> Mesmo igualando NumPy, pandas, SciPy e scikit-learn, foram observadas diferenças entre plataformas. A versão executada usou Python 3.13.18 no Colab; a verificação local usa Python 3.11.18. Isso é uma limitação de portabilidade, não uma nova falha de execução no Colab. Os registros foram mantidos sem substituir features ou escores.</p>'''
    body += '<pre>' + html.escape(json.dumps({k: v for k, v in local.items() if k not in ['differences', 'scope']}, ensure_ascii=False, indent=2)) + '</pre>'
    if local.get('rows_above_1e_6_all_at_tied_boundary'):
        body += '''<p>No diagnóstico posterior, todas as consultas com diferença absoluta de feature acima de 10⁻⁶ tinham empate numérico na fronteira do sétimo vizinho; as demais diferenças ficaram nessa escala pequena. O limiar de 10⁻⁶ é apenas descritivo: a tolerância da auditoria original foi mantida e seu resultado local continua sendo falha. Diferenças numéricas no cálculo de distâncias e desempates explicam a sensibilidade observada, mas o impacto de uma nova implementação nas métricas exigiria outra rodada registrada.</p>'''
    body += '''<h2>Limites científicos</h2>
<ul><li>Uma semente e bases já vistas: esta rodada é exploratória; a confirmação exige repetição e avaliação independente.</li>
<li>Nenhuma das 16 diferenças foi significativa após Holm. A sensibilidade com 27 famílias mínimas também não muda isso.</li>
<li>A relevância usa PCHIP exploratória ajustada no treino de seleção e congelada para avaliação. Não é equivalência IRon. Quatro folds de teste e oito validações não tinham exemplos com phi ≥0,8; MAE raro ausente é excluído da média desses folds.</li>
<li>Há mudança de tamanho de amostra entre OOF e refit. O gate fica ajustado nos 80% internos; os especialistas finais usam todo treino externo.</li>
<li>Especialistas e cross-fitting custam mais que um RF. O tempo acumulado dos folds foi aproximadamente 107 minutos; não é comparação controlada de custo.</li>
<li>V3 e V4 mudaram pool, divisão interna e parâmetros da relevância ajustados no treino. Melhoras entre versões não isolam o efeito do gate.</li>
<li>A tentativa inicial V4.0 foi interrompida após teste sintético revelar aprisionamento do prior em peso zero. A correção V4.1 foi registrada antes desta rodada completa; os registros não foram misturados.</li></ul>
<h2>Como isso pode orientar um artigo</h2>
<p>É possível desenvolver um estudo sobre a troca entre erro raro e erro global e sobre quanto o meta-gate acrescenta a especialistas voltados ao desbalanceamento. Os resultados atuais não sustentam anunciar um novo método superior. A literatura já contém seleção dinâmica em regressão e ponderação no META-DES: a contribuição precisa ser específica e comparada com esses trabalhos.</p>
<p>Antes de novos experimentos, é necessário tratar o desempate de vizinhos como uma nova versão registrada e validar sua determinização em dados sintéticos. Depois, manter configurações congeladas, repetir sementes previamente definidas, incluir bases novas e comparar com controles estáticos fortes, relevância de referência e métodos de seleção dinâmica em regressão. Não escolher outra variante a partir dos escores de teste desta rodada.</p>
<h2>Arquivos para revisão</h2>
<ul><li><a href="review/relatorio_v4.html">Relatório original das 16 comparações</a></li>
<li><a href="META_DES_V4_1_Resultados_com_Conclusoes.ipynb">Notebook executado com conclusões</a></li>
<li><a href="local_verification.json">Verificação local detalhada</a></li>
<li><a href="manifest_sha256.json">Manifesto SHA-256</a></li>
<li><a href="[archived Colab link omitted]">Notebook no Colab</a></li></ul>
<h2>Comparações predefinidas completas</h2>'''
    body += comparisons.to_html(index=False, border=0, float_format=lambda x: f'{x:.5g}')
    body += '<h2>Escolhas na validação interna</h2>'
    body += choices.groupby(['method', 'kind']).size().rename('folds').reset_index().to_html(index=False, border=0)
    body += '<h2>Ranks descritivos de SERA</h2><img src="review/ranks_v4.png" alt="Rank médio de SERA; menor é melhor">'
    body += '<h2>Comprovação no Colab</h2><img src="comprovacao_colab_v4_1.jpg" alt="Conclusão da rodada exibida no Colab">'
    page = '''<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Resultados META-DES V4.1</title><style>
body{font:16px/1.65 system-ui,sans-serif;color:#193342;max-width:1100px;margin:36px auto;padding:0 24px}h1{line-height:1.2}h2{margin-top:2em}.lead{font-size:1.25rem;color:#236b7a}table{border-collapse:collapse;display:block;overflow-x:auto;font-size:13px;margin:20px 0}th,td{padding:9px;border-bottom:1px solid #dbe4e8;text-align:left}th{background:#eef4f6}pre{background:#f3f6f8;padding:20px;white-space:pre-wrap;font-size:13px}img{max-width:100%;height:auto}a{color:#176b8e}code{background:#eef4f6;padding:1px 4px}@media print{body{font-size:11pt}table{font-size:8pt}img{max-height:500px;object-fit:contain}}</style></head><body>'''
    (directory / 'RESULTADOS_V4_1.html').write_text(page + body + '</body></html>', encoding='utf-8')
    guide = '''META-DES V4.1 — Resultados de 21/11/2026

Abra RESULTADOS_V4_1.html para a interpretação e review/relatorio_v4.html para a análise original.
150 folds, 1.500 avaliações, 30 bases, semente 101, zero falhas de execução.
Dinâmico vs RF: 23/30 vitórias SERA, redução mediana 7,88%; MAE raro reduz 10,79%, MAE geral aumenta 5,60%.
Dinâmico vs estático com opção RF: 22/30 vitórias, redução mediana SERA 1,16%; abaixo da triagem prática de 2%.
Dinâmico vs estático sem opção RF: 16/30, ganho mediano 0,25% (descritivo posterior).
Nenhuma comparação predefinida significativa após Holm. Dificuldade histórica não trouxe vantagem clara.

A auditoria estrita passou no Colab. A verificação local reconstruiu pesos, previsões e métricas;
a reconstrução estrita dos vizinhos divergiu entre plataformas. Consulte local_verification.json.
Não apresentar a auditoria local como aprovação estrita das features. Nenhum modelo foi reajustado na verificação.

meta_des_v4_review.zip: todos os escores, previsões, splits e fontes; exclui trace_arrays.npz.
meta_des_v4_results.zip: arquivo completo original, incluindo os 150 trace_arrays.npz.
META_DES_V4_1_Resultados_e_Codigo.zip: pacote de revisão com código, testes, protocolos e relatório.
Os ZIPs originais têm hashes preservados em manifest_sha256.json.

Para verificar os registros completos, extraia meta_des_v4_results.zip numa pasta e execute:
python code/verify_v4_archive.py PASTA_EXTRAIDA local_verification.json
O verificador informa divergências de features em vez de ocultá-las.
analyze_v4.py é a auditoria estrita original, congelada; pode falhar entre plataformas.
code/requirements-v4-colab-observed.txt registra versões do Colab; o Python foi 3.13.18.
O notebook autossuficiente usa os scripts congelados. Rodá-lo treina novamente; não é necessário para ler resultados.

Sem alegação automática de novidade ou superioridade. Ainda requer controles fortes, determinização dos vizinhos,
sementes adicionais e avaliação independente antes de uma conclusão confirmatória para artigo.
'''
    (directory / 'LEIA_ME.txt').write_text(guide, encoding='utf-8')
    return directory / 'RESULTADOS_V4_1.html'


if __name__ == '__main__':
    import sys
    print(build(sys.argv[1]))
