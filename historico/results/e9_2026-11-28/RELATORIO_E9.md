# E9 · Adaptação regional com margem de SERA

Rodada exploratória de 28 de novembro de 2026. O stack fixo foi o padrão. A troca pelo stack regional de E8 foi autorizada por região e dobra somente quando o ganho previsto em SERA, estimado dentro do treino, superou a margem de instabilidade entre os blocos internos.

## Resultados em SERA e MAE

Cada linha resume contrastes pareados por base para aquele par de métodos. Ganho positivo em SERA significa perda menor. Variação positiva em MAE significa erro maior. Os IC95% usam a mediana das médias por família, que é um estimando distinto da mediana por base.

| Coorte | Método / referência | Ganho mediano em SERA | IC95% familiar de SERA (p.p.) | Variação mediana de MAE | IC95% familiar de MAE (p.p.) |
| --- | --- | ---: | ---: | ---: | ---: |
| Desenvolvimento · 103 bases, 44 famílias | Com margem / fixo | 0,00% | [0; +0,0006] | 0,00% | [−0,0002; 0] |
| Desenvolvimento | Com margem / regional | +0,27% | [−0,23; +0,46] | −0,36% | [−0,66; +0,56] |
| Desenvolvimento | Regional / fixo (E8) | −0,25% | [−0,94; +0,34] | +0,45% | [−0,98; +0,76] |
| Revisitadas · 18 bases, 11 famílias | Com margem / fixo | 0,00% | [−0,11; +0,11] | 0,00% | [−0,16; +0,16] |
| Revisitadas | Com margem / regional | −0,22% | [−0,59; +0,27] | −0,29% | [−2,09; −0,17] |
| Revisitadas | Regional / fixo (E8) | +0,20% | [−0,12; +0,66] | +0,23% | [+0,20; +2,20] |

| Coorte | SERA com margem / fixo · melhora / empate / piora | MAE com margem / fixo · melhora / empate / piora | Dominância · com margem / fixo |
| --- | ---: | ---: | ---: |
| Desenvolvimento | 34 / 36 / 33 | 38 / 36 / 29 | 26 / 21 |
| Revisitadas | 5 / 6 / 7 | 4 / 6 / 8 | 2 / 5 |

Dominância significa melhorar pelo menos uma métrica sem piorar a outra. Todos os contrastes relativos foram definidos.

**Conclusão.** Em desenvolvimento, a política com margem recuperou o empate mediano com o fixo nas duas métricas. Frente à adaptação sem margem, as duas medianas favoreceram a versão com margem, com intervalos familiares que incluem zero. Nas revisitadas, a política com margem teve MAE menor que o regional, acompanhado de uma perda mediana em SERA. Frente ao fixo, as duas diferenças medianas voltaram a zero. O resultado sustenta o stack fixo como referência e mostra que a margem limitou o custo mediano da adaptação de E8. Ele se aplica à regra, margem e coortes avaliadas.

## Atividade da troca

| Coorte | Consultas | Troca autorizada | Predição efetivamente alterada | Dobras com autorização | Bases com autorização |
| --- | ---: | ---: | ---: | ---: | ---: |
| Desenvolvimento | 94.051 | 17.326 (18,42%) | 16.191 (17,22%) | 129 / 515 | 74 / 103 |
| Revisitadas | 36.535 | 5.864 (16,05%) | 5.812 (15,91%) | 24 / 90 | 12 / 18 |

A alteração numérica é medida com tolerâncias relativa de 10⁻¹⁰ e absoluta de 10⁻¹². Oito das 1.210 combinações de dobra e região ficaram sem margem estimável e mantiveram o padrão fixo.

## Auditoria

As 605 dobras reconstruíram o mesmo banco OOF de E8, com todos os hashes conferidos. A verificação comparou as predições e métricas dos dois candidatos com as de E8, recompôs as decisões dos limiares e recalculou SERA e MAE a partir das predições externas do E9. Os quatro testes direcionados passaram. A execução durou cerca de 5 min 18 s com sete trabalhadores.

## Desenho

1. **Candidatos congelados.** Em cada dobra externa, o stack fixo e o regional são os mesmos do E8. Ambos usam os cinco membros do HET5, o mesmo banco OOF e o mesmo objetivo penalizado de erro quadrático ponderado pela relevância. O E9 reconstrói esse banco e confere seu hash. No teste externo, a política seleciona uma das duas predições arquivadas do E8.
2. **Calibração dentro do treino.** Reutilizam-se os três blocos agrupados do banco OOF. Para validar no bloco A, os stacks são ajustados nos blocos B e C. As predições OOF de B vêm de modelos ajustados só em C, e vice-versa. Os componentes usados para prever A vêm do banco comum, ajustados em B+C. Os alvos de A entram apenas no cálculo das perdas de validação. A mesma construção é repetida para B e C. A PCA e o corte da mediana ficam fixos, usando os preditores de todo o treino externo, inclusive os preditores sem rótulo dos blocos internos de validação.
3. **Margem por região e dobra.** O ganho previsto é `100 × (1 − soma de SERA regional / soma de SERA fixa)` nos três blocos de validação, dentro da mesma região. A margem é o desvio-padrão amostral dos três ganhos percentuais regionais, em pontos percentuais. O stack regional só é escolhido quando o ganho previsto é estritamente maior que a margem. Se qualquer bloco da região tiver SERA fixa nula ou faltar suporte para ajustar a calibração, mantém-se o fixo. A margem penaliza instabilidade entre blocos. Ela é uma regra de decisão, sem interpretação de intervalo de confiança.
4. **Avaliação.** A comparação principal é política com margem versus stack fixo. A comparação secundária é política com margem versus stack regional sem margem. A SERA e os erros absolutos são somados pelas cinco dobras de cada base. O MAE divide a soma de erros absolutos pelo número de observações externas. Reportam-se medianas dos contrastes por base e IC95% por bootstrap da mediana das médias familiares, com 10.000 reamostragens. As 18 revisitadas têm histórico de uso e compartilham três famílias com desenvolvimento.

## Reprodução

Use o ambiente numérico do E8 com Python 3.11.18, NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1 e scikit-learn 1.9.1. Os dados, os protocolos e as predições arquivadas do E8 devem estar acessíveis no projeto.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python e9_guarded_stacking.py run \
  --protocol validation/e9_guarded_stacking_protocol.json \
  --output results/e9_reproducao --jobs 7
python -m unittest discover -s tests -p 'test_e9_guarded_stacking.py' -v
```

| Arquivo | Conteúdo |
| --- | --- |
| [protocolo.json](protocolo.json) | Desenho, regra de decisão, comparação principal e hashes |
| [resumo.csv](resumo.csv) | Medianas, intervalos e contagens para as três comparações |
| [contrastes_por_base.csv](contrastes_por_base.csv) | SERA, MAE e efeitos pareados por base |
| [metricas_por_base.csv](metricas_por_base.csv) | Métricas agregadas por base, coorte e método |
| [metricas_por_dobra.csv](metricas_por_dobra.csv) | Métricas externas por dobra e método |
| [limiares_por_regiao.csv](limiares_por_regiao.csv) | Ganho previsto, margem e decisão por base, dobra e região |
| [atividade.csv](atividade.csv) | Frequência com que a regra autorizou a troca e a predição mudou |
| [execucao.json](execucao.json) | Número de dobras, trabalhadores e tempo |
| `development/base/` e `holdout/base/` | Predições externas e recibos de proveniência e calibração |

[Código E9](../../e9_guarded_stacking.py) · [Testes E9](../../tests/test_e9_guarded_stacking.py) · [Protocolo fixado](../../validation/e9_guarded_stacking_protocol.json) · [Relatório E8](../e8_2026-11-28/RELATORIO_E8.md)
