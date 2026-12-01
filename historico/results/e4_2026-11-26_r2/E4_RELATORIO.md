# E4 · Recomendação de pipelines para regressão desbalanceada

A unidade do meta-aprendizado é a base. A recomendação por fold usa apenas meta-atributos do treino externo daquele fold. Cada ajuste de desenvolvimento exclui a família inteira da tarefa de teste.

MLRS-PDS recomenda pipelines de seleção dinâmica em classificação. Meta-IR recomenda pipelines de regressão desbalanceada. O E4 testa o encontro dessas duas perguntas com controles estáticos e pós-processamento no mesmo portfólio. [MLRS-PDS](https://arxiv.org/abs/2407.07528) · [Meta-IR](https://arxiv.org/abs/2507.11901)

## Coorte e execução

- Desenvolvimento elegível antes dos cortes: 103. Agendadas: 103. Avaliadas: 103 em 44 famílias, incluindo 27 examinadas anteriormente.
- Exclusões anteriores à rodada: {'eligible': 103, 'fewer_than_100_finite_targets': 85, 'reserved_holdout': 18, 'fewer_than_5_rare': 12}. Corte de orçamento: 0.
- Desenvolvimento: 9270 métricas reconstruídas. 0 falhas registradas. Nível base 9,78 min, nível meta 1,78 min, em 7 trabalhadores.
- Protocolo: e4_r2_protocol_before_run.json. Snapshot SHA-256: a6bacb68b34c60893c365ad0f66b2792593efdb314849238c1ef88edd0b7e3b0.

## Hipóteses no desenvolvimento

| Hipótese | Medida | Critério | Resultado |
| --- | --- | --- | --- |
| H1 | HET5\|STRETCH vence 48/103 (46,60%) | Menos de 50% | Passou |
| H2 | Ganho mediano 6,16%, P(ganha) 1,000, IC [-0,27%; 8,14%] | Ganho ≥ 1%, P(ganha) ≥ 0,90 e IC inferior > 0 | Não passou |
| H3 | Redução mediana no arrependimento de 1,14 p.p., P(ganha) 0,999 | Redução > 0 e P(ganha) ≥ 0,90 | Passou |

## Comparações de desenvolvimento

| Subconjunto | Método | Referência | n | Ganho mediano | V/E/D | P(ganha) | IC95% por família | Holm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | META_PERF | BEST_AVG | 103 | 6,16% | 76/0/27 | 1,000 | [-0,27%; 8,14%] | — |
| all | META_PERF | MAJORITY | 103 | 0,00% | 29/31/43 | 0,063 | [0,00%; 0,00%] | 0,235 |
| all | META_PERF | RF | 103 | 8,89% | 77/0/26 | 1,000 | [2,10%; 15,95%] | 0,000 |
| all | META_PERF | RANDOM | 103 | 12,43% | 95/0/8 | 1,000 | [9,90%; 24,51%] | — |
| all | META_PERF | ORACLE | 103 | -4,22% | 6/19/78 | 0,000 | [-9,57%; -1,52%] | — |
| all | META_CLF | BEST_AVG | 103 | 7,87% | 77/0/26 | 1,000 | [0,28%; 9,08%] | 0,000 |
| all | META_CLF | MAJORITY | 103 | 0,00% | 27/49/27 | 0,278 | [0,00%; 0,00%] | 0,833 |
| all | META_CLF | RF | 103 | 9,90% | 79/0/24 | 1,000 | [3,34%; 20,71%] | 0,000 |
| all | META_CLF | RANDOM | 103 | 14,85% | 96/0/7 | 1,000 | [11,07%; 28,34%] | — |
| all | META_CLF | ORACLE | 103 | -1,63% | 6/38/59 | 0,000 | [-4,48%; 0,00%] | — |
| not_examined | META_PERF | BEST_AVG | 76 | 8,37% | 61/0/15 | 1,000 | [0,93%; 9,65%] | — |
| not_examined | META_PERF | MAJORITY | 76 | 0,00% | 19/21/36 | 0,004 | [0,00%; 0,00%] | 0,009 |
| not_examined | META_PERF | RF | 76 | 8,90% | 58/0/18 | 1,000 | [1,62%; 18,72%] | 0,000 |
| not_examined | META_PERF | RANDOM | 76 | 11,65% | 72/0/4 | 1,000 | [7,34%; 18,32%] | — |
| not_examined | META_PERF | ORACLE | 76 | -4,02% | 6/14/56 | 0,000 | [-11,43%; 0,00%] | — |
| not_examined | META_CLF | BEST_AVG | 76 | 8,64% | 61/0/15 | 1,000 | [0,91%; 9,08%] | 0,000 |
| not_examined | META_CLF | MAJORITY | 76 | 0,00% | 16/37/23 | 0,023 | [0,00%; 0,00%] | 0,096 |
| not_examined | META_CLF | RF | 76 | 10,29% | 60/0/16 | 1,000 | [2,23%; 23,69%] | 0,000 |
| not_examined | META_CLF | RANDOM | 76 | 14,16% | 72/0/4 | 1,000 | [7,92%; 25,01%] | — |
| not_examined | META_CLF | ORACLE | 76 | -1,66% | 6/26/44 | 0,000 | [-5,57%; 0,00%] | — |
| examined | META_PERF | BEST_AVG | 27 | 0,48% | 15/0/12 | 0,709 | [-4,65%; 11,42%] | — |
| examined | META_PERF | MAJORITY | 27 | 0,00% | 10/10/7 | 0,832 | [0,00%; 1,75%] | 0,380 |
| examined | META_PERF | RF | 27 | 5,76% | 19/0/8 | 0,948 | [1,01%; 17,27%] | 0,317 |
| examined | META_PERF | RANDOM | 27 | 16,89% | 23/0/4 | 0,984 | [9,93%; 28,72%] | — |
| examined | META_PERF | ORACLE | 27 | -5,90% | 0/5/22 | 0,000 | [-12,59%; -1,42%] | — |
| examined | META_CLF | BEST_AVG | 27 | 4,30% | 16/0/11 | 0,842 | [-7,67%; 19,71%] | 0,380 |
| examined | META_CLF | MAJORITY | 27 | 0,00% | 11/12/4 | 0,809 | [0,00%; 14,20%] | 0,108 |
| examined | META_CLF | RF | 27 | 7,73% | 19/0/8 | 0,973 | [1,40%; 20,80%] | 0,262 |
| examined | META_CLF | RANDOM | 27 | 23,17% | 24/0/3 | 0,998 | [11,41%; 37,00%] | — |
| examined | META_CLF | ORACLE | 27 | -1,52% | 0/12/15 | 0,000 | [-10,77%; 0,00%] | — |

O IC reamostra famílias médias com peso igual. A probabilidade de Benavoli usa a ROPE de ±0,5 ponto percentual. O ajuste de Holm se aplica às comparações secundárias registradas por subconjunto. O oráculo descritivo escolhe um pipeline fixo por base. Um recomendador que alterna pipelines por fold pode superá-lo. RANDOM usa as perdas esperadas de uma escolha uniforme.

A competência dos membros de RF e Bagging é estimada por posição no pool com sementes fixas. Árvores ajustadas em folds diferentes ocupam posições correspondentes, com treinos e estruturas distintos.

## Coorte retida

Uma rodada com 18 bases em 11 famílias. O nível base levou 3,33 min.
O meta-modelo foi ajustado em todas as bases de desenvolvimento. Famílias que também aparecem no desenvolvimento: QSAR, cpu, friedman.

| Subconjunto | Método | Referência | n | Ganho mediano | V/E/D | P(ganha) | IC95% por família | Holm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | META_PERF | BEST_AVG | 18 | 5,22% | 11/0/7 | 0,664 | [-10,78%; 6,65%] | — |
| all | META_PERF | MAJORITY | 18 | 0,00% | 2/12/4 | 0,041 | [-4,55%; 0,00%] | 0,875 |
| all | META_PERF | RF | 18 | 12,38% | 14/0/4 | 0,990 | [2,97%; 19,35%] | 0,121 |
| all | META_PERF | RANDOM | 18 | 17,36% | 16/0/2 | 0,999 | [9,65%; 28,51%] | — |
| all | META_PERF | ORACLE | 18 | -0,47% | 0/9/9 | 0,000 | [-11,44%; 0,00%] | — |
| all | META_CLF | BEST_AVG | 18 | 4,35% | 13/0/5 | 0,888 | [-3,28%; 5,33%] | 0,794 |
| all | META_CLF | MAJORITY | 18 | 0,00% | 1/14/3 | 0,008 | [-4,55%; 0,00%] | 0,875 |
| all | META_CLF | RF | 18 | 10,29% | 15/0/3 | 0,999 | [3,18%; 14,33%] | 0,028 |
| all | META_CLF | RANDOM | 18 | 19,80% | 17/0/1 | 1,000 | [9,65%; 25,67%] | — |
| all | META_CLF | ORACLE | 18 | 0,00% | 0/10/8 | 0,000 | [-12,04%; 0,00%] | — |
| not_examined | META_PERF | BEST_AVG | 18 | 5,22% | 11/0/7 | 0,664 | [-10,78%; 6,65%] | — |
| not_examined | META_PERF | MAJORITY | 18 | 0,00% | 2/12/4 | 0,041 | [-4,55%; 0,00%] | 0,875 |
| not_examined | META_PERF | RF | 18 | 12,38% | 14/0/4 | 0,990 | [2,97%; 19,35%] | 0,121 |
| not_examined | META_PERF | RANDOM | 18 | 17,36% | 16/0/2 | 0,999 | [9,65%; 28,51%] | — |
| not_examined | META_PERF | ORACLE | 18 | -0,47% | 0/9/9 | 0,000 | [-11,44%; 0,00%] | — |
| not_examined | META_CLF | BEST_AVG | 18 | 4,35% | 13/0/5 | 0,888 | [-3,28%; 5,33%] | 0,794 |
| not_examined | META_CLF | MAJORITY | 18 | 0,00% | 1/14/3 | 0,008 | [-4,55%; 0,00%] | 0,875 |
| not_examined | META_CLF | RF | 18 | 10,29% | 15/0/3 | 0,999 | [3,18%; 14,33%] | 0,028 |
| not_examined | META_CLF | RANDOM | 18 | 19,80% | 17/0/1 | 1,000 | [9,65%; 25,67%] | — |
| not_examined | META_CLF | ORACLE | 18 | 0,00% | 0/10/8 | 0,000 | [-12,04%; 0,00%] | — |

H1 acima descreve o desenvolvimento. Nesta coorte, H2 e H3 são reportadas com os mesmos critérios e intervalos, com menor número de famílias.

## Síntese do teste retido

H2 teve ganho mediano de 5,22% sobre BEST_AVG, P(ganha) de 0,664 e IC de -10,78% a 6,65%. H3 reduziu o arrependimento em 1,46 pontos percentuais, com P(ganha) de 0,855. Ambas ficaram aquém dos critérios na coorte retida.

## Auditoria e reprodução

Os 71 testes passaram e as duas execuções do piloto coincidiram em 15 arquivos. A auditoria conferiu 9.270 avaliações no desenvolvimento e 1.620 na coorte retida. A rodada original foi encerrada por erro de gravação no nível meta. A rodada final r2 refez todos os cálculos com novo protocolo. O portfólio de 18 pipelines coube no orçamento. As etapas base e meta da rodada r2 consumiram 15,04 min de tempo de relógio, além dos pilotos.

[Comandos de reprodução](E4_REPRODUCAO.md) · [Verificação](verification_summary.json)
