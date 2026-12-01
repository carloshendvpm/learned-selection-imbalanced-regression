# E6 · Seleção dinâmica sobre pesos estáticos em regressão desbalanceada

Estudo pós-hoc e exploratório. As hipóteses nasceram da leitura dos resultados do E4, incluindo a coorte retida. A segunda leitura das dezoito bases reaproveita a coorte, com ajuste e decisões calibrados exclusivamente no desenvolvimento ou no treino de cada fold.

A seleção dinâmica aplica pesos locais a um pool fixo de cinco regressores. O controle estático minimiza SERA nas mesmas predições fora da amostra. Para RF e Bagging, cada árvore estima competência somente a partir das próprias observações OOB.

O MAJORITY_C conta os vencedores admissíveis de treino. O BEST_AVG_C calcula para cada pipeline seu arrependimento médio nas bases de treino em que ele foi admissível. O META_PERF_C filtra candidatos pela razão de MAE prevista. O limite real de MAE é avaliado após somar os erros absolutos dos cinco folds por base.

## Critérios

| Hipótese | Critério |
| --- | --- |
| HE6-1 | P ≥ 0,90, IC inferior > 0, ΔMAE mediano ≤ 0 e mais dominâncias que derrotas de Pareto |
| HE6-2 | Mesmo critério da HE6-1 |
| HE6-3 | Resgatado se ganho mediano de SERA > 0 e ΔMAE mediano ≤ 0 |
| HE6-4 | Ganho mediano ≥ 1%, P ≥ 0,90, IC inferior > 0 e MAE até 1,03× RF em ≥ 90% das bases |

SERA positiva na coluna de ganho significa redução da perda. ΔMAE negativo significa redução do erro absoluto. Dominância exige melhora em pelo menos uma métrica e ausência de piora na outra. P usa ROPE de 0,5% e o IC reamostra famílias. O ajuste de Holm vale para os seis contrastes secundários em cada subconjunto.

## Desenvolvimento

103 bases em 44 famílias.

### Todas

| Hipótese | Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | P(ganha) | IC95% SERA | MAE no teto | Resultado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE6-1 | HET5\|DESWPHI_PRIOR | HET5\|STACK_SERA | 103 | 0,06 | -0,16 | 49/21 | 0,058 | 0,00 a 0,62 | — | Aquém |
| HE6-2 | HET5\|DESWPHI_PRIOR_STRETCH | HET5\|STACK_SERA_STRETCH | 103 | 0,05 | -0,16 | 46/23 | 0,073 | -0,01 a 0,59 | — | Aquém |
| HE6-3 | RF50\|DRS_OOB | RF50\|STATIC | 103 | -26,03 | 21,14 | 2/85 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DRS_OOB | RF50\|DRS | 103 | 7,26 | -5,92 | 57/15 | — | — | — | Resgatado |
| HE6-3 | RF50\|DESW_OOB | RF50\|STATIC | 103 | -1,09 | 2,21 | 23/46 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESW_OOB | RF50\|DESW | 103 | -0,85 | 1,90 | 25/47 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|STATIC | 103 | -0,99 | 2,26 | 23/46 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|DESWPHI | 103 | -0,63 | 1,95 | 26/45 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|STATIC | 103 | -26,53 | 20,32 | 2/90 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|DRS | 103 | 7,83 | -6,88 | 59/21 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|STATIC | 103 | -1,63 | 1,81 | 24/49 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|DESW | 103 | -1,09 | 1,58 | 30/48 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|STATIC | 103 | -1,11 | 2,02 | 23/48 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|DESWPHI | 103 | -0,85 | 1,85 | 29/47 | — | — | — | Sem resgate |
| HE6-4 | META_PERF_C | MAJORITY_C | 103 | -0,06 | -0,67 | 27/22 | 0,006 | -0,27 a 0,45 | 63.0/103 | Aquém |
| HE6-4 | META_PERF_C | BEST_AVG_C | 103 | 1,97 | -3,40 | 65/15 | 1,000 | 0,07 a 1,26 | 63.0/103 | Aquém |
| HE6-4 | META_PERF_C | RF | 103 | 10,68 | 0,85 | 43/20 | 1,000 | 5,32 a 22,59 | 63.0/103 | Aquém |

**Contrastes secundários descritivos**

| Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| HET5\|DESWPHI | HET5\|STACK_SERA | 103 | -6,31 | -2,09 | 27/37 | 0,0000 |
| HET5\|DESWPHI | HET5\|STACK_MSE | 103 | -4,42 | 0,52 | 26/49 | 0,0000 |
| HET5\|DESW | HET5\|STACK_SERA | 103 | -5,60 | -2,49 | 26/36 | 0,0000 |
| HET5\|DESW | HET5\|STACK_MSE | 103 | -4,63 | 0,35 | 24/49 | 0,0000 |
| HET5\|STACK_SERA | HET5\|STACK_MSE | 103 | 0,22 | 2,51 | 11/44 | 0,2285 |
| HET5\|DESWPHI_PRIOR | HET5\|DESWPHI | 103 | 5,83 | 1,47 | 42/26 | 0,0000 |

**Recurso global OOB em pelo menos uma árvore por consulta**

| Pool | Consultas com recurso | Consultas | Fração % |
| --- | --- | --- | --- |
| BAG50 | 82075 | 94051 | 87,27 |
| RF50 | 82075 | 94051 | 87,27 |

### Sem as examinadas

| Hipótese | Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | P(ganha) | IC95% SERA | MAE no teto | Resultado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE6-1 | HET5\|DESWPHI_PRIOR | HET5\|STACK_SERA | 76 | 0,01 | -0,15 | 31/17 | 0,004 | -0,14 a 0,10 | — | Aquém |
| HE6-2 | HET5\|DESWPHI_PRIOR_STRETCH | HET5\|STACK_SERA_STRETCH | 76 | -0,01 | -0,14 | 28/18 | 0,012 | -0,18 a 0,07 | — | Aquém |
| HE6-3 | RF50\|DRS_OOB | RF50\|STATIC | 76 | -20,48 | 19,18 | 2/62 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DRS_OOB | RF50\|DRS | 76 | 9,10 | -5,57 | 41/12 | — | — | — | Resgatado |
| HE6-3 | RF50\|DESW_OOB | RF50\|STATIC | 76 | -0,32 | 1,43 | 18/30 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESW_OOB | RF50\|DESW | 76 | 0,12 | 1,56 | 19/31 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|STATIC | 76 | 0,15 | 1,62 | 18/30 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|DESWPHI | 76 | 0,64 | 1,75 | 20/30 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|STATIC | 76 | -21,30 | 18,42 | 1/66 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|DRS | 76 | 7,72 | -6,49 | 42/17 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|STATIC | 76 | -1,48 | 1,30 | 18/33 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|DESW | 76 | -0,45 | 1,18 | 23/33 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|STATIC | 76 | -0,65 | 1,69 | 17/32 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|DESWPHI | 76 | 0,45 | 1,40 | 22/32 | — | — | — | Sem resgate |
| HE6-4 | META_PERF_C | MAJORITY_C | 76 | -1,02 | -1,73 | 20/15 | 0,002 | -2,63 a 0,86 | 44.0/76 | Aquém |
| HE6-4 | META_PERF_C | BEST_AVG_C | 76 | 5,42 | -5,48 | 48/10 | 1,000 | -1,35 a 1,11 | 44.0/76 | Aquém |
| HE6-4 | META_PERF_C | RF | 76 | 9,66 | 1,35 | 30/15 | 1,000 | 1,60 a 13,01 | 44.0/76 | Aquém |

**Contrastes secundários descritivos**

| Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| HET5\|DESWPHI | HET5\|STACK_SERA | 76 | -3,85 | -3,69 | 23/21 | 0,0001 |
| HET5\|DESWPHI | HET5\|STACK_MSE | 76 | -2,30 | -0,28 | 24/30 | 0,0050 |
| HET5\|DESW | HET5\|STACK_SERA | 76 | -4,06 | -3,73 | 22/21 | 0,0000 |
| HET5\|DESW | HET5\|STACK_MSE | 76 | -2,46 | -0,33 | 23/30 | 0,0033 |
| HET5\|STACK_SERA | HET5\|STACK_MSE | 76 | 0,96 | 2,59 | 6/32 | 0,0758 |
| HET5\|DESWPHI_PRIOR | HET5\|DESWPHI | 76 | 3,62 | 2,89 | 23/22 | 0,0001 |

**Recurso global OOB em pelo menos uma árvore por consulta**

| Pool | Consultas com recurso | Consultas | Fração % |
| --- | --- | --- | --- |
| BAG50 | 22274 | 25600 | 87,01 |
| RF50 | 22274 | 25600 | 87,01 |

### Até 500 linhas

| Hipótese | Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | P(ganha) | IC95% SERA | MAE no teto | Resultado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE6-1 | HET5\|DESWPHI_PRIOR | HET5\|STACK_SERA | 81 | 0,00 | -0,14 | 32/18 | 0,004 | -0,19 a 0,17 | — | Aquém |
| HE6-2 | HET5\|DESWPHI_PRIOR_STRETCH | HET5\|STACK_SERA_STRETCH | 81 | -0,03 | -0,13 | 30/22 | 0,010 | -0,26 a 0,07 | — | Aquém |
| HE6-3 | RF50\|DRS_OOB | RF50\|STATIC | 81 | -19,18 | 19,21 | 2/67 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DRS_OOB | RF50\|DRS | 81 | 7,26 | -5,57 | 41/13 | — | — | — | Resgatado |
| HE6-3 | RF50\|DESW_OOB | RF50\|STATIC | 81 | -0,67 | 1,45 | 18/34 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESW_OOB | RF50\|DESW | 81 | -0,60 | 1,57 | 19/35 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|STATIC | 81 | -0,42 | 1,62 | 18/34 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|DESWPHI | 81 | 0,31 | 1,79 | 20/34 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|STATIC | 81 | -22,08 | 18,16 | 1/71 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|DRS | 81 | 7,58 | -6,88 | 44/18 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|STATIC | 81 | -1,54 | 1,36 | 18/36 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|DESW | 81 | -0,79 | 1,21 | 24/36 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|STATIC | 81 | -0,97 | 1,88 | 17/35 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|DESWPHI | 81 | -0,27 | 1,43 | 23/35 | — | — | — | Sem resgate |
| HE6-4 | META_PERF_C | MAJORITY_C | 81 | -1,17 | -1,67 | 22/19 | 0,001 | -2,63 a 0,86 | 43.0/81 | Aquém |
| HE6-4 | META_PERF_C | BEST_AVG_C | 81 | 4,91 | -5,40 | 49/13 | 1,000 | -1,35 a 1,11 | 43.0/81 | Aquém |
| HE6-4 | META_PERF_C | RF | 81 | 8,31 | 1,99 | 29/18 | 1,000 | 1,60 a 14,91 | 43.0/81 | Aquém |

**Contrastes secundários descritivos**

| Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| HET5\|DESWPHI | HET5\|STACK_SERA | 81 | -3,75 | -3,59 | 25/23 | 0,0002 |
| HET5\|DESWPHI | HET5\|STACK_MSE | 81 | -2,38 | -0,36 | 25/31 | 0,0059 |
| HET5\|DESW | HET5\|STACK_SERA | 81 | -3,95 | -3,51 | 24/23 | 0,0001 |
| HET5\|DESW | HET5\|STACK_MSE | 81 | -2,62 | -0,38 | 24/31 | 0,0037 |
| HET5\|STACK_SERA | HET5\|STACK_MSE | 81 | 1,07 | 2,55 | 8/31 | 0,0441 |
| HET5\|DESWPHI_PRIOR | HET5\|DESWPHI | 81 | 3,53 | 2,86 | 25/24 | 0,0002 |

**Recurso global OOB em pelo menos uma árvore por consulta**

| Pool | Consultas com recurso | Consultas | Fração % |
| --- | --- | --- | --- |
| BAG50 | 15324 | 17594 | 87,10 |
| RF50 | 15324 | 17594 | 87,10 |

### Acima de 500 linhas

| Hipótese | Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | P(ganha) | IC95% SERA | MAE no teto | Resultado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE6-1 | HET5\|DESWPHI_PRIOR | HET5\|STACK_SERA | 22 | 0,48 | -0,41 | 17/3 | 0,910 | 0,07 a 1,91 | — | Passou |
| HE6-2 | HET5\|DESWPHI_PRIOR_STRETCH | HET5\|STACK_SERA_STRETCH | 22 | 0,42 | -0,47 | 16/1 | 0,827 | 0,11 a 1,39 | — | Aquém |
| HE6-3 | RF50\|DRS_OOB | RF50\|STATIC | 22 | -44,67 | 29,63 | 0/18 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DRS_OOB | RF50\|DRS | 22 | 6,64 | -6,05 | 16/2 | — | — | — | Resgatado |
| HE6-3 | RF50\|DESW_OOB | RF50\|STATIC | 22 | -3,65 | 2,80 | 5/12 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESW_OOB | RF50\|DESW | 22 | -2,95 | 2,55 | 6/12 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|STATIC | 22 | -3,86 | 2,87 | 5/12 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|DESWPHI | 22 | -3,00 | 2,49 | 6/11 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|STATIC | 22 | -46,02 | 30,95 | 1/19 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|DRS | 22 | 8,41 | -6,68 | 15/3 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|STATIC | 22 | -4,63 | 2,78 | 6/13 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|DESW | 22 | -3,91 | 2,57 | 6/12 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|STATIC | 22 | -5,03 | 2,75 | 6/13 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|DESWPHI | 22 | -4,16 | 2,59 | 6/12 | — | — | — | Sem resgate |
| HE6-4 | META_PERF_C | MAJORITY_C | 22 | 0,00 | 0,00 | 5/3 | 0,450 | 0,00 a 0,49 | 20.0/22 | Aquém |
| HE6-4 | META_PERF_C | BEST_AVG_C | 22 | 1,08 | -0,48 | 16/2 | 0,973 | 0,22 a 1,89 | 20.0/22 | Passou |
| HE6-4 | META_PERF_C | RF | 22 | 27,67 | -7,18 | 14/2 | 0,999 | 13,32 a 37,71 | 20.0/22 | Passou |

**Contrastes secundários descritivos**

| Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| HET5\|DESWPHI | HET5\|STACK_SERA | 22 | -29,00 | 2,96 | 2/14 | 0,0000 |
| HET5\|DESWPHI | HET5\|STACK_MSE | 22 | -28,29 | 5,24 | 1/18 | 0,0000 |
| HET5\|DESW | HET5\|STACK_SERA | 22 | -24,66 | 2,20 | 2/13 | 0,0000 |
| HET5\|DESW | HET5\|STACK_MSE | 22 | -31,73 | 5,35 | 0/18 | 0,0000 |
| HET5\|STACK_SERA | HET5\|STACK_MSE | 22 | -0,43 | 1,62 | 3/13 | 0,1762 |
| HET5\|DESWPHI_PRIOR | HET5\|DESWPHI | 22 | 23,42 | -6,22 | 17/2 | 0,0000 |

**Recurso global OOB em pelo menos uma árvore por consulta**

| Pool | Consultas com recurso | Consultas | Fração % |
| --- | --- | --- | --- |
| BAG50 | 66751 | 76457 | 87,31 |
| RF50 | 66751 | 76457 | 87,31 |

## Coorte retida · segunda leitura, não independente

18 bases em 11 famílias.

Famílias em comum com desenvolvimento: QSAR, cpu, friedman.

### Todas

| Hipótese | Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | P(ganha) | IC95% SERA | MAE no teto | Resultado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE6-1 | HET5\|DESWPHI_PRIOR | HET5\|STACK_SERA | 18 | 0,36 | -0,22 | 10/3 | 0,304 | 0,06 a 0,93 | — | Aquém |
| HE6-2 | HET5\|DESWPHI_PRIOR_STRETCH | HET5\|STACK_SERA_STRETCH | 18 | 0,26 | -0,02 | 8/4 | 0,197 | -0,70 a 0,62 | — | Aquém |
| HE6-3 | RF50\|DRS_OOB | RF50\|STATIC | 18 | -41,38 | 27,26 | 1/17 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DRS_OOB | RF50\|DRS | 18 | 5,29 | -1,77 | 11/3 | — | — | — | Resgatado |
| HE6-3 | RF50\|DESW_OOB | RF50\|STATIC | 18 | -1,07 | 3,17 | 4/10 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESW_OOB | RF50\|DESW | 18 | -1,76 | 3,19 | 4/10 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|STATIC | 18 | -0,29 | 3,16 | 4/9 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|DESWPHI | 18 | -0,34 | 3,20 | 5/9 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|STATIC | 18 | -51,48 | 30,67 | 0/16 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|DRS | 18 | 13,61 | -1,74 | 12/4 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|STATIC | 18 | -1,16 | 3,18 | 4/10 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|DESW | 18 | -1,65 | 2,96 | 4/10 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|STATIC | 18 | -0,47 | 3,19 | 5/9 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|DESWPHI | 18 | -0,44 | 3,01 | 4/9 | — | — | — | Sem resgate |
| HE6-4 | META_PERF_C | MAJORITY_C | 18 | -0,17 | -0,38 | 5/3 | 0,102 | -3,61 a 0,47 | 11.0/18 | Aquém |
| HE6-4 | META_PERF_C | BEST_AVG_C | 18 | -1,19 | -0,38 | 6/6 | 0,069 | -4,54 a 1,41 | 11.0/18 | Aquém |
| HE6-4 | META_PERF_C | RF | 18 | 15,05 | -0,93 | 11/4 | 1,000 | 1,27 a 23,31 | 11.0/18 | Aquém |

**Contrastes secundários descritivos**

| Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| HET5\|DESWPHI | HET5\|STACK_SERA | 18 | -9,17 | 1,06 | 4/11 | 0,0047 |
| HET5\|DESWPHI | HET5\|STACK_MSE | 18 | -7,45 | 2,18 | 2/12 | 0,0034 |
| HET5\|DESW | HET5\|STACK_SERA | 18 | -10,00 | 1,10 | 4/11 | 0,0047 |
| HET5\|DESW | HET5\|STACK_MSE | 18 | -8,34 | 2,00 | 2/12 | 0,0025 |
| HET5\|STACK_SERA | HET5\|STACK_MSE | 18 | -0,22 | 0,95 | 1/9 | 0,5226 |
| HET5\|DESWPHI_PRIOR | HET5\|DESWPHI | 18 | 9,11 | -1,61 | 11/3 | 0,0042 |

**Recurso global OOB em pelo menos uma árvore por consulta**

| Pool | Consultas com recurso | Consultas | Fração % |
| --- | --- | --- | --- |
| BAG50 | 31652 | 36535 | 86,63 |
| RF50 | 31652 | 36535 | 86,63 |

### Sem as examinadas

| Hipótese | Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | P(ganha) | IC95% SERA | MAE no teto | Resultado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE6-1 | HET5\|DESWPHI_PRIOR | HET5\|STACK_SERA | 18 | 0,36 | -0,22 | 10/3 | 0,304 | 0,06 a 0,93 | — | Aquém |
| HE6-2 | HET5\|DESWPHI_PRIOR_STRETCH | HET5\|STACK_SERA_STRETCH | 18 | 0,26 | -0,02 | 8/4 | 0,197 | -0,70 a 0,62 | — | Aquém |
| HE6-3 | RF50\|DRS_OOB | RF50\|STATIC | 18 | -41,38 | 27,26 | 1/17 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DRS_OOB | RF50\|DRS | 18 | 5,29 | -1,77 | 11/3 | — | — | — | Resgatado |
| HE6-3 | RF50\|DESW_OOB | RF50\|STATIC | 18 | -1,07 | 3,17 | 4/10 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESW_OOB | RF50\|DESW | 18 | -1,76 | 3,19 | 4/10 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|STATIC | 18 | -0,29 | 3,16 | 4/9 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|DESWPHI | 18 | -0,34 | 3,20 | 5/9 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|STATIC | 18 | -51,48 | 30,67 | 0/16 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|DRS | 18 | 13,61 | -1,74 | 12/4 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|STATIC | 18 | -1,16 | 3,18 | 4/10 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|DESW | 18 | -1,65 | 2,96 | 4/10 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|STATIC | 18 | -0,47 | 3,19 | 5/9 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|DESWPHI | 18 | -0,44 | 3,01 | 4/9 | — | — | — | Sem resgate |
| HE6-4 | META_PERF_C | MAJORITY_C | 18 | -0,17 | -0,38 | 5/3 | 0,102 | -3,61 a 0,47 | 11.0/18 | Aquém |
| HE6-4 | META_PERF_C | BEST_AVG_C | 18 | -1,19 | -0,38 | 6/6 | 0,069 | -4,54 a 1,41 | 11.0/18 | Aquém |
| HE6-4 | META_PERF_C | RF | 18 | 15,05 | -0,93 | 11/4 | 1,000 | 1,27 a 23,31 | 11.0/18 | Aquém |

**Contrastes secundários descritivos**

| Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| HET5\|DESWPHI | HET5\|STACK_SERA | 18 | -9,17 | 1,06 | 4/11 | 0,0047 |
| HET5\|DESWPHI | HET5\|STACK_MSE | 18 | -7,45 | 2,18 | 2/12 | 0,0034 |
| HET5\|DESW | HET5\|STACK_SERA | 18 | -10,00 | 1,10 | 4/11 | 0,0047 |
| HET5\|DESW | HET5\|STACK_MSE | 18 | -8,34 | 2,00 | 2/12 | 0,0025 |
| HET5\|STACK_SERA | HET5\|STACK_MSE | 18 | -0,22 | 0,95 | 1/9 | 0,5226 |
| HET5\|DESWPHI_PRIOR | HET5\|DESWPHI | 18 | 9,11 | -1,61 | 11/3 | 0,0042 |

**Recurso global OOB em pelo menos uma árvore por consulta**

| Pool | Consultas com recurso | Consultas | Fração % |
| --- | --- | --- | --- |
| BAG50 | 31652 | 36535 | 86,63 |
| RF50 | 31652 | 36535 | 86,63 |

### Até 500 linhas

| Hipótese | Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | P(ganha) | IC95% SERA | MAE no teto | Resultado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE6-1 | HET5\|DESWPHI_PRIOR | HET5\|STACK_SERA | 7 | 0,92 | -1,43 | 5/0 | 0,640 | 0,40 a 1,49 | — | Aquém |
| HE6-2 | HET5\|DESWPHI_PRIOR_STRETCH | HET5\|STACK_SERA_STRETCH | 7 | 0,36 | -2,22 | 3/0 | 0,412 | -0,08 a 2,50 | — | Aquém |
| HE6-3 | RF50\|DRS_OOB | RF50\|STATIC | 7 | -10,91 | 21,11 | 1/6 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DRS_OOB | RF50\|DRS | 7 | 9,38 | -8,70 | 4/1 | — | — | — | Resgatado |
| HE6-3 | RF50\|DESW_OOB | RF50\|STATIC | 7 | 2,50 | 1,09 | 3/3 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESW_OOB | RF50\|DESW | 7 | 4,14 | 0,64 | 3/3 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|STATIC | 7 | 2,77 | 0,17 | 3/2 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|DESWPHI | 7 | 4,26 | -0,62 | 4/2 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|STATIC | 7 | -14,76 | 16,37 | 0/5 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|DRS | 7 | 15,06 | -8,37 | 5/1 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|STATIC | 7 | 3,13 | 0,85 | 3/3 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|DESW | 7 | 4,47 | 2,00 | 3/3 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|STATIC | 7 | 3,54 | -0,17 | 4/2 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|DESWPHI | 7 | 4,59 | 0,67 | 3/2 | — | — | — | Sem resgate |
| HE6-4 | META_PERF_C | MAJORITY_C | 7 | -0,35 | -5,31 | 3/0 | 0,320 | -4,72 a 6,09 | 1.0/7 | Aquém |
| HE6-4 | META_PERF_C | BEST_AVG_C | 7 | 0,49 | -7,47 | 4/0 | 0,320 | -4,54 a 8,44 | 1.0/7 | Aquém |
| HE6-4 | META_PERF_C | RF | 7 | 1,00 | 6,66 | 1/3 | 0,719 | 1,00 a 15,77 | 1.0/7 | Aquém |

**Contrastes secundários descritivos**

| Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| HET5\|DESWPHI | HET5\|STACK_SERA | 7 | 0,78 | -6,63 | 4/1 | 1,0000 |
| HET5\|DESWPHI | HET5\|STACK_MSE | 7 | -0,71 | -5,09 | 2/1 | 1,0000 |
| HET5\|DESW | HET5\|STACK_SERA | 7 | 0,63 | -6,97 | 4/1 | 1,0000 |
| HET5\|DESW | HET5\|STACK_MSE | 7 | -0,78 | -5,35 | 2/1 | 1,0000 |
| HET5\|STACK_SERA | HET5\|STACK_MSE | 7 | -0,14 | 4,47 | 0/4 | 1,0000 |
| HET5\|DESWPHI_PRIOR | HET5\|DESWPHI | 7 | 0,32 | 5,57 | 1/3 | 1,0000 |

**Recurso global OOB em pelo menos uma árvore por consulta**

| Pool | Consultas com recurso | Consultas | Fração % |
| --- | --- | --- | --- |
| BAG50 | 1116 | 1278 | 87,32 |
| RF50 | 1116 | 1278 | 87,32 |

### Acima de 500 linhas

| Hipótese | Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | P(ganha) | IC95% SERA | MAE no teto | Resultado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE6-1 | HET5\|DESWPHI_PRIOR | HET5\|STACK_SERA | 11 | 0,29 | -0,06 | 5/3 | 0,114 | -0,40 a 0,71 | — | Aquém |
| HE6-2 | HET5\|DESWPHI_PRIOR_STRETCH | HET5\|STACK_SERA_STRETCH | 11 | 0,09 | -0,01 | 5/4 | 0,077 | -1,44 a 0,62 | — | Aquém |
| HE6-3 | RF50\|DRS_OOB | RF50\|STATIC | 11 | -70,73 | 39,93 | 0/11 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DRS_OOB | RF50\|DRS | 11 | 5,23 | -1,13 | 7/2 | — | — | — | Resgatado |
| HE6-3 | RF50\|DESW_OOB | RF50\|STATIC | 11 | -2,80 | 3,29 | 1/7 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESW_OOB | RF50\|DESW | 11 | -2,67 | 3,24 | 1/7 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|STATIC | 11 | -2,62 | 3,27 | 1/7 | — | — | — | Sem resgate |
| HE6-3 | RF50\|DESWPHI_OOB | RF50\|DESWPHI | 11 | -2,48 | 3,27 | 1/7 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|STATIC | 11 | -62,84 | 37,32 | 0/11 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DRS_OOB | BAG50\|DRS | 11 | 5,63 | -1,06 | 7/3 | — | — | — | Resgatado |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|STATIC | 11 | -3,23 | 3,19 | 1/7 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESW_OOB | BAG50\|DESW | 11 | -3,41 | 2,96 | 1/7 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|STATIC | 11 | -3,71 | 3,20 | 1/7 | — | — | — | Sem resgate |
| HE6-3 | BAG50\|DESWPHI_OOB | BAG50\|DESWPHI | 11 | -4,40 | 3,02 | 1/7 | — | — | — | Sem resgate |
| HE6-4 | META_PERF_C | MAJORITY_C | 11 | 0,00 | 0,00 | 2/3 | 0,019 | -3,61 a 0,00 | 10.0/11 | Aquém |
| HE6-4 | META_PERF_C | BEST_AVG_C | 11 | -1,68 | 0,14 | 2/6 | 0,007 | -6,41 a 0,62 | 10.0/11 | Aquém |
| HE6-4 | META_PERF_C | RF | 11 | 23,31 | -8,47 | 10/1 | 1,000 | 9,94 a 37,33 | 10.0/11 | Passou |

**Contrastes secundários descritivos**

| Método | Referência | n | Ganho SERA % | ΔMAE % | Domina/Perde | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| HET5\|DESWPHI | HET5\|STACK_SERA | 11 | -21,45 | 7,42 | 0/10 | 0,0059 |
| HET5\|DESWPHI | HET5\|STACK_MSE | 11 | -22,72 | 8,03 | 0/11 | 0,0059 |
| HET5\|DESW | HET5\|STACK_SERA | 11 | -19,99 | 7,89 | 0/10 | 0,0059 |
| HET5\|DESW | HET5\|STACK_MSE | 11 | -21,25 | 7,70 | 0/11 | 0,0059 |
| HET5\|STACK_SERA | HET5\|STACK_MSE | 11 | -0,30 | 0,49 | 1/5 | 0,6377 |
| HET5\|DESWPHI_PRIOR | HET5\|DESWPHI | 11 | 16,11 | -7,90 | 10/0 | 0,0059 |

**Recurso global OOB em pelo menos uma árvore por consulta**

| Pool | Consultas com recurso | Consultas | Fração % |
| --- | --- | --- | --- |
| BAG50 | 30536 | 35257 | 86,61 |
| RF50 | 30536 | 35257 | 86,61 |

## Verificação e duração

Os dois pilotos coincidiram byte a byte em 16 arquivos.
As auditorias reconstruíram 15450 medidas de pipeline por fold no desenvolvimento e 2700 na coorte retida.

| Etapa | Segundos |
| --- | --- |
| pilot_a | 95,4 |
| pilot_b | 56,9 |
| pilot_estimate_development_base | 830,5 |
| development_base | 2684,6 |
| development_meta | 660,5 |
| holdout_base | 432,9 |
| holdout_meta | 21,5 |

Os hashes das tabelas de origem vêm dos registros por fold. As duas colunas HET5 recalculadas foram verificadas em tolerância absoluta de 1e-10. Os meta-atributos arquivados são os do E4. Os dois marcadores OOF legados dos pools homogêneos foram reaproveitados diretamente. Os demais foram também recalculados e conferidos.

## Reprodução

Da raiz do projeto, use o ambiente congelado e uma pasta de saída nova.

    python -m unittest discover -s tests
    python e6_heterogeneous.py register --protocol validation/e6_protocol_before_run.json
    python e6_heterogeneous.py pilot --protocol validation/e6_protocol_before_run.json --output results/e6_repro --jobs 7
    python e6_heterogeneous.py development --protocol validation/e6_protocol_before_run.json --output results/e6_repro --jobs 7
    python e6_meta.py development --protocol validation/e6_protocol_before_run.json --output results/e6_repro --jobs 7
    python e6_heterogeneous.py holdout --protocol validation/e6_protocol_before_run.json --output results/e6_repro --jobs 7
    python e6_meta.py holdout --protocol validation/e6_protocol_before_run.json --output results/e6_repro --jobs 7
    python e6_meta.py report --protocol validation/e6_protocol_before_run.json --output results/e6_repro
