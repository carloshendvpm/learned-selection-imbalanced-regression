# E8 · Stacking fixo e regional com o mesmo objetivo

Rodada exploratória de 28 de novembro de 2026. O experimento compara dois ajustes de pesos para o mesmo HET5. O braço fixo usa um vetor por dobra. O braço regional pode escolher entre dois vetores com base nos atributos da consulta. Ambos usam as mesmas predições internas OOF, as mesmas predições externas dos cinco membros e uma única definição de perda.

## Resultados em SERA e MAE

Os valores são medianas dos contrastes pareados por base. **Ganho em SERA positivo** significa que o stack regional reduziu a perda. **Variação de MAE positiva** significa que seu erro absoluto médio aumentou. Os intervalos descrevem a mediana das médias por família.

| Coorte | Bases / famílias | Ganho em SERA | IC95% familiar de SERA (p.p.) | Variação de MAE | IC95% familiar de MAE (p.p.) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Desenvolvimento | 103 / 44 | −0,25% | [−0,94; +0,34] | +0,45% | [−0,98; +0,76] |
| Revisitadas | 18 / 11 | +0,20% | [−0,12; +0,66] | +0,23% | [+0,20; +2,20] |

| Coorte | SERA do regional · melhor / empate / pior | MAE do regional · melhor / empate / pior | Dominância · regional / fixo |
| --- | ---: | ---: | ---: |
| Desenvolvimento | 47 / 1 / 55 | 43 / 1 / 59 | 25 / 37 |
| Revisitadas | 11 / 0 / 7 | 5 / 0 / 13 | 3 / 5 |

Dominância significa melhorar pelo menos uma métrica sem piorar a outra. Todos os contrastes relativos foram definidos.

**Conclusão.** Em desenvolvimento, as duas medianas favoreceram o stack fixo. Nas revisitadas, o ganho mediano em SERA do stack regional foi de 0,20%, acompanhado de aumento de MAE. Os dois intervalos familiares de SERA incluem zero. Para a regra regional testada, os resultados sustentam manter o stack fixo como referência. Essa conclusão se aplica à partição por PCA e às coortes avaliadas.

O modelo regional obteve objetivo OOF menor em 589 das 605 dobras, contando reduções em precisão numérica. A redução mediana do objetivo penalizado no OOF foi de 1,39% nas dobras de desenvolvimento e de 0,56% nas revisitadas. Esse ajuste interno mais baixo era possível porque o modelo regional tem mais parâmetros. Em desenvolvimento, a mediana externa de SERA favoreceu o stack fixo.

## Auditoria

- Foram avaliadas 605 dobras externas e 130.586 consultas. Os recibos registram um hash da matriz OOF compartilhada por dobra e os hashes das predições externas de E6 e E7.
- O stack fixo reproduziu as predições arquivadas de E6 com erro absoluto máximo zero. Nenhuma divisão em regiões colapsou. A salvaguarda do otimizador usou o vetor fixo em 80 das 1.210 regiões.
- A conferência recalculou SERA e MAE a partir dos arquivos externos, refez a agregação dos 121 pares por base e verificou as chaves, os hashes e a soma dos pesos. Os quatro testes direcionados passaram. A rodada levou cerca de 3 min 27 s com sete trabalhadores.

## Método

- **Pool compartilhado.** O HET5 combina Random Forest, Extra Trees, Histogram Gradient Boosting, kNN e Ridge. Uma única matriz OOF é reconstruída por dobra externa em três dobras internas agrupadas. Cada ajuste interno imputa e padroniza os dados com os seus próprios exemplos de treino. Os dois braços leem essa mesma matriz, com as mesmas observações, alvos e relevâncias.
- **Stack fixo.** Um vetor `w` de pesos não negativos que somam um é estimado sobre o banco OOF inteiro e aplicado a todas as consultas da dobra.
- **Stack regional.** Ajusta-se o primeiro componente principal aos atributos imputados e padronizados do treino externo. A mediana da projeção divide as observações de treino em duas regiões. O mesmo eixo e corte atribuem a região de cada consulta. Cada região tem seu próprio vetor convexo. Uma dobra com uma única região de treino usa o vetor fixo.
- **Objetivo idêntico.** Para cada linha interna, a predição é o produto entre as cinco predições OOF e seu vetor de pesos. Os dois braços minimizam a expressão abaixo. O braço fixo usa o mesmo vetor em todas as linhas. No braço regional, o vetor pode mudar entre regiões. A penalização de cada vetor é ponderada pela fração de linhas que a região ocupa. Isso permite ajustar pesos por região sob a mesma função objetivo. A salvaguarda numérica reutiliza o vetor fixo se ele obtiver objetivo menor que a solução daquela região.

```text
J = Σ_i φ_i [(p_iᵀ w(x_i) − y_i) / escala]^2
    + 10⁻⁶ (1/n) Σ_i ||w(x_i)||²
```

A relevância φ e a escala são as do protocolo E6 e vêm do treino externo. A segunda parcela vale `10⁻⁶ ||w||²` no stack fixo. Em uma região que ocupa a fração f das linhas, sua parcela da penalização é `10⁻⁶ f ||w_região||²`. O código reutiliza o otimizador de E6 aplicando-lhe os pesos de relevância divididos por f. Isso multiplica a função regional inteira pela constante positiva 1/f e preserva seu minimizador.

- **Avaliação externa.** Os dois braços combinam as mesmas cinco previsões por linha arquivadas no E7. Os hashes ligam essas previsões ao E6. Os pesos e as previsões do stack fixo reconstruído são comparados com os arquivos de E6 em cada dobra. Os alvos externos entram na verificação de identidade das linhas e no cálculo das métricas.
- **Unidade de comparação.** Somam-se a SERA e os erros absolutos nas cinco dobras externas de cada base. O MAE divide a soma dos erros absolutos pelo número de observações externas. O ganho em SERA é `100 × (1 − SERA_regional / SERA_fixo)` e a variação em MAE é `100 × (MAE_regional / MAE_fixo − 1)`. O resumo principal é a mediana dos contrastes por base. O IC95% usa a mediana das médias por família, com 10.000 reamostragens de famílias. Esse intervalo se refere a um estimando diferente da mediana por base.
- **Coortes.** A análise principal tem 103 bases de desenvolvimento em 44 famílias. A análise secundária tem 18 bases revisitadas em 11 famílias. QSAR, Friedman e CPU aparecem nos dois conjuntos, e as revisitadas já haviam sido examinadas. A rodada é exploratória. A regra regional e o protocolo foram fixados antes da execução.

## Reprodução

Use Python 3.11.18, NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1 e scikit-learn 1.9.1. O script usa os dados, o manifesto e os acervos de E6/E7 disponíveis no projeto.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python e8_same_objective.py run \
  --protocol validation/e8_same_objective_protocol.json \
  --output results/e8_reproducao --jobs 7
python -m unittest discover -s tests -p 'test_e8_same_objective.py' -v
```

| Arquivo | Conteúdo |
| --- | --- |
| [protocolo.json](protocolo.json) | Desenho, coortes e hashes congelados |
| [resumo.csv](resumo.csv) | Medianas, intervalos familiares, contagens e dominância |
| [contrastes_por_base.csv](contrastes_por_base.csv) | SERA, MAE, ganhos e variações por base |
| [metricas_por_base.csv](metricas_por_base.csv) | Perdas agregadas de cada braço em cada base |
| [metricas_por_dobra.csv](metricas_por_dobra.csv) | Perdas por dobra externa, base e braço |
| [auditoria.json](auditoria.json) | Paridade com E6 e verificações relativas ao banco OOF |
| `development/base/` e `holdout/base/` | Predições externas e recibos com pesos, regiões e hashes por dobra |

[Código do experimento](../../e8_same_objective.py) · [Testes do E8](../../tests/test_e8_same_objective.py) · [Protocolo registrado antes da rodada](../../validation/e8_same_objective_protocol.json)
