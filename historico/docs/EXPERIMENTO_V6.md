# Correção seletiva com tolerância de MAE

A pergunta do projeto é se uma correção por consulta reduz a SERA de um
ensemble estático dentro de uma tolerância predefinida de aumento do MAE
geral. O experimento usa as 30 bases, os cinco folds agrupados e a semente 101
da V5. As duas variantes reutilizam os quatro regressores congelados e treinam
apenas o meta-modelo dentro de cada base.

## Protocolo

Para cada consulta, o ensemble estático produz a âncora. A previsão candidata
corrigida percorre metade da distância entre a âncora e a previsão WERCS.
O meta-modelo estima dois efeitos pareados da correção.

- O benefício é a redução esperada na contribuição para a SERA escalada.
- O custo é o aumento esperado de erro absoluto, dividido pela escala do
  treino. Um custo negativo indica redução de erro absoluto.

A V6.0 aprende os efeitos diretamente com Ridge multissaída. A V6.1 preserva
a mesma arquitetura e fatora os alvos pela magnitude e direção da correção.
Com o resíduo normalizado `r = (y − âncora) / escala` e o deslocamento
`d = (corrigida − âncora) / escala`, o benefício é
`d × φ(y) × (2r − d)`. O custo é `|d| × taxa`, com taxa entre −1 e 1.
Assim, ambos os efeitos previstos são zero quando a correção é zero e o
custo previsto respeita o limite da desigualdade triangular.

Os alvos e os sinais de meta-treino usam predições fora da amostra, pesos
e relevância estimados sem o fold da consulta, e históricos com dupla
exclusão. A validação interna escolhe o peso λ do custo na regra
`benefício previsto − λ × custo previsto > 0`. A regra selecionada
maximiza a redução de SERA nessa validação dentro de uma tolerância
exploratória de **+1% de MAE geral frente à âncora estática**. A validação
pode escolher manter a âncora para todas as consultas. A tolerância é
medida novamente no teste externo.

O contraste primário compara a regra seletiva com a **melhor correção
fixa** escolhida em uma grade de intensidades, incluindo zero, na mesma
validação e sob a mesma tolerância. As ablações incluem a correção fixa
com a mesma intensidade de 0,5 e a regra seletiva que usa somente SERA
(λ = 0). A V5 e o Random Forest original dão contexto. O oráculo usa o
alvo de teste para escolher entre a âncora e a correção de 0,5 e mede
apenas o espaço retrospectivo dessa escolha.

## Resultados exploratórios

As duas execuções completaram **150 folds e 1.200 avaliações cada**.
Os folds são resumidos dentro de cada base. Uma vitória exige SERA
menor que a da melhor correção fixa. O critério prático exploratório
exige redução relativa de SERA de pelo menos 2% e MAE dentro da
tolerância de +1% frente à âncora.

| Variante seletiva | Vitórias / empates / derrotas | Ganho mediano de SERA | Bases dentro do limite de MAE | Vitórias com ganho ≥ 2% e MAE dentro do limite |
| --- | ---: | ---: | ---: | ---: |
| V6.0 · efeitos diretos | 15 / 2 / 13 | 0,034% | 27/30 | 2/30 |
| V6.1 · efeitos fatorados | 19 / 2 / 9 | 0,199% | 28/30 | 8/30 |

A V6.1 melhorou a SERA em 22 bases frente à âncora estática, com
ganho mediano de 0,336%. Frente à V6.0, obteve 22 vitórias, dois empates
e seis derrotas, com ganho mediano de 0,461%. Os controles fixos, a
âncora e as referências V5 e RF foram idênticos nas duas execuções.

Na V6.1, a seletiva só por SERA respeitou a tolerância de MAE em 19
bases e a seletiva com custo respeitou em 28. As violações externas
diminuíram de 46 para 17 dos 150 folds. A melhor correção fixa violou
o limite em 29 folds e o respeitou em 24 bases. No resultado por base,
as duas violações da regra seletiva com custo foram em `pdgfr`
(+2,11%) e `triazines` (+1,86%).

O intervalo exploratório de 95% do ganho mediano por família, calculado
por bootstrap sobre as 27 famílias mínimas, foi de **−0,001% a +1,217%**
na comparação primária da V6.1. O ganho mediano global ficou abaixo
do limiar prático de 2%. O oráculo com a mesma intensidade obteve
3,93% de redução mediana de SERA sobre a âncora.

Para a disciplina, o resultado sustenta uma análise do compromisso entre
ganho de SERA e piora de MAE. A fatoração melhora descritivamente os
resultados da versão direta, com ganhos concentrados em parte das bases.
A V6.1 decorreu do diagnóstico da V6.0 e foi avaliada nas mesmas bases e
com uma semente. Uma alegação de superioridade para o IJCNN depende de
replicação com protocolo congelado e bases independentes.

## Reproduzir

Use o Python do projeto com NumPy, pandas, SciPy, scikit-learn e resreg.
Os protocolos nas pastas de resultados registram as versões efetivas, o
hash da implementação usada e o hash do protocolo de origem.
Use o arquivo completo da V5, que contém `traces.npz` em cada fold.

```bash
python -m unittest discover -s tests -p 'test_v6.py' -v

python meta_des_v6.py \
  --source results/colab_v5_2026-11-22/full \
  --output results/v6_0_repro \
  --effect-model direct

python meta_des_v6.py \
  --source results/colab_v5_2026-11-22/full \
  --output results/v6_1_repro \
  --effect-model factorized
```

Cada pasta de execução salva protocolo, resumo, métricas por fold e
por base, comparações agregadas e diferenças pareadas por base.
As saídas originais estão em [V6.0](../results/v6_0_cache/comparisons.csv)
e [V6.1](../results/v6_1_cache/comparisons.csv).
