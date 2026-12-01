# Roteiro da defesa de Meta-Learn

**1º de dezembro de 2026 · 15 min de apresentação e 5 min de perguntas.** A meta de ensaio é terminar a fala em **14:30**, com 30 s de margem até **15:00**. As pausas indicadas servem para apontar as figuras e deixar tempo para a leitura. As perguntas ocupam o intervalo de **15:00 a 20:00**. O bloco de meta-aprendizado E4 ocupa três minutos nos slides 9 e 10.

## 1. Seleção dinâmica na regressão desbalanceada

**0:00–0:40 · 0:40**

Em regressão desbalanceada, alguns valores raros do alvo têm importância especial. Pense na vazão de um rio. Uma média de erros pode esconder o desempenho nos poucos dias de cheia.

Avalio se combinar regressores de acordo com cada consulta ajuda nesses casos. Vou mostrar como a conclusão depende do comparador e como usamos meta-aprendizado para recomendar pipelines por base.

[RASTREABILIDADE.md](../../ijcnn_2027_final/RASTREABILIDADE.md)

## 2. Stacking e competência local no HET5

**0:40–1:50 · 1:10**

O HET5 reúne cinco regressores. Para ajustar o stacking usamos previsões fora da dobra, ou OOF. Cada previsão vem de um modelo ajustado sem a observação prevista. O stacking usa esse banco para ajustar pesos não negativos que somam um. Ele minimiza erro quadrático ponderado pela relevância, indicada por φ. Os pesos são fixos para todas as consultas da dobra.

Na regra local, buscamos sete vizinhos da consulta. Os regressores com menor erro absoluto entre os vizinhos recebem mais peso. A regra usa 1 + 4φ para dar mais influência aos erros relevantes. A variante com prior modula os pesos do stacking. A comparação entre os pipelines envolve critérios de ajuste diferentes.

[E6 no código](../../../e6_heterogeneous.py) · [Relatório E6](../../e6_2026-11-26/E6_RELATORIO.md)

## 3. Mesmas dobras e comparações pareadas

**1:50–2:55 · 1:05**

Temos 103 bases de desenvolvimento em 44 famílias e 18 revisitadas em 11 famílias. As revisitadas já haviam sido examinadas e compartilham três famílias com o desenvolvimento.

Comparamos os métodos nas mesmas cinco dobras externas. Somamos as perdas por base e formamos os contrastes pareados. Os intervalos reamostram famílias para lidar com tarefas relacionadas.

[Aponte as métricas.] A SERA pesa o erro quadrático pela relevância definida no treino. O MAE é o erro absoluto médio no conjunto inteiro. Ganho positivo em SERA significa perda menor. Variação positiva em MAE significa erro global maior.

[Coortes](../../ijcnn_2027_final/data/cohort_inventory.csv) · [Predições](../../ijcnn_2027_final/data/predictions_manifest.csv)

## 4. A conclusão muda com o comparador

**2:55–4:05 · 1:10**

[Leia as três linhas.] Frente à média simples, a competência local ganha 1,43% em SERA. Frente ao stacking, a mesma regra tem SERA 6,31% maior e MAE 2,09% menor. A média dá pesos iguais. O stacking ajusta os pesos para SERA.

Na terceira linha, a competência local modula os pesos do stacking a cada consulta. O ganho mediano de 0,06% indica pouca vantagem sobre os pesos fixos.

Os destaques à direita são medianas dos efeitos por base. Os pontos e intervalos do gráfico resumem as médias dentro de cada família. Por isso, a posição de um ponto pode diferir do número ao lado.

[Dados da figura](../../ijcnn_2027_final/data/figure_comparator.csv) · [Contrastes pareados](../../ijcnn_2027_final/data/central_contrasts.csv)

## 5. Raridade e benefício da correção

**4:05–5:00 · 0:55**

A AUC mediana de 0,916 mede detecção de raridade com o escore da âncora. A de 0,511 mede o quanto o escore WERCS separou os casos em que a correção testada ajudava. São duas tarefas e dois escores.

No E2, a regra foi ajustada em validação com orçamento de 3% de aumento em MAE. No teste, o alvo observado serviu para escolher o controle retrospectivo. Em 19 bases havia uma mistura fixa com MAE no máximo igual ao da regra. O ganho em SERA foi −1,00% nesse pareamento. Relaxando a condição em 11 bases, o ganho nas 30 foi −0,08%.

[Resultados de E1 e E2](../../ijcnn_2027_final/data/early_results.json) · [Contrastes de E2](../../ijcnn_2027_final/data/early_contrasts.csv)

## 6. Quanto custa reduzir a SERA?

**5:00–5:45 · 0:45**

Todos os pontos usam a floresta sem pesos como referência. Subir significa reduzir a SERA. Mover-se para a direita significa aumentar o MAE.

A floresta ponderada por relevância reduz SERA em 17,87% e aumenta MAE em 45,51%. O stacking HET5, contra a mesma referência, reduz SERA em 5,57%, com aumento de 0,77% em MAE. A linha vertical marca 3% de aumento em MAE. Os colchetes indicam dominância base a base.

[Dados da figura](../../ijcnn_2027_final/data/figure_tradeoff.csv)

## 7. Especialistas e oráculos na mesma escala

**5:45–7:00 · 1:15**

O EXPP treina até três florestas especialistas em regiões do alvo. O roteador estima a partir de X a massa de relevância para cada região e combina as previsões dos especialistas.

[Separe os painéis.] O painel A mostra o roteamento aprendido. No painel B subtraímos a SERA do oráculo EXPP da SERA do oráculo HET5 e dividimos pela SERA da mesma floresta sem pesos. Os diamantes marcam medianas de 30,68 pontos percentuais em desenvolvimento e 4,20 nas revisitadas. O oráculo convexo de EXPP tem SERA menor em 83 de 103 bases.

Essa comparação é retrospectiva: os oráculos utilizam o alvo verdadeiro. Ela mostra uma oportunidade de combinação, mas não garante que os pesos possam ser escolhidos a partir de X antes de observar y.

[Dados do painel A](../../ijcnn_2027_final/data/figure_experts_learned.csv) · [Dados do painel B](../../ijcnn_2027_final/data/figure_experts_oracles.csv) · [Resumo dos oráculos](../../ijcnn_2027_final/data/oracle_common_summary.csv) · [Código de E7](../../../e7_relevance_experts.py)

## 8. O roteamento por massa e seus controles

**7:00–7:55 · 0:55**

Com os mesmos especialistas, o roteador por massa RF reduz SERA em 12,19% e MAE em 7,40% frente ao próprio stacking. A versão kNN também reduz as duas perdas.

Frente à floresta global ponderada por relevância, a massa RF ganha 1,07% em SERA e aumenta o MAE em 3,43%. O intervalo familiar vai de −1,69 a +4,93 pontos percentuais e inclui zero. Esse roteador também acrescenta florestas ao sistema, o que limita a atribuição do ganho ao roteamento isoladamente.

Esse é um problema de decisão por consulta. No E4, a unidade da decisão passa a ser a base e a dobra.

[Dados de E7](../../ijcnn_2027_final/data/figure_experts_learned.csv) · [Contrastes pareados](../../ijcnn_2027_final/data/central_contrasts.csv)

## 9. Como o E4 recomenda um pipeline

**7:55–9:25 · 1:30**

A pergunta do E4 é qual pipeline recomendar para uma nova base de regressão desbalanceada. Temos 18 candidatos, incluindo combinações estáticas e alternativas com seleção dinâmica. Na hora da recomendação, a entrada são características da base disponível para treino.

Dos 29 meta-atributos, parte descreve a base, como o tamanho e a fração de casos raros. Outros medem a complexidade da regressão e o desempenho de candidatos a partir de previsões fora da amostra. Para cada pipeline, ajustamos uma floresta que prevê quanto sua perda SERA fica acima da melhor daquele portfólio, em escala logarítmica. Escolhemos o pipeline com menor perda adicional prevista.

[Aponte a validação.] Para cada família avaliada, tiramos do meta-treino todas as bases que pertencem a ela. Em cada dobra da base avaliada, calculamos os meta-atributos com o treino daquela dobra. A escolha vale para todas as consultas da dobra. A MAJORITY usa a mesma divisão por família e recomenda o vencedor mais frequente nas bases de meta-treino.

[Meta-modelo](../../../e4_meta.py) · [Protocolo do E4](../../../validation/e4_r2_protocol_before_run.json) · [Resposta de apoio](RESPOSTA_META_MODELO_E4.md)

## 10. Uma decisão do E4 em wine_quality

**9:25–10:55 · 1:30**

Aqui está uma decisão real. Na dobra zero de wine_quality, a família wine_quality ficou fora do meta-treino. Com os meta-atributos do treino dessa dobra, o recomendador escolheu BAG50 com esticamento. Nessa mesma divisão, a MAJORITY recomendou HET5 com esticamento. Em ambas, o esticamento ajusta a escala das previsões a partir da mediana do alvo de treino.

[Mostre primeiro o exemplo e depois os números agregados.] Nas 103 bases, as escolhas divergiram em 266 de 515 decisões. A medida que importa é o erro realizado. Agregando as perdas por base, a mediana do ganho em SERA contra a MAJORITY foi zero.

Uma segunda referência, BEST_AVG, escolhe o menor arrependimento relativo médio no meta-treino. Frente a ela, a mediana foi de 6,16% de ganho em SERA, com intervalo familiar incluindo zero. A comparação com a MAJORITY mostra que mudar de pipeline com frequência trouxe pouco ganho típico frente ao vencedor mais frequente.

[Decisões por dobra](../../e4_2026-11-26_r2/recommendations_by_fold.csv) · [Registro do meta-treino](../../e4_2026-11-26_r2/training_ledger.json) · [Relatório E4](../../e4_2026-11-26_r2/E4_RELATORIO.md)

## 11. Adaptação regional com o mesmo objetivo

**10:55–14:05 · 3:10**

Volto à decisão por consulta. Nos contrastes iniciais, a competência local e o stacking usavam critérios diferentes para ajustar pesos. No E8 e no E9, seguramos o mesmo HET5, as mesmas previsões fora da dobra e a mesma função de ajuste. Os pesos são convexos e minimizam o erro quadrático ponderado pela relevância, com a mesma penalização. Os dois braços também usam as mesmas cinco previsões externas dos componentes. Conferimos a paridade do stack fixo com o arquivo de E6 nas 605 dobras.

[Aponte o stack fixo como referência das duas primeiras linhas.] No E8, dividimos o conjunto de treino em duas regiões pela mediana do primeiro componente principal dos atributos. A cada consulta, o stack regional usa o vetor da sua região. Em desenvolvimento, a mediana do ganho em SERA foi −0,25% e a variação em MAE foi +0,45%. Os dois sinais mostram piora.

No E9, o fixo é o padrão. Só trocamos se o ganho previsto para a região superar uma margem calculada no treino. Usamos três blocos internos. A dispersão dos ganhos entre esses blocos define a margem. A avaliação externa ficou separada dessa decisão.

[Aponte as duas últimas linhas.] Frente ao regional, a política com margem ganha 0,27% em SERA e reduz MAE em 0,36% na mediana. Frente ao fixo, as duas medianas são zero, embora 17,22% das predições tenham mudado. Os intervalos familiares de SERA incluem zero nesses contrastes. Nas 18 revisitadas, a política com margem também empatou com o fixo na mediana das duas métricas. Elas já haviam sido examinadas e compartilham famílias com desenvolvimento.

O resultado depende da referência. Com os especialistas, o roteamento melhorou o próprio stacking, com vantagem incerta frente à floresta global ponderada. No HET5, com a comparação controlada, o stack fixo seguiu como a referência mais simples para as regras que testamos.

[Relatório E8](../../e8_2026-11-28/RELATORIO_E8.md) · [Relatório E9](../../e9_2026-11-28/RELATORIO_E9.md) · [Contrastes E9](../../e9_2026-11-28/resumo.csv)

## 12. Referências para discussão

**14:05–14:30 · 0:25**

Deixo aqui as referências que situam o trabalho. Moura, Cavalcanti e Oliveira tratam da seleção dinâmica de regressores. Avelino, Cavalcanti e Cruz fundamentam o problema de regressão desbalanceada e a recomendação de pipelines no Meta-IR. Obrigado.

[Fontes da revisão](../../../research/IJCNN_FONTES_REVISAO.md)

## Perguntas · 15:00–20:00

A banca define a ordem. Responda primeiro em 20 a 30 segundos. Volte ao slide ou ao código para mostrar a evidência se pedirem detalhes.

| Pergunta | Resposta curta e apoio |
| --- | --- |
| O que o E4 aprende e onde se evita vazamento? | Uma floresta por pipeline prevê o arrependimento em SERA. A família avaliada fica fora do meta-treino. Os meta-atributos vêm do treino da dobra. Use os slides 9–10. |
| O exemplo wine_quality demonstra melhora? | Ele demonstra como duas políticas escolheram pipelines diferentes na mesma dobra. A comparação de desempenho usa as perdas agregadas por base. A mediana foi zero contra a MAJORITY. |
| O que era igual no E8 e no E9? | HET5, banco OOF, predições externas dos membros e objetivo penalizado. O E8 admite pesos por região. O E9 só troca quando o ganho previsto supera a margem estimada no treino. Use o slide 11. |
| Como interpretar o empate mediano? | As escolhas e algumas predições mudaram. Os ganhos e perdas por base podem coexistir com uma mediana zero. O resultado se aplica à regra e às coortes avaliadas. |
| O que os oráculos demonstram? | Com y observado, o EXPP teve SERA menor em 83 de 103 bases. O painel B usa a mesma RF sem pesos como denominador. Use o slide 7. |

[Demonstração e perguntas adicionais](../defesa/PREPARACAO_ORAL.md)
