# Estudo sintético futuro com Y dado X conhecido

**Protocolo proposto. Nenhum dado sintético foi gerado e nenhuma rodada foi executada.**

## Pergunta e desenho

Separar o ganho retrospectivo, o ganho condicional disponível com X e a fração desse ganho recuperada pela regra aprendida. Cruzar dois níveis de informação regional com dois níveis de ruído. Usar X = (U,R), com U normal padrão e R um indicador equilibrado visível. Para todo cenário, usar Y = √(1−σ²)·U + σ·ε + B·δ·T, com ε normal padrão independente, B Bernoulli(0,10), δ = 3 e T em {−1,+1}. Usar σ ∈ {0,2; 0,8}. No cenário homogêneo, T independe de X. No regional, T é dado por R. A distribuição marginal de Y é a mesma nos quatro cenários e o sinal T só afeta Y quando B = 1. X inclui R em todos os cenários.

Fixar uma curva de relevância populacional a partir dos quantis dessa mesma distribuição marginal, com PCHIP/Tukey e limiar de 0,8. A massa rara e a curva de relevância são comuns aos quatro cenários. A escolha sintética da curva populacional facilita a comparação dos riscos. A versão aplicada usa os parâmetros de cópia do protocolo e técnicas de ajuste restritas a treino. Registrar as proporções de raros empíricas como checagem do gerador.

## Referências e hipóteses

1. Treinar HET5, pesos convexos para SERA, DESWPHI e DESWPHI_PRIOR, e EXPP com média, stacking SERA, Z_KNN, Z_RF e RF_φ com parâmetros congelados nos protocolos arquivados. Aplicar comparações dentro do pool e contra o controle global.
2. Usar como referência estática aprendida o stack SERA de cada pool, ajustado em treino. Calcular também como referência diagnóstica o ótimo populacional sobre pesos convexos constantes para o mesmo pool. Otimizá-lo com a lei conhecida e malha independente de referência. Assim ficam identificadas as perdas do stacking aprendido em relação ao melhor peso constante.
3. Para o oráculo retrospectivo, projetar y sobre o intervalo das predições. Para o ótimo condicional convexo, projetar a média condicional ponderada por relevância sobre o mesmo intervalo. Integrar o risco ponderado condicional no gerador conhecido, com quadratura numérica e checagem de tolerância antes de comparar efeitos. Usar o oráculo condicional contra o melhor stack populacional para medir oportunidade dada X. Usar a mesma referência para medir ganho aprendido e a distância até o ótimo condicional.
4. Controle positivo independente do ajuste. Usar dois especialistas fixos de verificação cujos valores ficam em torno de médias condicionais diferentes nas duas regiões, e uma regra que conhece R. A regra deve aproximar o risco condicional calculado por integração. Se a checagem falhar, pausar antes de comparar os algoritmos. Aplicar os pipelines também no cenário com T independente de X, no qual R não contém o sinal do lado do extremo.

## Orçamento e encerramento

Fixar 12 sementes explícitas antes de executar, 500 e 2.000 observações de treino, e 5.000 de teste por replicação. Usar as mesmas partições internas dos protocolos e uma partição externa independente por réplica. Com quatro cenários e dois tamanhos são 96 ajustes externos por variante. Não acrescentar fatores após observar os resultados. Reportar SERA e MAE pareados, os três ganhos na unidade de cada réplica e as diferenças entre eles. A razão de recuperação é atribuída somente quando a vantagem condicional é positiva e maior que a tolerância de integração.

A interpretação distingue os regimes em que apenas o oráculo retrospectivo tem vantagem, aqueles em que X oferece vantagem com um pool fixo e aqueles em que o roteador a recupera. Encerrar após as 96 réplicas e a auditoria do controle positivo, da prevalência rara e da convergência da quadratura. Uma vantagem observada no sintético não substitui confirmação em famílias reais inéditas.
