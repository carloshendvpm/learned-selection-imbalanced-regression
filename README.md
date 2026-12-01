# Experimentos de regressão desbalanceada · Meta-Learn

**Seleção dinâmica na regressão desbalanceada.** Este código acompanha o artigo «Learning to Select per Query and per Task». Ele reúne o código dos métodos, os protocolos arquivados e as tabelas por tarefa necessárias para reproduzir a apresentação dos resultados.

## Comece pelo notebook

1. Abra o [notebook mestre no Google Colab](https://colab.research.google.com/github/carloshendvpm/learned-selection-imbalanced-regression/blob/main/00_COMECE_AQUI.ipynb) ou [veja o código no GitHub](00_COMECE_AQUI.ipynb).
2. Baixe o [ZIP de reprodução](https://github.com/carloshendvpm/learned-selection-imbalanced-regression/raw/refs/heads/main/ENTREGA_META_LEARN_NOTEBOOK.zip).
3. No Colab, selecione **Ambiente de execução → Executar tudo** e envie o ZIP quando solicitado.

O notebook percorre V1–V6 e E1–E9, incluindo E2b e as revisões. Ele explica os comparadores e confere os resultados arquivados. O ZIP pode ser usado também em uma sessão local.

| Pasta | Conteúdo |
| --- | --- |
| `src/` | Implementações dos experimentos e scripts de análise |
| `protocolos/` | Protocolos, inventário e mapa de famílias |
| `data/` | Resultados agregados e diagnósticos usados na reprodução |
| `historico/` | Registros, resultados e notebooks das rodadas e revisões |

## Demonstração sem dependências

Abra um terminal na pasta extraída. O comando abaixo usa apenas a biblioteca padrão do Python 3.11 ou superior. Ele confere os arquivos pelo SHA-256, verifica os números centrais nas tabelas e mostra a decisão real de E4 em wine_quality e recompõe as medianas de SERA e MAE de E8/E9 pelas perdas por dobra. Também confere os contrastes de E6/E7.

```bash
python3 reproduzir_entrega.py verificar
```

Na exposição, destaque a dobra 0 de wine_quality. A família ficou fora do meta-treino. O META_PERF escolheu BAG50 com esticamento e a MAJORITY escolheu HET5 com esticamento. Em 515 decisões, os dois divergiram 266 vezes, com ganho mediano zero em SERA contra a MAJORITY. A decisão do E4 é por base e dobra. A dos braços adaptativos de E8/E9 é por consulta.

O comando confere as 605 dobras de E8/E9, os limiares regionais de E9 e a taxa de predições alteradas nas tabelas arquivadas. Ganho positivo em SERA significa perda menor. Variação positiva em MAE significa erro maior.

## Reprodução das tabelas e figuras

Use Python 3.11.18 e as versões de `requirements.txt`. Os comandos de reprodução escrevem em diretórios novos.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduzir_entrega.py reproduzir --saida reproducao
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v
```

O comando de reprodução grava `tabela_e8_e9.csv` com os contrastes usados na defesa, para desenvolvimento e revisitadas. Também gera três arquivos LaTeX para as tabelas e as macros, confere seu conteúdo com a versão entregue e gera quatro figuras do manuscrito em PDF e quatro versões em português em PNG. Os testes de execução independente são de E2b e E4 e usam entradas sintéticas.

Os diagnósticos atualizados do E4 estão em `data/e4_diagnostics_extra.json`. Para refazer Spearman, top-1/top-3 e McNemar, indique o acervo local que contém os CSVs por dobra:

```bash
PYTHONPATH=src python src/compute_e4_diagnostics.py \
  --results /caminho/do/acervo/results/e4_2026-11-26_r2 \
  --protocol protocolos/e4_r2_protocol_before_run.json --output-dir diagnosticos_e4
```

## Auditoria das predições arquivadas

Com acesso ao acervo local, indique a raiz que contém `validation/`, `data/meta_ir/`, `diagnostics/e1/` e os diretórios das rodadas abaixo. O comando recalcula métricas e contrastes das predições existentes, sem ajustar modelos, e compara as tabelas e as contagens centrais com a entrega.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduzir_entrega.py auditar \
    --acervo "/caminho/do/projeto-original" --saida auditoria
```

| Insumo | Origem no projeto |
| --- | --- |
| Predições, métricas e decisões por dobra | `results/e4_2026-11-26_r2`, `results/e6_2026-11-26`, `results/e7_2026-11-26` |
| Controles retrospectivos e permutações | `results/e2_e3_2026-11-25`, `results/e2b_2026-11-26` |
| AUCs de E1 | `diagnostics/e1/e1_by_dataset.csv`, `diagnostics/e1/e1_summary.csv` |
| Bases, famílias e partições | `data/meta_ir`, `validation/e4_r2_protocol_before_run.json` e protocolos E6/E7 |

Este pacote inclui as tabelas por tarefa e os manifestos. Os arquivos que contêm observações e predições por linha ficam no acervo original. O manifesto de predições mantém caminhos relativos à raiz do acervo e hashes dos arquivos. Para a auditoria integral, use esses arquivos arquivados. As matrizes OOF internas históricas de E6 e E7 seguem indisponíveis. As 18 tarefas revisitadas já foram examinadas e compartilham três famílias com as 103 tarefas de desenvolvimento.

## E8/E9 com o acervo do projeto

As tabelas por dobra, por base e por coorte, assim como os limiares e a atividade do E9, ficam em `data/e8` e `data/e9`. A verificação a partir do pacote usa as métricas agregadas por dobra. Para repetir os ajustes, use o acervo original de E6, E7 e E8, os dados em `data/meta_ir` e a estrutura de caminhos do projeto. Os arquivos em `src/` e os protocolos são cópias dos originais. A partir da raiz do projeto, execute:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python e8_same_objective.py run --output results/e8_reproducao
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python e9_guarded_stacking.py run --output results/e9_reproducao
python -m unittest discover -s tests -p 'test_e[89]*.py' -v
```

O E9 referencia o diretório histórico `results/e8_2026-11-28`. Os testes do E8/E9 guardados em `src/tests/` incluem verificações que usam o acervo original. Este pacote contém perdas agregadas por dobra e decisões regionais, enquanto as predições individuais ficam no acervo.

## Arquivos e créditos

| Arquivo | Uso |
| --- | --- |
| [Diagnóstico E1](src/build_e1.py) · [Resumo E3](data/e3_spearman.csv) | AUCs e diagnóstico do ganho da regra de E2 por base |
| [META_PERF do E4](src/e4_meta.py) e [portfólio](src/e4_des_recommendation.py) | Meta-atributos, alvo de aprendizado, validação entre famílias e escolha por dobra |
| [Margem por família no E5](src/e5_guarded.py) · [Protocolo](protocolos/e5_guarded_r2_protocol.json) | Recomendação a partir das perdas arquivadas de E4 |
| [Stacking e competência local do E6](src/e6_heterogeneous.py) | Ajuste da combinação e variações por consulta |
| [Especialistas e roteamento do E7](src/e7_relevance_experts.py) | Especialistas por região, massas e regras de roteamento |
| [Stacking regional sob o mesmo objetivo](src/e8_same_objective.py) · [Regra com margem](src/e9_guarded_stacking.py) | E8 e E9. Comparação sob o mesmo HET5, OOF e objetivo |
| [Controle retrospectivo de E2](src/e2_analysis.py) e [extensão](src/e2b_selective.py) | Pareamento e fronteira contínua da mistura fixa |
| [Protocolos](protocolos/) e [tabelas verificadas](data/) | Configurações congeladas, manifestos e resultados usados na demonstração |

A fonte das bases alinhadas é o catálogo Meta-IR de Juscimara N. Avelino e colaboradores, com revisão fixada no protocolo de E4. Consulte a atribuição e as condições da fonte de cada base ao montar um acervo próprio. Os scripts históricos de treino têm dependências adicionais dos registros locais de execução. Os três comandos acima são os pontos de entrada para demonstração, reprodução de resultados e auditoria.
