# Seleção aprendida na regressão desbalanceada

Experimentos de seleção de regressores por consulta e recomendação de pipelines por base. As métricas principais são SERA e MAE.

## Colab

1. No [espelho anônimo](https://anonymous.4open.science/r/learned-selection-imbalanced-regression-E2A6/), abra [00_COMECE_AQUI.ipynb](00_COMECE_AQUI.ipynb) e clique em **Download file**.
2. No Colab, selecione **Arquivo → Fazer upload de notebook** e abra o arquivo baixado.
3. Selecione **Ambiente de execução → Executar tudo**. A primeira célula baixa e extrai a cópia completa do repositório na sessão e confere os arquivos.

Se a pasta completa já estiver disponível no Colab, informe seu caminho em `PASTA_PROJETO` na primeira célula. A pasta deve conter `SHA256_MASTER`, `src/`, `data/` e `historico/`. Para baixar a pasta completa e trabalhar localmente, use o botão **ZIP** na árvore de arquivos do espelho e extraia o download antes de abrir o notebook.

O notebook cobre V1–V6 e E1–E9, incluindo E2b e as revisões experimentais. As células recompõem resultados a partir dos arquivos incluídos.

## Reprodução local

A conferência usa Python 3.11 ou superior e a biblioteca padrão.

```bash
python3 reproduzir_entrega.py verificar
```

O comando verifica a integridade dos arquivos, as escolhas de E4, os contrastes de E6/E7 e as agregações das 605 dobras de E8/E9. Para regenerar tabelas e figuras e rodar os testes sintéticos de E2b e E4, use Python 3.11.18 e as dependências fixadas.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduzir_entrega.py reproduzir --saida reproducao
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v
```

Os diagnósticos de ranking do E4 podem ser recalculados dos CSVs incluídos.

```bash
PYTHONPATH=src python src/compute_e4_diagnostics.py \
  --results historico/results/e4_2026-11-26_r2 \
  --protocol protocolos/e4_r2_protocol_before_run.json \
  --output-dir diagnosticos_e4
```

## Arquivos

| Pasta | Conteúdo |
| --- | --- |
| [src/](src/) | Implementações dos experimentos e rotinas de análise |
| [protocolos/](protocolos/) | Configurações registradas, inventário de bases e mapa de famílias |
| [data/](data/) | Perdas agregadas por dobra ou base e diagnósticos |
| [historico/](historico/) | Notebooks, resultados e registros das versões anteriores |
| [paper/](paper/) | Tabelas e macros LaTeX que a rotina de reprodução confere |

## Auditoria com o acervo original

As observações, previsões por consulta e caches necessários ao retreinamento ficam no acervo do projeto. O manifesto [data/predictions_manifest.csv](data/predictions_manifest.csv) registra caminhos e hashes dos arquivos. Com acesso ao acervo, use sua pasta raiz, que contém `results/`, `validation/`, `diagnostics/e1/` e `data/meta_ir/`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduzir_entrega.py auditar \
  --acervo /caminho/do/acervo --saida auditoria
```

As matrizes OOF internas históricas de E6/E7 ficaram indisponíveis. O pacote permite verificar os resultados agregados dessas rodadas. As 18 bases revisitadas foram examinadas anteriormente e compartilham três famílias com a coorte de desenvolvimento.

## Fontes das bases

As rodadas iniciais usam [imbalancedRegression](https://github.com/JusciAvelino/imbalancedRegression), de Juscimara Avelino, na revisão registrada no notebook. A coorte ampliada usa o catálogo [Meta-IR](https://github.com/JusciAvelino/Meta-IR), de Avelino, Cavalcanti e Cruz. O [protocolo de E4](protocolos/e4_r2_protocol_before_run.json) registra a revisão e o desenho de avaliação.
