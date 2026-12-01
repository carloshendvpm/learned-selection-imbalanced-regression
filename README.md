# Seleção aprendida na regressão desbalanceada

Experimentos de seleção de regressores por consulta e recomendação de pipelines por base. As métricas principais são SERA e MAE.

## Colab

1. Extraia o ZIP no seu computador. No Colab, abra **Arquivo → Fazer upload de notebook** e envie **00_COMECE_AQUI.ipynb**.
2. Selecione **Ambiente de execução → Executar tudo**.
3. Quando a primeira célula pedir o pacote, envie **ENTREGA_META_LEARN_NOTEBOOK.zip**.

O notebook cobre V1–V6 e E1–E9, incluindo E2b e as revisões experimentais. As células recompõem resultados a partir dos arquivos incluídos. Para executar localmente, abra o notebook a partir da pasta extraída do ZIP.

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
