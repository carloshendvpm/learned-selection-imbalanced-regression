# E5 · Recomendação com margem calibrada por família

Reanálise exploratória de 103 bases e 44 famílias de desenvolvimento do E4, com 515 folds. A coorte de 18 bases do E4 ficou fora desta rodada. O E5 lê os meta-atributos e as perdas já auditadas do E4.

## Regra e validação

O padrão é HET5|STRETCH. Um Ridge multissaída estima, para cada candidato, a diferença de log SERA contra o padrão. O treinamento resume os folds de cada base e atribui peso total igual a cada família. O modelo pontua cada fold retido com os meta-atributos do respectivo treino. A diferença em log é convertida em um escore percentual.

Em cada divisão externa, cinco partições internas excluem famílias inteiras para produzir escores fora do ajuste. A margem é escolhida entre os valores registrados usando o ganho médio realizado, com peso igual por família. A opção de manter o padrão sempre faz parte da grade. Quando duas opções empatam, prevalece a maior margem. A regra troca apenas quando o escore do melhor candidato supera estritamente essa margem.

## Resultados fora da família de treino

O ganho por base compara a soma de SERA nos folds com a soma do padrão. A medida primária é a média dos ganhos por família, cada qual com peso igual. O IC95% reamostra essas médias. A mediana das bases aparece à parte.

| Regra | Média por família | IC95% | Mediana por base | V/E/D | Bases com piora ≥ 5% | Bases com troca | Δ MAE mediano |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DEFAULT | 0,00% | [0,00%; 0,00%] | 0,00% | 0/103/0 | 0 | 0 | 0,00% |
| PAIR_NO_MARGIN | 9,93% | [0,45%; 21,03%] | -1,16% | 23/23/57 | 37 | 80 | -2,27% |
| PAIR_GUARDED | 8,77% | [0,30%; 18,50%] | 0,00% | 18/44/41 | 29 | 59 | 0,00% |
| E4_META_PERF | 9,04% | [0,42%; 18,84%] | 0,00% | 29/31/43 | 26 | 72 | 0,00% |

PAIR_NO_MARGIN usa o mesmo Ridge e troca com escore acima de zero. E4_META_PERF é a escolha original do E4 e serve de referência de contexto. A comparação entre as duas regras PAIR isola a margem.

A margem mudou o ganho médio por família em -1,16 p.p. frente à regra sem margem (IC95% de -6,67 a 2,60 p.p.).

A calibração escolheu preservar sempre o padrão em 0 das 44 famílias externas. Os CSVs guardam os escores, as escolhas por fold, todo o caminho da calibração e os ganhos por base e por família.

O E5 foi motivado por resultados dessas mesmas bases. A validação por família protege o ajuste da regra. Uma avaliação em novas famílias é necessária para testar generalização da hipótese exploratória.

## Reprodução

A partir da raiz do projeto, use o ambiente Python registrado no protocolo e uma pasta nova para a saída.

    python e5_guarded.py register --protocol validation/e5_guarded_r2_protocol.json
    python e5_guarded.py run --protocol validation/e5_guarded_r2_protocol.json --output results/e5_guarded_repro
    python -m unittest discover -s tests -p 'test_e5_guarded.py'

## Margens, perdas extremas e auditoria

| Margem prevista | Famílias externas |
| ---: | ---: |
| 7,5% | 1 |
| 10% | 2 |
| 15% | 5 |
| 20% | 7 |
| 30% | 27 |
| 50% | 2 |

A mediana das médias por família foi de 0,00%. A pior base foi QSAR-TID-12536. A regra mudou os cinco folds e a SERA subiu 157,29% frente ao padrão. A calibração otimizou o ganho médio por família. Uma contagem menor de pioras de 5% ainda pode coexistir com uma perda extrema.

A primeira execução parou antes de salvar resultados devido ao nome do índice na exportação. O protocolo r2 foi registrado após a correção, com os mesmos critérios analíticos. Os 77 testes passaram. A auditoria conferiu 2.060 perdas contra o cache do E4, a condição estrita de troca e as divisões por família. Uma repetição reproduziu seis artefatos gerados pelo programa byte a byte, antes deste apêndice de verificação.

[Verificação e hashes](verification.json) · [Escores por fold](decisions_by_fold.csv) · [Margens da calibração](calibration_by_family.csv) · [Registro das divisões](training_ledger.json)
