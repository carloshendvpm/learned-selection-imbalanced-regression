# E9 · Regional adaptation with a SERA margin

Exploratory round on November 28, 2026. Fixed stacking was the default. The policy switched to E8 regional stacking for a region and fold only when the predicted SERA gain, estimated on training data, exceeded the margin for instability across inner blocks.

## SERA and MAE results

Each row summarizes paired dataset-level contrasts for a method and reference. Positive SERA gain means lower loss. Positive MAE change means higher error. The 95% CIs use a different estimand from the dataset median: the median of the family means.

| Cohort | Method / reference | Median SERA gain | Family-level 95% CI for SERA (pp) | Median MAE change | Family-level 95% CI for MAE (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Development · 103 datasets, 44 families | Margin-gated / fixed | 0.00% | [0; +0.0006] | 0.00% | [−0.0002; 0] |
| Development | Margin-gated / regional | +0.27% | [−0.23; +0.46] | −0.36% | [−0.66; +0.56] |
| Development | Regional / fixed (E8) | −0.25% | [−0.94; +0.34] | +0.45% | [−0.98; +0.76] |
| Revisited · 18 datasets, 11 families | Margin-gated / fixed | 0.00% | [−0.11; +0.11] | 0.00% | [−0.16; +0.16] |
| Revisited | Margin-gated / regional | −0.22% | [−0.59; +0.27] | −0.29% | [−2.09; −0.17] |
| Revisited | Regional / fixed (E8) | +0.20% | [−0.12; +0.66] | +0.23% | [+0.20; +2.20] |

| Cohort | SERA vs fixed · wins / ties / losses | MAE vs fixed · wins / ties / losses | Dominance · margin-gated / fixed |
| --- | ---: | ---: | ---: |
| Development | 34 / 36 / 33 | 38 / 36 / 29 | 26 / 21 |
| Revisited | 5 / 6 / 7 | 4 / 6 / 8 | 2 / 5 |

A method dominates if it improves at least one metric without worsening the other. All relative contrasts were defined.

**Conclusion.** In development, the margin-gated policy tied fixed stacking at the median on both metrics. Compared with ungated regional adaptation, both medians favored the margin-gated policy, and the family-level intervals included zero. On revisited datasets, the margin-gated policy had lower MAE and worse median SERA than regional stacking. Both median differences versus fixed stacking were zero. The results support fixed stacking as a reference and show that the margin limited the median cost of E8 adaptation under the evaluated rule, margin, and cohorts.

## Switching activity

| Cohort | Queries | Switch allowed | Prediction changed | Folds with a switch allowed | Datasets with a switch allowed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 94,051 | 17,326 (18.42%) | 16,191 (17.22%) | 129 / 515 | 74 / 103 |
| Revisited | 36,535 | 5,864 (16.05%) | 5,812 (15.91%) | 24 / 90 | 12 / 18 |

Prediction changes use a relative tolerance of 10⁻¹⁰ and an absolute tolerance of 10⁻¹². Eight of the 1,210 fold–region combinations had no estimable margin and kept the fixed default.

## Audit

All 605 folds reconstructed the E8 OOF bank with matching hashes. The audit compared predictions and metrics for the two candidates against E8, recomputed the threshold decisions, and recalculated SERA and MAE from E9 outer predictions. All four targeted tests passed. The run took about 5 min 18 s with seven workers.

## Design

1. **Frozen candidates.** In every outer fold, the fixed and regional stacks are the same as in E8. Both use the five HET5 members, the same OOF bank, and the same penalized relevance-weighted squared-error objective. E9 reconstructs this bank and verifies its hash. For each outer test query, the policy selects one of the two archived E8 predictions.
2. **Training-only calibration.** Reuse the three grouped blocks of the OOF bank. To validate on A, fit the stacks on B and C. OOF predictions for B come from models fitted only on C, and vice versa. Component predictions for A come from the shared bank and are fitted on B+C. The targets in A enter only the validation losses. Repeat for B and C. The PCA and median cutoff remain fixed using the predictors from all outer training rows, including the unlabeled predictors of the inner validation blocks.
3. **Margin by region and fold.** Compute predicted gain as `100 × (1 − total regional SERA / total fixed SERA)` across the three validation blocks within the same region. The margin is the sample standard deviation of the three regional percentage gains, in percentage points. Switch only when predicted gain strictly exceeds the margin. Keep the fixed prediction if fixed SERA is zero in any block for the region or if calibration lacks support. The margin penalizes instability across blocks and serves as a decision rule.
4. **Evaluation.** The primary contrast is the margin-gated policy versus fixed stacking. The secondary contrast is the margin-gated policy versus ungated regional stacking. Sum SERA and absolute errors over each dataset's five folds. MAE divides the absolute-error sum by the number of outer observations. Report the median of dataset-level contrasts and the 95% bootstrap CI for the median of the family means, using 10,000 resamples. The 18 revisited datasets were previously used and share three families with development.

## Reproduction

Use the E8 environment with Python 3.11.18, NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1, and scikit-learn 1.9.1. The original project must contain the data, protocols, and archived E8 predictions.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python e9_guarded_stacking.py run \
  --protocol validation/e9_guarded_stacking_protocol.json \
  --output results/e9_reproducao --jobs 7
python -m unittest discover -s tests -p 'test_e9_guarded_stacking.py' -v
```

| File | Contents |
| --- | --- |
| [protocolo.json](protocolo.json) | Design, rule of decision, main comparison and hashes |
| [resumo.csv](resumo.csv) | Medians, ranges and counts for all three comparisons |
| [contrastes_por_base.csv](contrastes_por_base.csv) | SERA, MAE, and paired effects by dataset |
| [metricas_por_base.csv](metricas_por_base.csv) | Aggregated metrics by dataset, cohort and method |
| [metricas_por_dobra.csv](metricas_por_dobra.csv) | External metrics by fold and method |
| [limiares_por_regiao.csv](limiares_por_regiao.csv) | Expected gain, margin and decision by dataset, fold and region |
| [atividade.csv](atividade.csv) | Counts of allowed switches and changed predictions |
| [execucao.json](execucao.json) | Number of folds, workers and time |
| `development/base/` and `holdout/base/` | Outer predictions and provenance and calibration receipts |

[E9 code](../../../src/e9_guarded_stacking.py) · [E9 tests in the original archive](../../tests/test_e9_guarded_stacking.py) · [Registered protocol](../../../protocolos/e9_guarded_stacking_protocol.json) · [E8 report](../e8_2026-11-28/RELATORIO_E8.md)
