# E8 · Fixed and regional stacking with the same objective

Exploratory round on November 28, 2026. The experiment compares two weight fits for the same HET5 pool. The fixed arm uses one vector per fold. The regional arm can choose between two vectors based on the query features. Both use the same inner OOF predictions, the same outer predictions from all five members, and a single loss definition.

## SERA and MAE results

Values are medians of paired dataset-level contrasts. **Positive SERA gain** means lower loss for regional stacking. **Positive MAE change** means higher mean absolute error. Intervals summarize the median of the family means.

| Cohort | Datasets / families | SERA gain | Family-level 95% CI for SERA (pp) | MAE change | Family-level 95% CI for MAE (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 103 / 44 | −0.25% | [−0.94; +0.34] | +0.45% | [−0.98; +0.76] |
| Revisited | 18 / 11 | +0.20% | [−0.12; +0.66] | +0.23% | [+0.20; +2.20] |

| Cohort | Regional SERA · wins / ties / losses | Regional MAE · wins / ties / losses | Dominance · regional / fixed |
| --- | ---: | ---: | ---: |
| Development | 47 / 1 / 55 | 43 / 1 / 59 | 25 / 37 |
| Revisited | 11 / 0 / 7 | 5 / 0 / 13 | 3 / 5 |

A method dominates if it improves at least one metric without worsening the other. All relative contrasts were defined.

**Conclusion.** Both development medians favored fixed stacking. On the revisited datasets, the regional stack's median SERA gain was 0.20%, with a higher MAE. Both family-level SERA intervals include zero. The results support fixed stacking as the reference for the evaluated PCA partition and cohorts.

The regional model achieved a lower OOF objective in 589 of 605 folds, including reductions within numerical precision. The median reduction in the penalized OOF objective was 1.39% in development folds and 0.56% in revisited folds. The regional model has more parameters and can fit the inner data more closely. In development, median outer SERA favored fixed stacking.

## Audit

- The evaluation covered 605 outer folds and 130,586 queries. Receipts record one shared OOF matrix hash per fold and the hashes of outer predictions from E6 and E7.
- The fixed stack reproduced the archived E6 predictions with zero maximum absolute error. All regional splits produced two regions. The optimizer safeguard used the fixed vector in 80 of 1,210 regions.
- The audit recomputed SERA and MAE from the outer files, reaggregated the 121 dataset-level pairs, and checked keys, hashes, and weight sums. All four targeted tests passed. The run took about 3 min 27 s with seven workers.

## Method

- **Shared pool.** HET5 includes Random Forest, Extra Trees, Histogram Gradient Boosting, kNN, and Ridge. Reconstruct one OOF matrix for each outer fold using three grouped inner folds. Each inner fit imputes and standardizes with its own training examples. Both arms read the same matrix, observations, targets, and relevance values.
- **Fixed stacking.** Fit one nonnegative weight vector `w` summing to one on the entire OOF bank. Apply it to all queries in the fold.
- **Regional stacking.** Fit the first principal component on the imputed and standardized outer training features. The median projection splits training observations into two regions. Use the same axis and cutoff to assign each query. Each region fits a separate convex vector. If a fold has only one training region, use the fixed vector.
- **Identical objective.** For each inner row, predict with the dot product of the five OOF predictions and its weight vector. Both arms minimize the expression below. Fixed stacking uses the same vector for all rows. Regional stacking can use a different vector in each region. The penalty for each vector is weighted by the fraction of rows in its region. The numerical safeguard reuses the fixed vector if it achieves a lower objective than that region's solution.

```text
J = Σ_i φ_i [(p_iᵀ w(x_i) − y_i) / scale]^2
    + 10⁻⁶ (1/n) Σ_i ||w(x_i)||²
```

Relevance φ and the scale follow the E6 protocol and come from outer training. The second term is `10⁻⁶ ||w||²` for fixed stacking. For a region containing fraction f of the rows, its penalty is `10⁻⁶ f ||w_region||²`. The code reuses the E6 optimizer with relevance weights divided by f. This multiplies the entire regional objective by the positive constant 1/f and preserves its minimizer.

- **Outer evaluation.** Both arms combine the same five per-row predictions archived in E7. Hashes link the predictions to E6. Each fold's reconstructed fixed stack weights and predictions are compared with the E6 archive. Outer targets are used to check row identity and calculate metrics.
- **Unit of comparison.** Sum SERA and absolute errors over the five outer folds of each dataset. MAE is the absolute-error sum divided by the number of outer observations. SERA gain is `100 × (1 − regional_SERA / fixed_SERA)` and MAE change is `100 × (regional_MAE / fixed_MAE − 1)`. The main summary is the median of the dataset-level contrasts. The 95% CI uses the median of the family means and 10,000 family bootstrap resamples. This interval describes a different estimand from the dataset median.
- **Cohorts.** The primary analysis uses 103 development datasets in 44 families. The secondary analysis uses 18 revisited datasets in 11 families. QSAR, Friedman, and CPU appear in both sets. The revisited datasets had been examined previously. This is an exploratory round. The regional rule and protocol were fixed before execution.

## Reproduction

Use Python 3.11.18, NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1, and scikit-learn 1.9.1. The script requires the project data, manifest, and original E6/E7 archives.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python e8_same_objective.py run \
  --protocol validation/e8_same_objective_protocol.json \
  --output results/e8_reproducao --jobs 7
python -m unittest discover -s tests -p 'test_e8_same_objective.py' -v
```

| File | Contents |
| --- | --- |
| [protocolo.json](protocolo.json) | Frozen design, cohorts, and hashes |
| [resumo.csv](resumo.csv) | Medians, family intervals, counts and dominance |
| [contrastes_por_base.csv](contrastes_por_base.csv) | SERA, MAE, gains and variations by dataset |
| [metricas_por_base.csv](metricas_por_base.csv) | Aggregated losses of each arm in each dataset |
| [metricas_por_dobra.csv](metricas_por_dobra.csv) | Losses for external fold, dataset and arm |
| [auditoria.json](auditoria.json) | E6 parity and OOF bank checks |
| `development/base/` and `holdout/base/` | Outer predictions and receipts with weights, regions, and hashes per fold |

[Experiment code](../../../src/e8_same_objective.py) · [E8 tests in the original archive](../../tests/test_e8_same_objective.py) · [Registered protocol](../../../protocolos/e8_same_objective_protocol.json)
