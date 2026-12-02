# E7 · Target-region specialists and local relevance mass

This post-hoc exploratory round was motivated by the E6 results and a subsequent literature review.

The identity that decomposes the SERA-optimal predictor into regional weighted means follows from the sum of the masks. This experiment evaluates the finite-sample performance of mass estimators against controls including RF_PHI and SERA stacking.

## Prior work

- Orhobor et al. combine regressors by interval using probabilities from a classifier and evaluate R². E7 estimates soft relevance-weighted mass and evaluates SERA. [Imbalanced regression using regressor-classifier ensembles](https://doi.org/10.1007/s10994-022-06199-4)
- Rashiwa and Branco specialize by segment and use regularization to link segments. ROUTE uses a simplified SER-inspired rule as a control for mass estimators. [Segmentation Expert-Mixture Regularization](https://proceedings.mlr.press/v318/rashiwa26a.html)
- Zhou and Lin study regional gains over a static convex combination under distribution shift. E7 evaluates specialists by relevance region using SERA. [When Does Dynamic Ensembling Pay Off?](https://arxiv.org/abs/2608.18330)
- REBAGG_B is an independent implementation inspired by REBAGG. Each of its 50 trees receives floor(n/2) draws with replacement from each training stratum. [REBAGG](https://proceedings.mlr.press/v94/branco18a.html)

## How to read the results

The criteria for each control are P(win) ≥ 0.90, a family-level 95% CI with lower bound > 0, and more instances of dominance than of being dominated. The median MAE ratio versus RF must be ≤ 1.03.

Positive SERA gain means lower loss. Negative ΔMAE means lower MAE. Dominance requires improvement on at least one metric and no deterioration on the other. The Bayesian analysis uses a 0.5% ROPE. The CI resamples families. HE7-2 reports medians of raw dataset-level values. Oracle bounds use the outer targets retrospectively and do not enter decisions.

Minimum support is checked on outer training data. Eligible experts participate in all three inner fits using only their positive-weight rows. Query weights are computed over the active pool. Zero usable mass triggers a fallback to global RF.

In the first test suite, passing explicit unit weights triggered a different scikit-learn bootstrap draw and failed the RF_PHI versus RF parity test. The fit was changed to omit sample weights when all selected rows have weight one. This correction preceded registration and the pilot runs. [Pre-run invalidation record](../../validation/e7_pre_run_invalidation.json).

## Pilot

The two pilots matched across 17 files. Extrapolation from E6 initially estimated 4,434.9 s for the development base level.

## Development

103 datasets in 44 families.

**Registered decision for development: STOP.**

### All datasets (103)

**HE7-1**

Median MAE ratio of EXPP|Z_KNN compared to RF: 1,5570.

| Reference | SERA gain % | ΔMAE % | P(win) | 95% CI for SERA | Dominates/Dominated | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RF_PHI | -2.47 | -0.27 | 0.0024 | -9.62 to 1.98 | 29/37 | Below threshold |
| EXPP\|STACK_SERA | 8.58 | -18.35 | 0.9997 | 6.00 to 31.22 | 47/14 | Below threshold |
| HET5\|STACK_SERA | 12.67 | 52.86 | 0.9425 | -8.38 to 12.98 | 3/41 | Below threshold |

**HE7-2 · Compatibility grid**

| Pipeline | Median SERA | Median MAE |
| --- | --- | --- |
| EXPM\|PI_KNN | 94.0101 | 0.6390 |
| EXPM\|Z_KNN | 83.1101 | 0.8899 |
| EXPP\|PI_KNN | 76.9165 | 1.0416 |
| EXPP\|Z_KNN | 78.3979 | 1.1023 |

Minor SERA: EXPP|PI_KNN. Minor MAE: EXPM|PI_KNN.

| Pipeline | Reference | SERA % | ΔMAE % | Dominates/Dominated | Holm SERA | Holm MAE |
| --- | --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | EXPM\|Z_KNN | -28.59 | -15.33 | 8/12 | 6,29e-16 | 1,61e-15 |
| EXPM\|PI_KNN | EXPP\|PI_KNN | -20.57 | -15.31 | 10/1 | 3,99e-16 | 7,48e-18 |
| EXPM\|PI_KNN | EXPP\|Z_KNN | -41.17 | -30.74 | 11/0 | 8,73e-16 | 7,48e-18 |
| EXPM\|Z_KNN | EXPP\|PI_KNN | 2.86 | 0.21 | 30/22 | 0.0934 | 0.6147 |
| EXPM\|Z_KNN | EXPP\|Z_KNN | -8.87 | -16.28 | 30/1 | 2,56e-10 | 7,48e-18 |
| EXPP\|PI_KNN | EXPP\|Z_KNN | -13.19 | -14.99 | 24/10 | 5,23e-10 | 5,62e-15 |

**HE7-3 · Mass KNN against mass RF**

SERA gain -4,81%. ΔMAE -6,43%. Domina/dominado 31/24. Probabilities (KNN, ROPE, RF) 0,0000, 0,0000, 1,0000. Dominant category Z_RF.

**HE7-4 · Local competence and SER-inspired routing**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated |
| --- | --- | --- | --- | --- |
| EXPP\|Z_KNN | EXPP\|DESWPHI | 12.73 | 13.71 | 14/16 |
| EXPP\|Z_KNN | EXPP\|ROUTE | 9.79 | 23.49 | 6/32 |

**HE7-5 · Oracle SERA gains over each pool's stack**

| Pool | Oracle bound | Median gain % | Datasets |
| --- | --- | --- | --- |
| EXPM | l_hard | 66.08 | 103 |
| EXPM | l_conv | 72.22 | 103 |
| EXPP | l_hard | 65.60 | 103 |
| EXPP | l_conv | 75.03 | 103 |
| HET5 | l_hard | 38.38 | 103 |
| HET5 | l_conv | 39.16 | 103 |

**Fallback for global RF per query**

| Pipeline | Fallback queries | Queries | Fraction % |
| --- | --- | --- | --- |
| EXPM\|PI_KNN | 0 | 94051 | 0.0000 |
| EXPM\|Z_KNN | 811 | 94051 | 0.8623 |
| EXPM\|PI_RF | 0 | 94051 | 0.0000 |
| EXPM\|Z_RF | 1 | 94051 | 0.0011 |
| EXPP\|PI_KNN | 0 | 94051 | 0.0000 |
| EXPP\|Z_KNN | 811 | 94051 | 0.8623 |
| EXPP\|PI_RF | 0 | 94051 | 0.0000 |
| EXPP\|Z_RF | 1 | 94051 | 0.0011 |

**Experts discarded by dataset, fold and region**

| Pool | Descartados | Oportunidades | Fraction % |
| --- | --- | --- | --- |
| EXPM | 168 | 1545 | 10.87 |
| EXPP | 255 | 1545 | 16.50 |

**Descriptive secondary contrasts**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated | Holm SERA |
| --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | RF_PHI | -55.31 | -29.84 | 8/4 | 3,52e-15 |
| EXPM\|PI_KNN | HET5\|STACK_SERA | -16.18 | -0.57 | 16/44 | 3,50e-11 |
| EXPM\|Z_KNN | RF_PHI | -13.33 | -17.40 | 21/11 | 3,68e-09 |
| EXPM\|Z_KNN | HET5\|STACK_SERA | 2.97 | 27.08 | 6/46 | 1.0000 |
| EXPM\|PI_RF | RF_PHI | -38.38 | -31.66 | 10/2 | 2,30e-14 |
| EXPM\|PI_RF | HET5\|STACK_SERA | -15.32 | -1.63 | 15/39 | 1,95e-10 |
| EXPM\|Z_RF | RF_PHI | -8.28 | -11.33 | 31/14 | 4,48e-05 |
| EXPM\|Z_RF | HET5\|STACK_SERA | 9.49 | 29.80 | 4/39 | 0.7519 |
| EXPM\|ROUTE | RF_PHI | -49.89 | -30.07 | 10/0 | 1,46e-14 |
| EXPM\|ROUTE | HET5\|STACK_SERA | -28.86 | -0.26 | 8/46 | 5,14e-12 |
| EXPM\|STACK_SERA | RF_PHI | -20.10 | 2.67 | 15/43 | 2,34e-08 |
| EXPM\|STACK_SERA | HET5\|STACK_SERA | -5.45 | 97.39 | 2/56 | 0.0925 |
| EXPM\|DESWPHI | RF_PHI | -52.41 | -23.06 | 8/9 | 2,79e-16 |
| EXPM\|DESWPHI | HET5\|STACK_SERA | -18.64 | 11.60 | 7/62 | 1,05e-05 |
| EXPM\|MEAN | RF_PHI | -98.90 | -6.18 | 7/41 | 1,53e-16 |
| EXPM\|MEAN | HET5\|STACK_SERA | -46.32 | 52.83 | 6/69 | 5,76e-08 |
| EXPP\|PI_KNN | RF_PHI | -16.47 | -15.00 | 25/16 | 1,21e-09 |
| EXPP\|PI_KNN | HET5\|STACK_SERA | 2.13 | 23.42 | 4/46 | 1.0000 |
| EXPP\|Z_KNN | RF_PHI | -2.47 | -0.27 | 29/37 | 0.0614 |
| EXPP\|Z_KNN | HET5\|STACK_SERA | 12.67 | 52.86 | 3/41 | 0.8787 |
| EXPP\|PI_RF | RF_PHI | -9.00 | -15.05 | 30/5 | 1,06e-06 |
| EXPP\|PI_RF | HET5\|STACK_SERA | 6.49 | 18.89 | 3/40 | 1.0000 |
| EXPP\|Z_RF | RF_PHI | 1.07 | 3.43 | 16/31 | 1.0000 |
| EXPP\|Z_RF | HET5\|STACK_SERA | 15.53 | 61.73 | 3/32 | 0.0078 |
| EXPP\|ROUTE | RF_PHI | -16.28 | -17.51 | 23/4 | 9,43e-10 |
| EXPP\|ROUTE | HET5\|STACK_SERA | 0.21 | 20.53 | 9/48 | 0.9201 |
| EXPP\|STACK_SERA | RF_PHI | -12.94 | 12.72 | 12/50 | 2,31e-06 |
| EXPP\|STACK_SERA | HET5\|STACK_SERA | 2.17 | 98.75 | 2/49 | 1.0000 |
| EXPP\|DESWPHI | RF_PHI | -15.00 | -11.91 | 12/17 | 2,65e-10 |
| EXPP\|DESWPHI | HET5\|STACK_SERA | -3.81 | 39.37 | 6/52 | 0.9172 |
| EXPP\|MEAN | RF_PHI | -43.80 | 6.18 | 10/47 | 8,32e-12 |
| EXPP\|MEAN | HET5\|STACK_SERA | -18.85 | 99.05 | 4/61 | 0.0005 |
| RF_PHI | RF | 17.87 | 45.51 | 0/24 | 1,12e-07 |
| RF_W | RF | 11.01 | 6.39 | 10/20 | 2,34e-08 |
| REBAGG_B | RF | 4.81 | 10.36 | 4/41 | 0.3945 |

### Without datasets already examined (76)

**HE7-1**

Median MAE ratio of EXPP|Z_KNN compared to RF: 1,5661.

| Reference | SERA gain % | ΔMAE % | P(win) | 95% CI for SERA | Dominates/Dominated | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RF_PHI | -2.11 | -0.43 | 0.0167 | -5.76 to 2.52 | 23/25 | Below threshold |
| EXPP\|STACK_SERA | 7.52 | -17.45 | 0.9863 | -10.15 to 25.94 | 33/12 | Below threshold |
| HET5\|STACK_SERA | 13.69 | 53.76 | 0.9859 | -5.66 to 14.40 | 1/28 | Below threshold |

**HE7-2 · Compatibility grid**

| Pipeline | Median SERA | Median MAE |
| --- | --- | --- |
| EXPM\|PI_KNN | 55.1066 | 0.6123 |
| EXPM\|Z_KNN | 41.8217 | 0.7746 |
| EXPP\|PI_KNN | 47.7273 | 0.8159 |
| EXPP\|Z_KNN | 37.8000 | 0.9948 |

Minor SERA: EXPP|Z_KNN. Minor MAE: EXPM|PI_KNN.

| Pipeline | Reference | SERA % | ΔMAE % | Dominates/Dominated | Holm SERA | Holm MAE |
| --- | --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | EXPM\|Z_KNN | -30.22 | -16.17 | 6/6 | 6,81e-12 | 9,68e-13 |
| EXPM\|PI_KNN | EXPP\|PI_KNN | -22.33 | -15.49 | 7/1 | 2,44e-12 | 2,16e-13 |
| EXPM\|PI_KNN | EXPP\|Z_KNN | -41.16 | -30.51 | 7/0 | 8,84e-12 | 2,16e-13 |
| EXPM\|Z_KNN | EXPP\|PI_KNN | 2.44 | -0.22 | 21/15 | 0.3152 | 0.6749 |
| EXPM\|Z_KNN | EXPP\|Z_KNN | -8.26 | -15.60 | 22/1 | 1,50e-07 | 2,16e-13 |
| EXPP\|PI_KNN | EXPP\|Z_KNN | -12.35 | -15.61 | 20/7 | 9,18e-07 | 4,49e-11 |

**HE7-3 · Mass KNN against mass RF**

SERA gain -4,28%. ΔMAE -6,70%. Domina/dominado 23/16. Probabilities (KNN, ROPE, RF) 5,00e-05, 0,0000, 1,0000. Dominant category Z_RF.

**HE7-4 · Local competence and SER-inspired routing**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated |
| --- | --- | --- | --- | --- |
| EXPP\|Z_KNN | EXPP\|DESWPHI | 10.85 | 14.49 | 10/13 |
| EXPP\|Z_KNN | EXPP\|ROUTE | 11.97 | 23.04 | 5/20 |

**HE7-5 · Oracle SERA gains over each pool's stack**

| Pool | Oracle bound | Median gain % | Datasets |
| --- | --- | --- | --- |
| EXPM | l_hard | 63.69 | 76 |
| EXPM | l_conv | 69.17 | 76 |
| EXPP | l_hard | 64.26 | 76 |
| EXPP | l_conv | 72.76 | 76 |
| HET5 | l_hard | 38.24 | 76 |
| HET5 | l_conv | 38.97 | 76 |

**Fallback for global RF per query**

| Pipeline | Fallback queries | Queries | Fraction % |
| --- | --- | --- | --- |
| EXPM\|PI_KNN | 0 | 25600 | 0.0000 |
| EXPM\|Z_KNN | 566 | 25600 | 2.2109 |
| EXPM\|PI_RF | 0 | 25600 | 0.0000 |
| EXPM\|Z_RF | 1 | 25600 | 0.0039 |
| EXPP\|PI_KNN | 0 | 25600 | 0.0000 |
| EXPP\|Z_KNN | 566 | 25600 | 2.2109 |
| EXPP\|PI_RF | 0 | 25600 | 0.0000 |
| EXPP\|Z_RF | 1 | 25600 | 0.0039 |

**Experts discarded by dataset, fold and region**

| Pool | Descartados | Oportunidades | Fraction % |
| --- | --- | --- | --- |
| EXPM | 134 | 1140 | 11.75 |
| EXPP | 204 | 1140 | 17.89 |

**Descriptive secondary contrasts**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated | Holm SERA |
| --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | RF_PHI | -52.76 | -32.23 | 6/3 | 3,62e-11 |
| EXPM\|PI_KNN | HET5\|STACK_SERA | -14.92 | -1.42 | 12/29 | 2,13e-09 |
| EXPM\|Z_KNN | RF_PHI | -11.69 | -15.77 | 17/8 | 3,11e-06 |
| EXPM\|Z_KNN | HET5\|STACK_SERA | 8.21 | 27.19 | 4/28 | 1.0000 |
| EXPM\|PI_RF | RF_PHI | -42.90 | -35.27 | 6/1 | 3,62e-11 |
| EXPM\|PI_RF | HET5\|STACK_SERA | -16.75 | -2.43 | 9/28 | 1,18e-09 |
| EXPM\|Z_RF | RF_PHI | -6.37 | -11.75 | 24/11 | 0.0021 |
| EXPM\|Z_RF | HET5\|STACK_SERA | 11.73 | 33.83 | 2/27 | 0.2674 |
| EXPM\|ROUTE | RF_PHI | -50.74 | -30.47 | 5/0 | 3,21e-11 |
| EXPM\|ROUTE | HET5\|STACK_SERA | -29.40 | -0.66 | 4/31 | 1,24e-10 |
| EXPM\|STACK_SERA | RF_PHI | -9.19 | 1.52 | 12/26 | 5,56e-05 |
| EXPM\|STACK_SERA | HET5\|STACK_SERA | -3.33 | 97.46 | 1/40 | 0.5534 |
| EXPM\|DESWPHI | RF_PHI | -46.57 | -27.80 | 7/6 | 7,18e-12 |
| EXPM\|DESWPHI | HET5\|STACK_SERA | -13.92 | 11.43 | 5/42 | 0.0006 |
| EXPM\|MEAN | RF_PHI | -90.54 | -12.72 | 5/24 | 3,53e-12 |
| EXPM\|MEAN | HET5\|STACK_SERA | -31.29 | 45.80 | 5/50 | 8,23e-06 |
| EXPP\|PI_KNN | RF_PHI | -13.62 | -17.19 | 20/10 | 2,23e-06 |
| EXPP\|PI_KNN | HET5\|STACK_SERA | 2.75 | 22.03 | 2/31 | 1.0000 |
| EXPP\|Z_KNN | RF_PHI | -2.11 | -0.43 | 23/25 | 0.3159 |
| EXPP\|Z_KNN | HET5\|STACK_SERA | 13.69 | 53.76 | 1/28 | 0.2674 |
| EXPP\|PI_RF | RF_PHI | -10.31 | -17.34 | 22/4 | 5,04e-05 |
| EXPP\|PI_RF | HET5\|STACK_SERA | 6.55 | 19.14 | 1/29 | 1.0000 |
| EXPP\|Z_RF | RF_PHI | 1.03 | 3.06 | 13/26 | 1.0000 |
| EXPP\|Z_RF | HET5\|STACK_SERA | 16.55 | 61.00 | 1/21 | 0.0018 |
| EXPP\|ROUTE | RF_PHI | -19.18 | -18.52 | 18/3 | 1,71e-07 |
| EXPP\|ROUTE | HET5\|STACK_SERA | 0.03 | 20.81 | 6/35 | 1.0000 |
| EXPP\|STACK_SERA | RF_PHI | -7.39 | 8.58 | 10/34 | 0.0025 |
| EXPP\|STACK_SERA | HET5\|STACK_SERA | 4.60 | 99.59 | 1/34 | 1.0000 |
| EXPP\|DESWPHI | RF_PHI | -10.86 | -14.69 | 11/10 | 2,45e-06 |
| EXPP\|DESWPHI | HET5\|STACK_SERA | -0.31 | 41.24 | 4/35 | 1.0000 |
| EXPP\|MEAN | RF_PHI | -35.10 | 0.31 | 8/32 | 2,58e-08 |
| EXPP\|MEAN | HET5\|STACK_SERA | -12.32 | 94.37 | 3/44 | 0.0238 |
| RF_PHI | RF | 19.82 | 48.29 | 0/14 | 1,88e-08 |
| RF_W | RF | 11.30 | 6.42 | 10/11 | 1,99e-09 |
| REBAGG_B | RF | 6.74 | 9.64 | 4/30 | 0.2378 |

### Up to 500 rows (81)

**HE7-1**

Median MAE ratio of EXPP|Z_KNN compared to RF: 1,6471.

| Reference | SERA gain % | ΔMAE % | P(win) | 95% CI for SERA | Dominates/Dominated | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RF_PHI | -1.49 | -0.36 | 0.0282 | -11.30 to 2.53 | 23/27 | Below threshold |
| EXPP\|STACK_SERA | 4.64 | -18.35 | 0.9454 | -9.72 to 17.70 | 34/11 | Below threshold |
| HET5\|STACK_SERA | 14.43 | 52.86 | 0.9999 | -4.88 to 14.40 | 2/26 | Below threshold |

**HE7-2 · Compatibility grid**

| Pipeline | Median SERA | Median MAE |
| --- | --- | --- |
| EXPM\|PI_KNN | 68.6961 | 0.6374 |
| EXPM\|Z_KNN | 47.3357 | 0.8548 |
| EXPP\|PI_KNN | 54.6850 | 0.9157 |
| EXPP\|Z_KNN | 50.3435 | 1.0867 |

Minor SERA: EXPM|Z_KNN. Minor MAE: EXPM|PI_KNN.

| Pipeline | Reference | SERA % | ΔMAE % | Dominates/Dominated | Holm SERA | Holm MAE |
| --- | --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | EXPM\|Z_KNN | -32.22 | -22.08 | 6/5 | 9,43e-13 | 5,66e-14 |
| EXPM\|PI_KNN | EXPP\|PI_KNN | -22.31 | -15.40 | 8/1 | 4,18e-13 | 3,22e-14 |
| EXPM\|PI_KNN | EXPP\|Z_KNN | -47.54 | -33.72 | 7/0 | 1,11e-12 | 3,22e-14 |
| EXPM\|Z_KNN | EXPP\|PI_KNN | 2.86 | 2.35 | 19/16 | 0.1503 | 0.1219 |
| EXPM\|Z_KNN | EXPP\|Z_KNN | -8.87 | -15.47 | 23/1 | 2,38e-08 | 3,22e-14 |
| EXPP\|PI_KNN | EXPP\|Z_KNN | -13.19 | -17.49 | 18/6 | 3,34e-08 | 3,68e-12 |

**HE7-3 · Mass KNN against mass RF**

SERA gain -3,60%. ΔMAE -8,33%. Domina/dominado 25/16. Probabilities (KNN, ROPE, RF) 0,0004, 0,0000, 0,9996. Dominant category Z_RF.

**HE7-4 · Local competence and SER-inspired routing**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated |
| --- | --- | --- | --- | --- |
| EXPP\|Z_KNN | EXPP\|DESWPHI | 9.78 | 17.66 | 10/14 |
| EXPP\|Z_KNN | EXPP\|ROUTE | 15.64 | 25.68 | 5/19 |

**HE7-5 · Oracle SERA gains over each pool's stack**

| Pool | Oracle bound | Median gain % | Datasets |
| --- | --- | --- | --- |
| EXPM | l_hard | 51.01 | 81 |
| EXPM | l_conv | 56.46 | 81 |
| EXPP | l_hard | 62.00 | 81 |
| EXPP | l_conv | 70.25 | 81 |
| HET5 | l_hard | 36.78 | 81 |
| HET5 | l_conv | 36.85 | 81 |

**Fallback for global RF per query**

| Pipeline | Fallback queries | Queries | Fraction % |
| --- | --- | --- | --- |
| EXPM\|PI_KNN | 0 | 17594 | 0.0000 |
| EXPM\|Z_KNN | 613 | 17594 | 3.4841 |
| EXPM\|PI_RF | 0 | 17594 | 0.0000 |
| EXPM\|Z_RF | 1 | 17594 | 0.0057 |
| EXPP\|PI_KNN | 0 | 17594 | 0.0000 |
| EXPP\|Z_KNN | 613 | 17594 | 3.4841 |
| EXPP\|PI_RF | 0 | 17594 | 0.0000 |
| EXPP\|Z_RF | 1 | 17594 | 0.0057 |

**Experts discarded by dataset, fold and region**

| Pool | Descartados | Oportunidades | Fraction % |
| --- | --- | --- | --- |
| EXPM | 162 | 1215 | 13.33 |
| EXPP | 235 | 1215 | 19.34 |

**Descriptive secondary contrasts**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated | Holm SERA |
| --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | RF_PHI | -56.93 | -36.09 | 6/3 | 4,73e-12 |
| EXPM\|PI_KNN | HET5\|STACK_SERA | -13.74 | -1.94 | 13/29 | 5,33e-09 |
| EXPM\|Z_KNN | RF_PHI | -10.06 | -15.65 | 18/8 | 9,98e-07 |
| EXPM\|Z_KNN | HET5\|STACK_SERA | 8.78 | 27.70 | 5/28 | 0.1799 |
| EXPM\|PI_RF | RF_PHI | -48.81 | -37.38 | 5/1 | 3,66e-12 |
| EXPM\|PI_RF | HET5\|STACK_SERA | -13.06 | -3.78 | 13/25 | 1,92e-08 |
| EXPM\|Z_RF | RF_PHI | -6.50 | -10.84 | 24/13 | 0.0006 |
| EXPM\|Z_RF | HET5\|STACK_SERA | 16.06 | 35.43 | 3/25 | 0.0055 |
| EXPM\|ROUTE | RF_PHI | -58.22 | -37.56 | 6/0 | 4,09e-12 |
| EXPM\|ROUTE | HET5\|STACK_SERA | -24.53 | -1.76 | 5/29 | 3,67e-10 |
| EXPM\|STACK_SERA | RF_PHI | -6.83 | 2.56 | 13/29 | 0.0003 |
| EXPM\|STACK_SERA | HET5\|STACK_SERA | 0.66 | 106.53 | 2/38 | 1.0000 |
| EXPM\|DESWPHI | RF_PHI | -44.56 | -29.37 | 7/6 | 9,95e-13 |
| EXPM\|DESWPHI | HET5\|STACK_SERA | -10.61 | 10.58 | 6/43 | 0.0058 |
| EXPM\|MEAN | RF_PHI | -74.58 | -12.74 | 5/24 | 4,93e-13 |
| EXPM\|MEAN | HET5\|STACK_SERA | -22.38 | 34.59 | 6/50 | 0.0001 |
| EXPP\|PI_KNN | RF_PHI | -15.00 | -19.57 | 21/9 | 3,09e-07 |
| EXPP\|PI_KNN | HET5\|STACK_SERA | 3.53 | 18.16 | 3/31 | 1.0000 |
| EXPP\|Z_KNN | RF_PHI | -1.49 | -0.36 | 23/27 | 0.4066 |
| EXPP\|Z_KNN | HET5\|STACK_SERA | 14.43 | 52.86 | 2/26 | 0.0055 |
| EXPP\|PI_RF | RF_PHI | -15.57 | -20.99 | 20/4 | 1,21e-06 |
| EXPP\|PI_RF | HET5\|STACK_SERA | 8.84 | 17.99 | 2/27 | 0.2843 |
| EXPP\|Z_RF | RF_PHI | 1.07 | 4.61 | 12/27 | 1.0000 |
| EXPP\|Z_RF | HET5\|STACK_SERA | 18.62 | 61.73 | 2/19 | 1,79e-05 |
| EXPP\|ROUTE | RF_PHI | -23.05 | -20.13 | 17/3 | 6,17e-09 |
| EXPP\|ROUTE | HET5\|STACK_SERA | 0.45 | 18.03 | 7/35 | 1.0000 |
| EXPP\|STACK_SERA | RF_PHI | -5.25 | 11.79 | 10/36 | 0.0124 |
| EXPP\|STACK_SERA | HET5\|STACK_SERA | 8.09 | 116.41 | 2/32 | 1.0000 |
| EXPP\|DESWPHI | RF_PHI | -10.58 | -16.00 | 11/9 | 3,25e-06 |
| EXPP\|DESWPHI | HET5\|STACK_SERA | 1.71 | 38.21 | 5/34 | 1.0000 |
| EXPP\|MEAN | RF_PHI | -24.88 | 0.10 | 8/30 | 6,48e-08 |
| EXPP\|MEAN | HET5\|STACK_SERA | -3.98 | 92.90 | 4/42 | 0.2436 |
| RF_PHI | RF | 24.94 | 57.67 | 0/14 | 2,40e-09 |
| RF_W | RF | 12.44 | 6.60 | 10/12 | 2,19e-09 |
| REBAGG_B | RF | 8.40 | 10.36 | 4/29 | 0.0089 |

### More than 500 rows (22)

**HE7-1**

Median MAE ratio of EXPP|Z_KNN compared to RF: 1,4463.

| Reference | SERA gain % | ΔMAE % | P(win) | 95% CI for SERA | Dominates/Dominated | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RF_PHI | -7.89 | 0.06 | 0.0075 | -20.67 to 1.70 | 6/10 | Below threshold |
| EXPP\|STACK_SERA | 53.30 | -17.84 | 1.0000 | 21.30 to 60.67 | 13/3 | Below threshold |
| HET5\|STACK_SERA | -46.45 | 51.89 | 0.0109 | -101.53 to 12.67 | 1/15 | Below threshold |

**HE7-2 · Compatibility grid**

| Pipeline | Median SERA | Median MAE |
| --- | --- | --- |
| EXPM\|PI_KNN | 7462.0987 | 1.7622 |
| EXPM\|Z_KNN | 5724.8233 | 1.7731 |
| EXPP\|PI_KNN | 5502.3721 | 2.1283 |
| EXPP\|Z_KNN | 4743.0624 | 2.1701 |

Minor SERA: EXPP|Z_KNN. Minor MAE: EXPM|PI_KNN.

| Pipeline | Reference | SERA % | ΔMAE % | Dominates/Dominated | Holm SERA | Holm MAE |
| --- | --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | EXPM\|Z_KNN | -23.09 | -5.46 | 2/7 | 0.0001 | 0.0658 |
| EXPM\|PI_KNN | EXPP\|PI_KNN | -17.14 | -15.18 | 2/0 | 0.0001 | 2,86e-06 |
| EXPM\|PI_KNN | EXPP\|Z_KNN | -36.61 | -25.52 | 4/0 | 0.0001 | 2,86e-06 |
| EXPM\|Z_KNN | EXPP\|PI_KNN | 1.99 | -13.70 | 11/6 | 0.4628 | 0.0658 |
| EXPM\|Z_KNN | EXPP\|Z_KNN | -9.19 | -19.24 | 7/0 | 0.0058 | 2,86e-06 |
| EXPP\|PI_KNN | EXPP\|Z_KNN | -12.73 | -8.38 | 6/4 | 0.0094 | 0.0015 |

**HE7-3 · Mass KNN against mass RF**

SERA gain -13,66%. ΔMAE -0,79%. Domina/dominado 6/8. Probabilities (KNN, ROPE, RF) 0,0001, 0,0000, 0,9999. Dominant category Z_RF.

**HE7-4 · Local competence and SER-inspired routing**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated |
| --- | --- | --- | --- | --- |
| EXPP\|Z_KNN | EXPP\|DESWPHI | 34.46 | 12.98 | 4/2 |
| EXPP\|Z_KNN | EXPP\|ROUTE | -3.20 | 11.17 | 1/13 |

**HE7-5 · Oracle SERA gains over each pool's stack**

| Pool | Oracle bound | Median gain % | Datasets |
| --- | --- | --- | --- |
| EXPM | l_hard | 77.89 | 22 |
| EXPM | l_conv | 81.44 | 22 |
| EXPP | l_hard | 80.76 | 22 |
| EXPP | l_conv | 84.98 | 22 |
| HET5 | l_hard | 45.04 | 22 |
| HET5 | l_conv | 47.99 | 22 |

**Fallback for global RF per query**

| Pipeline | Fallback queries | Queries | Fraction % |
| --- | --- | --- | --- |
| EXPM\|PI_KNN | 0 | 76457 | 0.0000 |
| EXPM\|Z_KNN | 198 | 76457 | 0.2590 |
| EXPM\|PI_RF | 0 | 76457 | 0.0000 |
| EXPM\|Z_RF | 0 | 76457 | 0.0000 |
| EXPP\|PI_KNN | 0 | 76457 | 0.0000 |
| EXPP\|Z_KNN | 198 | 76457 | 0.2590 |
| EXPP\|PI_RF | 0 | 76457 | 0.0000 |
| EXPP\|Z_RF | 0 | 76457 | 0.0000 |

**Experts discarded by dataset, fold and region**

| Pool | Descartados | Oportunidades | Fraction % |
| --- | --- | --- | --- |
| EXPM | 6 | 330 | 1.82 |
| EXPP | 20 | 330 | 6.06 |

**Descriptive secondary contrasts**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated | Holm SERA |
| --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | RF_PHI | -52.52 | -22.66 | 2/1 | 0.0005 |
| EXPM\|PI_KNN | HET5\|STACK_SERA | -69.31 | 17.59 | 3/15 | 0.0087 |
| EXPM\|Z_KNN | RF_PHI | -16.61 | -19.51 | 3/3 | 0.0101 |
| EXPM\|Z_KNN | HET5\|STACK_SERA | -46.54 | 20.54 | 1/18 | 0.0326 |
| EXPM\|PI_RF | RF_PHI | -21.29 | -24.99 | 5/1 | 0.0169 |
| EXPM\|PI_RF | HET5\|STACK_SERA | -43.12 | 7.29 | 2/14 | 0.0376 |
| EXPM\|Z_RF | RF_PHI | -10.70 | -15.28 | 7/1 | 0.2979 |
| EXPM\|Z_RF | HET5\|STACK_SERA | -28.92 | 23.69 | 1/14 | 0.3946 |
| EXPM\|ROUTE | RF_PHI | -18.03 | -24.68 | 4/0 | 0.0094 |
| EXPM\|ROUTE | HET5\|STACK_SERA | -40.38 | 7.71 | 3/17 | 0.0351 |
| EXPM\|STACK_SERA | RF_PHI | -165.93 | 36.35 | 2/14 | 7,87e-05 |
| EXPM\|STACK_SERA | HET5\|STACK_SERA | -224.25 | 72.11 | 0/18 | 0.0030 |
| EXPM\|DESWPHI | RF_PHI | -106.76 | -14.98 | 1/3 | 5,01e-05 |
| EXPM\|DESWPHI | HET5\|STACK_SERA | -138.84 | 23.74 | 1/19 | 0.0026 |
| EXPM\|MEAN | RF_PHI | -575.11 | 65.47 | 2/17 | 7,87e-05 |
| EXPM\|MEAN | HET5\|STACK_SERA | -524.16 | 135.13 | 0/19 | 0.0009 |
| EXPP\|PI_KNN | RF_PHI | -26.09 | -5.83 | 4/7 | 0.0094 |
| EXPP\|PI_KNN | HET5\|STACK_SERA | -54.01 | 41.37 | 1/15 | 0.0931 |
| EXPP\|Z_KNN | RF_PHI | -7.89 | 0.06 | 6/10 | 0.2979 |
| EXPP\|Z_KNN | HET5\|STACK_SERA | -46.45 | 51.89 | 1/15 | 0.3946 |
| EXPP\|PI_RF | RF_PHI | -1.61 | -7.22 | 10/1 | 0.9390 |
| EXPP\|PI_RF | HET5\|STACK_SERA | -15.51 | 28.31 | 1/13 | 0.4791 |
| EXPP\|Z_RF | RF_PHI | 1.19 | 0.45 | 4/4 | 1.0000 |
| EXPP\|Z_RF | HET5\|STACK_SERA | -14.69 | 60.34 | 1/13 | 0.9349 |
| EXPP\|ROUTE | RF_PHI | -3.79 | -10.45 | 6/1 | 0.3946 |
| EXPP\|ROUTE | HET5\|STACK_SERA | -17.66 | 26.27 | 2/13 | 0.3946 |
| EXPP\|STACK_SERA | RF_PHI | -155.88 | 34.39 | 2/14 | 7,87e-05 |
| EXPP\|STACK_SERA | HET5\|STACK_SERA | -126.29 | 80.05 | 0/17 | 0.0154 |
| EXPP\|DESWPHI | RF_PHI | -80.76 | -7.54 | 1/8 | 5,01e-05 |
| EXPP\|DESWPHI | HET5\|STACK_SERA | -94.51 | 40.82 | 1/18 | 0.0087 |
| EXPP\|MEAN | RF_PHI | -583.13 | 79.16 | 2/17 | 7,87e-05 |
| EXPP\|MEAN | HET5\|STACK_SERA | -549.11 | 164.26 | 0/19 | 0.0009 |
| RF_PHI | RF | 5.94 | 39.69 | 0/10 | 1.0000 |
| RF_W | RF | 5.69 | 5.43 | 0/8 | 1.0000 |
| REBAGG_B | RF | -4.39 | 10.71 | 0/12 | 0.5905 |


## Held-out cohort · partially independent evaluation

18 datasets in 11 families.

Common families with development: QSAR, cpu, friedman.

### All datasets (18)

**HE7-1**

Median MAE ratio of EXPP|Z_KNN compared to RF: 1,4060.

| Reference | SERA gain % | ΔMAE % | P(win) | 95% CI for SERA | Dominates/Dominated | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RF_PHI | -4.06 | -1.70 | 0.0431 | -31.68 to 7.86 | 6/4 | Below threshold |
| EXPP\|STACK_SERA | 13.92 | -4.43 | 0.9976 | 0.53 to 18.79 | 9/2 | Below threshold |
| HET5\|STACK_SERA | -6.74 | 54.30 | 0.0657 | -26.81 to 16.45 | 0/10 | Below threshold |

**HE7-2 · Compatibility grid**

| Pipeline | Median SERA | Median MAE |
| --- | --- | --- |
| EXPM\|PI_KNN | 57.8781 | 0.3653 |
| EXPM\|Z_KNN | 51.8791 | 0.4723 |
| EXPP\|PI_KNN | 48.6223 | 0.5371 |
| EXPP\|Z_KNN | 49.7861 | 0.5479 |

Minor SERA: EXPP|PI_KNN. Minor MAE: EXPM|PI_KNN.

| Pipeline | Reference | SERA % | ΔMAE % | Dominates/Dominated | Holm SERA | Holm MAE |
| --- | --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | EXPM\|Z_KNN | -10.78 | -16.43 | 1/3 | 0.0001 | 0.0016 |
| EXPM\|PI_KNN | EXPP\|PI_KNN | -17.93 | -16.72 | 3/0 | 0.0004 | 4,58e-05 |
| EXPM\|PI_KNN | EXPP\|Z_KNN | -20.19 | -26.66 | 1/0 | 9,16e-05 | 4,58e-05 |
| EXPM\|Z_KNN | EXPP\|PI_KNN | -7.47 | -4.96 | 3/4 | 0.5509 | 0.4423 |
| EXPM\|Z_KNN | EXPP\|Z_KNN | -6.56 | -15.24 | 6/0 | 0.0710 | 4,58e-05 |
| EXPP\|PI_KNN | EXPP\|Z_KNN | -3.40 | -10.09 | 5/2 | 0.3347 | 0.0966 |

**HE7-3 · Mass KNN against mass RF**

SERA gain -8,56%. ΔMAE -1,03%. Domina/dominado 2/7. Probabilities (KNN, ROPE, RF) 0,0001, 0,0000, 0,9999. Dominant category Z_RF.

**HE7-4 · Local competence and SER-inspired routing**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated |
| --- | --- | --- | --- | --- |
| EXPP\|Z_KNN | EXPP\|DESWPHI | 23.41 | 10.94 | 4/1 |
| EXPP\|Z_KNN | EXPP\|ROUTE | 3.04 | 15.02 | 1/6 |

**HE7-5 · Oracle SERA gains over each pool's stack**

| Pool | Oracle bound | Median gain % | Datasets |
| --- | --- | --- | --- |
| EXPM | l_hard | 65.40 | 18 |
| EXPM | l_conv | 70.20 | 18 |
| EXPP | l_hard | 58.68 | 18 |
| EXPP | l_conv | 69.50 | 18 |
| HET5 | l_hard | 44.78 | 18 |
| HET5 | l_conv | 48.50 | 18 |

**Fallback for global RF per query**

| Pipeline | Fallback queries | Queries | Fraction % |
| --- | --- | --- | --- |
| EXPM\|PI_KNN | 0 | 36535 | 0.0000 |
| EXPM\|Z_KNN | 2922 | 36535 | 7.9978 |
| EXPM\|PI_RF | 0 | 36535 | 0.0000 |
| EXPM\|Z_RF | 2682 | 36535 | 7.3409 |
| EXPP\|PI_KNN | 14 | 36535 | 0.0383 |
| EXPP\|Z_KNN | 2922 | 36535 | 7.9978 |
| EXPP\|PI_RF | 0 | 36535 | 0.0000 |
| EXPP\|Z_RF | 2682 | 36535 | 7.3409 |

**Experts discarded by dataset, fold and region**

| Pool | Descartados | Oportunidades | Fraction % |
| --- | --- | --- | --- |
| EXPM | 15 | 270 | 5.56 |
| EXPP | 31 | 270 | 11.48 |

**Descriptive secondary contrasts**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated | Holm SERA |
| --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | RF_PHI | -37.63 | -24.68 | 0/0 | 0.0003 |
| EXPM\|PI_KNN | HET5\|STACK_SERA | -27.31 | 3.18 | 1/14 | 0.0005 |
| EXPM\|Z_KNN | RF_PHI | -14.34 | -15.21 | 2/3 | 0.0058 |
| EXPM\|Z_KNN | HET5\|STACK_SERA | -10.96 | 26.86 | 1/11 | 0.7329 |
| EXPM\|PI_RF | RF_PHI | -19.01 | -28.72 | 1/0 | 0.0036 |
| EXPM\|PI_RF | HET5\|STACK_SERA | -14.50 | 2.83 | 2/11 | 0.0036 |
| EXPM\|Z_RF | RF_PHI | -5.87 | -14.83 | 6/0 | 0.4828 |
| EXPM\|Z_RF | HET5\|STACK_SERA | -6.69 | 29.87 | 1/10 | 1.0000 |
| EXPM\|ROUTE | RF_PHI | -29.36 | -26.07 | 2/0 | 0.0092 |
| EXPM\|ROUTE | HET5\|STACK_SERA | -26.14 | 2.93 | 2/10 | 0.0030 |
| EXPM\|STACK_SERA | RF_PHI | -82.69 | -0.18 | 1/6 | 0.0092 |
| EXPM\|STACK_SERA | HET5\|STACK_SERA | -58.89 | 76.82 | 0/13 | 0.0347 |
| EXPM\|DESWPHI | RF_PHI | -74.23 | -19.25 | 0/2 | 0.0003 |
| EXPM\|DESWPHI | HET5\|STACK_SERA | -58.27 | 12.07 | 0/15 | 0.0022 |
| EXPM\|MEAN | RF_PHI | -277.42 | 29.68 | 0/11 | 0.0003 |
| EXPM\|MEAN | HET5\|STACK_SERA | -257.89 | 87.22 | 0/16 | 0.0005 |
| EXPP\|PI_KNN | RF_PHI | -10.22 | -7.96 | 3/1 | 0.0209 |
| EXPP\|PI_KNN | HET5\|STACK_SERA | -28.20 | 30.98 | 0/11 | 0.2370 |
| EXPP\|Z_KNN | RF_PHI | -4.06 | -1.70 | 6/4 | 0.9496 |
| EXPP\|Z_KNN | HET5\|STACK_SERA | -6.74 | 54.30 | 0/10 | 1.0000 |
| EXPP\|PI_RF | RF_PHI | -2.04 | -13.62 | 6/0 | 1.0000 |
| EXPP\|PI_RF | HET5\|STACK_SERA | -7.53 | 25.32 | 1/10 | 1.0000 |
| EXPP\|Z_RF | RF_PHI | 4.44 | 0.31 | 5/3 | 1.0000 |
| EXPP\|Z_RF | HET5\|STACK_SERA | -9,75e-03 | 52.68 | 0/9 | 1.0000 |
| EXPP\|ROUTE | RF_PHI | -11.92 | -12.50 | 5/0 | 0.1154 |
| EXPP\|ROUTE | HET5\|STACK_SERA | -10.31 | 22.36 | 0/12 | 0.3340 |
| EXPP\|STACK_SERA | RF_PHI | -30.27 | 1.45 | 2/6 | 0.0209 |
| EXPP\|STACK_SERA | HET5\|STACK_SERA | -41.17 | 64.36 | 0/13 | 0.1255 |
| EXPP\|DESWPHI | RF_PHI | -47.06 | -9.10 | 2/5 | 0.0030 |
| EXPP\|DESWPHI | HET5\|STACK_SERA | -47.98 | 28.97 | 0/13 | 0.0449 |
| EXPP\|MEAN | RF_PHI | -194.11 | 45.01 | 0/11 | 0.0005 |
| EXPP\|MEAN | HET5\|STACK_SERA | -194.49 | 127.27 | 0/16 | 0.0030 |
| RF_PHI | RF | 8.34 | 41.92 | 0/3 | 0.3222 |
| RF_W | RF | 6.54 | 3.50 | 1/2 | 0.0397 |
| REBAGG_B | RF | 2.53 | 10.69 | 1/7 | 1.0000 |

### Without datasets already examined (18)

**HE7-1**

Median MAE ratio of EXPP|Z_KNN compared to RF: 1,4060.

| Reference | SERA gain % | ΔMAE % | P(win) | 95% CI for SERA | Dominates/Dominated | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RF_PHI | -4.06 | -1.70 | 0.0431 | -31.68 to 7.86 | 6/4 | Below threshold |
| EXPP\|STACK_SERA | 13.92 | -4.43 | 0.9976 | 0.53 to 18.79 | 9/2 | Below threshold |
| HET5\|STACK_SERA | -6.74 | 54.30 | 0.0657 | -26.81 to 16.45 | 0/10 | Below threshold |

**HE7-2 · Compatibility grid**

| Pipeline | Median SERA | Median MAE |
| --- | --- | --- |
| EXPM\|PI_KNN | 57.8781 | 0.3653 |
| EXPM\|Z_KNN | 51.8791 | 0.4723 |
| EXPP\|PI_KNN | 48.6223 | 0.5371 |
| EXPP\|Z_KNN | 49.7861 | 0.5479 |

Minor SERA: EXPP|PI_KNN. Minor MAE: EXPM|PI_KNN.

| Pipeline | Reference | SERA % | ΔMAE % | Dominates/Dominated | Holm SERA | Holm MAE |
| --- | --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | EXPM\|Z_KNN | -10.78 | -16.43 | 1/3 | 0.0001 | 0.0016 |
| EXPM\|PI_KNN | EXPP\|PI_KNN | -17.93 | -16.72 | 3/0 | 0.0004 | 4,58e-05 |
| EXPM\|PI_KNN | EXPP\|Z_KNN | -20.19 | -26.66 | 1/0 | 9,16e-05 | 4,58e-05 |
| EXPM\|Z_KNN | EXPP\|PI_KNN | -7.47 | -4.96 | 3/4 | 0.5509 | 0.4423 |
| EXPM\|Z_KNN | EXPP\|Z_KNN | -6.56 | -15.24 | 6/0 | 0.0710 | 4,58e-05 |
| EXPP\|PI_KNN | EXPP\|Z_KNN | -3.40 | -10.09 | 5/2 | 0.3347 | 0.0966 |

**HE7-3 · Mass KNN against mass RF**

SERA gain -8,56%. ΔMAE -1,03%. Domina/dominado 2/7. Probabilities (KNN, ROPE, RF) 0,0001, 0,0000, 0,9999. Dominant category Z_RF.

**HE7-4 · Local competence and SER-inspired routing**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated |
| --- | --- | --- | --- | --- |
| EXPP\|Z_KNN | EXPP\|DESWPHI | 23.41 | 10.94 | 4/1 |
| EXPP\|Z_KNN | EXPP\|ROUTE | 3.04 | 15.02 | 1/6 |

**HE7-5 · Oracle SERA gains over each pool's stack**

| Pool | Oracle bound | Median gain % | Datasets |
| --- | --- | --- | --- |
| EXPM | l_hard | 65.40 | 18 |
| EXPM | l_conv | 70.20 | 18 |
| EXPP | l_hard | 58.68 | 18 |
| EXPP | l_conv | 69.50 | 18 |
| HET5 | l_hard | 44.78 | 18 |
| HET5 | l_conv | 48.50 | 18 |

**Fallback for global RF per query**

| Pipeline | Fallback queries | Queries | Fraction % |
| --- | --- | --- | --- |
| EXPM\|PI_KNN | 0 | 36535 | 0.0000 |
| EXPM\|Z_KNN | 2922 | 36535 | 7.9978 |
| EXPM\|PI_RF | 0 | 36535 | 0.0000 |
| EXPM\|Z_RF | 2682 | 36535 | 7.3409 |
| EXPP\|PI_KNN | 14 | 36535 | 0.0383 |
| EXPP\|Z_KNN | 2922 | 36535 | 7.9978 |
| EXPP\|PI_RF | 0 | 36535 | 0.0000 |
| EXPP\|Z_RF | 2682 | 36535 | 7.3409 |

**Experts discarded by dataset, fold and region**

| Pool | Descartados | Oportunidades | Fraction % |
| --- | --- | --- | --- |
| EXPM | 15 | 270 | 5.56 |
| EXPP | 31 | 270 | 11.48 |

**Descriptive secondary contrasts**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated | Holm SERA |
| --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | RF_PHI | -37.63 | -24.68 | 0/0 | 0.0003 |
| EXPM\|PI_KNN | HET5\|STACK_SERA | -27.31 | 3.18 | 1/14 | 0.0005 |
| EXPM\|Z_KNN | RF_PHI | -14.34 | -15.21 | 2/3 | 0.0058 |
| EXPM\|Z_KNN | HET5\|STACK_SERA | -10.96 | 26.86 | 1/11 | 0.7329 |
| EXPM\|PI_RF | RF_PHI | -19.01 | -28.72 | 1/0 | 0.0036 |
| EXPM\|PI_RF | HET5\|STACK_SERA | -14.50 | 2.83 | 2/11 | 0.0036 |
| EXPM\|Z_RF | RF_PHI | -5.87 | -14.83 | 6/0 | 0.4828 |
| EXPM\|Z_RF | HET5\|STACK_SERA | -6.69 | 29.87 | 1/10 | 1.0000 |
| EXPM\|ROUTE | RF_PHI | -29.36 | -26.07 | 2/0 | 0.0092 |
| EXPM\|ROUTE | HET5\|STACK_SERA | -26.14 | 2.93 | 2/10 | 0.0030 |
| EXPM\|STACK_SERA | RF_PHI | -82.69 | -0.18 | 1/6 | 0.0092 |
| EXPM\|STACK_SERA | HET5\|STACK_SERA | -58.89 | 76.82 | 0/13 | 0.0347 |
| EXPM\|DESWPHI | RF_PHI | -74.23 | -19.25 | 0/2 | 0.0003 |
| EXPM\|DESWPHI | HET5\|STACK_SERA | -58.27 | 12.07 | 0/15 | 0.0022 |
| EXPM\|MEAN | RF_PHI | -277.42 | 29.68 | 0/11 | 0.0003 |
| EXPM\|MEAN | HET5\|STACK_SERA | -257.89 | 87.22 | 0/16 | 0.0005 |
| EXPP\|PI_KNN | RF_PHI | -10.22 | -7.96 | 3/1 | 0.0209 |
| EXPP\|PI_KNN | HET5\|STACK_SERA | -28.20 | 30.98 | 0/11 | 0.2370 |
| EXPP\|Z_KNN | RF_PHI | -4.06 | -1.70 | 6/4 | 0.9496 |
| EXPP\|Z_KNN | HET5\|STACK_SERA | -6.74 | 54.30 | 0/10 | 1.0000 |
| EXPP\|PI_RF | RF_PHI | -2.04 | -13.62 | 6/0 | 1.0000 |
| EXPP\|PI_RF | HET5\|STACK_SERA | -7.53 | 25.32 | 1/10 | 1.0000 |
| EXPP\|Z_RF | RF_PHI | 4.44 | 0.31 | 5/3 | 1.0000 |
| EXPP\|Z_RF | HET5\|STACK_SERA | -9,75e-03 | 52.68 | 0/9 | 1.0000 |
| EXPP\|ROUTE | RF_PHI | -11.92 | -12.50 | 5/0 | 0.1154 |
| EXPP\|ROUTE | HET5\|STACK_SERA | -10.31 | 22.36 | 0/12 | 0.3340 |
| EXPP\|STACK_SERA | RF_PHI | -30.27 | 1.45 | 2/6 | 0.0209 |
| EXPP\|STACK_SERA | HET5\|STACK_SERA | -41.17 | 64.36 | 0/13 | 0.1255 |
| EXPP\|DESWPHI | RF_PHI | -47.06 | -9.10 | 2/5 | 0.0030 |
| EXPP\|DESWPHI | HET5\|STACK_SERA | -47.98 | 28.97 | 0/13 | 0.0449 |
| EXPP\|MEAN | RF_PHI | -194.11 | 45.01 | 0/11 | 0.0005 |
| EXPP\|MEAN | HET5\|STACK_SERA | -194.49 | 127.27 | 0/16 | 0.0030 |
| RF_PHI | RF | 8.34 | 41.92 | 0/3 | 0.3222 |
| RF_W | RF | 6.54 | 3.50 | 1/2 | 0.0397 |
| REBAGG_B | RF | 2.53 | 10.69 | 1/7 | 1.0000 |

### Up to 500 rows (7)

**HE7-1**

Median MAE ratio of EXPP|Z_KNN compared to RF: 1,4188.

| Reference | SERA gain % | ΔMAE % | P(win) | 95% CI for SERA | Dominates/Dominated | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RF_PHI | -19.78 | -3.28 | 0.0098 | -42.93 to 17.88 | 1/1 | Below threshold |
| EXPP\|STACK_SERA | 19.93 | -27.84 | 0.9990 | 0.53 to 27.48 | 6/0 | Below threshold |
| HET5\|STACK_SERA | -5.20 | 30.45 | 0.3513 | -10.74 to 49.69 | 0/3 | Below threshold |

**HE7-2 · Compatibility grid**

| Pipeline | Median SERA | Median MAE |
| --- | --- | --- |
| EXPM\|PI_KNN | 57.7955 | 0.4697 |
| EXPM\|Z_KNN | 50.2539 | 0.6719 |
| EXPP\|PI_KNN | 55.0487 | 0.6143 |
| EXPP\|Z_KNN | 51.6533 | 0.8011 |

Minor SERA: EXPM|Z_KNN. Minor MAE: EXPM|PI_KNN.

| Pipeline | Reference | SERA % | ΔMAE % | Dominates/Dominated | Holm SERA | Holm MAE |
| --- | --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | EXPM\|Z_KNN | -11.71 | -20.45 | 1/1 | 0.1875 | 0.0938 |
| EXPM\|PI_KNN | EXPP\|PI_KNN | -4.99 | -19.51 | 3/0 | 0.6562 | 0.0938 |
| EXPM\|PI_KNN | EXPP\|Z_KNN | -8.53 | -29.31 | 1/0 | 0.1875 | 0.0938 |
| EXPM\|Z_KNN | EXPP\|PI_KNN | 11.60 | 6.50 | 2/1 | 0.3125 | 0.9375 |
| EXPM\|Z_KNN | EXPP\|Z_KNN | 2.71 | -12.12 | 6/0 | 0.6562 | 0.0938 |
| EXPP\|PI_KNN | EXPP\|Z_KNN | -9.70 | -20.83 | 1/1 | 0.6562 | 0.9375 |

**HE7-3 · Mass KNN against mass RF**

SERA gain -11,90%. ΔMAE -11,80%. Domina/dominado 1/3. Probabilities (KNN, ROPE, RF) 0,0009, 0,0003, 0,9988. Dominant category Z_RF.

**HE7-4 · Local competence and SER-inspired routing**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated |
| --- | --- | --- | --- | --- |
| EXPP\|Z_KNN | EXPP\|DESWPHI | 18.97 | 8.71 | 2/0 |
| EXPP\|Z_KNN | EXPP\|ROUTE | -4.92 | 27.50 | 0/3 |

**HE7-5 · Oracle SERA gains over each pool's stack**

| Pool | Oracle bound | Median gain % | Datasets |
| --- | --- | --- | --- |
| EXPM | l_hard | 65.46 | 7 |
| EXPM | l_conv | 71.83 | 7 |
| EXPP | l_hard | 65.52 | 7 |
| EXPP | l_conv | 73.30 | 7 |
| HET5 | l_hard | 48.90 | 7 |
| HET5 | l_conv | 50.16 | 7 |

**Fallback for global RF per query**

| Pipeline | Fallback queries | Queries | Fraction % |
| --- | --- | --- | --- |
| EXPM\|PI_KNN | 0 | 1278 | 0.0000 |
| EXPM\|Z_KNN | 165 | 1278 | 12.9108 |
| EXPM\|PI_RF | 0 | 1278 | 0.0000 |
| EXPM\|Z_RF | 0 | 1278 | 0.0000 |
| EXPP\|PI_KNN | 14 | 1278 | 1.0955 |
| EXPP\|Z_KNN | 165 | 1278 | 12.9108 |
| EXPP\|PI_RF | 0 | 1278 | 0.0000 |
| EXPP\|Z_RF | 0 | 1278 | 0.0000 |

**Experts discarded by dataset, fold and region**

| Pool | Descartados | Oportunidades | Fraction % |
| --- | --- | --- | --- |
| EXPM | 5 | 105 | 4.76 |
| EXPP | 11 | 105 | 10.48 |

**Descriptive secondary contrasts**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated | Holm SERA |
| --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | RF_PHI | -37.76 | -31.39 | 0/0 | 0.5469 |
| EXPM\|PI_KNN | HET5\|STACK_SERA | -11.73 | -1.25 | 1/3 | 0.8438 |
| EXPM\|Z_KNN | RF_PHI | -17.88 | -19.71 | 2/1 | 1.0000 |
| EXPM\|Z_KNN | HET5\|STACK_SERA | 0.48 | 18.23 | 1/3 | 1.0000 |
| EXPM\|PI_RF | RF_PHI | -34.20 | -35.36 | 0/0 | 0.5469 |
| EXPM\|PI_RF | HET5\|STACK_SERA | -12.86 | -7.09 | 2/1 | 1.0000 |
| EXPM\|Z_RF | RF_PHI | -10.76 | -12.79 | 3/0 | 1.0000 |
| EXPM\|Z_RF | HET5\|STACK_SERA | 15.74 | 27.60 | 1/2 | 1.0000 |
| EXPM\|ROUTE | RF_PHI | -27.72 | -34.94 | 1/0 | 1.0000 |
| EXPM\|ROUTE | HET5\|STACK_SERA | -13.59 | -6.12 | 2/0 | 1.0000 |
| EXPM\|STACK_SERA | RF_PHI | -80.79 | 28.21 | 0/4 | 1.0000 |
| EXPM\|STACK_SERA | HET5\|STACK_SERA | -30.53 | 88.67 | 0/4 | 1.0000 |
| EXPM\|DESWPHI | RF_PHI | -66.47 | -24.83 | 0/0 | 0.5469 |
| EXPM\|DESWPHI | HET5\|STACK_SERA | -53.69 | 7.11 | 0/4 | 1.0000 |
| EXPM\|MEAN | RF_PHI | -188.98 | -6.45 | 0/3 | 0.5469 |
| EXPM\|MEAN | HET5\|STACK_SERA | -91.46 | 30.91 | 0/5 | 0.8438 |
| EXPP\|PI_KNN | RF_PHI | -21.78 | -24.61 | 0/0 | 0.5469 |
| EXPP\|PI_KNN | HET5\|STACK_SERA | -12.81 | 22.68 | 0/3 | 1.0000 |
| EXPP\|Z_KNN | RF_PHI | -19.78 | -3.28 | 1/1 | 1.0000 |
| EXPP\|Z_KNN | HET5\|STACK_SERA | -5.20 | 30.45 | 0/3 | 1.0000 |
| EXPP\|PI_RF | RF_PHI | -22.68 | -22.32 | 0/0 | 0.5469 |
| EXPP\|PI_RF | HET5\|STACK_SERA | 3.07 | 12.27 | 1/3 | 1.0000 |
| EXPP\|Z_RF | RF_PHI | -10.28 | 3.41 | 2/3 | 1.0000 |
| EXPP\|Z_RF | HET5\|STACK_SERA | 15.78 | 50.57 | 0/2 | 1.0000 |
| EXPP\|ROUTE | RF_PHI | -36.22 | -23.87 | 1/0 | 1.0000 |
| EXPP\|ROUTE | HET5\|STACK_SERA | -6.47 | 20.60 | 0/4 | 1.0000 |
| EXPP\|STACK_SERA | RF_PHI | -81.59 | 23.37 | 0/5 | 0.8438 |
| EXPP\|STACK_SERA | HET5\|STACK_SERA | -22.61 | 80.77 | 0/5 | 1.0000 |
| EXPP\|DESWPHI | RF_PHI | -64.20 | -16.10 | 1/1 | 0.8438 |
| EXPP\|DESWPHI | HET5\|STACK_SERA | -50.21 | 20.00 | 0/4 | 1.0000 |
| EXPP\|MEAN | RF_PHI | -155.11 | -1.26 | 0/3 | 0.5469 |
| EXPP\|MEAN | HET5\|STACK_SERA | -93.26 | 33.58 | 0/6 | 1.0000 |
| RF_PHI | RF | 16.82 | 55.56 | 0/1 | 1.0000 |
| RF_W | RF | 6.50 | 3.62 | 0/0 | 0.5469 |
| REBAGG_B | RF | 13.03 | 5.98 | 1/1 | 1.0000 |

### More than 500 rows (11)

**HE7-1**

Median MAE ratio of EXPP|Z_KNN compared to RF: 1,3731.

| Reference | SERA gain % | ΔMAE % | P(win) | 95% CI for SERA | Dominates/Dominated | Result |
| --- | --- | --- | --- | --- | --- | --- |
| RF_PHI | 1.17 | -0.65 | 0.4349 | -9.27 to 7.86 | 5/3 | Below threshold |
| EXPP\|STACK_SERA | 7.54 | 1.73 | 0.8952 | -6.27 to 18.79 | 3/2 | Below threshold |
| HET5\|STACK_SERA | -26.81 | 59.01 | 0.0461 | -43.05 to 16.45 | 0/7 | Below threshold |

**HE7-2 · Compatibility grid**

| Pipeline | Median SERA | Median MAE |
| --- | --- | --- |
| EXPM\|PI_KNN | 57.9607 | 0.3041 |
| EXPM\|Z_KNN | 53.5044 | 0.3771 |
| EXPP\|PI_KNN | 41.1813 | 0.3532 |
| EXPP\|Z_KNN | 48.6844 | 0.4601 |

Minor SERA: EXPP|PI_KNN. Minor MAE: EXPM|PI_KNN.

| Pipeline | Reference | SERA % | ΔMAE % | Dominates/Dominated | Holm SERA | Holm MAE |
| --- | --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | EXPM\|Z_KNN | -8.96 | -9.11 | 0/2 | 0.0059 | 0.0557 |
| EXPM\|PI_KNN | EXPP\|PI_KNN | -26.49 | -11.75 | 0/0 | 0.0059 | 0.0059 |
| EXPM\|PI_KNN | EXPP\|Z_KNN | -22.22 | -24.00 | 0/0 | 0.0059 | 0.0059 |
| EXPM\|Z_KNN | EXPP\|PI_KNN | -15.42 | -9.70 | 1/3 | 0.1660 | 0.4131 |
| EXPM\|Z_KNN | EXPP\|Z_KNN | -10.49 | -16.13 | 0/0 | 0.0059 | 0.0059 |
| EXPP\|PI_KNN | EXPP\|Z_KNN | -2.02 | -6.97 | 4/1 | 0.4648 | 0.1074 |

**HE7-3 · Mass KNN against mass RF**

SERA gain -2,21%. ΔMAE -0,03%. Domina/dominado 1/4. Probabilities (KNN, ROPE, RF) 0,0126, 0,0025, 0,9849. Dominant category Z_RF.

**HE7-4 · Local competence and SER-inspired routing**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated |
| --- | --- | --- | --- | --- |
| EXPP\|Z_KNN | EXPP\|DESWPHI | 27.94 | 11.26 | 2/1 |
| EXPP\|Z_KNN | EXPP\|ROUTE | 3.90 | 10.31 | 1/3 |

**HE7-5 · Oracle SERA gains over each pool's stack**

| Pool | Oracle bound | Median gain % | Datasets |
| --- | --- | --- | --- |
| EXPM | l_hard | 65.35 | 11 |
| EXPM | l_conv | 68.57 | 11 |
| EXPP | l_hard | 57.92 | 11 |
| EXPP | l_conv | 69.17 | 11 |
| HET5 | l_hard | 44.70 | 11 |
| HET5 | l_conv | 48.41 | 11 |

**Fallback for global RF per query**

| Pipeline | Fallback queries | Queries | Fraction % |
| --- | --- | --- | --- |
| EXPM\|PI_KNN | 0 | 35257 | 0.0000 |
| EXPM\|Z_KNN | 2757 | 35257 | 7.8197 |
| EXPM\|PI_RF | 0 | 35257 | 0.0000 |
| EXPM\|Z_RF | 2682 | 35257 | 7.6070 |
| EXPP\|PI_KNN | 0 | 35257 | 0.0000 |
| EXPP\|Z_KNN | 2757 | 35257 | 7.8197 |
| EXPP\|PI_RF | 0 | 35257 | 0.0000 |
| EXPP\|Z_RF | 2682 | 35257 | 7.6070 |

**Experts discarded by dataset, fold and region**

| Pool | Descartados | Oportunidades | Fraction % |
| --- | --- | --- | --- |
| EXPM | 10 | 165 | 6.06 |
| EXPP | 20 | 165 | 12.12 |

**Descriptive secondary contrasts**

| Pipeline | Reference | SERA gain % | ΔMAE % | Dominates/Dominated | Holm SERA |
| --- | --- | --- | --- | --- | --- |
| EXPM\|PI_KNN | RF_PHI | -37.35 | -17.08 | 0/0 | 0.0342 |
| EXPM\|PI_KNN | HET5\|STACK_SERA | -51.00 | 18.14 | 0/11 | 0.0342 |
| EXPM\|Z_KNN | RF_PHI | -10.80 | -12.05 | 0/2 | 0.1504 |
| EXPM\|Z_KNN | HET5\|STACK_SERA | -26.97 | 36.19 | 0/8 | 0.4395 |
| EXPM\|PI_RF | RF_PHI | -9.99 | -24.60 | 1/0 | 0.2598 |
| EXPM\|PI_RF | HET5\|STACK_SERA | -14.96 | 17.34 | 0/10 | 0.0342 |
| EXPM\|Z_RF | RF_PHI | -4.23 | -16.90 | 3/0 | 0.9141 |
| EXPM\|Z_RF | HET5\|STACK_SERA | -28.94 | 32.14 | 0/8 | 0.6982 |
| EXPM\|ROUTE | RF_PHI | -29.99 | -23.79 | 1/0 | 0.0527 |
| EXPM\|ROUTE | HET5\|STACK_SERA | -31.06 | 15.33 | 0/10 | 0.0342 |
| EXPM\|STACK_SERA | RF_PHI | -84.59 | -13.89 | 1/2 | 0.1504 |
| EXPM\|STACK_SERA | HET5\|STACK_SERA | -112.39 | 35.25 | 0/9 | 0.1123 |
| EXPM\|DESWPHI | RF_PHI | -79.77 | -7.99 | 0/2 | 0.0342 |
| EXPM\|DESWPHI | HET5\|STACK_SERA | -98.75 | 29.28 | 0/11 | 0.0342 |
| EXPM\|MEAN | RF_PHI | -469.96 | 37.01 | 0/8 | 0.0342 |
| EXPM\|MEAN | HET5\|STACK_SERA | -746.20 | 139.59 | 0/11 | 0.0342 |
| EXPP\|PI_KNN | RF_PHI | -3.81 | -5.10 | 3/1 | 0.9141 |
| EXPP\|PI_KNN | HET5\|STACK_SERA | -29.55 | 45.40 | 0/8 | 0.5156 |
| EXPP\|Z_KNN | RF_PHI | 1.17 | -0.65 | 5/3 | 0.9141 |
| EXPP\|Z_KNN | HET5\|STACK_SERA | -26.81 | 59.01 | 0/7 | 0.9141 |
| EXPP\|PI_RF | RF_PHI | 4.63 | -8.20 | 6/0 | 0.9141 |
| EXPP\|PI_RF | HET5\|STACK_SERA | -12.25 | 37.04 | 0/7 | 0.9141 |
| EXPP\|Z_RF | RF_PHI | 5.57 | -0.47 | 3/0 | 0.4395 |
| EXPP\|Z_RF | HET5\|STACK_SERA | -28.49 | 60.63 | 0/7 | 0.9141 |
| EXPP\|ROUTE | RF_PHI | -7.25 | -10.53 | 4/0 | 0.7412 |
| EXPP\|ROUTE | HET5\|STACK_SERA | -29.64 | 35.95 | 0/8 | 0.6982 |
| EXPP\|STACK_SERA | RF_PHI | -21.26 | -3.31 | 2/1 | 0.5879 |
| EXPP\|STACK_SERA | HET5\|STACK_SERA | -54.70 | 52.90 | 0/8 | 0.5156 |
| EXPP\|DESWPHI | RF_PHI | -44.41 | -3.12 | 1/4 | 0.0703 |
| EXPP\|DESWPHI | HET5\|STACK_SERA | -45.75 | 42.92 | 0/9 | 0.1953 |
| EXPP\|MEAN | RF_PHI | -454.87 | 48.01 | 0/8 | 0.0527 |
| EXPP\|MEAN | HET5\|STACK_SERA | -718.91 | 164.98 | 0/10 | 0.0527 |
| RF_PHI | RF | 6.12 | 30.79 | 0/2 | 0.9141 |
| RF_W | RF | 6.59 | 3.38 | 1/2 | 0.7412 |
| REBAGG_B | RF | -10.30 | 10.98 | 0/6 | 0.9141 |

## Audit and duration

SHA-256 of the development section before the held-out cohort: `2102f96d82232ea02e8ecf25dae648b5ed744b5e8c68a0bbb39c0818267ba01c`.

The audit checked lines, targets and relevance of E4 and E6, archived predictions of the two HET5 controls, reconstructed metrics, weights and ordering of the ceilings.

| Stage | Seconds |
| --- | --- |
| pilot_a | 99.1 |
| pilot_b | 138.6 |
| pilot_estimate_development_base | 4434.9 |
| development_base | 1461.0 |
| development_analysis | 1.2 |
| holdout_base | 351.5 |
| holdout_analysis | 1.0 |

## Reproduction

In the registered environment, from the project root.

    python -m unittest discover -s tests
    python e7_relevance_experts.py register --protocol validation/e7_protocol_before_run.json
    saida=results/e7_repro
    python e7_relevance_experts.py pilot --protocol validation/e7_protocol_before_run.json --output "$saida"
    python e7_relevance_experts.py development --protocol validation/e7_protocol_before_run.json --output "$saida"
    python e7_analysis.py development --protocol validation/e7_protocol_before_run.json --output "$saida"
    python e7_relevance_experts.py holdout --protocol validation/e7_protocol_before_run.json --output "$saida"
    python e7_analysis.py report --protocol validation/e7_protocol_before_run.json --output "$saida"
