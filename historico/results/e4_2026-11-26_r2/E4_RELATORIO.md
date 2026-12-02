# E4 · Pipeline recommendation for imbalanced regression

The unit of meta-learning is the dataset. Each recommendation uses only outer-training meta-features for that fold. Each development meta-model excludes the entire family of the evaluated task.

MLRS-PDS recommends dynamic selection pipelines for classification. Meta-IR recommends pipelines for imbalanced regression. E4 combines these questions and includes static and post-processing controls in the same portfolio. [MLRS-PDS](https://arxiv.org/abs/2407.07528) · [Meta-IR](https://arxiv.org/abs/2507.11901)

## Cohort and execution

- Development datasets remaining before cuts: 103. Scheduled: 103. Evaluated: 103 in 44 families, including 27 examined previously.
- Pre-round exclusions: {'eligible': 103, 'fewer_than_100_finite_targets': 85, 'reserved_holdout': 18, 'fewer_than_5_rare': 12}. Budget cut: 0.
- Development: 9,270 reconstructed metrics and 0 recorded failures. Base level: 9.78 min. Meta-level: 1.78 min. Both used 7 workers.
- Protocol: e4_r2_protocol_before_run.json. Snapshot SHA-256: a6bacb68b34c60893c365ad0f66b2792593efdb314849238c1ef88edd0b7e3b0.

## Development hypotheses

| Hypothesis | Measure | Criterion | Result |
| --- | --- | --- | --- |
| H1 | HET5\|STRETCH wins on 48/103 (46.60%) | Below 50% | Passed |
| H2 | Median gain 6.16%, P(win) 1.000, CI [-0.27%; 8.14%] | Gain ≥ 1%, P(win) ≥ 0.90, and lower CI bound > 0 | Did not pass |
| H3 | Median regret reduction 1.14 pp, P(win) 0.999 | Reduction > 0 and P(win) ≥ 0.90 | Passed |

## Development comparisons

| Subset | Method | Reference | n | Median gain | Wins / ties / losses | P(win) | 95% CI per family | Holm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | META_PERF | BEST_AVG | 103 | 6.16% | 76/0/27 | 1.000 | [-0.27%; 8.14%] | — |
| all | META_PERF | MAJORITY | 103 | 0.00% | 29/31/43 | 0.063 | [0.00%; 0.00%] | 0.235 |
| all | META_PERF | RF | 103 | 8.89% | 77/0/26 | 1.000 | [2.10%; 15.95%] | 0.000 |
| all | META_PERF | RANDOM | 103 | 12.43% | 95/0/8 | 1.000 | [9.90%; 24.51%] | — |
| all | META_PERF | ORACLE | 103 | -4.22% | 6/19/78 | 0.000 | [-9.57%; -1.52%] | — |
| all | META_CLF | BEST_AVG | 103 | 7.87% | 77/0/26 | 1.000 | [0.28%; 9.08%] | 0.000 |
| all | META_CLF | MAJORITY | 103 | 0.00% | 27/49/27 | 0.278 | [0.00%; 0.00%] | 0.833 |
| all | META_CLF | RF | 103 | 9.90% | 79/0/24 | 1.000 | [3.34%; 20.71%] | 0.000 |
| all | META_CLF | RANDOM | 103 | 14.85% | 96/0/7 | 1.000 | [11.07%; 28.34%] | — |
| all | META_CLF | ORACLE | 103 | -1.63% | 6/38/59 | 0.000 | [-4.48%; 0.00%] | — |
| not_examined | META_PERF | BEST_AVG | 76 | 8.37% | 61/0/15 | 1.000 | [0.93%; 9.65%] | — |
| not_examined | META_PERF | MAJORITY | 76 | 0.00% | 19/21/36 | 0.004 | [0.00%; 0.00%] | 0.009 |
| not_examined | META_PERF | RF | 76 | 8.90% | 58/0/18 | 1.000 | [1.62%; 18.72%] | 0.000 |
| not_examined | META_PERF | RANDOM | 76 | 11.65% | 72/0/4 | 1.000 | [7.34%; 18.32%] | — |
| not_examined | META_PERF | ORACLE | 76 | -4.02% | 6/14/56 | 0.000 | [-11.43%; 0.00%] | — |
| not_examined | META_CLF | BEST_AVG | 76 | 8.64% | 61/0/15 | 1.000 | [0.91%; 9.08%] | 0.000 |
| not_examined | META_CLF | MAJORITY | 76 | 0.00% | 16/37/23 | 0.023 | [0.00%; 0.00%] | 0.096 |
| not_examined | META_CLF | RF | 76 | 10.29% | 60/0/16 | 1.000 | [2.23%; 23.69%] | 0.000 |
| not_examined | META_CLF | RANDOM | 76 | 14.16% | 72/0/4 | 1.000 | [7.92%; 25.01%] | — |
| not_examined | META_CLF | ORACLE | 76 | -1.66% | 6/26/44 | 0.000 | [-5.57%; 0.00%] | — |
| examined | META_PERF | BEST_AVG | 27 | 0.48% | 15/0/12 | 0.709 | [-4.65%; 11.42%] | — |
| examined | META_PERF | MAJORITY | 27 | 0.00% | 10/10/7 | 0.832 | [0.00%; 1.75%] | 0.380 |
| examined | META_PERF | RF | 27 | 5.76% | 19/0/8 | 0.948 | [1.01%; 17.27%] | 0.317 |
| examined | META_PERF | RANDOM | 27 | 16.89% | 23/0/4 | 0.984 | [9.93%; 28.72%] | — |
| examined | META_PERF | ORACLE | 27 | -5.90% | 0/5/22 | 0.000 | [-12.59%; -1.42%] | — |
| examined | META_CLF | BEST_AVG | 27 | 4.30% | 16/0/11 | 0.842 | [-7.67%; 19.71%] | 0.380 |
| examined | META_CLF | MAJORITY | 27 | 0.00% | 11/12/4 | 0.809 | [0.00%; 14.20%] | 0.108 |
| examined | META_CLF | RF | 27 | 7.73% | 19/0/8 | 0.973 | [1.40%; 20.80%] | 0.262 |
| examined | META_CLF | RANDOM | 27 | 23.17% | 24/0/3 | 0.998 | [11.41%; 37.00%] | — |
| examined | META_CLF | ORACLE | 27 | -1.52% | 0/12/15 | 0.000 | [-10.77%; 0.00%] | — |

The CI resamples family means with equal weight. The Benavoli probability uses a ROPE of ±0.5 percentage points. Holm adjustment applies to the registered secondary comparisons within each subset. The descriptive oracle selects one fixed pipeline per dataset. A recommender that switches pipelines across folds can outperform it. RANDOM uses the expected loss of a uniform choice.

RF and Bagging member competence is estimated by pool position using fixed seeds. Trees fitted in different folds occupy corresponding positions, with different training data and tree structures.

## Held-out cohort

This cohort has 18 datasets in 11 families. The base level took 3.33 min.
The meta-model was fitted on all development datasets. QSAR, cpu, and friedman also occur in development.

| Subset | Method | Reference | n | Median gain | Wins / ties / losses | P(win) | 95% CI per family | Holm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | META_PERF | BEST_AVG | 18 | 5.22% | 11/0/7 | 0.664 | [-10.78%; 6.65%] | — |
| all | META_PERF | MAJORITY | 18 | 0.00% | 2/12/4 | 0.041 | [-4.55%; 0.00%] | 0.875 |
| all | META_PERF | RF | 18 | 12.38% | 14/0/4 | 0.990 | [2.97%; 19.35%] | 0.121 |
| all | META_PERF | RANDOM | 18 | 17.36% | 16/0/2 | 0.999 | [9.65%; 28.51%] | — |
| all | META_PERF | ORACLE | 18 | -0.47% | 0/9/9 | 0.000 | [-11.44%; 0.00%] | — |
| all | META_CLF | BEST_AVG | 18 | 4.35% | 13/0/5 | 0.888 | [-3.28%; 5.33%] | 0.794 |
| all | META_CLF | MAJORITY | 18 | 0.00% | 1/14/3 | 0.008 | [-4.55%; 0.00%] | 0.875 |
| all | META_CLF | RF | 18 | 10.29% | 15/0/3 | 0.999 | [3.18%; 14.33%] | 0.028 |
| all | META_CLF | RANDOM | 18 | 19.80% | 17/0/1 | 1.000 | [9.65%; 25.67%] | — |
| all | META_CLF | ORACLE | 18 | 0.00% | 0/10/8 | 0.000 | [-12.04%; 0.00%] | — |
| not_examined | META_PERF | BEST_AVG | 18 | 5.22% | 11/0/7 | 0.664 | [-10.78%; 6.65%] | — |
| not_examined | META_PERF | MAJORITY | 18 | 0.00% | 2/12/4 | 0.041 | [-4.55%; 0.00%] | 0.875 |
| not_examined | META_PERF | RF | 18 | 12.38% | 14/0/4 | 0.990 | [2.97%; 19.35%] | 0.121 |
| not_examined | META_PERF | RANDOM | 18 | 17.36% | 16/0/2 | 0.999 | [9.65%; 28.51%] | — |
| not_examined | META_PERF | ORACLE | 18 | -0.47% | 0/9/9 | 0.000 | [-11.44%; 0.00%] | — |
| not_examined | META_CLF | BEST_AVG | 18 | 4.35% | 13/0/5 | 0.888 | [-3.28%; 5.33%] | 0.794 |
| not_examined | META_CLF | MAJORITY | 18 | 0.00% | 1/14/3 | 0.008 | [-4.55%; 0.00%] | 0.875 |
| not_examined | META_CLF | RF | 18 | 10.29% | 15/0/3 | 0.999 | [3.18%; 14.33%] | 0.028 |
| not_examined | META_CLF | RANDOM | 18 | 19.80% | 17/0/1 | 1.000 | [9.65%; 25.67%] | — |
| not_examined | META_CLF | ORACLE | 18 | 0.00% | 0/10/8 | 0.000 | [-12.04%; 0.00%] | — |

H1 above pertains to development. In this cohort, H2 and H3 are reported with the same criteria and intervals, using fewer families.

## Held-out results

H2 yielded a median gain of 5.22% over BEST_AVG, P(win) of 0.664, and a CI from -10.78% to 6.65%. H3 reduced regret by 1.46 percentage points, with P(win) of 0.855. Both fell short of the criteria in the held-out cohort.

## Audit and reproduction

All 71 tests passed and the two pilot runs matched across 15 files. The audit checked 9,270 development evaluations and 1,620 held-out evaluations. The original run ended because the meta-level record could not be written. The final r2 run repeated all calculations under a new protocol. The portfolio of 18 pipelines fit the budget. The r2 base and meta-level stages took 15.04 min of wall-clock time, excluding the pilots.

[Replay Commands](E4_REPRODUCAO.md) · [Verification](verification_summary.json)]
