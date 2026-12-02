# Selective correction with MAE tolerance

The project question is whether a query correction reduces the SERA of a
static ensemble within a predefined MAE increase tolerance
general. The experiment uses the 30 datasets, the five folds grouped and the seed 101
from V5. The two variants reuse the four frozen regressors and train
only the meta-model within each dataset.

## Protocol

For each query, the static ensemble produces the anchor.
corrected runs half the distance between anchor and forecast WERCS.
The meta-model estimates two paired effects of correction.

- The benefit is the expected reduction in the contribution to the climbing SERA.
- The cost is the expected increase in absolute error, divided by the scale of the
  A negative cost indicates absolute error reduction.

V6.0 learns the effects directly from multi-output Ridge. V6.1 preserves
the same architecture and factor targets by magnitude and direction of correction.
With standard residue `r = (y − âncora) / escala` and displacement
`d = (corrigida − âncora) / escala`, the benefit is
`d × φ(y) × (2r − d)`. The cost is `|d| × taxa`, with a rate between −1 and 1.
Thus, both the predicted effects are zero when the correction is zero and the
the predicted cost respects the triangle inequality bound.

Targets and meta-training signals use out-of-sample predictions, weights
and estimated relevance without the fold of the query, and historical with double
exclusion. Internal validation chooses the λ weight of the cost in the rule
`predicted benefit − λ × predicted cost > 0`. The selected rule
maximizes the reduction of SERA in this validation within a tolerance
Exploratory of **+1% of general MAE facing static anchor**. Validation
can choose to keep anchor for all queries. Tolerance is
measured again in the outer test.

The primary contrast compares the selective rule with the best correction
fixed** chosen in a grid of intensities, including zero, in the same
validation and under the same tolerance. Ablations include fixed correction
with the same 0,5 intensity and selective rule that uses only SERA
(λ = 0). The original V5 and Random Forest give context.
test target to choose between anchor and 0,5 correction and measure
only the retrospective space of this choice.

## Exploratory results

The two executions completed **150 folds and 1.200 reviews each**.
Folds are summarized within each dataset. A win requires SERA
less than the best fixed correction. The exploratory practical criterion
requires relative reduction of SERA of at least 2% and MAE within the
+1% tolerance against anchor.

| Selective variant | Wins / ties / losses | Median SERA gain | Datasets within MAE cap | Wins with ≥ 2% gain and MAE within cap |
| --- | ---: | ---: | ---: | ---: |
| V6.0 · direct effects | 15 / 2 / 13 | 0.034% | 27/30 | 2/30 |
| V6.1 · factored effects | 19 / 2 / 9 | 0.199% | 28/30 | 8/30 |

V6.1 improved SERA in 22 datasets in front of static anchor, with
Average 0,336% gain. Faced with V6.0, he won 22 wins, two draws
and six losses, with a median gain of 0,461%.
anchor and references V5 and RF were identical in both executions.

In V6.1, the selective SERA only respected the tolerance of MAE in 19
datasets and the selective with cost respected in 28. External violations
decreased from 46 to 17 of 150 folds. The best fixed correction violated
the limit in 29 folds and respected it in 24 datasets. In the result by dataset,
the two violations of the selective rule with cost were in `pdgfr`.
(+2,11%) e `triazines` (+1,86%).

The exploratory interval of 95% of median family gain, calculated
by bootstrap on the 27 minimum families, it was **−0,001% to +1,217%**
in the primary comparison of V6.1. The overall median gain was below
of the practical threshold of 2%. The oracle with the same intensity obtained
3,93% median reduction of SERA on anchor.

For the discipline, the result supports an analysis of the commitment between
SERA gain and worsening of MAE. Factoring improves descriptively
results of the direct version, with concentrated gains in part of the datasets.
V6.1 resulted from the diagnosis of V6.0 and was evaluated in the same datasets and
with a seed. A claim of superiority for IJCNN depends on
replication with frozen protocol and independent datasets.

## Reproduzir

Use Python for the project with NumPy, pandas, SciPy, scikit-learn and resreg.
The protocols in the results folders record the actual versions, the
hash of the implementation used and hash of the source protocol.
Use the full V5 file, which contains `traces.npz` in each fold.

```bash
python -m unittest discover -s tests -p 'test_v6.py' -v

python meta_des_v6.py \
  --source results/colab_v5_2026-11-22/full \
  --output results/v6_0_repro \
  --effect-model direct

python meta_des_v6.py \
  --source results/colab_v5_2026-11-22/full \
  --output results/v6_1_repro \
  --effect-model factorized
```

Each execution folder saves protocol, summary, metrics per fold and
by dataset, aggregate comparisons and dataset paired differences.
The original outputs are in [V6.0](../results/v6_0_cache/comparisons.csv)
e [V6.1](../results/v6_1_cache/comparisons.csv).
