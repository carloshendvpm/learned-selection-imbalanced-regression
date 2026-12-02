# E5 · Recommendation with a family-calibrated margin

Exploratory reanalysis of 103 E4 development datasets from 44 families across 515 folds. The 18 held-out E4 datasets were excluded. E5 reads the previously audited E4 meta-features and losses.

## Decision rule and validation

The default is HET5|STRETCH. A multi-output Ridge model estimates each candidate's log-SERA difference from the default. Meta-training summarizes folds by dataset and assigns equal total weight to each family. The model scores each held-out fold using meta-features from its training set. Log differences are converted to percentage scores.

In each outer split, five inner splits exclude whole families to produce out-of-fit scores. Select a margin from the registered grid using realized mean gain with equal weight per family. Keeping the default for all cases is also a grid option. Ties favor the larger margin. Switch only when the best candidate's score strictly exceeds the margin.

## Out-of-family results

Dataset-level gain compares the sum of SERA across folds with the corresponding sum for the default. The primary summary is the equally weighted mean of the family gains. The 95% CI resamples family means. The dataset median is reported separately.

| Rule | Mean across families | 95% CI | Dataset median | Wins / ties / losses | Datasets with deterioration ≥ 5% | Datasets with a switch | Median ΔMAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DEFAULT | 0.00% | [0.00%; 0.00%] | 0.00% | 0/103/0 | 0 | 0 | 0.00% |
| PAIR_NO_MARGIN | 9.93% | [0.45%; 21.03%] | -1.16% | 23/23/57 | 37 | 80 | -2.27% |
| PAIR_GUARDED | 8.77% | [0.30%; 18.50%] | 0.00% | 18/44/41 | 29 | 59 | 0.00% |
| E4_META_PERF | 9.04% | [0.42%; 18.84%] | 0.00% | 29/31/43 | 26 | 72 | 0.00% |

PAIR_NO_MARGIN uses the same Ridge model and switches whenever the score exceeds zero. E4_META_PERF is the original E4 recommendation and provides context. Comparing the two PAIR rules isolates the margin.

The margin changed mean family-level gain by -1.16 pp versus the rule without a margin, with a 95% CI from -6.67 to 2.60 pp.

Calibration selected the always-default policy for 0 of the 44 outer families. The CSVs record scores, per-fold choices, the calibration path, and gains by dataset and family.

E5 was motivated by findings on these same datasets. Family-level validation protects fitting of the rule. Testing the exploratory hypothesis requires evaluation on new families.

## Reproduction

From the project root, use the Python environment registered in the protocol and a new folder for output.

    python e5_guarded.py register --protocol validation/e5_guarded_r2_protocol.json
    python e5_guarded.py run --protocol validation/e5_guarded_r2_protocol.json --output results/e5_guarded_repro
    python -m unittest discover -s tests -p 'test_e5_guarded.py'

## Margins, extreme losses, and audit

| Margem prevista | External households |
| ---: | ---: |
| 7.5% | 1 |
| 10% | 2 |
| 15% | 5 |
| 20% | 7 |
| 30% | 27 |
| 50% | 2 |

The median of the family means was 0.00%. The worst dataset was QSAR-TID-12536. The rule switched in all five folds and SERA increased by 157.29% relative to the default. Calibration optimized mean gain over families. Fewer losses of 5% can still coexist with an extreme loss.

The first run stopped before saving results because of the index name during export. The r2 protocol was registered after the fix, with the same analytical criteria. All 77 tests passed. The audit checked 2,060 losses against the E4 cache, the strict switching condition, and the family splits. A rerun reproduced six outputs byte for byte before this verification appendix was added.

[Verification and hashes](verification.json) · [Scorres per fold](decisions_by_fold.csv) · [Calibration Margins](calibration_by_family.csv) · [Register of Divisions](training_ledger.json)]
