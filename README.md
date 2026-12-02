# Learned selection for imbalanced regression

This artifact contains the code and archived results for experiments on per-query ensemble selection and per-dataset pipeline recommendation. The primary metrics are SERA (squared error relevance area) and MAE (mean absolute error).

## Run the notebook in Colab

1. In the [anonymous mirror](https://anonymous.4open.science/r/learned-selection-imbalanced-regression-E2A6/), open [00_START_HERE.ipynb](00_START_HERE.ipynb) and select **Download file**.
2. In Google Colab, select **File → Upload notebook** and open the downloaded file.
3. Select **Runtime → Run all**. The first cell downloads and extracts the full repository into the session, then verifies the files against its checksum manifest.

If the full repository is already available in the runtime, set `PROJECT_DIR` in the first cell to the folder containing `SHA256_MASTER`. To work locally, use the mirror's **ZIP** button to download the repository, extract it, and open the notebook from the extracted folder.

The notebook walks through V1–V6 and E1–E9, including E2b and the experimental revisions. The default workflow reads the archived evidence and recomputes the reported summaries.

## Reproduce locally

Verification uses Python 3.11 or newer and the standard library. From the repository root, run:

```bash
python3 reproduzir_entrega.py verify
```

The command checks file integrity, the E4 recommendations, the E6/E7 contrasts, and the E8/E9 summaries across 605 folds. To regenerate the tables and figures and run the synthetic E2b and E4 tests, use Python 3.11.18 and the pinned dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduzir_entrega.py reproduce --output reproduction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v
```

Recompute the E4 ranking diagnostics from the included CSVs:

```bash
PYTHONPATH=src python src/compute_e4_diagnostics.py \
  --results historico/results/e4_2026-11-26_r2 \
  --protocol protocolos/e4_r2_protocol_before_run.json \
  --output-dir e4_diagnostics
```

## Repository contents

| Directory | Contents |
| --- | --- |
| [src/](src/) | Experiment implementations and analysis scripts |
| [protocolos/](protocolos/) | Frozen protocols, dataset inventory, and family map |
| [data/](data/) | Fold- or dataset-level aggregate losses and diagnostics |
| [historico/](historico/) | Historical notebooks, reports, and experiment records |
| [paper/](paper/) | LaTeX tables and macros checked by the reproduction workflow |

Archived data, protocols, run identifiers, and checksum-bound experiment code retain their original names and contents. The historical notebooks keep their embedded engines so they can read the original run records. Checksums in historical run receipts refer to the original run records. `SHA256_MASTER` and `SHA256SUMS` verify the files distributed in this repository.

## Audit against the original archive

The original archive contains the observations, per-query predictions, and caches required for retraining. The [prediction manifest](data/predictions_manifest.csv) records their paths and checksums. Given access to the archive, use its root directory, which contains `results/`, `validation/`, `diagnostics/e1/`, and `data/meta_ir/`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduzir_entrega.py audit \
  --archive /path/to/experiment_archive --output audit
```

The historical inner OOF banks for E6/E7 are unavailable. The repository supports verification of aggregate results for both rounds. The 18 revisited datasets were evaluated previously and share three families with the development cohort.

## Dataset sources

The early rounds use Juscimara Avelino's [imbalancedRegression](https://github.com/JusciAvelino/imbalancedRegression) datasets at the revision recorded in the notebook. The larger cohort uses the [Meta-IR](https://github.com/JusciAvelino/Meta-IR) catalog by Avelino, Cavalcanti, and Cruz. The [E4 protocol](protocolos/e4_r2_protocol_before_run.json) records the catalog revision and evaluation design.
