# Como reproduzir o E4

Run at the repository root with frozen Python environment. The protocol
records Python 3.11.18 and the effective versions of NumPy, Pandas, SciPy and
The previous tests also use resreg and Matplotlib.

## Check the data and run tests

    uv venv --seed --python 3.11.18 .venv-e4
    source .venv-e4/bin/activate
    python -m pip install numpy==2.4.6 pandas==2.3.3 scipy==1.17.1 scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl==3.8.0 resreg==0.2 matplotlib==3.11.2
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    curl --fail --location --output /tmp/meta-ir-e4.zip https://codeload.github.com/JusciAvelino/Meta-IR/zip/312c3924f00248e91aff3589a1751990f41a4900
    python e4_des_recommendation.py prepare --snapshot /tmp/meta-ir-e4.zip
    python -m unittest discover -s tests

Preparation command confirms commit, signature of ZIP and list
The manifest records an SHA-256 per CSV.

## Pilot and development

Use separate playback directories. The two scientific outputs of
Pilot must be identical byte to byte. The times are recorded separately.

    out=results/e4_repro
    pilot=validation/e4_repro_pilot.json
    protocol=validation/e4_repro_protocol.json
    python e4_des_recommendation.py freeze --protocol "$pilot"
    python e4_des_recommendation.py base --phase pilot --jobs 1 --protocol "$pilot" --output "$out/pilot_a" --timing "$out/pilot_a_timing.json"
    python e4_des_recommendation.py base --phase pilot --jobs 1 --protocol "$pilot" --output "$out/pilot_b" --timing "$out/pilot_b_timing.json"
    python e4_meta.py check-pilot --first "$out/pilot_a" --second "$out/pilot_b" --timing "$out/pilot_a_timing.json" --estimate "$out/pilot_estimate.json"
    python e4_des_recommendation.py freeze --protocol "$protocol" --pilot-estimate "$out/pilot_estimate.json" --cut 0
    python e4_des_recommendation.py base --phase development --protocol "$protocol" --output "$out" --timing "$out/base_timing.json"
    python e4_meta.py development --protocol "$protocol" --output "$out"

The dataset phase resumes valid checkspoints in the same directory and rebuilds the
CSV metrics from saved predictions. Environment and hashes
To register a new experiment,
use a new path with the freezer subcommand and pass the pilot JSON
by --pilot-estimate before calculating external metrics. The 0 cut reproduces the 18 pipelines of the final experiment.

## Reserved cohort and report

After completing the development round and auditing, turn the cohort
reserved once in the playback directory.

    python e4_meta.py holdout --protocol "$protocol" --output "$out"
    python e4_meta.py report --protocol "$protocol" --output "$out"

Training history is in training_ledger.json. The round of
development excludes the whole family.
meta-model uses all datasets development, as recorded,
and the summary identifies families in common.
