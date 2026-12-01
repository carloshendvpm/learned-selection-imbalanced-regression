# Executado após a rodada primária; análise de sensibilidade registrada por integridade dos dados.
from pathlib import Path
from io import BytesIO
from urllib.request import urlopen
import hashlib, json, shutil, zipfile
import numpy as np
import pandas as pd
from google.colab import files

uci_url = 'https://archive.ics.uci.edu/static/public/291/airfoil%2Bself%2Bnoise.zip'
raw = urlopen(uci_url, timeout=60).read()
z = zipfile.ZipFile(BytesIO(raw))
source = z.read(next(name for name in z.namelist() if name.endswith('.dat')))
canonical = pd.read_csv(BytesIO(source), sep=chr(9), header=None)
benchmark = pd.read_csv(next(path for path in paths if path.stem == 'airfoild'))
assert np.allclose(canonical.iloc[:, :5], benchmark.iloc[:, 1:])
ratio = benchmark.iloc[:, 0].to_numpy() / canonical.iloc[:, 5].to_numpy()
audit = {'source_url': uci_url, 'sha256': hashlib.sha256(raw).hexdigest(),
         'features_match_rowwise': True, 'n': len(benchmark),
         'target_ratio_1': int(np.isclose(ratio, 1).sum()),
         'target_ratio_1000': int(np.isclose(ratio, 1000).sum()),
         'other_ratios': int((~np.isclose(ratio, 1) & ~np.isclose(ratio, 1000)).sum()),
         'scope': 'Sensibilidade por integridade; análise primária dos 30 datasets originais preservada.'}
base.atomic_json(OUTPUT / 'uci_airfoil_audit.json', audit)
(OUTPUT / 'uci_airfoil_original.zip').write_bytes(raw)
print('AUDITORIA AIRFOIL:', audit, flush=True)

# Mesmas predições: apenas análise secundária sem a base inconsistente.
clean = OUTPUT / 'sensitivity_without_airfoild'
clean.mkdir(exist_ok=True)
base.atomic_json(clean / 'scope.json', {'excluded': ['airfoild'], 'reason': audit})
v2.write_summaries(clean, results[results.dataset != 'airfoild'], [], [])
print('Sensibilidade: comparações nas outras 29 bases gravadas.', flush=True)

# Dataset original da UCI: 5 folds adicionais, mesmos parâmetros congelados.
sensitivity = OUTPUT / 'sensitivity_uci_airfoil'
sensitivity.mkdir(exist_ok=True)
corrected = benchmark.copy()
corrected.iloc[:, 0] = canonical.iloc[:, 5].to_numpy()
corrected_path = sensitivity / 'airfoild_uci.csv'
corrected.to_csv(corrected_path, index=False)
base.atomic_json(sensitivity / 'source.json', audit)
corrected_results, corrected_failures = v2.run_suite([corrected_path], sensitivity, CONFIG)
assert not corrected_failures
print('AIRFOIL UCI: 5 folds concluídos.', flush=True)
print(corrected_results.groupby('method')[['sera_scaled', 'mae', 'mae_rare']].mean().to_string())

source_folder = OUTPUT / 'benchmark_source_data'
source_folder.mkdir(exist_ok=True)
for path in paths:
    shutil.copy2(path, source_folder / path.name)
import postprocess_v2, verify_v2
verify_v2.verify(OUTPUT, source_folder)
verify_v2.verify(sensitivity, sensitivity)
postprocess_v2.postprocess(OUTPUT)
for name in ['meta_des_experiments.py', 'meta_des_v2.py', 'analyze_v2.py', 'postprocess_v2.py', 'verify_v2.py']:
    shutil.copy2(name, OUTPUT / name)
archive = shutil.make_archive('/content/meta_des_v2_viability_results', 'zip', root_dir=OUTPUT)
print('ZIP:', archive, flush=True)
print('SHA256:', hashlib.sha256(Path(archive).read_bytes()).hexdigest(), flush=True)
files.download(archive)
