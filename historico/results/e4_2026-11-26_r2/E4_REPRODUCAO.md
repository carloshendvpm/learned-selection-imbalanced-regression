# Como reproduzir o E4

Execute na raiz do repositório com o ambiente Python congelado. O protocolo
registra Python 3.11.18 e as versões efetivas de NumPy, pandas, SciPy e
scikit-learn. Os testes anteriores também usam resreg e Matplotlib.

## Conferir os dados e testar

    uv venv --seed --python 3.11.18 .venv-e4
    source .venv-e4/bin/activate
    python -m pip install numpy==2.4.6 pandas==2.3.3 scipy==1.17.1 scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl==3.8.0 resreg==0.2 matplotlib==3.11.2
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    curl --fail --location --output /tmp/meta-ir-e4.zip https://codeload.github.com/JusciAvelino/Meta-IR/zip/312c3924f00248e91aff3589a1751990f41a4900
    python e4_des_recommendation.py prepare --snapshot /tmp/meta-ir-e4.zip
    python -m unittest discover -s tests

O comando de preparação confirma o commit, a assinatura do ZIP e a lista
reservada. O manifesto registra um SHA-256 por CSV.

## Piloto e desenvolvimento

Use diretórios de reprodução separados. As duas saídas científicas do
piloto devem ser idênticas byte a byte. Os tempos são gravados à parte.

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

A fase base retoma checkpoints válidos no mesmo diretório e recompõe o
CSV de métricas a partir das predições salvas. O ambiente e os hashes
precisam corresponder ao registro. Para registrar um experimento novo,
use um caminho novo com o subcomando freeze e passe o JSON do piloto
por --pilot-estimate antes de calcular as métricas externas. O corte 0 reproduz os 18 pipelines do experimento final.

## Coorte reservada e relatório

Após concluir a rodada de desenvolvimento e a auditoria, rode a coorte
reservada uma vez no diretório de reprodução.

    python e4_meta.py holdout --protocol "$protocol" --output "$out"
    python e4_meta.py report --protocol "$protocol" --output "$out"

O histórico de treino fica em training_ledger.json. A rodada de
desenvolvimento exclui a família inteira. Na avaliação reservada, o
meta-modelo usa todas as bases de desenvolvimento, conforme registrado,
e o resumo identifica famílias em comum.
