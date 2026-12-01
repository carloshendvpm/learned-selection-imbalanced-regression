"""Compare fixed and query-dependent HET5 stacks with one shared SERA objective."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from e2_analysis import family_interval
import e4_des_recommendation as e4
import e6_heterogeneous as e6
from e6_meta import relative
import e7_relevance_experts as e7


ROOT = Path(__file__).resolve().parent
E7_PROTOCOL = ROOT / "validation/e7_protocol_before_run.json"
E4_PROTOCOL = ROOT / "validation/e4_r2_protocol_before_run.json"
PROTOCOL = ROOT / "validation/e8_same_objective_protocol.json"
MEMBERS = tuple(f"member:HET5:{name}" for name in e7.HET_MEMBERS)
FIXED, REGIONAL = "stack_fixo", "stack_regional"
PENALTY = 1e-6
COHORTS = ("development", "holdout")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol_payload():
    e4_spec = e4.check_protocol(E4_PROTOCOL)
    e6_spec, e7_spec = (read_json(path) for path in (e6.PROTOCOL, E7_PROTOCOL))
    shared_keys = ("seed", "outer_splits", "inner_ooF_splits", *COHORTS, "family_map")
    for key in shared_keys:
        if not e4_spec[key] == e6_spec[key] == e7_spec[key]:
            raise ValueError(f"Protocolos históricos divergem em {key}.")
    if e7_spec["e6_protocol_sha256"] != e4.sha(e6.PROTOCOL):
        raise ValueError("O vínculo entre os protocolos de E6 e E7 diverge.")
    sources = (
        "e8_same_objective.py", "e4_des_recommendation.py", "meta_des_experiments.py",
        "meta_des_v4.py", "e6_heterogeneous.py", "e7_relevance_experts.py", "e6_meta.py",
        "e2_analysis.py", "tests/test_e8_same_objective.py",
    )
    return {
        "experiment": "E8",
        "status": "exploratório pós-hoc",
        "question": "O stacking ganha ao permitir que os pesos dependam da região da consulta, sob o mesmo objetivo?",
        "fixed": "Um vetor convexo por dobra, ajustado em todo o OOF.",
        "regional": "Dois vetores convexos por dobra, separados pela mediana do primeiro componente principal de X.",
        "pca": {"n_components": 1, "svd_solver": "randomized", "seed": e4.SEED,
                "fit": "X externo de treino imputado e padronizado; corte <= mediana",
                "degenerate": "Se o treino ficar em uma única região, usa-se o stack fixo."},
        "objective": "sum(phi * ((y - OOF*w(X)) / scale)^2) + 1e-6 * mean(||w(X)||^2), "
                     "com w no simplex e media sobre todas as linhas OOF.",
        "solver": "Mesmo SLSQP de E6. Dividir os pesos de relevância regionais pela fração de linhas da região. "
                  "Usar os pesos fixos quando sua função objetivo for menor que a solução numérica regional.",
        "pool": {"name": "HET5", "ordered_members": list(MEMBERS)},
        "predictions": {"train": "Um banco OOF reconstruído com três dobras agrupadas e compartilhado pelos dois braços.",
                        "test": "Mesmas cinco previsões por linha, arquivadas no E7 e validadas contra o stack fixo E6.",
                        "parity_tolerance_absolute": e6.PARITY_TOL},
        "analysis": {
            "primary_cohort": "development",
            "secondary_cohort": "holdout previamente revisitada, não independente",
            "metrics": ["ganho percentual em SERA", "variação percentual de MAE"],
            "aggregation": "Somar perdas das dobras por base antes de formar o contraste pareado. "
                           "Usar medianas por base, contagens de ganhos/empates/pioras e dominância nas duas métricas.",
            "interval": "Mediana das médias familiares; percentis de 10.000 reamostragens de famílias, seed 20261125.",
            "interpretation": "SERA favorável se intervalo familiar todo positivo; para ganho sem custo observado, "
                              "também exigir mediana de variação em MAE não positiva.",
        },
        **{key: e6_spec[key] for key in shared_keys},
        "environments": e4.versions(),
        "sha256": {name: e4.sha(ROOT / name) for name in sources},
        "archives": {str(path.relative_to(ROOT)): e4.sha(path)
                     for path in (E4_PROTOCOL, e6.PROTOCOL, E7_PROTOCOL, e4.MANIFEST)},
    }


def shared_oof(X, y, folds, jaccard):
    bank = np.full((len(y), len(MEMBERS)), np.nan)
    for train, test in e4.splits(X, folds):
        imputer, scaler, raw, scaled = e4.fit_preprocess(X.iloc[train])
        query = imputer.transform(X.iloc[test])
        fitted = e4.pools_fit(raw, scaled, y[train], ("HET5",), False, jaccard)
        if np.isfinite(bank[test]).any():
            raise ValueError("Uma linha foi prevista em mais de uma dobra OOF.")
        bank[test] = e4.members_predict(fitted, query, scaler.transform(query))["HET5"]
    if not np.isfinite(bank).all():
        raise ValueError("Banco OOF incompleto ou não finito.")
    return bank


def regions(X_train, X_test):
    imputer, scaler, _, history = e4.fit_preprocess(X_train)
    if np.all(history == history[0]):
        return np.zeros(len(history), dtype=int), np.zeros(len(X_test), dtype=int)
    component = PCA(n_components=1, svd_solver="randomized", random_state=e4.SEED).fit(history)
    train_score = component.transform(history).ravel()
    cut = np.median(train_score)
    train = (train_score > cut).astype(int)
    if not train.any():
        return train, np.zeros(len(X_test), dtype=int)
    test = component.transform(scaler.transform(imputer.transform(X_test))).ravel()
    return train, (test > cut).astype(int)


def regional_objective(bank, y, phi, scale, weights, fraction):
    error = ((bank-y[:, None]) / scale) @ weights
    return float(phi @ np.square(error) + PENALTY * fraction * (weights @ weights))


def fit_stacks(bank, y, phi, scale, train_regions):
    fixed = e6.stack_weights(bank, y, phi, scale)
    regional = np.tile(fixed, (2, 1))
    fixed_objective = regional_objective(bank, y, phi, scale, fixed, 1.)
    counts = np.bincount(train_regions, minlength=2)
    info = {"train_rows_by_region": counts.tolist(), "fixed_oof_objective": fixed_objective,
            "regional_oof_objective": fixed_objective, "numerical_fallback_regions": []}
    if not counts.all():
        return fixed, regional, info

    adaptive_loss = 0.
    for region, count in enumerate(counts):
        mask = train_regions == region
        fraction = count / len(y)
        subset = bank[mask], y[mask], phi[mask], scale
        # Multiplying the entire regional objective by 1/fraction leaves its minimum unchanged.
        candidate = e6.stack_weights(subset[0], subset[1], subset[2]/fraction, scale)
        objective = regional_objective(*subset, candidate, fraction)
        control = regional_objective(*subset, fixed, fraction)
        if objective > control:
            info["numerical_fallback_regions"].append(region)
            adaptive_loss += control
        else:
            regional[region] = candidate
            adaptive_loss += objective
    info["regional_oof_objective"] = adaptive_loss
    e6.assert_simplex(regional)
    return fixed, regional, info


def archive_predictions(cohort, dataset, fold):
    cols = ["row", "y", "phi", "HET5|STACK_SERA"]
    e6_paths = e6.fold_paths(e7.E6_ARCHIVE / cohort / "base", dataset, fold)
    e7_paths = e6.fold_paths(ROOT / "results/e7_2026-11-26" / cohort / "base", dataset, fold)
    former, digest6 = e7.read_archive(e6_paths, cols)
    members, digest7 = e7.read_archive(e7_paths, [*cols, *MEMBERS])
    receipt6, receipt7 = map(read_json, (e6_paths[1], e7_paths[1]))
    if any((receipt["dataset"], receipt["fold"]) != (dataset, fold) for receipt in (receipt6, receipt7)):
        raise ValueError(f"Dobra inesperada nos arquivos de {dataset}/{fold}.")
    if receipt7["e6_sha256"] != digest6:
        raise ValueError(f"Vínculo E6/E7 inválido em {dataset}/{fold}.")
    np.testing.assert_array_equal(former[cols], members[cols])
    return members, receipt6, {"e6_prediction_sha256": digest6, "e7_prediction_sha256": digest7}


def evaluate_fold(X, y, ids, train, test, cohort, dataset, fold, inner_folds):
    X_train, y_train, X_test = X.iloc[train], y[train], X.iloc[test]
    relevance = e4.PilotRelevance(y_train)
    phi = relevance(y_train)
    bank = shared_oof(X_train, y_train, inner_folds, dataset.startswith("QSAR-TID-"))
    train_regions, test_regions = regions(X_train, X_test)
    fixed, regional, info = fit_stacks(bank, y_train, phi, relevance.scale, train_regions)

    # The external labels enter only when checking the archived rows and scoring predictions.
    external, original, provenance = archive_predictions(cohort, dataset, fold)
    np.testing.assert_array_equal(external.row, ids[test])
    np.testing.assert_array_equal(external.y, y[test])
    np.testing.assert_array_equal(external.phi, relevance(y[test]))
    np.testing.assert_allclose(fixed, original["weights"]["HET5|STACK_SERA"], rtol=0, atol=e6.PARITY_TOL)
    members = np.ascontiguousarray(external.loc[:, list(MEMBERS)].to_numpy(dtype=float))
    baseline = members @ fixed
    archived = external["HET5|STACK_SERA"].to_numpy()
    np.testing.assert_allclose(baseline, archived, rtol=0, atol=e6.PARITY_TOL)
    adaptive = np.sum(members * regional[test_regions], axis=1)
    if not np.isfinite(adaptive).all():
        raise ValueError("Predições regionais não finitas.")
    frame = external[["row", "y", "phi"]].assign(**{FIXED: baseline, REGIONAL: adaptive, "region": test_regions})
    info.update(provenance)
    info.update(oof_sha256=hashlib.sha256(bank.astype("<f8").tobytes()).hexdigest(),
                max_fixed_prediction_parity_error=float(np.max(np.abs(baseline-archived))),
                fixed_weights=fixed.tolist(), regional_weights=regional.tolist(),
                test_rows_by_region=np.bincount(test_regions, minlength=2).tolist())
    return frame, info


def run_dataset(output, cohort, dataset, digest, outer_folds, inner_folds):
    source = e4.DATA / f"{dataset}.csv"
    if e4.sha(source) != digest:
        raise ValueError(f"SHA-256 da base divergente: {dataset}.")
    X, y, ids = e4.load_filtered(source)
    start = time.perf_counter()
    for fold, (train, test) in enumerate(e4.splits(X, outer_folds)):
        prediction, receipt = e6.fold_paths(output / cohort / "base", dataset, fold)
        if receipt.exists():
            saved = read_json(receipt)
            if not prediction.is_file() or saved["prediction_sha256"] != e4.sha(prediction):
                raise ValueError(f"Checkpoint inválido: {cohort}/{dataset}/{fold}.")
            continue
        frame, info = evaluate_fold(X, y, ids, train, test, cohort, dataset, fold, inner_folds)
        e4.write_predictions(prediction, frame)
        info.update(cohort=cohort, dataset=dataset, fold=fold, prediction_sha256=e4.sha(prediction))
        e4.atomic_json(receipt, info)
    return dataset, time.perf_counter()-start


def tally(series):
    return {label: int(mask.sum()) for label, mask in
            (("melhora", series > 0), ("empate", series == 0), ("piora", series < 0))}


def summaries(output, spec):
    records, receipts, summaries_by_cohort, comparisons = [], [], [], []
    for cohort in COHORTS:
        for dataset in spec[cohort]:
            for fold in range(spec["outer_splits"]):
                prediction, receipt = e6.fold_paths(output / cohort / "base", dataset, fold)
                info = read_json(receipt)
                if ((info["cohort"], info["dataset"], info["fold"]) != (cohort, dataset, fold)
                        or e4.sha(prediction) != info["prediction_sha256"]):
                    raise ValueError(f"Evidência inválida: {cohort}/{dataset}/{fold}.")
                rows = pd.read_csv(prediction, float_precision="round_trip")
                measures = e6.measure_fold(dataset, fold, rows, (FIXED, REGIONAL))
                records.extend({"cohort": cohort, **r} for r in measures)
                receipts.append(info)
    folds = pd.DataFrame(records)
    folds.to_csv(output / "metricas_por_dobra.csv", index=False)
    trials = folds.groupby(["cohort", "dataset", "pipeline"])[["sera", "abs_sum", "n"]].sum()
    trials["mae"] = trials.abs_sum / trials.n
    trials.to_csv(output / "metricas_por_base.csv")
    for cohort in COHORTS:
        data = trials.loc[cohort]
        sera = data.sera.unstack("pipeline")
        mae = data.mae.unstack("pipeline")
        gain = relative(sera[REGIONAL], sera[FIXED])
        change = -relative(mae[REGIONAL], mae[FIXED])
        family = spec["family_map"]
        sera_tie = np.isclose(sera[REGIONAL], sera[FIXED], rtol=1e-10, atol=1e-12)
        mae_tie = np.isclose(mae[REGIONAL], mae[FIXED], rtol=1e-10, atol=1e-12)
        sera_wins, mae_wins = (sera[REGIONAL] < sera[FIXED]) & ~sera_tie, (mae[REGIONAL] < mae[FIXED]) & ~mae_tie
        sera_losses, mae_losses = (sera[REGIONAL] > sera[FIXED]) & ~sera_tie, (mae[REGIONAL] > mae[FIXED]) & ~mae_tie
        comparisons.append(pd.DataFrame({"cohort": cohort, "family": gain.index.map(family),
                                         "sera_fixo": sera[FIXED], "sera_regional": sera[REGIONAL],
                                         "mae_fixo": mae[FIXED], "mae_regional": mae[REGIONAL],
                                         "ganho_sera_pct": gain, "delta_mae_pct": change}))
        rec = {"cohort": cohort, "bases": len(gain), "families": gain.index.map(family).nunique(),
               "domina": int((~sera_losses & ~mae_losses & (sera_wins | mae_wins)).sum()),
               "dominado": int((~sera_wins & ~mae_wins & (sera_losses | mae_losses)).sum())}
        for metric, values in (("sera", gain), ("mae", change)):
            low, high = family_interval(values, family)
            rec.update({f"{metric}_definido": int(values.count()), f"{metric}_mediana_pct": float(values.median()),
                        f"{metric}_familia_ic95_inf_pp": float(low), f"{metric}_familia_ic95_sup_pp": float(high)})
            rec.update({f"{metric}_{key}": value
                        for key, value in tally(values if metric == "sera" else -values).items()})
        summaries_by_cohort.append(rec)
    pd.concat(comparisons).to_csv(output / "contrastes_por_base.csv")
    pd.DataFrame(summaries_by_cohort).to_csv(output / "resumo.csv", index=False)
    e4.atomic_json(output / "auditoria.json", {
        "folds": len(receipts),
        "queries": int(folds.loc[folds.pipeline == FIXED, "n"].sum()),
        "max_predicted_fixed_parity_error": max(r["max_fixed_prediction_parity_error"] for r in receipts),
        "oof_sha256_per_fold": sum(len(r["oof_sha256"]) == 64 for r in receipts),
        "train_objective_regional_strictly_lower": sum(r["regional_oof_objective"] < r["fixed_oof_objective"]
                                                      for r in receipts),
        "degenerate_folds": sum(not all(r["train_rows_by_region"]) for r in receipts),
        "numerical_fallback_regions": sum(len(r["numerical_fallback_regions"]) for r in receipts),
    })


def run(output, protocol, jobs):
    spec = read_json(protocol)
    if spec != protocol_payload():
        raise ValueError("Código, ambiente ou insumos divergem do protocolo registrado.")
    if output.exists():
        if read_json(output / "protocolo.json") != spec:
            raise ValueError("A saída existe e pertence a outro protocolo.")
    else:
        output.mkdir(parents=True)
        e4.atomic_json(output / "protocolo.json", spec)
    manifest = pd.read_csv(e4.MANIFEST).set_index("dataset")
    work = [(cohort, name) for cohort in COHORTS for name in spec[cohort]]
    work.sort(key=lambda entry: manifest.at[entry[1], "n"] * manifest.at[entry[1], "p"], reverse=True)
    start = time.perf_counter()
    for cohort in COHORTS:
        (output / cohort / "base").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs, initializer=threadpool_limits, initargs=(1,)) as executor:
        futures = {
            executor.submit(run_dataset, output, cohort, name, manifest.at[name, "sha256"],
                            spec["outer_splits"], spec["inner_ooF_splits"]): (cohort, name)
            for cohort, name in work
        }
        for i, future in enumerate(as_completed(futures), 1):
            cohort, name = futures[future]
            try:
                _, seconds = future.result()
            except Exception as error:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(f"Erro em {cohort}/{name}.") from error
            print(f"{i}/{len(work)} · {cohort}/{name} · {seconds:.1f} s", flush=True)
    summaries(output, spec)
    print(f"E8 finalizado em {time.perf_counter()-start:.1f} s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "run"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    if args.stage == "register":
        if args.protocol.exists():
            parser.error("O protocolo já existe.")
        e4.atomic_json(args.protocol, protocol_payload())
    else:
        if args.output is None or args.jobs < 1:
            parser.error("Informe --output e um número positivo de trabalhadores.")
        run(args.output, args.protocol, args.jobs)


if __name__ == "__main__":
    main()
