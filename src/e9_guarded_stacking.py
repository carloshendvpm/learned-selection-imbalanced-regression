"""Keep the fixed HET5 stack unless a regional training-only SERA margin is exceeded."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from e2_analysis import family_interval
import e4_des_recommendation as e4
import e6_heterogeneous as e6
from e6_meta import contrast, relative
import e8_same_objective as e8


ROOT = Path(__file__).resolve().parent
E8_RESULTS = ROOT / "results/e8_2026-11-28"
PROTOCOL = ROOT / "validation/e9_guarded_stacking_protocol.json"
GUARDED = "stack_com_margem"
METHODS = (e8.FIXED, e8.REGIONAL, GUARDED)


def protocol_payload():
    source = e8.read_json(E8_RESULTS / "protocolo.json")
    if source != e8.protocol_payload():
        raise ValueError("Código, ambiente ou insumos do E8 divergem do protocolo arquivado.")
    return {
        "experiment": "E9",
        "status": "exploratório pós-hoc",
        "question": "Um gate conservador preserva o stack fixo e recupera ganhos em SERA com adaptação regional?",
        "e8_protocol_sha256": e4.sha(E8_RESULTS / "protocolo.json"),
        "sha256": {name: e4.sha(ROOT / name) for name in
                   ("e9_guarded_stacking.py", "tests/test_e9_guarded_stacking.py")},
        "pool": source["pool"],
        "objective": source["objective"],
        "candidate_predictions": "Predições externas do stack fixo e regional do E8, reaproveitadas byte a byte "
                                 "no nível de valores. Banco OOF completo reconstruído e conferido pelo SHA-256.",
        "calibration": {
            "blocks": "Os mesmos três blocos agrupados do OOF do E8.",
            "stack_training": "Para calibrar no bloco A, o OOF de B/C usa modelos ajustados em C/B, "
                              "respectivamente. A perda e o otimizador são os mesmos do E8. Os componentes "
                              "em A vêm do banco compartilhado e foram ajustados em B+C.",
            "regions": "PCA, corte e regiões do treino externo de E8, fixados usando apenas X do treino externo.",
            "score": "Ganho previsto por região = 100 × (SERA_fixa − SERA_regional) / SERA_fixa, "
                     "somando as perdas honestas sobre os três blocos; relevância ajustada no complemento de cada bloco.",
            "margin": "Desvio-padrão amostral (ddof=1) dos três ganhos percentuais regionais. "
                      "Margem em p.p., multiplicador um, fixado antes da execução.",
            "decision": "Trocar pelo stack regional apenas quando ganho previsto > margem. "
                        "Se faltar SERA fixa positiva em algum bloco da região, manter o fixo. Se um bloco de "
                        "treino tiver menos de 10 linhas ou o alvo do complemento for constante, manter o fixo.",
        },
        "analysis": {**source["analysis"],
                     "primary_comparison": f"{GUARDED} versus {e8.FIXED}",
                     "secondary_comparison": f"{GUARDED} versus {e8.REGIONAL}",
                     "frozen_context": f"{e8.REGIONAL} versus {e8.FIXED}, registrado no E8"},
        **{key: source[key] for key in ("development", "holdout", "seed", "family_map",
                                       "outer_splits", "inner_ooF_splits", "environments")},
    }


def margin_decision(losses):
    """Three rows of validation losses, with fixed and regional loss as columns."""
    fixed, regional = np.asarray(losses, dtype=float).T
    if len(fixed) != 3 or not np.isfinite(losses).all() or (fixed <= 0).any():
        return {"ganho_previsto_pct": None, "margem_pp": None, "ganhos_por_bloco_pct": None, "troca": False}
    gains = 100 * (fixed - regional) / fixed
    scores = 100 * (fixed.sum() - regional.sum()) / fixed.sum()
    margin = float(gains.std(ddof=1))
    return {"ganho_previsto_pct": float(scores), "margem_pp": margin,
            "ganhos_por_bloco_pct": gains.tolist(), "troca": bool(scores > margin)}


def singleton_predictions(X, y, groups, jaccard):
    """Each pool sees just its own block and predicts only the other two."""
    predictions = []
    for block in groups:
        other = np.setdiff1d(np.arange(len(y)), block)
        imp, scale, raw, scaled = e4.fit_preprocess(X.iloc[block])
        query = imp.transform(X.iloc[other])
        models = e4.pools_fit(raw, scaled, y[block], ("HET5",), False, jaccard)
        prediction = np.full((len(y), len(e8.MEMBERS)), np.nan)
        prediction[other] = e4.members_predict(models, query, scale.transform(query))["HET5"]
        predictions.append(prediction)
    return predictions


def calibration_block_losses(y, regions, groups, held, shared, singleton):
    other = [i for i in range(len(groups)) if i != held]
    left, right = (groups[i] for i in other)
    fit = np.concatenate([left, right])
    test = groups[held]
    # The learner predicting rows in one training block has seen only the other.
    training_oof = np.vstack([singleton[other[1]][left], singleton[other[0]][right]])
    relevance = e4.PilotRelevance(y[fit])
    fixed, regional, _ = e8.fit_stacks(training_oof, y[fit], relevance(y[fit]), relevance.scale, regions[fit])
    fixed_prediction = shared[test] @ fixed
    regional_prediction = (shared[test] * regional[regions[test]]).sum(axis=1)
    phi = relevance(y[test])
    return np.array([[phi[mask] @ (y[test][mask] - prediction[mask])**2
                      for prediction in (fixed_prediction, regional_prediction)]
                     for mask in (regions[test] == 0, regions[test] == 1)])


def calibrate(X, y, regions, shared, jaccard):
    partitions = list(e4.splits(X, 3))
    groups = [held for _, held in partitions]
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(y)))
    constant_complement = any(np.ptp(y[train]) == 0 for train, _ in partitions)
    if min(map(len, groups)) < 10 or constant_complement:
        return [margin_decision(np.zeros((3, 2))) for _ in range(2)], None
    singleton = singleton_predictions(X, y, groups, jaccard)
    losses = np.stack([calibration_block_losses(y, regions, groups, held, shared, singleton)
                       for held in range(3)])
    return [margin_decision(losses[:, region, :]) for region in range(2)], losses.tolist()


def evaluate_fold(X, y, ids, train, test, cohort, dataset, fold):
    path, info_path = e6.fold_paths(E8_RESULTS / cohort / "base", dataset, fold)
    archived = e8.read_json(info_path)
    if ((archived["cohort"], archived["dataset"], archived["fold"]) != (cohort, dataset, fold)
            or e4.sha(path) != archived["prediction_sha256"]):
        raise ValueError(f"Proveniência de E8 inválida: {cohort}/{dataset}/{fold}.")
    X_train, y_train, X_test = X.iloc[train], y[train], X.iloc[test]
    jaccard = dataset.startswith("QSAR-TID-")
    shared = e8.shared_oof(X_train, y_train, 3, jaccard)
    digest = hashlib.sha256(shared.astype("<f8").tobytes()).hexdigest()
    if digest != archived["oof_sha256"]:
        raise ValueError(f"Banco OOF comum diverge do E8 em {cohort}/{dataset}/{fold}.")
    history, query = e8.regions(X_train, X_test)
    np.testing.assert_array_equal(np.bincount(history, minlength=2), archived["train_rows_by_region"])
    gates, losses = calibrate(X_train, y_train, history, shared, jaccard)

    activate = np.array([entry["troca"] for entry in gates], dtype=bool)[query]
    frame = pd.read_csv(path, float_precision="round_trip")
    np.testing.assert_array_equal(frame.row, ids[test])
    np.testing.assert_array_equal(frame.y, y[test])
    np.testing.assert_array_equal(frame.region, query)
    fixed, regional = (frame[key].to_numpy() for key in (e8.FIXED, e8.REGIONAL))
    frame[GUARDED] = np.where(activate, regional, fixed)
    frame["troca"] = activate
    return frame, {"oof_sha256": digest, "e8_prediction_sha256": archived["prediction_sha256"],
                   "gates": gates, "validation_sera": losses,
                   "n_external": len(frame), "n_activated": int(activate.sum()),
                   "n_changed": int((activate & ~np.isclose(regional, fixed, rtol=1e-10, atol=1e-12)).sum())}


def run_dataset(output, cohort, dataset, digest, outer_folds):
    source = e4.DATA / f"{dataset}.csv"
    if e4.sha(source) != digest:
        raise ValueError(f"SHA-256 da base divergente: {dataset}.")
    X, y, ids = e4.load_filtered(source)
    for fold, (train, test) in enumerate(e4.splits(X, outer_folds)):
        prediction, receipt = e6.fold_paths(output / cohort / "base", dataset, fold)
        if receipt.exists():
            data = e8.read_json(receipt)
            if (data["cohort"], data["dataset"], data["fold"], data["prediction_sha256"]) != (
                    cohort, dataset, fold, e4.sha(prediction)):
                raise ValueError(f"Checkpoint inválido: {cohort}/{dataset}/{fold}.")
            continue
        frame, info = evaluate_fold(X, y, ids, train, test, cohort, dataset, fold)
        e4.write_predictions(prediction, frame)
        info.update(cohort=cohort, dataset=dataset, fold=fold, prediction_sha256=e4.sha(prediction))
        e4.atomic_json(receipt, info)


def read_outputs(output, spec):
    metrics, gates, receipts = [], [], []
    for cohort in e8.COHORTS:
        for dataset in spec[cohort]:
            for fold in range(spec["outer_splits"]):
                prediction, receipt = e6.fold_paths(output / cohort / "base", dataset, fold)
                info = e8.read_json(receipt)
                if (info["cohort"], info["dataset"], info["fold"], info["prediction_sha256"]) != (
                        cohort, dataset, fold, e4.sha(prediction)):
                    raise ValueError(f"Proveniência de E9 inválida: {cohort}/{dataset}/{fold}.")
                frame = pd.read_csv(prediction, float_precision="round_trip")
                metrics.extend({"cohort": cohort, **m} for m in e6.measure_fold(dataset, fold, frame, METHODS))
                receipts.append({k: v for k, v in info.items() if k not in ("gates", "validation_sera")})
                for region, gate in enumerate(info["gates"]):
                    gains = gate["ganhos_por_bloco_pct"] or [None] * 3
                    count = frame.region.eq(region)
                    gates.append({"cohort": cohort, "dataset": dataset, "fold": fold, "regiao": region,
                                  "consultas": int(count.sum()), "ganho_previsto_pct": gate["ganho_previsto_pct"],
                                  "margem_pp": gate["margem_pp"], "troca": gate["troca"],
                                  **{f"ganho_bloco_{i}_pct": gain for i, gain in enumerate(gains, 1)}})
    return pd.DataFrame(metrics), pd.DataFrame(gates), pd.DataFrame(receipts)


def summarize(output, spec):
    folds, gates, receipts = read_outputs(output, spec)
    folds.to_csv(output / "metricas_por_dobra.csv", index=False)
    gates.to_csv(output / "limiares_por_regiao.csv", index=False)
    trials = folds.groupby(["cohort", "dataset", "pipeline"])[["sera", "abs_sum", "n"]].sum()
    trials["mae"] = trials.abs_sum / trials.n
    trials.to_csv(output / "metricas_por_base.csv")
    family = spec["family_map"]
    comparisons, summary = [], []
    for cohort in e8.COHORTS:
        sera = trials.loc[cohort, "sera"].unstack("pipeline")
        mae = trials.loc[cohort, "mae"].unstack("pipeline")
        for method, reference in ((GUARDED, e8.FIXED), (GUARDED, e8.REGIONAL), (e8.REGIONAL, e8.FIXED)):
            stats, gain = contrast(sera[method], sera[reference], mae[method], mae[reference], family, False)
            d_mae = -relative(mae[method], mae[reference])
            fields = {"cohort": cohort, "method": method, "reference": reference}
            comparisons.append(pd.DataFrame({**fields, "family": gain.index.map(family),
                                             "sera_metodo": sera[method], "sera_referencia": sera[reference],
                                             "mae_metodo": mae[method], "mae_referencia": mae[reference],
                                             "ganho_sera_pct": gain, "delta_mae_pct": d_mae}))
            row = {**fields, **stats, "families": gain.index.map(family).nunique(), "mae_n": int(d_mae.count())}
            for label, series in (("sera", gain), ("mae", d_mae)):
                lo, hi = family_interval(series, family)
                row.update({f"{label}_familia_ic95_inf_pp": lo, f"{label}_familia_ic95_sup_pp": hi})
                row.update({f"{label}_{key}": value for key, value
                            in e8.tally(series if label == "sera" else -series).items()})
            summary.append(row)
    pd.concat(comparisons).to_csv(output / "contrastes_por_base.csv")
    pd.DataFrame(summary).to_csv(output / "resumo.csv", index=False)
    activity = []
    for cohort, rows in receipts.groupby("cohort", sort=False):
        regions = gates[gates.cohort.eq(cohort)]
        active = rows.n_activated.gt(0)
        activity.append({"cohort": cohort, "folds": len(rows), "folds_with_activation": int(active.sum()),
                         "bases_with_activation": rows.loc[active, "dataset"].nunique(),
                         "queries": int(rows.n_external.sum()), "activated": int(rows.n_activated.sum()),
                         "changed": int(rows.n_changed.sum()), "regions": len(regions),
                         "regions_calibrated": int(regions.margem_pp.notna().sum()),
                         "regions_approved": int(regions.troca.sum())})
    pd.DataFrame(activity).to_csv(output / "atividade.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "run"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    expected = protocol_payload()
    if args.stage == "register":
        if args.protocol.exists():
            parser.error("O protocolo já existe.")
        e4.atomic_json(args.protocol, expected)
        return
    if args.output is None or args.jobs < 1:
        parser.error("Informe --output e um número positivo de trabalhadores.")
    spec = e8.read_json(args.protocol)
    if spec != expected:
        raise ValueError("Código, ambiente ou insumos divergem do protocolo registrado.")
    output = args.output
    if output.exists() and e8.read_json(output / "protocolo.json") != spec:
        raise ValueError("A saída existe e pertence a outro protocolo.")
    e4.atomic_json(output / "protocolo.json", spec)
    for cohort in e8.COHORTS:
        (output / cohort / "base").mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(e4.MANIFEST).set_index("dataset")
    work = [(cohort, name) for cohort in e8.COHORTS for name in spec[cohort]]
    work.sort(key=lambda entry: manifest.at[entry[1], "n"] * manifest.at[entry[1], "p"], reverse=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=threadpool_limits, initargs=(1,)) as executor:
        futures = {executor.submit(run_dataset, output, cohort, name, manifest.at[name, "sha256"],
                                   spec["outer_splits"]): (cohort, name) for cohort, name in work}
        for i, future in enumerate(as_completed(futures), 1):
            cohort, name = futures[future]
            try:
                future.result()
            except Exception as error:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(f"Erro em {cohort}/{name}.") from error
            print(f"{i}/{len(work)} · {cohort}/{name}", flush=True)
    summarize(output, spec)
    elapsed = time.perf_counter() - start
    e4.atomic_json(output / "execucao.json", {"folds": len(work)*spec["outer_splits"],
                                              "workers": args.jobs, "wall_seconds": elapsed})
    print(f"E9 finalizado em {elapsed:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
