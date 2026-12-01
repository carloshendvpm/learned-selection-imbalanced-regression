"""Evaluate the E6 MAE-constrained recommendation and registered contrasts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

from e4_meta import fit_features, signed_stat, train_names_for
from e6_heterogeneous import (BASE_PARITY, HOLDOUT_LABEL, HOMOGENEOUS, MAE_CAP, OOB_METHODS,
                              PROTOCOL, RF, load_protocol)
from meta_des_experiments import atomic_json

METHODS = ("META_PERF_C", "MAJORITY_C", "BEST_AVG_C", "RF")
SUBSETS = ("all", "not_examined", "le500", "gt500")
HET = "HET5|"
PRIMARY = (
    ("HE6-1", HET + "DESWPHI_PRIOR", HET + "STACK_SERA"),
    ("HE6-2", HET + "DESWPHI_PRIOR_STRETCH", HET + "STACK_SERA_STRETCH"),
)
SECONDARY = (
    (HET + "DESWPHI", HET + "STACK_SERA"),
    (HET + "DESWPHI", HET + "STACK_MSE"),
    (HET + "DESW", HET + "STACK_SERA"),
    (HET + "DESW", HET + "STACK_MSE"),
    (HET + "STACK_SERA", HET + "STACK_MSE"),
    (HET + "DESWPHI_PRIOR", HET + "DESWPHI"),
)
CRITERIA = {
    "HE6-1": "P ≥ 0,90, IC inferior > 0, ΔMAE mediano ≤ 0 e mais dominâncias que derrotas de Pareto",
    "HE6-2": "Mesmo critério da HE6-1",
    "HE6-3": "Resgatado se ganho mediano de SERA > 0 e ΔMAE mediano ≤ 0",
    "HE6-4": "Ganho mediano ≥ 1%, P ≥ 0,90, IC inferior > 0 e MAE até 1,03× RF em ≥ 90% das bases",
}
METRIC_COLS = ["sera", "abs_sum", "rare_abs_sum", "square_sum", "n", "n_rare"]


def floor_loss(loss):
    return np.maximum(loss, np.maximum(1e-300, 1e-12 * loss.max(axis=1, keepdims=True)))


def constrained_targets(loss, absolute, rf_index):
    admissible = absolute <= MAE_CAP * absolute[:, [rf_index]]
    if not admissible[:, rf_index].all():
        raise ValueError("Random Forest is not admissible.")
    winners = np.where(admissible, loss, np.inf).argmin(axis=1)
    safe_sera = floor_loss(loss)
    best = safe_sera[np.arange(len(winners)), winners, None]
    regret = np.log(safe_sera) - np.log(best)
    safe_mae = floor_loss(absolute)
    log_mae = np.log(safe_mae) - np.log(safe_mae[:, [rf_index]])
    n = admissible.sum(axis=0)
    total = np.where(admissible, (safe_sera / best) - 1, 0).sum(axis=0)
    avg_regret = np.divide(total, n, out=np.full(n.shape, np.inf), where=n > 0)
    majority = np.bincount(winners, minlength=loss.shape[1]).argmax()
    return regret, log_mae, winners, int(majority), int(avg_regret.argmin())


def pick_constrained(regret, log_mae, rf_index):
    if not np.isfinite(regret).all() or not np.isfinite(log_mae).all():
        raise ValueError("Nonfinite constrained meta-predictions.")
    admissible = log_mae <= np.log(MAE_CAP)
    chosen = np.where(admissible, regret, np.inf).argmin(axis=1)
    chosen[~admissible.any(axis=1)] = rf_index
    return chosen, admissible.sum(axis=1)


def recommend(train_features, test_features, loss, abs_errors, names, pipelines, families,
              held_family, seed):
    if held_family is not None and any(families[n] == held_family for n in names):
        raise ValueError(f"Same-family leakage in {held_family}.")
    if set(names).intersection(test_features.dataset):
        raise ValueError("A target dataset appears in meta-training.")
    rf_index = pipelines.index(RF)
    train = train_features.loc[names]
    feats = train.columns.tolist()
    x, q = fit_features(train, test_features, feats)
    regret, mae, _, majority, best = constrained_targets(loss.loc[names, pipelines].to_numpy(),
                                                          abs_errors.loc[names, pipelines].to_numpy(),
                                                          rf_index)

    def predict(targets):
        predictions = []
        for target in targets.T:
            model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=1)
            predictions.append(model.fit(x, target).predict(q))
        return np.column_stack(predictions)

    estimated_regret, estimated_mae = predict(regret), predict(mae)
    picked, counts = pick_constrained(estimated_regret, estimated_mae, rf_index)
    result = test_features[["dataset", "fold"]].reset_index(drop=True).copy()
    result["META_PERF_C"] = np.asarray(pipelines)[picked]
    result["MAJORITY_C"] = pipelines[majority]
    result["BEST_AVG_C"] = pipelines[best]
    result["RF"] = RF
    result["predicted_admissible_count"] = counts
    result["meta_perf_predicted_log_regret"] = estimated_regret[np.arange(len(picked)), picked]
    result["meta_perf_predicted_mae_ratio"] = np.exp(estimated_mae[np.arange(len(picked)), picked])
    result["family"] = result.dataset.map(families)
    return result


def read_base(root, names, pipelines, folds):
    audit = json.loads((root / "audit.json").read_text())
    if not all(audit[key] for key in ("metrics_reconstruction", "same_test_rows_targets_and_relevance_as_e4",
                                      "prediction_and_archive_hashes_match")):
        raise ValueError(f"Missing approved E6 base audit at {root}.")
    if not all(audit["max_e4_prediction_abs_difference"][p] <= 1e-10 for p in BASE_PARITY):
        raise ValueError(f"Failed E4 prediction parity at {root}.")
    feats = pd.read_csv(root / "meta_features_by_fold.csv", float_precision="round_trip")
    metrics = pd.read_csv(root / "base_metrics.csv", float_precision="round_trip")
    expected = pd.MultiIndex.from_product([sorted(names), range(folds)], names=["dataset", "fold"])
    for actual in (feats.set_index(["dataset", "fold"]).index, metrics.groupby(["dataset", "fold"]).size().index):
        if not actual.sort_values().equals(expected):
            raise ValueError(f"Incomplete audited E6 folds at {root}.")
    per_fold = metrics.groupby(["dataset", "fold"]).pipeline.agg(list)
    if not all(block == pipelines for block in per_fold):
        raise ValueError(f"Unexpected E6 portfolio at {root}.")
    return metrics, feats


def dataset_losses(metrics, pipelines):
    totals = metrics.groupby(["dataset", "pipeline"])[METRIC_COLS].sum()
    return [totals[col].unstack("pipeline").loc[:, pipelines] for col in ("sera", "abs_sum")]


def realize(metrics, recommendations):
    indexed = metrics.set_index(["dataset", "fold", "pipeline"])[METRIC_COLS]
    frames = []
    for method in METHODS:
        keys = pd.MultiIndex.from_frame(
            recommendations[["dataset", "fold", method]].rename(columns={method: "pipeline"}))
        frame = indexed.loc[keys].groupby(level="dataset").sum()
        frame["mae"] = frame.abs_sum / frame.n
        frame["mae_rare"] = frame.rare_abs_sum / frame.n_rare.replace(0, np.nan)
        frame["rmse"] = np.sqrt(frame.square_sum / frame.n)
        frame["method"] = method
        frames.append(frame.reset_index())
    return pd.concat(frames, ignore_index=True)


def relative(a, b):
    tie = pd.Series(np.isclose(a, b, rtol=1e-10, atol=1e-12), index=a.index)
    return (100 * (b - a) / b.replace(0, np.nan)).where(~tie, 0.)


def contrast(a_sera, b_sera, a_mae, b_mae, task_families, inference):
    sera_gain = relative(a_sera, b_sera)
    mae_change = -relative(a_mae, b_mae)
    s_tie = np.isclose(a_sera, b_sera, rtol=1e-10, atol=1e-12)
    m_tie = np.isclose(a_mae, b_mae, rtol=1e-10, atol=1e-12)
    s_win, m_win = (a_sera < b_sera) & ~s_tie, (a_mae < b_mae) & ~m_tie
    s_loss, m_loss = (a_sera > b_sera) & ~s_tie, (a_mae > b_mae) & ~m_tie
    scores = {
        "bases": len(a_sera),
        "gain_n": int(sera_gain.notna().sum()),
        "median_gain_pct": float(sera_gain.median()),
        "median_mae_change_pct": float(mae_change.median()),
        "dominates": int(((s_win | s_tie) & (m_win | m_tie) & (s_win | m_win)).sum()),
        "dominated": int(((s_loss | s_tie) & (m_loss | m_tie) & (s_loss | m_loss)).sum()),
    }
    if inference:
        scores.update(signed_stat(sera_gain, task_families))
    return scores, sera_gain


def subsets(names, sizes, examined):
    return {
        "all": names,
        "not_examined": [n for n in names if n not in examined],
        "le500": [n for n in names if sizes.loc[n] <= 500],
        "gt500": [n for n in names if sizes.loc[n] > 500],
    }


def analyse(metrics, recommendations, fallback, spec):
    pipelines = spec["pipelines"]
    families = spec["family_map"]
    base_sera, base_ae = dataset_losses(metrics, pipelines)
    sizes = metrics[metrics.pipeline.eq(RF)].groupby("dataset").n.sum()
    realized = realize(metrics, recommendations)
    meta_sera = realized.pivot(index="dataset", columns="method", values="sera")
    meta_ae = realized.pivot(index="dataset", columns="method", values="abs_sum")
    if not np.array_equal(meta_ae.RF.to_numpy(), base_ae[RF].to_numpy()):
        raise ValueError("Constrained RF absolute errors differ from the frozen reference.")
    compared, secondary, fallback_rows = [], [], []
    for label, names in subsets(base_sera.index.tolist(), sizes, spec["examined"]).items():
        s, a = base_sera.loc[names], base_ae.loc[names]
        ms, ma = meta_sera.loc[names], meta_ae.loc[names]
        for hypothesis, method, ref in PRIMARY:
            stat, _ = contrast(s[method], s[ref], a[method], a[ref], families, True)
            passed = (stat["bayes_win"] >= .90 and stat["family_ci_low"] > 0
                      and stat["median_mae_change_pct"] <= 0 and stat["dominates"] > stat["dominated"])
            compared.append(dict(subset=label, hypothesis=hypothesis, method=method, reference=ref,
                                 passed=bool(passed), **stat))
        for pool in HOMOGENEOUS:
            for rule in OOB_METHODS:
                method = f"{pool}|{rule}_OOB"
                for ref in (f"{pool}|STATIC", f"{pool}|{rule}"):
                    stat, _ = contrast(s[method], s[ref], a[method], a[ref], families, False)
                    passed = stat["median_gain_pct"] > 0 and stat["median_mae_change_pct"] <= 0
                    compared.append(dict(subset=label, hypothesis="HE6-3", method=method, reference=ref,
                                         passed=bool(passed), **stat))
        mae_ok = ma.META_PERF_C <= MAE_CAP * ma.RF
        for ref in METHODS[1:]:
            stat, _ = contrast(ms.META_PERF_C, ms[ref], ma.META_PERF_C, ma[ref], families, True)
            passed = (stat["median_gain_pct"] >= 1 and stat["bayes_win"] >= .90
                      and stat["family_ci_low"] > 0 and mae_ok.mean() >= .90)
            compared.append(dict(subset=label, hypothesis="HE6-4", method="META_PERF_C", reference=ref,
                                 passed=bool(passed), mae_cap_count=int(mae_ok.sum()),
                                 mae_cap_fraction=float(mae_ok.mean()), **stat))
        block = []
        for method, ref in SECONDARY:
            stat, gain = contrast(s[method], s[ref], a[method], a[ref], families, False)
            nonzero = gain.dropna()
            nonzero = nonzero[nonzero.ne(0)]
            p = float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.
            block.append(dict(subset=label, method=method, reference=ref, wilcoxon_p=p, **stat))
        for rank, row in enumerate(sorted(block, key=lambda row: row["wilcoxon_p"])):
            adjusted = row["wilcoxon_p"] * (len(block) - rank)
            cumulative = adjusted if rank == 0 else max(cumulative, adjusted)
            row["holm_p"] = min(1., cumulative)
        secondary.extend(block)
        grouped = fallback[fallback.dataset.isin(names)].groupby("pool")
        for pool, rows in grouped:
            n, q = int(rows.queries.sum()), int(rows.queries_using_global.sum())
            fallback_rows.append(dict(subset=label, pool=pool, queries=n,
                                      queries_using_global=q, fraction=q/n))
    return realized, pd.DataFrame(compared), pd.DataFrame(secondary), pd.DataFrame(fallback_rows)


def evaluate(output, spec, phase, jobs):
    start = time.perf_counter()
    pipelines, families = spec["pipelines"], spec["family_map"]
    dev = output / "development"
    eval_root = output / phase
    if (eval_root / "analysis_summary.json").exists():
        raise ValueError(f"E6 {phase} analysis already published.")
    train_metrics, train_feats = read_base(dev, spec["development"], pipelines, spec["outer_splits"])
    train_names = sorted(spec["development"])
    if set(train_names).intersection(spec["holdout"]):
        raise ValueError("Holdout datasets appear in development.")
    loss, abs_errors = dataset_losses(train_metrics, pipelines)
    train_mean = train_feats.drop(columns="fold").groupby("dataset").mean()
    overlap = sorted({families[n] for n in train_names} & {families[n] for n in spec["holdout"]})
    if phase == "holdout":
        if not (dev / "analysis_summary.json").exists():
            raise ValueError("Development results must precede second reading.")
        eval_metrics, eval_feats = read_base(eval_root, spec["holdout"], pipelines, spec["outer_splits"])
        ledger = {"ALL_DEVELOPMENT": train_names}
        batches = [(train_names, eval_feats, None)]
    else:
        eval_metrics = train_metrics
        eval_feats = train_feats.assign(family=train_feats.dataset.map(families))
        ledger = {f: train_names_for(f, families, train_names) for f in sorted(eval_feats.family.unique())}
        batches = [(names, eval_feats.loc[eval_feats.family.eq(f)], f) for f, names in ledger.items()]
    atomic_json(eval_root / "training_ledger.json", ledger)

    def fit(batch):
        names, test, family = batch
        return recommend(train_mean, test, loss, abs_errors, names, pipelines, families, family, spec["seed"])

    with threadpool_limits(1), ThreadPoolExecutor(max_workers=jobs) as executor:
        decisions = pd.concat(executor.map(fit, batches), ignore_index=True).sort_values(["dataset", "fold"])
        fallback = pd.read_csv(eval_root / "oob_fallback_by_fold.csv")
        realized, comparisons, secondary, oob = analyse(eval_metrics, decisions, fallback, spec)

    for name, frame in (("recommendations_by_fold", decisions), ("recommendation_by_dataset", realized),
                        ("hypotheses", comparisons), ("secondary_contrasts", secondary),
                        ("oob_fallback_summary", oob)):
        frame.to_csv(eval_root / f"{name}.csv", index=False)

    def records(frame):
        return json.loads(frame.to_json(orient="records", double_precision=15))

    summary = {
        "cohort": HOLDOUT_LABEL if phase == "holdout" else "desenvolvimento",
        "datasets": int(decisions.dataset.nunique()), "families": int(decisions.family.nunique()),
        "shared_families": overlap, "training_datasets": len(train_names),
        "wall_seconds": time.perf_counter() - start,
        "hypotheses": records(comparisons), "secondary": records(secondary), "oob_fallback": records(oob),
    }
    atomic_json(eval_root / "analysis_summary.json", summary)
    print(f"{phase}: meta-análise concluída em {summary['wall_seconds']:.1f} s.", flush=True)


def display(value, precision=2):
    return "—" if value is None else f"{value:.{precision}f}".replace(".", ",")


def table(header, rows):
    fields = lambda cells: "| " + " | ".join(str(c).replace("|", r"\|") for c in cells) + " |"
    return [fields(header), fields(["---"] * len(header)), *(fields(row) for row in rows)]


def write_report(output, spec, protocol_path):
    read = lambda p: json.loads((output / p).read_text())
    dev, held = (read(f"{p}/analysis_summary.json") for p in ("development", "holdout"))
    pilot = read("pilot_verification.json")
    audit_dev, audit_held = (read(f"{p}/audit.json") for p in ("development", "holdout"))
    times = {phase: read(f"{phase}_timing.json")["wall_seconds"] for phase in ("development", "holdout")}
    timing = {"pilot_a": pilot["first"]["wall_seconds"], "pilot_b": pilot["second"]["wall_seconds"],
              "pilot_estimate_development_base": pilot["estimated_development_base_seconds"],
              "development_base": times["development"], "development_meta": dev["wall_seconds"],
              "holdout_base": times["holdout"], "holdout_meta": held["wall_seconds"]}
    summary = {"status": "pós-hoc e exploratório", "protocol_sha256": spec["protocol_sha256"],
               "timing_seconds": timing, "development": dev, "holdout": held,
               "audits": {"development": audit_dev, "holdout": audit_held},
               "pilot_matching_files": len(pilot["same_files"]), "criteria": CRITERIA}
    atomic_json(output / "summary.json", summary)
    lines = [
        "# E6 · Seleção dinâmica sobre pesos estáticos em regressão desbalanceada", "",
        "Estudo pós-hoc e exploratório. As hipóteses nasceram da leitura dos resultados do E4, "
        "incluindo a coorte retida. A segunda leitura das dezoito bases reaproveita a coorte, "
        "com ajuste e decisões calibrados exclusivamente no desenvolvimento ou no treino de cada fold.", "",
        "A seleção dinâmica aplica pesos locais a um pool fixo de cinco regressores. O controle "
        "estático minimiza SERA nas mesmas predições fora da amostra. Para RF e Bagging, cada "
        "árvore estima competência somente a partir das próprias observações OOB.", "",
        "O MAJORITY_C conta os vencedores admissíveis de treino. O BEST_AVG_C calcula para cada "
        "pipeline seu arrependimento médio nas bases de treino em que ele foi admissível. O "
        "META_PERF_C filtra candidatos pela razão de MAE prevista. O limite real de MAE é avaliado "
        "após somar os erros absolutos dos cinco folds por base.", "",
        "## Critérios", "",
    ]
    lines += table(("Hipótese", "Critério"), CRITERIA.items())
    lines += ["", "SERA positiva na coluna de ganho significa redução da perda. ΔMAE negativo "
              "significa redução do erro absoluto. Dominância exige melhora em pelo menos uma "
              "métrica e ausência de piora na outra. P usa ROPE de 0,5% e o IC reamostra famílias. "
              "O ajuste de Holm vale para os seis contrastes secundários em cada subconjunto.", ""]
    labels = {"all": "Todas", "not_examined": "Sem as examinadas", "le500": "Até 500 linhas",
              "gt500": "Acima de 500 linhas"}
    for phase, data in (("Desenvolvimento", dev), ("Coorte retida · " + HOLDOUT_LABEL, held)):
        lines += [f"## {phase}", "", f"{data['datasets']} bases em {data['families']} famílias.", ""]
        if data is held:
            lines += ["Famílias em comum com desenvolvimento: " + ", ".join(data["shared_families"]) + ".", ""]
        for subset in SUBSETS:
            lines += [f"### {labels[subset]}", ""]
            def row(r):
                decision = ("Resgatado" if r["passed"] else "Sem resgate") if r["hypothesis"] == "HE6-3" else (
                    "Passou" if r["passed"] else "Aquém")
                ci = (f"{display(r.get('family_ci_low'))} a {display(r.get('family_ci_high'))}"
                      if "family_ci_low" in r and r["family_ci_low"] is not None else "—")
                cap = f"{r['mae_cap_count']}/{r['bases']}" if r.get("mae_cap_count") is not None else "—"
                return (r["hypothesis"], r["method"], r["reference"], r["bases"],
                        display(r["median_gain_pct"]), display(r["median_mae_change_pct"]),
                        f"{r['dominates']}/{r['dominated']}", display(r.get("bayes_win"), 3),
                        ci, cap, decision)
            lines += table(("Hipótese", "Método", "Referência", "n", "Ganho SERA %", "ΔMAE %", "Domina/Perde",
                            "P(ganha)", "IC95% SERA", "MAE no teto", "Resultado"),
                           (row(r) for r in data["hypotheses"] if r["subset"] == subset))
            lines += ["", "**Contrastes secundários descritivos**", ""]
            lines += table(("Método", "Referência", "n", "Ganho SERA %", "ΔMAE %", "Domina/Perde", "Holm"),
                           ((r["method"], r["reference"], r["bases"], display(r["median_gain_pct"]),
                             display(r["median_mae_change_pct"]), f"{r['dominates']}/{r['dominated']}",
                             display(r["holm_p"], 4)) for r in data["secondary"] if r["subset"] == subset))
            lines += ["", "**Recurso global OOB em pelo menos uma árvore por consulta**", ""]
            lines += table(("Pool", "Consultas com recurso", "Consultas", "Fração %"),
                           ((r["pool"], r["queries_using_global"], r["queries"], display(100*r["fraction"]))
                            for r in data["oob_fallback"] if r["subset"] == subset))
            lines.append("")
    lines += ["## Verificação e duração", "",
              f"Os dois pilotos coincidiram byte a byte em {summary['pilot_matching_files']} arquivos.",
              f"As auditorias reconstruíram {audit_dev['pipeline_folds']} medidas de pipeline por fold "
              f"no desenvolvimento e {audit_held['pipeline_folds']} na coorte retida.", ""]
    lines += table(("Etapa", "Segundos"), ((k, display(v, 1)) for k, v in timing.items()))
    lines += ["", "Os hashes das tabelas de origem vêm dos registros por fold. As duas colunas HET5 "
              "recalculadas foram verificadas em tolerância absoluta de 1e-10. Os meta-atributos "
              "arquivados são os do E4. Os dois marcadores OOF legados dos pools homogêneos foram "
              "reaproveitados diretamente. Os demais foram também recalculados e conferidos.", "",
              "## Reprodução", "",
              "Da raiz do projeto, use o ambiente congelado e uma pasta de saída nova.", "",
              "    python -m unittest discover -s tests",
              f"    python e6_heterogeneous.py register --protocol {protocol_path}",
              f"    python e6_heterogeneous.py pilot --protocol {protocol_path} --output results/e6_repro --jobs 7",
              f"    python e6_heterogeneous.py development --protocol {protocol_path} --output results/e6_repro --jobs 7",
              f"    python e6_meta.py development --protocol {protocol_path} --output results/e6_repro --jobs 7",
              f"    python e6_heterogeneous.py holdout --protocol {protocol_path} --output results/e6_repro --jobs 7",
              f"    python e6_meta.py holdout --protocol {protocol_path} --output results/e6_repro --jobs 7",
              f"    python e6_meta.py report --protocol {protocol_path} --output results/e6_repro", ""]
    (output / "E6_RELATORIO.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "holdout", "report"])
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    spec = load_protocol(args.protocol)
    if args.stage == "report":
        write_report(args.output, spec, args.protocol)
    elif args.jobs < 1:
        parser.error("--jobs must be positive.")
    else:
        evaluate(args.output, spec, args.stage, args.jobs)


if __name__ == "__main__":
    main()
