"""Training-only E4 meta-features, family-out recommendation and paired analysis."""

import argparse
import json
import time
from pathlib import Path

from joblib import Parallel, cpu_count, delayed
import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.stats import kurtosis, rankdata, skew, wilcoxon
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from threadpoolctl import threadpool_limits

from e2_analysis import bayes, family_interval
import e4_des_recommendation as base

SIMPLE = ("n", "p", "log_n", "p_over_n", "rare_fraction", "skewness", "excess_kurtosis",
          "iqr_over_sd", "relevance_mean", "duplicate_fraction")
COMPLEX = ("C1", "C2", "L1", "L2", "S1", "T2")
METHODS = ("META_PERF", "META_CLF", "META_PERF_12", "MAJORITY", "BEST_AVG", "RF", "RANDOM", "ORACLE")
REFERENCES = ("BEST_AVG", "MAJORITY", "RF", "RANDOM", "ORACLE")
LOSS_COLUMNS = ["sera", "abs_sum", "rare_abs_sum", "square_sum", "n", "n_rare"]
SECONDARY = (("META_PERF", "MAJORITY"), ("META_PERF", "RF"), ("META_CLF", "BEST_AVG"),
             ("META_CLF", "MAJORITY"), ("META_CLF", "RF"))


def basic_features(X, y, phi, groups):
    rows, cols = X.shape
    sd = y.std()
    target = (y-y.mean())/sd
    ranks = rankdata(X, axis=0)
    ranks -= ranks.mean(axis=0)
    rank_y = rankdata(y)
    rank_y -= rank_y.mean()
    norm = np.linalg.norm(ranks, axis=0)*np.linalg.norm(rank_y)
    corr = np.divide(np.abs(rank_y @ ranks), norm, out=np.zeros(cols), where=norm > 0)
    design = np.column_stack((np.ones(rows), X))
    coefficients = lstsq(design, target, lapack_driver="gelsy")[0]
    error = design @ coefficients-target
    sample = (np.sort(np.random.default_rng(base.SEED).choice(rows, 2000, replace=False))
              if rows > 2000 else np.arange(rows))
    distance = cdist(X[sample], X[sample])
    # Sparse graph format retains explicitly positive zero-distance edges.
    distance[distance == 0] = np.finfo(float).eps
    np.fill_diagonal(distance, 0)
    mst = minimum_spanning_tree(csr_matrix(distance)).tocoo()
    if mst.nnz != len(sample)-1:
        raise ValueError("Disconnected MST in the complexity feature.")
    q1, q3 = np.quantile(y, (.25, .75))
    return dict(n=rows, p=cols, log_n=np.log(rows), p_over_n=cols/rows,
                rare_fraction=np.mean(phi >= base.RARE), skewness=skew(target),
                excess_kurtosis=kurtosis(target), iqr_over_sd=(q3-q1)/sd,
                relevance_mean=np.mean(phi), duplicate_fraction=1-len(np.unique(groups))/rows,
                C1=corr.max(), C2=corr.mean(), L1=np.mean(np.abs(error)), L2=np.mean(error**2),
                S1=np.mean(np.abs(target[sample[mst.row]]-target[sample[mst.col]])), T2=cols/rows)


def read_base(output, phase):
    audit = json.loads((output/"audit.json").read_text())
    available = audit["complete"]
    if not available:
        raise ValueError(f"No complete E4 datasets for {phase}.")
    metrics = pd.read_csv(output/"base_metrics.csv", float_precision="round_trip")
    features = pd.read_csv(output/"meta_features_by_fold.csv", float_precision="round_trip")
    return metrics[metrics.dataset.isin(available)], features[features.dataset.isin(available)], audit


def fit_features(train, test, features):
    med = train[features].median().fillna(0)
    return train[features].fillna(med).to_numpy(), test[features].fillna(med).to_numpy()


def train_names_for(held_family, families, development):
    return [name for name in development if families[name] != held_family]


def fit_meta(train, test, losses, pipelines, all_feats, ablated_feats):
    y = losses.loc[train.index, pipelines].to_numpy()
    winner = np.argmin(y, axis=1)
    floor = np.maximum(1e-300, 1e-12*y.max(axis=1, keepdims=True))
    logs = np.log(np.maximum(y, floor))
    regret = logs-logs.min(axis=1, keepdims=True)
    relative_regret = np.maximum(y, floor)/np.maximum(y.min(axis=1, keepdims=True), floor)-1
    X, Q = fit_features(train, test, all_feats)
    short_X, short_Q = fit_features(train, test, ablated_feats)
    forest = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=base.SEED,
                                    n_jobs=1).fit(X, winner)
    prob = np.zeros((len(test), len(pipelines)))
    prob[:, forest.classes_] = forest.predict_proba(Q)

    def targets(x, q):
        estimates = []
        for target in regret.T:
            model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                          random_state=base.SEED, n_jobs=1).fit(x, target)
            estimates.append(model.predict(q))
        return np.argmin(np.column_stack(estimates), axis=1)

    return {"META_PERF": targets(X, Q), "META_CLF": np.argmax(prob, axis=1),
            "META_PERF_12": targets(short_X, short_Q),
            "MAJORITY": np.full(len(test), np.argmax(np.bincount(winner, minlength=len(pipelines)))),
            "BEST_AVG": np.full(len(test), np.argmin(relative_regret.mean(axis=0))),
            "RF": np.full(len(test), pipelines.index("RF50|STATIC"))}


def recommend(train_features, scores, held_features, train_names, pipelines, families, held_family):
    if held_family is not None and any(families[name] == held_family for name in train_names):
        raise ValueError(f"Same-family leakage in {held_family}")
    numeric = train_features.loc[train_names].drop(columns="fold", errors="ignore")
    full = list(numeric.columns)
    trimmed = [c for c in (*SIMPLE, *COMPLEX) if c in full]
    selections = fit_meta(numeric, held_features, scores, pipelines, full, trimmed)
    frame = held_features[["dataset", "fold"]].reset_index(drop=True).copy()
    for method, picked in selections.items():
        frame[method] = np.asarray(pipelines)[picked]
    if held_family is not None:
        frame["held_family"] = held_family
    return frame


def portfolio_sum(metrics):
    result = metrics.groupby(["dataset", "pipeline"])[LOSS_COLUMNS].sum().reset_index()
    result["mae"] = result.abs_sum/result.n
    result["mae_rare"] = result.rare_abs_sum/result.n_rare.replace(0, np.nan)
    result["rmse"] = np.sqrt(result.square_sum/result.n)
    return result


def score_totals(metrics, recommendations, pipelines, spec):
    rows = []
    for dataset, metric in metrics.groupby("dataset"):
        m = metric.set_index(["fold", "pipeline"])[LOSS_COLUMNS]
        s = m["sera"].unstack().reindex(columns=pipelines).sum()
        ordered = s.sort_values(kind="stable")
        oracle, top = ordered.index[0], set(ordered.index[:3])
        rf = m.xs("RF50|STATIC", level="pipeline")
        rf_abs = rf.abs_sum.sum()
        chosen = recommendations[recommendations.dataset.eq(dataset)].sort_values("fold")
        for method in METHODS:
            if method == "RANDOM":
                block = m.groupby(level="fold").mean()
                hit, top_hit = 1/len(pipelines), min(3, len(pipelines))/len(pipelines)
            else:
                ids = [oracle]*len(chosen) if method == "ORACLE" else chosen[method].tolist()
                block = m.loc[list(zip(chosen.fold.tolist(), ids))]
                hit = np.mean(np.asarray(ids) == oracle)
                top_hit = sum(p in top for p in ids)/len(ids)
            tot = block.sum()
            reference = float(ordered.iloc[0])
            if any(reference > value + max(1, abs(value))*1e-12 for value in s):
                raise ValueError(f"Oracle worse than a fixed portfolio member: {dataset}")
            rows.append({"dataset": dataset, "family": spec["family_map"][dataset],
                         "examined": dataset in spec["examined"], "method": method,
                         "oracle_pipeline": oracle, "sera": tot.sera,
                         "regret": tot.sera/reference-1 if reference > 0 else (0 if tot.sera == 0 else np.nan),
                         "top1_hit_fraction": hit, "top3_hit_fraction": top_hit,
                         "mae": tot.abs_sum/tot.n,
                         "mae_rare": tot.rare_abs_sum/tot.n_rare if tot.n_rare else np.nan,
                         "rmse": np.sqrt(tot.square_sum/tot.n),
                         "mae_change_vs_rf_pct": 100*(tot.abs_sum/rf_abs-1) if rf_abs else np.nan})
    return pd.DataFrame(rows)


def signed_stat(gains, families):
    gain = gains.dropna()
    clean = gain.mask(np.isclose(gain, 0, atol=1e-10, rtol=0), 0)
    n = len(clean)
    if not n:
        return dict(n=0)
    nonzero = clean[clean.ne(0)]
    posterior = bayes(clean.to_numpy(), rope=.5)
    lo, hi = family_interval(clean, families)
    return dict(n=n, median_gain_pct=clean.median(), wins=int(clean.gt(0).sum()),
                ties=int(clean.eq(0).sum()), losses=int(clean.lt(0).sum()), bayes_win=posterior[2],
                family_ci_low=lo, family_ci_high=hi,
                wilcoxon_p=float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.)


def statistics(outcomes, families):
    comparisons, effects = [], []
    for subset, frame in (("all", outcomes), ("not_examined", outcomes[~outcomes.examined]),
                          ("examined", outcomes[outcomes.examined])):
        if frame.empty:
            continue
        wide = frame.pivot(index="dataset", columns="method", values="sera")
        for method in ("META_PERF", "META_CLF"):
            for reference in REFERENCES:
                denom, pred = wide[reference], wide[method]
                gain = 100*(denom-pred)/denom.replace(0, np.nan)
                tied = np.isclose(denom, pred, rtol=1e-10, atol=1e-12)
                gain = gain.where(~tied, 0)
                comparisons.append(dict(subset=subset, method=method, reference=reference,
                                        **signed_stat(gain, families)))
        regrets = frame.pivot(index="dataset", columns="method", values="regret")
        gain = 100*(regrets.META_PERF_12-regrets.META_PERF)
        effects.append(dict(subset=subset, **signed_stat(gain, families)))
    table = pd.DataFrame(comparisons)
    for _, group in table.groupby("subset"):
        eligible = [i for i, row in group.iterrows() if (row.method, row.reference) in SECONDARY]
        ordered = group.loc[eligible].sort_values("wilcoxon_p")
        adjusted = np.maximum.accumulate(ordered.wilcoxon_p.to_numpy()*np.arange(len(ordered), 0, -1))
        table.loc[ordered.index, "holm_secondary_p"] = np.clip(adjusted, 0, 1)
    return table, pd.DataFrame(effects)


def evaluate(root, meta_out, spec, jobs, held=None):
    base_metrics, base_attrs, _ = read_base(root, "development")
    pipelines, families = spec["pipelines"], spec["family_map"]
    table = portfolio_sum(base_metrics)
    scores = table.pivot(index="dataset", columns="pipeline", values="sera").reindex(columns=pipelines)
    avg = base_attrs.drop(columns="fold").groupby("dataset").mean()
    dev = avg.index.tolist()
    if set(dev) & set(spec["holdout"]):
        raise ValueError("Held-out task present in development data.")
    start = time.perf_counter()
    ledger = {}
    with threadpool_limits(limits=1):
        if held:
            metrics, attrs, _ = read_base(held, "holdout")
            if set(attrs.dataset) != set(spec["holdout"]):
                raise ValueError("Reserved cohort is incomplete.")
            ledger["ALL_DEVELOPMENT"] = dev
            recommendations = recommend(avg, scores, attrs, dev, pipelines, families, None)
            recommendations["family_seen_in_development"] = recommendations.dataset.map(
                lambda name: families[name] in {families[d] for d in dev})
        else:
            metrics = base_metrics
            groups = sorted({families[d] for d in dev})
            ledger = {group: train_names_for(group, families, dev) for group in groups}
            recommendations = pd.concat(Parallel(n_jobs=jobs, prefer="threads")(
                delayed(recommend)(avg, scores, base_attrs[base_attrs.dataset.map(families).eq(group)],
                                   ledger[group], pipelines, families, group)
                for group in groups), ignore_index=True)
    outcomes = score_totals(metrics, recommendations, pipelines, spec)
    comparisons, ablations = statistics(outcomes, families)
    summary_kind = "holdout" if held else "development"
    meta_out.mkdir(parents=True, exist_ok=True)
    portfolio_sum(metrics).to_csv(meta_out/"base_metrics_by_dataset.csv", index=False)
    recommendations.to_csv(meta_out/"recommendations_by_fold.csv", index=False)
    outcomes.to_csv(meta_out/"recommendation_by_dataset.csv", index=False)
    comparisons.to_csv(meta_out/"reference_comparisons.csv", index=False)
    ablations.to_csv(meta_out/"ablation.csv", index=False)
    base.atomic_json(meta_out/"training_ledger.json", ledger)
    study = {"phase": summary_kind, "development_datasets": len(dev),
             "evaluated_datasets": outcomes.dataset.nunique(), "evaluated_families": outcomes.family.nunique(),
             "examined": int(outcomes[outcomes.method.eq("META_PERF")].examined.sum()),
             "families_seen_in_training": sorted(set(outcomes.family) & {families[d] for d in dev}) if held else [],
             "heldout_from_meta_training": True}
    h2 = comparisons[(comparisons.subset == "all") & (comparisons.method == "META_PERF")
                     & (comparisons.reference == "BEST_AVG")].iloc[0].to_dict()
    h3 = ablations[ablations.subset.eq("all")].iloc[0].to_dict()
    h1_pipeline = scores.idxmin(axis=1).value_counts()
    study["H1"] = {"pipeline": h1_pipeline.index[0], "wins": int(h1_pipeline.iloc[0]), "n": len(scores),
                   "fraction": h1_pipeline.iloc[0]/len(scores), "passed": bool(h1_pipeline.iloc[0]/len(scores) < .5)}
    study["H2"] = {**h2, "passed": bool(h2["median_gain_pct"] >= 1 and h2["bayes_win"] >= .90
                                      and h2["family_ci_low"] > 0)}
    study["H3"] = {**h3, "passed": bool(h3["median_gain_pct"] > 0 and h3["bayes_win"] >= .90),
                  "unit": "percentage points decrease in oracle-relative regret"}
    study["meta_metrics"] = (outcomes.groupby("method")[["regret", "top1_hit_fraction", "top3_hit_fraction",
                                                        "mae_change_vs_rf_pct"]].median().to_dict(orient="index"))
    study = json.loads(pd.Series(study).to_json(double_precision=15))
    base.atomic_json(meta_out/("holdout_summary.json" if held else "summary.json"), study)
    print(json.dumps(study, indent=2), flush=True)
    return time.perf_counter()-start


def check_pilot(first, second, timing_path, result):
    def hashes(root):
        return {p.relative_to(root).as_posix(): base.sha(p) for p in root.rglob("*")
                if p.is_file() and p.name != "timing.json"}
    a, b = hashes(first), hashes(second)
    if a != b:
        raise ValueError("Pilot determinism check failed.")
    with timing_path.open() as reader:
        durations = json.load(reader)
    manifest = base.input_tables()
    eligible = manifest[manifest.status.eq("eligible")]
    eligible = eligible.assign(qsar=eligible.dataset.str.startswith("QSAR-TID-"))
    timer = pd.DataFrame(durations["tasks"]).merge(eligible, on="dataset")
    if len(timer) != 5 or durations["datasets_completed"] != 5:
        raise ValueError("Pilot must complete all five functional tests.")
    projected = {"total_seconds": 0., "non_qsar_seconds": 0., "qsar_seconds": 0.}
    for task in eligible.itertuples():
        options = timer[timer.qsar.eq(task.qsar)]
        if options.empty:
            options = timer
        closest = options.iloc[np.argmin(abs(np.log(options.n/task.n)))]
        seconds = 5*closest.cpu_seconds*(task.n/closest.n)*(task.p/closest.p)
        projected["total_seconds"] += seconds
        projected["qsar_seconds" if task.qsar else "non_qsar_seconds"] += seconds
    base.atomic_json(result, {"byte_identical_files": len(a), "functional_pilot": durations,
                              "method": "nearest log n within QSAR/non-QSAR, linear scaling in rows and columns, five folds",
                              "projected_cpu_hours": {k.replace("seconds", "hours"): v/3600
                                                      for k, v in projected.items()}})


def write_report(root, spec, protocol_path):
    dev = json.loads((root/"summary.json").read_text())
    timing = json.loads((root/"base_timing.json").read_text())
    meta_timing = json.loads((root/"meta_timing.json").read_text())
    audit = json.loads((root/"audit.json").read_text())
    failures = json.loads((root/"failures.json").read_text())
    meta = pd.read_csv(root/"reference_comparisons.csv")
    held_path = root/"holdout/holdout_summary.json"
    out = root/"E4_RELATORIO.md"

    def f(value, digits=2):
        return "—" if value is None or pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")

    def result(hypothesis):
        return "Passou" if hypothesis["passed"] else "Não passou"

    def score_table(rows):
        lines = ["| Subconjunto | Método | Referência | n | Ganho mediano | V/E/D | P(ganha) | IC95% por família | Holm |",
                 "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows.itertuples():
            lines.append(f"| {r.subset} | {r.method} | {r.reference} | {r.n} | {f(r.median_gain_pct)}% "
                         f"| {r.wins}/{r.ties}/{r.losses} | {f(r.bayes_win,3)} "
                         f"| [{f(r.family_ci_low)}%; {f(r.family_ci_high)}%] | {f(r.holm_secondary_p,3)} |")
        return lines

    h1,h2,h3 = (dev[k] for k in ("H1","H2","H3"))
    h1_label = h1["pipeline"].replace("|", r"\|")
    text = [
        "# E4 · Recomendação de pipelines para regressão desbalanceada", "",
        "A unidade do meta-aprendizado é a base. A recomendação por fold usa apenas meta-atributos "
        "do treino externo daquele fold. Cada ajuste de desenvolvimento exclui a família inteira "
        "da tarefa de teste.", "",
        "MLRS-PDS recomenda pipelines de seleção dinâmica em classificação. Meta-IR recomenda "
        "pipelines de regressão desbalanceada. O E4 testa o encontro dessas duas perguntas "
        "com controles estáticos e pós-processamento no mesmo portfólio. "
        "[MLRS-PDS](https://arxiv.org/abs/2407.07528) · [Meta-IR](https://arxiv.org/abs/2507.11901)", "",
        "## Coorte e execução", "",
        f"- Desenvolvimento elegível antes dos cortes: {len(spec['eligible_development_all'])}. "
        f"Agendadas: {len(spec['development'])}. Avaliadas: {dev['evaluated_datasets']} em "
        f"{dev['evaluated_families']} famílias, incluindo {dev['examined']} examinadas anteriormente.",
        f"- Exclusões anteriores à rodada: {spec['eligibility_status_counts']}. "
        f"Corte de orçamento: {spec['cut']}.",
        f"- Desenvolvimento: {audit['reconstructed_pipeline_folds']} métricas reconstruídas. "
        f"{len(failures)} falhas registradas. Nível base {f(timing['wall_seconds']/60)} min, "
        f"nível meta {f(meta_timing['wall_seconds']/60)} min, em {timing['workers']} trabalhadores.",
        f"- Protocolo: {protocol_path.name}. Snapshot SHA-256: {spec['source']['snapshot_sha256']}.", "",
        "## Hipóteses no desenvolvimento", "",
        "| Hipótese | Medida | Critério | Resultado |",
        "| --- | --- | --- | --- |",
        f"| H1 | {h1_label} vence {h1['wins']}/{h1['n']} ({f(100*h1['fraction'])}%) "
        f"| Menos de 50% | {result(h1)} |",
        f"| H2 | Ganho mediano {f(h2['median_gain_pct'])}%, P(ganha) {f(h2['bayes_win'],3)}, "
        f"IC [{f(h2['family_ci_low'])}%; {f(h2['family_ci_high'])}%] | Ganho ≥ 1%, "
        f"P(ganha) ≥ 0,90 e IC inferior > 0 | {result(h2)} |",
        f"| H3 | Redução mediana no arrependimento de {f(h3['median_gain_pct'])} p.p., "
        f"P(ganha) {f(h3['bayes_win'],3)} | Redução > 0 e P(ganha) ≥ 0,90 | {result(h3)} |", "",
        "## Comparações de desenvolvimento", "",
        *score_table(meta), "",
        "O IC reamostra famílias médias com peso igual. A probabilidade de Benavoli usa a "
        "ROPE de ±0,5 ponto percentual. O ajuste de Holm se aplica às comparações secundárias "
        "registradas por subconjunto. O oráculo descritivo escolhe um pipeline fixo por base. "
        "Um recomendador que alterna pipelines por fold pode superá-lo. RANDOM usa as perdas "
        "esperadas de uma escolha uniforme.", "",
        "A competência dos membros de RF e Bagging é estimada por posição no pool com sementes "
        "fixas. Árvores ajustadas em folds diferentes ocupam posições correspondentes, com "
        "treinos e estruturas distintos.", "",
        "## Coorte retida", "",
    ]
    if held_path.exists():
        held = json.loads(held_path.read_text())
        timing = json.loads((root/"holdout/timing.json").read_text())
        text.extend([
            f"Uma rodada com {held['evaluated_datasets']} bases em {held['evaluated_families']} famílias. "
            f"O nível base levou {f(timing['wall_seconds']/60)} min.",
            "O meta-modelo foi ajustado em todas as bases de desenvolvimento. "
            "Famílias que também aparecem no desenvolvimento: "
            + (", ".join(held["families_seen_in_training"]) or "nenhuma") + ".", "",
            *score_table(pd.read_csv(root/"holdout/reference_comparisons.csv")), "",
            "H1 acima descreve o desenvolvimento. Nesta coorte, H2 e H3 são reportadas com "
            "os mesmos critérios e intervalos, com menor número de famílias.",
        ])
    else:
        text.append("A avaliação reservada ainda não foi iniciada.")
    out.write_text("\n".join(text)+"\n", encoding="utf-8")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    pilot = sub.add_parser("check-pilot")
    for parameter in ("first", "second", "timing", "estimate"):
        pilot.add_argument("--"+parameter, type=Path, required=True)
    for stage in ("development", "holdout", "report"):
        cmd = sub.add_parser(stage)
        cmd.add_argument("--protocol", type=Path, default=base.PROTOCOL)
        cmd.add_argument("--output", type=Path, required=True, help="Root of the E4 experiment.")
        cmd.add_argument("--jobs", type=int, default=max(1, cpu_count()-1))
    args = parser.parse_args()
    if args.step == "check-pilot":
        check_pilot(args.first, args.second, args.timing, args.estimate)
        return
    spec = base.check_protocol(args.protocol)
    root = args.output
    if args.step == "report":
        write_report(root, spec, args.protocol)
        return
    registered_run = json.loads((root/"run_protocol.json").read_text())
    if registered_run["sha256"] != base.sha(args.protocol) or registered_run["phase"] != "development":
        raise ValueError("Development protocol checksum differs from meta-level input.")
    if args.step == "development":
        reserved = args.output/"holdout"
        if (reserved/"run_protocol.json").exists():
            raise ValueError("Cannot revise development after the start of held-out evaluation.")
        seconds = evaluate(root, args.output, spec, args.jobs)
        base.atomic_json(args.output/"meta_timing.json", {"wall_seconds": seconds, "workers": args.jobs})
    else:
        if not (args.output/"summary.json").is_file():
            raise ValueError("Development meta-evaluation must finish before holdout.")
        reserved = args.output/"holdout"
        if (reserved/"holdout_summary.json").exists():
            raise ValueError("The reserved cohort was already evaluated.")
        if not (reserved/"audit.json").exists():
            timing = base.run_base(reserved, args.protocol, "holdout", args.jobs)
            base.atomic_json(reserved/"timing.json", timing)
        seconds = evaluate(root, reserved, spec, args.jobs, held=reserved)
        base.atomic_json(reserved/"meta_timing.json", {"wall_seconds": seconds})


if __name__ == "__main__":
    main()
