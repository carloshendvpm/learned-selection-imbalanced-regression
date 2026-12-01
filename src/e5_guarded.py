"""Reanalyse the audited E4 development portfolio with a family-calibrated default."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from e2_analysis import family_interval
from e4_des_recommendation import SEED, atomic_json, sha, versions
from e4_meta import read_base

ROOT = Path(__file__).resolve().parent
E4_PROTOCOL = ROOT / "validation/e4_r2_protocol_before_run.json"
BASELINE = "HET5|STRETCH"
MARGINS = (0., 1., 2., 3., 5., 7.5, 10., 15., 20., 30., 50., None)
METHODS = ("DEFAULT", "PAIR_NO_MARGIN", "PAIR_GUARDED", "E4_META_PERF")
SOURCE_FILES = ("base_metrics.csv", "meta_features_by_fold.csv", "recommendations_by_fold.csv",
                "audit.json", "run_protocol.json", "integrity_check.json")
CODE_FILES = ("e5_guarded.py", "tests/test_e5_guarded.py", "e4_meta.py",
              "e4_des_recommendation.py", "e2_analysis.py", "meta_des_experiments.py")


@dataclass(frozen=True)
class Study:
    features: pd.DataFrame
    losses: pd.DataFrame
    abs_errors: pd.DataFrame
    families: pd.Series
    archived: pd.Series

    @property
    def tasks(self):
        return self.families.index


def protocol_payload(source, e4_protocol):
    return {
        "experiment": "E5 guarded recommendation, exploratory E4 development reanalysis",
        "baseline": BASELINE,
        "source_sha256": {name: sha(source / name) for name in SOURCE_FILES},
        "e4_protocol_sha256": sha(e4_protocol),
        "code_sha256": {name: sha(ROOT / name) for name in CODE_FILES},
        "versions": versions(),
        "seed": SEED,
        "margin_grid_pct": MARGINS,
        "outer": "leave one E4 family out",
        "inner": "up to 5 shuffled GroupKFold splits on dataset IDs; whole families stay together",
        "training": {
            "unit": "one row per dataset; mean of training-only E4 fold meta-features",
            "target": "for each challenger, log SERA default - log SERA challenger, after summing dataset folds",
            "target_floor": "1e-12 times the largest SERA in that dataset, at least 1e-300, used in fitting only",
            "model": "multi-output Ridge (alpha=1), training-only median imputation and standardization",
            "weight": "each family has total weight one; datasets within a family split that weight equally",
        },
        "decision": "for each test fold, switch to the highest scoring challenger iff its predicted "
                    "relative gain is strictly above the margin; None means keep the default on every fold",
        "calibration": "maximize mean realized gain in inner OOF, summing SERA over folds per task and averaging "
                       "task gains within each family before averaging families; ties within 1e-10 pp keep the larger margin",
        "comparisons": METHODS,
        "primary": "family-balanced mean paired relative SERA gain versus the fixed default; "
                   "percentile bootstrap on the same family-level means",
        "family_bootstrap": {"seed": 20261125, "draws": 10000},
        "secondary": "dataset median; per-family and per-dataset gains; W/T/L; action frequency; "
                     "SERA deterioration of at least 5%; global MAE versus the default",
        "excluded": "the E4 cohort of 18 previously evaluated held-out datasets",
    }


def register(source, e4_protocol, path):
    design = protocol_payload(source, e4_protocol)
    if path.exists():
        if json.loads(json.dumps(design)) != json.loads(path.read_text()):
            raise ValueError("Different protocol or input; use a new registration path.")
    else:
        atomic_json(path, design)
    return design


def load_study(source, e4_path):
    e4 = json.loads(e4_path.read_text())
    run = json.loads((source/"run_protocol.json").read_text())
    if run["phase"] != "development" or run["sha256"] != sha(e4_path):
        raise ValueError("Expected the audited E4 development run.")
    metrics, features, audit = read_base(source, "development")
    tasks = set(e4["development"])
    if set(audit["complete"]) != tasks or tasks.intersection(e4["holdout"]):
        raise ValueError("E4 development coverage or held-out separation differs from protocol.")
    integrity = json.loads((source/"integrity_check.json").read_text())
    if integrity["protocol_sha256"] != sha(e4_path) or not integrity["metrics_reconstruction"]:
        raise ValueError("Missing matching reconstruction of E4 metrics.")
    nk = len(tasks)*run["folds"]
    pipelines = e4["pipelines"]
    if BASELINE not in pipelines:
        raise ValueError("Missing fixed default.")
    features = features.set_index(["dataset", "fold"]).sort_index()
    expected = pd.MultiIndex.from_product((sorted(tasks), range(run["folds"])), names=["dataset", "fold"])
    reference = pd.read_csv(source/"recommendations_by_fold.csv").set_index(["dataset", "fold"]).sort_index()
    losses = metrics.pivot(index=["dataset", "fold"], columns="pipeline", values="sera").reindex(columns=pipelines)
    absolute = metrics.pivot(index=["dataset", "fold"], columns="pipeline", values="abs_sum").reindex(columns=pipelines)
    if not all(table.index.equals(expected) for table in (losses, absolute, features, reference)):
        raise ValueError("Invalid E4 task/fold alignment.")
    if not reference.MAJORITY.eq(BASELINE).all() or not reference.META_PERF.isin(pipelines).all():
        raise ValueError("Missing E4 fixed-default parity or archived recommendation.")
    if integrity["evaluations_rechecked"] != nk*len(pipelines) or len(metrics) != nk*len(pipelines):
        raise ValueError("E4 portfolio is incomplete.")
    for table in (losses, absolute):
        values = table.to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("E4 losses must be finite and nonnegative.")
    families = pd.Series(e4["family_map"]).reindex(sorted(tasks)).rename("family").rename_axis("dataset")
    if families.isna().any():
        raise ValueError("Missing E4 family assignment.")
    return Study(features, losses, absolute, families, reference.META_PERF)


def select_tasks(frame, tasks):
    return frame.loc[frame.index.get_level_values("dataset").isin(tasks)]


def predict_scores(study, train_tasks, query_tasks):
    """Fit targets and transform features exclusively on training families."""
    train_groups = study.families.loc[train_tasks]
    query_groups = study.families.loc[query_tasks]
    if set(train_groups).intersection(query_groups):
        raise ValueError("E5 training and prediction share a family.")
    train_feats = select_tasks(study.features, train_tasks).groupby("dataset").mean()
    train_sums = select_tasks(study.losses, train_tasks).groupby("dataset").sum().loc[train_feats.index]
    challengers = train_sums.columns.drop(BASELINE)
    floor = np.maximum(1e-300, 1e-12*train_sums.max(axis=1).to_numpy())[:, None]
    baseline = train_sums[[BASELINE]].to_numpy()
    log_gain = np.log(np.maximum(baseline, floor))-np.log(np.maximum(train_sums[challengers].to_numpy(), floor))
    family = study.families.loc[train_feats.index]
    weights = (1/family.map(family.value_counts())).to_numpy()
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x = imputer.fit_transform(train_feats)
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = Ridge(alpha=1.).fit(scaler.transform(x), log_gain, sample_weight=weights)
    query = select_tasks(study.features, query_tasks)
    estimates = model.predict(scaler.transform(imputer.transform(query)))
    best = estimates.argmax(axis=1)
    score = -100*np.expm1(-np.clip(estimates[np.arange(len(best)), best], -50, 50))
    return pd.DataFrame({"challenger": challengers.to_numpy()[best], "predicted_gain_pct": score},
                        index=query.index)


def action(scores, margin):
    if margin is None:
        return pd.Series(BASELINE, index=scores.index)
    return scores.challenger.where(scores.predicted_gain_pct > margin, BASELINE)


def realized(table, choices):
    aligned = table.loc[choices.index]
    columns = aligned.columns.get_indexer(choices)
    if (columns < 0).any():
        raise ValueError("A recommendation is missing from the portfolio.")
    return pd.Series(aligned.to_numpy()[np.arange(len(columns)), columns], index=choices.index)


def dataset_gain(candidate, default):
    method_loss = candidate.groupby("dataset").sum()
    default_loss = default.groupby("dataset").sum()
    if (default_loss <= 0).any():
        raise ValueError("A dataset has no positive default SERA; relative E5 gain is undefined.")
    return 100*(default_loss-method_loss)/default_loss


def calibrate(study, train_tasks):
    groups = study.families.loc[train_tasks]
    splitter = GroupKFold(n_splits=min(5, groups.nunique()), shuffle=True, random_state=SEED)
    scores, splits = [], []
    for fit, validation in splitter.split(train_tasks, groups=groups):
        fitting, checking = train_tasks[fit], train_tasks[validation]
        scores.append(predict_scores(study, fitting, checking))
        splits.append({"fit_families": sorted(study.families.loc[fitting].unique()),
                       "validation_families": sorted(study.families.loc[checking].unique())})
    predictions = pd.concat(scores).sort_index()
    if not predictions.index.equals(select_tasks(study.features, train_tasks).index):
        raise ValueError("Inner predictions do not cover each training fold exactly once.")
    default = study.losses.loc[predictions.index, BASELINE]
    rows = []
    for margin in MARGINS:
        choices = action(predictions, margin)
        gain = dataset_gain(realized(study.losses, choices), default)
        value = gain.groupby(study.families).mean().mean()
        rows.append({"margin_pct": margin, "keep_default": margin is None,
                     "family_mean_gain_pct": float(value), "switched_folds": int(choices.ne(BASELINE).sum())})
    best = max(item["family_mean_gain_pct"] for item in rows)
    chosen = next(item for item in reversed(rows) if item["family_mean_gain_pct"] >= best-1e-10)
    return chosen, rows, splits


def run_families(study):
    records, calibration, ledger = [], [], {}
    for family, names in study.families.groupby(study.families, sort=True):
        train = study.tasks.drop(names.index)
        chosen, margins, splits = calibrate(study, train)
        margin = chosen["margin_pct"]
        query = predict_scores(study, train, names.index)
        query["margin_pct"] = np.nan if margin is None else margin
        query["kept_default_for_family"] = chosen["keep_default"]
        query["DEFAULT"] = BASELINE
        query["PAIR_NO_MARGIN"] = action(query, 0.)
        query["PAIR_GUARDED"] = action(query, margin)
        query["E4_META_PERF"] = study.archived.loc[query.index]
        query["family"] = family
        records.append(query)
        calibration.extend({"held_family": family, **item, "selected": item is chosen} for item in margins)
        ledger[family] = {"fit_families": sorted(study.families.loc[train].unique()),
                          "held_tasks": names.index.tolist(), "inner_splits": splits}
    predictions = pd.concat(records).sort_index()
    if not predictions.index.equals(study.features.index):
        raise ValueError("Outer predictions are missing or repeated.")
    return predictions, pd.DataFrame(calibration), ledger


def summarize(study, predictions):
    rows, family_rows, summary = [], [], {}
    default = study.losses[BASELINE]
    default_abs = study.abs_errors[BASELINE].groupby("dataset").sum()
    for name in METHODS:
        choices = predictions[name]
        loss = realized(study.losses, choices)
        absolute = realized(study.abs_errors, choices).groupby("dataset").sum()
        gain = dataset_gain(loss, default)
        if (default_abs <= 0).any():
            raise ValueError("A dataset has zero default MAE; relative E5 change is undefined.")
        failures = gain < -1e-10
        changed = 100*(absolute-default_abs)/default_abs
        switched = choices.ne(BASELINE).groupby("dataset").sum()
        low, high = family_interval(gain, study.families, statistic=np.mean)
        family_gain = gain.groupby(study.families).mean()
        summary[name] = {
            "family_mean_gain_pct": float(family_gain.mean()), "family_bootstrap_95": [float(low), float(high)],
            "dataset_median_gain_pct": float(gain.median()), "dataset_wins": int((gain > 1e-10).sum()),
            "dataset_ties": int(gain.between(-1e-10, 1e-10).sum()), "dataset_losses": int(failures.sum()),
            "dataset_losses_ge_5pct": int((gain <= -5).sum()),
            "worst_dataset_gain_pct": float(gain.min()),
            "switched_datasets": int((switched > 0).sum()), "switched_folds": int(switched.sum()),
            "median_mae_change_pct": float(changed.median()),
        }
        rows.append(pd.DataFrame({"family": study.families, "method": name, "sera": loss.groupby("dataset").sum(),
                                  "gain_pct": gain, "mae_change_pct": changed, "switched_folds": switched}))
        family_rows.append(pd.DataFrame({"method": name, "gain_pct": family_gain,
                                         "datasets": study.families.value_counts()}).rename_axis("family"))
    return pd.concat(rows).rename_axis("dataset").reset_index(), pd.concat(family_rows).reset_index(), summary


def report(path, summary, protocol_path):
    def f(value, places=2):
        return f"{value:.{places}f}".replace(".", ",")

    lines = [
        "# E5 · Recomendação com margem calibrada por família", "",
        f"Reanálise exploratória de {summary['datasets']} bases e {summary['families']} famílias de desenvolvimento "
        f"do E4, com {summary['folds']} folds. A coorte de 18 bases do E4 ficou fora desta rodada. "
        "O E5 lê os meta-atributos e as perdas já auditadas do E4.", "",
        "## Regra e validação", "",
        "O padrão é HET5|STRETCH. Um Ridge multissaída estima, para cada candidato, a diferença de log SERA "
        "contra o padrão. O treinamento resume os folds de cada base e atribui peso total igual a cada família. "
        "O modelo pontua cada fold retido com os meta-atributos do respectivo treino. A diferença em log "
        "é convertida em um escore percentual.", "",
        "Em cada divisão externa, cinco partições internas excluem famílias inteiras para produzir escores "
        "fora do ajuste. A margem é escolhida entre os valores registrados usando o ganho médio realizado, "
        "com peso igual por família. A opção de manter o padrão sempre faz parte da grade. "
        "Quando duas opções empatam, prevalece a maior margem. A regra troca apenas quando "
        "o escore do melhor candidato supera estritamente essa margem.", "",
        "## Resultados fora da família de treino", "",
        "O ganho por base compara a soma de SERA nos folds com a soma do padrão. A medida primária é "
        "a média dos ganhos por família, cada qual com peso igual. O IC95% reamostra essas médias. "
        "A mediana das bases aparece à parte.", "",
        "| Regra | Média por família | IC95% | Mediana por base | V/E/D | Bases com piora ≥ 5% | Bases com troca | Δ MAE mediano |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, score in summary["methods"].items():
        low, high = score["family_bootstrap_95"]
        lines.append(f"| {method} | {f(score['family_mean_gain_pct'])}% | [{f(low)}%; {f(high)}%] "
                     f"| {f(score['dataset_median_gain_pct'])}% "
                     f"| {score['dataset_wins']}/{score['dataset_ties']}/{score['dataset_losses']} "
                     f"| {score['dataset_losses_ge_5pct']} | {score['switched_datasets']} "
                     f"| {f(score['median_mae_change_pct'])}% |")
    lines.extend(["", "PAIR_NO_MARGIN usa o mesmo Ridge e troca com escore acima de zero. "
                  "E4_META_PERF é a escolha original do E4 e serve de referência de contexto. "
                  "A comparação entre as duas regras PAIR isola a margem.", "",
                  f"A margem mudou o ganho médio por família em "
                  f"{f(summary['margin_effect_pp']['family_mean'])} p.p. frente à regra sem margem "
                  f"(IC95% de {f(summary['margin_effect_pp']['family_bootstrap_95'][0])} a "
                  f"{f(summary['margin_effect_pp']['family_bootstrap_95'][1])} p.p.).", "",
                  f"A calibração escolheu preservar sempre o padrão em {summary['families_with_no_switch_policy']} "
                  f"das {summary['families']} famílias externas. Os CSVs guardam os escores, as escolhas por fold, "
                  "todo o caminho da calibração e os ganhos por base e por família.", "",
                  "O E5 foi motivado por resultados dessas mesmas bases. A validação por família protege "
                  "o ajuste da regra. Uma avaliação em novas famílias é necessária para testar generalização "
                  "da hipótese exploratória.", "",
                  "## Reprodução", "",
                  "A partir da raiz do projeto, use o ambiente Python registrado no protocolo e uma pasta nova "
                  "para a saída.", "",
                  f"    python e5_guarded.py register --protocol {protocol_path}",
                  f"    python e5_guarded.py run --protocol {protocol_path} --output results/e5_guarded_repro",
                  "    python -m unittest discover -s tests -p 'test_e5_guarded.py'", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def run(source, e4_path, protocol_path, output):
    start = time.perf_counter()
    design = protocol_payload(source, e4_path)
    if json.loads(json.dumps(design)) != json.loads(protocol_path.read_text()):
        raise ValueError("Current inputs or code differ from the registered protocol.")
    if output.exists():
        raise FileExistsError(output)
    study = load_study(source, e4_path)
    with threadpool_limits(limits=1):
        predictions, calibration, ledger = run_families(study)
        datasets, families, methods = summarize(study, predictions)
    gain = datasets.pivot(index="dataset", columns="method", values="gain_pct")
    effect = gain.PAIR_GUARDED-gain.PAIR_NO_MARGIN
    low, high = family_interval(effect, study.families, statistic=np.mean)
    summary = {
        "datasets": len(study.tasks), "families": int(study.families.nunique()),
        "folds": len(study.features), "methods": methods,
        "margin_effect_pp": {"family_mean": float(effect.groupby(study.families).mean().mean()),
                             "family_bootstrap_95": [float(low), float(high)]},
        "families_with_no_switch_policy": int(calibration[calibration.selected].keep_default.sum()),
        "protocol_sha256": sha(protocol_path), "wall_seconds": time.perf_counter()-start,
    }
    for name in METHODS:
        predictions[f"{name}_sera"] = realized(study.losses, predictions[name])
    output.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(output/"decisions_by_fold.csv")
    datasets.to_csv(output/"scores_by_dataset.csv", index=False)
    families.to_csv(output/"scores_by_family.csv", index=False)
    calibration.to_csv(output/"calibration_by_family.csv", index=False)
    atomic_json(output/"training_ledger.json", ledger)
    report(output/"E5_RELATORIO.md", summary, protocol_path)
    atomic_json(output/"summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "run"))
    parser.add_argument("--source", type=Path, default=ROOT/"results/e4_2026-11-26_r2")
    parser.add_argument("--e4-protocol", type=Path, default=E4_PROTOCOL)
    parser.add_argument("--protocol", type=Path, default=ROOT/"validation/e5_guarded_r2_protocol.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.phase == "register":
        register(args.source, args.e4_protocol, args.protocol)
    elif args.output:
        run(args.source, args.e4_protocol, args.protocol, args.output)
    else:
        parser.error("run requires --output")


if __name__ == "__main__":
    main()
