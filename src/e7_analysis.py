"""Analyze the registered E7 contrasts, freeze development, then append holdout."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

from e2_analysis import bayes, family_interval
from e4_des_recommendation import sha
from e6_meta import relative, subsets, table, display
from e7_relevance_experts import (EXPERT_RULES, HELD_LABEL, MASS_RULES, PIPELINES, POOL_NAMES, PROTOCOL,
                                  check_development_registration, cohort_names, load_protocol)
from meta_des_experiments import atomic_json

PRIMARY = "EXPP|Z_KNN"
REFERENCES = ("RF_PHI", "EXPP|STACK_SERA", "HET5|STACK_SERA")
GRID = tuple(f"{pool}|{rule}" for pool in POOL_NAMES for rule in ("PI_KNN", "Z_KNN"))
SECONDARY = (*( (f"{pool}|{rule}", ref) for pool in POOL_NAMES for rule in EXPERT_RULES
                for ref in ("RF_PHI", "HET5|STACK_SERA")),
             *((name, "RF") for name in ("RF_PHI", "RF_W", "REBAGG_B")))
CRITERION = "Para cada controle, P(ganha) ≥ 0,90, IC95% por família inferior > 0 e domina > dominado. " \
            "Razão mediana de MAE frente à RF ≤ 1,03."
SUBSETS = {"all": "Todas as bases", "not_examined": "Sem as bases já examinadas",
           "le500": "Até 500 linhas", "gt500": "Acima de 500 linhas"}


def eligible_gain(values_a, values_b):
    return relative(values_a, values_b).dropna()


def paired(sera, mae, a, b, families, infer=False, rank=()):
    sa, sb, ma, mb = sera[a], sera[b], mae[a], mae[b]
    eps = {"rtol": 1e-10, "atol": 1e-12}
    same_s, same_m = np.isclose(sa, sb, **eps), np.isclose(ma, mb, **eps)
    s_win, m_win = (sa < sb) & ~same_s, (ma < mb) & ~same_m
    s_loss, m_loss = (sa > sb) & ~same_s, (ma > mb) & ~same_m
    gs, gm = eligible_gain(sa, sb), eligible_gain(ma, mb)
    r = dict(method=a, reference=b, n=len(sa), n_relative_sera=len(gs),
             sera_gain_pct=float(gs.median()), mae_change_pct=float(-gm.median()),
             dominates=int(((s_win | same_s) & (m_win | same_m) & (s_win | m_win)).sum()),
             dominated=int(((s_loss | same_s) & (m_loss | same_m) & (s_loss | m_loss)).sum()))
    if infer:
        if not len(gs):
            raise ValueError(f"Undefined SERA contrast: {a} vs {b}")
        lose, rope, win = bayes(gs.to_numpy(), rope=.5)
        low, high = family_interval(gs, families)
        r.update(p_knn_or_method=float(win), p_rope=float(rope), p_reference=float(lose),
                 ci_low=float(low), ci_high=float(high))
    gains = {"sera": gs, "mae": gm}
    for metric in rank:
        values = gains[metric]
        nonzero = values[values != 0]
        r[f"{metric}_wilcoxon"] = float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.
    return r


def holm(rows, metric):
    high = 0.
    ordered = sorted(rows, key=lambda r: r[f"{metric}_wilcoxon"])
    for i, row in enumerate(ordered):
        high = max(high, (len(rows) - i) * row[f"{metric}_wilcoxon"])
        row[f"{metric}_holm"] = min(1., high)


def decision(he1, mae_ratio, he3):
    if not np.isfinite(mae_ratio):
        raise ValueError("Median MAE ratio versus RF is undefined.")
    if all(r["passed"] for r in he1):
        return "SEGUIR-DES" if he3["rope_verdict"] == "Z_KNN" else "SEGUIR-agregação"
    if all(r["sera_criteria"] for r in he1) and mae_ratio > 1.03:
        return "TROCA"
    return "PARAR"


def subsets_analysis(sera, mae, bounds, fallback, support, families):
    rf = mae.RF
    valid = rf > 0
    ratios = (mae[PRIMARY] / rf.where(valid)).where(valid | mae[PRIMARY].ne(0), 1.)
    ratio = float(ratios.median())
    he1 = [paired(sera, mae, PRIMARY, b, families, infer=True) for b in REFERENCES]
    for row in he1:
        row["sera_criteria"] = row["p_knn_or_method"] >= .90 and row["ci_low"] > 0
        row["dominance_criterion"] = row["dominates"] > row["dominated"]
        row["mae_criterion"] = ratio <= 1.03
        row["passed"] = row["sera_criteria"] and row["dominance_criterion"] and row["mae_criterion"]

    grid = [dict(pipeline=p, sera_median=float(sera[p].median()), mae_median=float(mae[p].median()))
            for p in GRID]
    grid_pairs = [paired(sera, mae, p, q, families, rank=("sera", "mae")) for p, q in combinations(GRID, 2)]
    for metric in ("sera", "mae"):
        holm(grid_pairs, metric)
    min_s = [x["pipeline"] for x in grid if x["sera_median"] == min(v["sera_median"] for v in grid)]
    min_m = [x["pipeline"] for x in grid if x["mae_median"] == min(v["mae_median"] for v in grid)]

    he3 = paired(sera, mae, PRIMARY, "EXPP|Z_RF", families, infer=True)
    categories = [("equivalência", he3["p_rope"]), ("Z_RF", he3["p_reference"]),
                  ("Z_KNN", he3["p_knn_or_method"])]
    he3["rope_verdict"] = max(categories, key=lambda pair: pair[1])[0]
    he4 = [paired(sera, mae, PRIMARY, f"EXPP|{rule}", families) for rule in ("DESWPHI", "ROUTE")]
    he5 = []
    for pool, rows in bounds.groupby("pool"):
        sums = rows.groupby("dataset")[["l_hard", "l_conv", "stack_sera"]].sum()
        for key in ("l_hard", "l_conv"):
            gain = eligible_gain(sums[key], sums.stack_sera)
            he5.append(dict(pool=pool, oracle=key, n=len(gain), gain_pct=float(gain.median())))
    secondary = [paired(sera, mae, p, q, families, rank=("sera",)) for p, q in SECONDARY]
    holm(secondary, "sera")

    fallback_summary = []
    for p in (f"{pool}|{rule}" for pool in POOL_NAMES for rule in MASS_RULES):
        rows = fallback[fallback.pipeline.eq(p)]
        n, count = int(rows.queries.sum()), int(rows["count"].sum())
        fallback_summary.append(dict(pipeline=p, queries=n, fallback_count=count, fraction=count/n))
    discard_summary = []
    for pool, rows in support.groupby("pool"):
        n, count = len(rows), int(rows.discarded.sum())
        discard_summary.append(dict(pool=pool, opportunities=n, discarded=count, fraction=count/n))

    return {"n": len(sera), "median_mae_ratio_vs_rf": ratio, "he7_1": he1,
            "he7_2": {"grid": grid, "pairs": grid_pairs, "sera_min": min_s, "mae_min": min_m,
                      "prediction_matches": PRIMARY in min_s and "EXPM|PI_KNN" in min_m},
            "he7_3": he3, "he7_4": he4, "he7_5": he5, "secondary": secondary,
            "fallback": fallback_summary, "discard": discard_summary}


def analyse(root, spec, phase):
    start = time.perf_counter()
    directory = root / phase
    names = cohort_names(spec, phase)
    families = spec["family_map"]
    audit = json.loads((directory / "audit.json").read_text())
    if (audit["folds"], audit["pipeline_folds_reconstructed"], audit["oracle_pool_folds_reconstructed"]) != (
            len(names)*5, len(names)*5*len(PIPELINES), len(names)*5*3):
        raise ValueError(f"Incomplete verified E7 coverage for {phase}.")
    if not all(audit[k] for k in ("same_e4_e6_rows_targets_and_relevance", "same_archived_e6_predictions",
                                  "oracle_order_verified", "all_predictions_finite", "weights_verified")):
        raise ValueError(f"Missing audit validation for {phase}.")
    data = pd.read_csv(directory / "base_metrics_by_dataset.csv", float_precision="round_trip")
    bounds = pd.read_csv(directory / "oracle_bounds.csv", float_precision="round_trip")
    fallback = pd.read_csv(directory / "fallback_by_fold.csv", float_precision="round_trip")
    discard = pd.read_csv(directory / "expert_support_by_fold.csv")
    sera = data.pivot(index="dataset", columns="pipeline", values="sera")
    mae = data.pivot(index="dataset", columns="pipeline", values="mae")
    sizes = data.loc[data.pipeline.eq("RF")].set_index("dataset").n
    if set(sera.index) != set(names) or set(sera.columns) != set(PIPELINES):
        raise ValueError(f"Unexpected E7 cohort or portfolio for {phase}.")
    result = {}
    with threadpool_limits(1):
        for subset, ids in subsets(sorted(names), sizes, spec["examined"]).items():
            if not ids:
                raise ValueError(f"E7 requested subset has no data: {phase}/{subset}")
            filtered = [frame[frame.dataset.isin(ids)] for frame in (bounds, fallback, discard)]
            result[subset] = subsets_analysis(sera.loc[ids], mae.loc[ids], *filtered, families)
    result_all = result["all"]
    overlap = sorted({families[n] for n in spec["development"]} & {families[n] for n in spec["holdout"]})
    summary = {"cohort": HELD_LABEL if phase == "holdout" else "desenvolvimento",
               "n": len(names), "families": len({families[n] for n in names}),
               "shared_families": overlap, "subsets": result, "wall_seconds": time.perf_counter()-start}
    if phase == "development":
        summary["decision"] = decision(result_all["he7_1"], result_all["median_mae_ratio_vs_rf"],
                                       result_all["he7_3"])
    atomic_json(directory / "analysis.json", summary)
    return summary


def number(value, precision=2):
    if not np.isfinite(value):
        return "—"
    if value != 0 and abs(value) < 10**(-precision):
        return f"{value:.2e}".replace(".", ",")
    return display(value, precision)


def contrast_rows(rows):
    for r in rows:
        yield (r["method"], r["reference"], number(r["sera_gain_pct"]), number(r["mae_change_pct"]),
               f'{r["dominates"]}/{r["dominated"]}')


def result_section(label, data):
    lines = [f"## {label}", "", f"{data['n']} bases em {data['families']} famílias.", ""]
    if "decision" in data:
        lines.extend([f"**Decisão registrada aplicada ao desenvolvimento: {data['decision']}.**", ""])
    else:
        lines.extend(["Famílias em comum com desenvolvimento: " + ", ".join(data["shared_families"]) + ".", ""])
    for subset, name in SUBSETS.items():
        r = data["subsets"][subset]
        g = r["he7_2"]
        q = r["he7_3"]
        lines.extend([f"### {name} ({r['n']})", "", "**HE7-1**", "",
                      f"Razão mediana de MAE de {PRIMARY} frente à RF: "
                      f"{number(r['median_mae_ratio_vs_rf'], 4)}.", ""])
        lines += table(("Referência", "Ganho SERA %", "ΔMAE %", "P(ganha)", "IC95% SERA",
                        "Domina/dominado", "Resultado"),
                      ((v["reference"], number(v["sera_gain_pct"]), number(v["mae_change_pct"]),
                        number(v["p_knn_or_method"], 4),
                        f"{number(v['ci_low'])} a {number(v['ci_high'])}",
                        f'{v["dominates"]}/{v["dominated"]}', "Passou" if v["passed"] else "Aquém")
                       for v in r["he7_1"]))
        lines += ["", "**HE7-2 · Grade de compatibilidade**", ""]
        lines += table(("Pipeline", "SERA mediana", "MAE mediano"),
                       ((v["pipeline"], number(v["sera_median"], 4), number(v["mae_median"], 4))
                        for v in g["grid"]))
        lines += ["", "Menor SERA: " + ", ".join(g["sera_min"]) + ". Menor MAE: " +
                  ", ".join(g["mae_min"]) + ".", ""]
        lines += table(("Pipeline", "Referência", "SERA %", "ΔMAE %", "Domina/dominado",
                        "Holm SERA", "Holm MAE"),
                       ((*values, number(v["sera_holm"], 4), number(v["mae_holm"], 4))
                        for values, v in zip(contrast_rows(g["pairs"]), g["pairs"], strict=True)))
        lines += ["", "**HE7-3 · Massa KNN frente à massa RF**", "",
                  f"Ganho SERA {number(q['sera_gain_pct'])}%. "
                  f"ΔMAE {number(q['mae_change_pct'])}%. "
                  f"Domina/dominado {q['dominates']}/{q['dominated']}. "
                  f"Probabilidades (KNN, ROPE, RF) {number(q['p_knn_or_method'], 4)}, "
                  f"{number(q['p_rope'], 4)}, {number(q['p_reference'], 4)}. "
                  f"Categoria dominante {q['rope_verdict']}.", "",
                  "**HE7-4 · Competência local e roteamento inspirado no SER**", ""]
        lines += table(("Pipeline", "Referência", "Ganho SERA %", "ΔMAE %", "Domina/dominado"),
                       contrast_rows(r["he7_4"]))
        lines += ["", "**HE7-5 · Ganho SERA dos tetos sobre o stacking de cada pool**", ""]
        lines += table(("Pool", "Teto", "Ganho mediano %", "Bases"),
                       ((v["pool"], v["oracle"], number(v["gain_pct"]), v["n"]) for v in r["he7_5"]))
        lines += ["", "**Fallback para RF global por consulta**", ""]
        lines += table(("Pipeline", "Consultas com fallback", "Consultas", "Fração %"),
                       ((v["pipeline"], v["fallback_count"], v["queries"], number(100*v["fraction"], 4))
                        for v in r["fallback"]))
        lines += ["", "**Experts descartados por base, fold e região**", ""]
        lines += table(("Pool", "Descartados", "Oportunidades", "Fração %"),
                       ((v["pool"], v["discarded"], v["opportunities"], number(100*v["fraction"]))
                        for v in r["discard"]))
        lines += ["", "**Contrastes secundários descritivos**", ""]
        lines += table(("Pipeline", "Referência", "Ganho SERA %", "ΔMAE %", "Domina/dominado", "Holm SERA"),
                       ((*values, number(v["sera_holm"], 4))
                        for values, v in zip(contrast_rows(r["secondary"]), r["secondary"], strict=True)))
        lines.append("")
    return lines


def write_development(output, spec):
    registration = output / "development_registration.json"
    report = output / "E7_RELATORIO.md"
    if registration.exists() or report.exists():
        raise ValueError("E7 development is already written.")
    data = analyse(output, spec, "development")
    pilot = json.loads((output / "pilot_verification.json").read_text())
    lines = [
        "# E7 · Especialistas por região do alvo e massa de relevância local", "",
        "Rodada pós-hoc e exploratória. As hipóteses surgiram da leitura do E6 e de uma revisão "
        "da literatura feita depois dele.", "",
        "A identidade que decompõe o preditor ótimo de SERA em médias ponderadas por região "
        "segue da soma das máscaras. O experimento mede o desempenho em amostra finita dos "
        "estimadores dessa massa, diante de controles que incluem RF_PHI e stacking com SERA.", "",
        "## Antecedentes", "",
        "- Orhobor et al. combinam regressores por intervalo com probabilidades de um classificador e "
        "avaliam R². O E7 estima massa suave ponderada por relevância e avalia SERA. "
        "[Imbalanced regression using regressor-classifier ensembles](https://doi.org/10.1007/s10994-022-06199-4)",
        "- Rashiwa e Branco usam especialização por segmento e regularização para ligar segmentos. "
        "O ROUTE usa uma regra simplificada inspirada no SER e funciona como controle para os "
        "estimadores de massa. [Segmentation Expert-Mixture Regularization](https://proceedings.mlr.press/v318/rashiwa26a.html)",
        "- Zhou e Lin investigam ganho regional sobre uma combinação convexa estática sob mudança "
        "de distribuição. O E7 testa especialistas por região de relevância e usa SERA. "
        "[When Does Dynamic Ensembling Pay Off?](https://arxiv.org/abs/2608.18330)",
        "- REBAGG_B é uma implementação própria inspirada no REBAGG. Cada uma das 50 árvores "
        "recebe floor(n/2) sorteios com reposição de cada estrato do treino. "
        "[REBAGG](https://proceedings.mlr.press/v94/branco18a.html)", "",
        "## Como ler os resultados", "",
        CRITERION, "",
        "Ganho positivo em SERA indica redução da perda. ΔMAE negativo indica redução do MAE. "
        "Dominância é melhorar pelo menos uma métrica sem piorar a outra. O Bayes usa ROPE de 0,5%. "
        "O IC reamostra famílias. A HE7-2 apresenta medianas dos valores brutos por base. "
        "Os tetos usam o alvo externo retrospectivamente e ficam fora das decisões.", "",
        "O suporte mínimo é avaliado no treino externo. Os experts que passam entram nos três "
        "ajustes internos usando somente suas linhas de peso positivo. Os pesos de consulta "
        "são calculados no pool ativo. Fallback de massa zero usa a RF global.", "",
        "Na primeira suíte, pesos unitários explícitos acionaram um sorteio de bootstrap diferente "
        "no scikit-learn e falharam no teste de paridade entre RF_PHI e RF. Com autorização, "
        "o ajuste passou a usar a chamada sem pesos quando todas as linhas selecionadas têm peso "
        "um. A correção precedeu o registro e os pilotos. "
        "[Registro da invalidação prévia](../../validation/e7_pre_run_invalidation.json).", "",
        "## Piloto", "",
        f"Os dois pilotos coincidiram em {len(pilot['same_files'])} arquivos. A estimativa inicial "
        f"de tempo para o nível base de desenvolvimento foi {number(pilot['estimated_development_wall_seconds'],1)} s, "
        "por extrapolação sobre o E6.", "",
    ]
    lines += result_section("Desenvolvimento", data)
    report.write_text("\n".join(lines) + "\n")
    tracked = ("E7_RELATORIO.md", "development/analysis.json", "development/audit.json")
    receipt = {"protocol_sha256": spec["protocol_sha256"],
               "file_sha256": {name: sha(output / name) for name in tracked}}
    atomic_json(registration, receipt)
    print(f"Desenvolvimento registrado · decisão {data['decision']} · SHA-256 {receipt['file_sha256']['E7_RELATORIO.md']}",
          flush=True)


def finish(output, spec, protocol_path):
    receipt = check_development_registration(output, spec)
    report = output / "E7_RELATORIO.md"
    development = json.loads((output / "development/analysis.json").read_text())
    held = analyse(output, spec, "holdout")
    pilot = json.loads((output / "pilot_verification.json").read_text())
    times = {"pilot_a": pilot["first"]["wall_seconds"], "pilot_b": pilot["second"]["wall_seconds"],
             "pilot_estimate_development_base": pilot["estimated_development_wall_seconds"]}
    audits = {}
    for phase, analysis in (("development", development), ("holdout", held)):
        base_time = json.loads((output / f"{phase}_timing.json").read_text())
        times[f"{phase}_base"] = base_time["wall_seconds"]
        times[f"{phase}_analysis"] = analysis["wall_seconds"]
        audits[phase] = json.loads((output / phase / "audit.json").read_text())
    summary = {"status": "pós-hoc e exploratório", "protocol_sha256": spec["protocol_sha256"],
               "development_registration": receipt, "decision": development["decision"],
               "timing_seconds": times, "pilot_matching_files": len(pilot["same_files"]),
               "audits": audits, "development": development, "holdout": held}
    lines = result_section(f"Coorte retida · {HELD_LABEL}", held)
    lines += ["## Auditoria e duração", "",
              f"SHA-256 da seção de desenvolvimento antes da coorte retida: "
              f"`{receipt['file_sha256']['E7_RELATORIO.md']}`.", "",
              "A auditoria conferiu linhas, alvo e relevância do E4 e do E6, previsões arquivadas "
              "dos dois controles HET5, métricas reconstruídas, pesos e ordenação dos tetos.", ""]
    lines += table(("Etapa", "Segundos"), ((name, number(v, 1)) for name, v in times.items()))
    lines += ["", "## Reprodução", "", "No ambiente registrado, a partir da raiz do projeto.", "",
              "    python -m unittest discover -s tests",
              f"    python e7_relevance_experts.py register --protocol {protocol_path}",
              "    saida=results/e7_repro",
              f"    python e7_relevance_experts.py pilot --protocol {protocol_path} --output \"$saida\"",
              f"    python e7_relevance_experts.py development --protocol {protocol_path} --output \"$saida\"",
              f"    python e7_analysis.py development --protocol {protocol_path} --output \"$saida\"",
              f"    python e7_relevance_experts.py holdout --protocol {protocol_path} --output \"$saida\"",
              f"    python e7_analysis.py report --protocol {protocol_path} --output \"$saida\"", ""]
    with report.open("a") as file:
        file.write("\n" + "\n".join(lines))
    atomic_json(output / "summary.json", summary)
    print(f"E7 finalizado · {development['decision']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "report"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = load_protocol(args.protocol)
    if args.stage == "development":
        write_development(args.output, spec)
    else:
        finish(args.output, spec, args.protocol)


if __name__ == "__main__":
    main()
