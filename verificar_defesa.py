"""Recompute the defense's E8/E9 paired medians from the archived fold losses."""
from collections import defaultdict
import csv
import json
from math import isclose
from statistics import median

FIXED = "stack_fixo"
REGIONAL = "stack_regional"
GUARDED = "stack_com_margem"
PAIRS = ((REGIONAL, FIXED), (GUARDED, FIXED), (GUARDED, REGIONAL))
FIELDS = ("cohort", "method", "reference", "bases", "sera_gain_pct", "mae_change_pct")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def relative_loss(method, reference):
    if isclose(method, reference, rel_tol=1e-10, abs_tol=1e-12):
        return 0.0
    require(reference > 0, "Unexpected denominator in the SERA or MAE comparison.")
    return 100 * (reference - method) / reference


def paired_medians(losses, cohort, method, reference):
    sera, mae = [], []
    for (split, dataset), pipelines in losses.items():
        if split != cohort:
            continue
        a, b = pipelines[method], pipelines[reference]
        require(a[2] == b[2], f"Query count differs for {dataset}.")
        sera.append(relative_loss(a[0], b[0]))
        mae.append(-relative_loss(a[1] / a[2], b[1] / b[2]))
    return len(sera), median(sera) or 0.0, median(mae) or 0.0


def verify_defense(data):
    protocol = json.loads((data.parent / "protocolos/e4_r2_protocol_before_run.json").read_text())
    ledger = json.loads((data / "e4_meta_treino_wine_quality.json").read_text())
    family = protocol["family_map"]
    require(ledger["held_family"] == family["wine_quality"]
            and set(ledger["datasets_meta_treino"]) == {
                name for name in protocol["development"] if family[name] != family["wine_quality"]},
            "The wine_quality family differs from the meta-training record.")
    example = [r for r in rows(data / "e4_escolhas_desenvolvimento.csv")
               if (r["dataset"], r["fold"]) == ("wine_quality", "0")]
    require(len(example) == 1 and (example[0]["META_PERF"], example[0]["MAJORITY"])
            == ("BAG50|STRETCH", "HET5|STRETCH"), "O exemplo do E4 diverge do registro.")

    back = rows(data / "e8/metricas_por_dobra.csv")
    fold_rows = rows(data / "e9/metricas_por_dobra.csv")
    require(len(back) == 1210 and back == [r for r in fold_rows if r["pipeline"] in (FIXED, REGIONAL)],
            "The two E9 candidate metrics differ from the archived E8 values.")
    losses = defaultdict(dict)
    actual = set()
    for r in fold_rows:
        cohort, dataset, pipeline, fold = (r[k] for k in ("cohort", "dataset", "pipeline", "fold"))
        key = cohort, dataset, fold, pipeline
        require(key not in actual, f"Dobra duplicada: {key}.")
        actual.add(key)
        totals = losses[cohort, dataset].setdefault(pipeline, [0., 0., 0])
        totals[0] += float(r["sera"])
        totals[1] += float(r["abs_sum"])
        totals[2] += int(r["n"])
    e9_spec = json.loads((data.parent / "protocolos/e9_guarded_stacking_protocol.json").read_text())
    expected = {(cohort, dataset, str(fold), pipeline)
                for cohort in ("development", "holdout") for dataset in e9_spec[cohort]
                for fold in range(e9_spec["outer_splits"]) for pipeline in (FIXED, REGIONAL, GUARDED)}
    require(actual == expected and len(actual) == 1815, "The E9 fold grid is incomplete.")

    e8_table = {r["cohort"]: r for r in rows(data / "e8/resumo.csv")}
    e9_table = {(r["cohort"], r["method"], r["reference"]): r for r in rows(data / "e9/resumo.csv")}
    results = []
    for cohort in ("development", "holdout"):
        for method, reference in PAIRS:
            count, sera, mae = paired_medians(losses, cohort, method, reference)
            reported = e9_table[cohort, method, reference]
            require(int(reported["bases"]) == count
                    and isclose(sera, float(reported["median_gain_pct"]), abs_tol=1e-10)
                    and isclose(mae, float(reported["median_mae_change_pct"]), abs_tol=1e-10),
                    f"E9 medians differ from the record: {cohort}/{method}/{reference}.")
            if method == REGIONAL:
                old = e8_table[cohort]
                require(int(old["bases"]) == count and isclose(sera, float(old["sera_mediana_pct"]), abs_tol=1e-10)
                        and isclose(mae, float(old["mae_mediana_pct"]), abs_tol=1e-10),
                        f"E8 medians differ from the record: {cohort}.")
            results.append(dict(zip(FIELDS, (cohort, method, reference, count, sera, mae), strict=True)))

    activity = {r["cohort"]: r for r in rows(data / "e9/atividade.csv")}
    totals = defaultdict(lambda: [0, 0, 0, 0])
    gates = rows(data / "e9/limiares_por_regiao.csv")
    require(len(gates) == 1210, "Missing regional thresholds.")
    for r in gates:
        has_margin = r["margem_pp"] != ""
        switch = has_margin and float(r["ganho_previsto_pct"]) > float(r["margem_pp"])
        require(r["troca"] == str(switch), "The switch decision differs from the registered margin.")
        x = totals[r["cohort"]]
        x[0] += int(r["consultas"])
        x[1] += int(r["consultas"]) if switch else 0
        x[2] += int(has_margin)
        x[3] += int(switch)
    changed = {}
    for cohort, r in activity.items():
        require(tuple(totals[cohort]) ==
                tuple(int(r[k]) for k in ("queries","activated","regions_calibrated","regions_approved")),
                f"Atividade da troca diverge em {cohort}.")
        require(0 <= int(r["changed"]) <= int(r["activated"]), f"Invalid count of changed predictions in {cohort}.")
        changed[cohort] = 100 * int(r["changed"]) / int(r["queries"])
    require(f"{changed['development']:.2f}" == "17.22", "A frequência do E9 na defesa diverge do registro.")
    return results, example[0], changed


def write_defense_table(path, results):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
