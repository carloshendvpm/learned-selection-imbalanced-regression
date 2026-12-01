"""Write the paper tables from the verified archival contrasts."""
from pathlib import Path
import csv

paper = Path(__file__).resolve().parent
with (paper.parent / "data/central_contrasts.csv").open() as source:
    contrasts = {(r["experiment"], r["cohort"], r["method"], r["reference"]): r
                 for r in csv.DictReader(source) if r["subset"] == "all"}


def make(experiment, rows):
    result = []
    for name, method, ref in rows:
        cells = [name]
        for cohort in ("development", "holdout"):
            entry = contrasts[experiment, cohort, method, ref]
            cells += [f"{float(entry[k]):+.2f}" for k in ("sera_gain_pct", "mae_change_pct")]
        result.append(" & ".join(cells) + r" \\")
    (paper / (experiment.lower()+"_rows.tex")).write_text("\n".join([*result, r"\bottomrule"]) + "\n")


make("E6", [
    ("Local / mean", "HET5|DESWPHI", "HET5|STATIC"),
    ("Local / stack", "HET5|DESWPHI", "HET5|STACK_SERA"),
    ("Prior / stack", "HET5|DESWPHI_PRIOR", "HET5|STACK_SERA"),
])
make("E7", [
    (r"Stack / RF$_{\phi}$", "EXPP|STACK_SERA", "RF_PHI"),
    (r"kNN / RF$_{\phi}$", "EXPP|Z_KNN", "RF_PHI"),
    (r"Mass RF / RF$_{\phi}$", "EXPP|Z_RF", "RF_PHI"),
    ("kNN / own stack", "EXPP|Z_KNN", "EXPP|STACK_SERA"),
    ("Mass RF / own stack", "EXPP|Z_RF", "EXPP|STACK_SERA"),
    ("kNN / mass RF", "EXPP|Z_KNN", "EXPP|Z_RF"),
])


def source_rows(name):
    with (paper.parent / "data" / name).open() as source:
        return list(csv.DictReader(source))


common = {
    row["cohort"]: row for row in source_rows("oracle_common_summary.csv")
    if row["pool"] == "EXPP" and row["oracle"] == "l_conv"
}
activity = next(row for row in source_rows("expert_activity.csv")
                if row["cohort"] == "development" and row["pool"] == "EXPP")
fallback = {
    row["pipeline"]: row for row in source_rows("expert_fallback.csv")
    if row["cohort"] == "development"
}
block = next(row for row in source_rows("e7_wilcoxon_holm_blocks.csv")
             if (row["cohort"], row["method"], row["reference"]) == ("development", "EXPP|Z_RF", "RF_PHI"))
values = {
    "CommonConvex": f"{float(common['development']['median_margin_in_rf_pp']):.2f}",
    "CommonDefined": common["development"]["defined"],
    "CommonWins": common["development"]["specialist_wins"],
    "CommonLosses": common["development"]["het5_wins"],
    "CommonRevisit": f"{float(common['holdout']['median_margin_in_rf_pp']):.2f}",
    "CommonRevisitWins": common["holdout"]["specialist_wins"],
    "SecondaryCount": block["hypotheses"],
    "ActiveDiscard": activity["folds_with_discard"],
    "FallbackKnn": fallback["EXPP|Z_KNN"]["fallback_count"],
    "FallbackRf": fallback["EXPP|Z_RF"]["fallback_count"],
    "FallbackQueries": format(int(fallback["EXPP|Z_RF"]["queries"]), ",").replace(",", r"{,}"),
}
(paper / "review_values.tex").write_text(
    "".join(rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in values.items())
)
