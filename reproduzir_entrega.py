"""Verify and reproduce the artifact from archived evidence."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys

from verificar_defesa import verify_defense, write_defense_table

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCES = ROOT / "src"
FIGURE_SOURCE = SOURCES / "results/ijcnn_2027_final/make_figures.py"
TABLE_FILES = ("e6_rows.tex", "e7_rows.tex", "review_values.tex")
PLOT_INPUTS = ("central_contrasts.csv", "oracle_common_by_dataset.csv",
               "correction_components_by_dataset.csv")
TABLE_INPUTS = ("oracle_common_summary.csv", "expert_activity.csv",
                "expert_fallback.csv", "e7_wilcoxon_holm_blocks.csv")
AUDIT_FILES = (*PLOT_INPUTS, *TABLE_INPUTS, "recommendations_reconstructed.csv",
               "cohort_inventory.csv", "early_contrasts.csv", "predictions_manifest.csv")
COMPARISONS = (
    ("E6", "HET5|DESWPHI", "HET5|STATIC", "1.43", "-0.96"),
    ("E6", "HET5|DESWPHI", "HET5|STACK_SERA", "-6.31", "-2.09"),
    ("E6", "HET5|DESWPHI_PRIOR", "HET5|STACK_SERA", "0.06", "-0.16"),
    ("E7", "EXPP|Z_KNN", "EXPP|STACK_SERA", "8.58", "-18.35"),
    ("E7", "EXPP|Z_RF", "EXPP|STACK_SERA", "12.19", "-7.40"),
    ("E7", "EXPP|Z_KNN", "RF_PHI", "-2.47", "-0.27"),
    ("E7", "EXPP|Z_RF", "RF_PHI", "1.07", "3.43"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(directory, name):
    with (directory / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_json(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def verify_manifest():
    verified = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, sep, relative = line.partition("  ")
        path = ROOT / relative
        require(sep and re.fullmatch("[0-9a-f]{64}", digest) and relative not in verified
                and path.resolve().is_relative_to(ROOT) and not path.is_symlink(),
                f"Invalid manifest entry: {line}")
        require(path.is_file(), f"Missing file: {relative}")
        require(sha256(path.read_bytes()).hexdigest() == digest, f"SHA-256 mismatch: {relative}")
        verified.add(relative)
    require(verified, "Empty manifest.")
    return len(verified)


def verify_claims(directory):
    spec = read_json(ROOT / "protocolos", "e4_r2_protocol_before_run.json")
    choices = read_csv(directory, "e4_escolhas_desenvolvimento.csv")
    expected = {(dataset, str(fold)) for dataset in spec["development"] for fold in range(5)}
    require(len(choices) == len(expected) == 515
            and {(r["dataset"], r["fold"]) for r in choices} == expected,
            "E4 dataset and fold keys differ from the protocol.")
    require(all(r["MAJORITY"] == "HET5|STRETCH" for r in choices)
            and sum(r["META_PERF"] != r["MAJORITY"] for r in choices) == 266,
            "E4 decisions differ from the record.")
    scores = {method: {} for method in ("META_PERF", "MAJORITY", "BEST_AVG")}
    for row in read_csv(directory, "recommendations_reconstructed.csv"):
        method = row["method"]
        if row["experiment"] == "E4" and row["cohort"] == "development" and method in scores:
            require(row["dataset"] not in scores[method], f"Duplicate row in E4: {row}")
            scores[method][row["dataset"]] = float(row["sera"])
    for method, entries in scores.items():
        require(entries.keys() == set(spec["development"]), f"Incomplete E4 cohort: {method}")
    for method, result in (("MAJORITY", "0.00"), ("BEST_AVG", "6.16")):
        differences = [100 * (reference - scores["META_PERF"][base]) / reference
                       for base, reference in scores[method].items()]
        require(f"{median(differences):.2f}" == result, f"E4 gain differs from the record: {method}")

    contrasts = read_csv(directory, "central_contrasts.csv")
    require(len(contrasts) == 360, "Unexpected number of E6/E7 contrasts.")
    central = {(r["experiment"], r["method"], r["reference"]): r for r in contrasts
               if r["cohort"] == "development" and r["subset"] == "all"}
    for exp, method, reference, sera, mae in COMPARISONS:
        row = central[exp, method, reference]
        require(f"{float(row['sera_gain_pct']):.2f}" == sera
                and f"{float(row['mae_change_pct']):.2f}" == mae, f"Contrast differs from the record: {method} / {reference}")
    mass = central["E7", "EXPP|Z_RF", "RF_PHI"]
    require(tuple(f"{float(mass[k]):.2f}" for k in ("family_ci_low", "family_ci_high")) == ("-1.69", "4.93"),
            "E7 family-level interval differs from the record.")
    oracles = {r["cohort"]: r for r in read_csv(directory, "oracle_common_summary.csv")
               if r["pool"] == "EXPP" and r["oracle"] == "l_conv"}
    for cohort, wins, defined, margin in (("development", "83", "103", "30.68"), ("holdout", "10", "18", "4.20")):
        row = oracles[cohort]
        require(row["specialist_wins"] == wins and row["defined"] == defined and row["zero_rf"] == "0"
                and f"{float(row['median_margin_in_rf_pp']):.2f}" == margin, f"Oracle result differs from the record: {cohort}")
    early = read_json(directory, "early_results.json")["e1"]
    e2 = read_json(directory, "audit_receipt.json")["E2"]
    require(tuple(f"{early[k]['median']:.3f}" for k in ("auc_rarity_anchor", "auc_benefit_wercs"))
            == ("0.916", "0.511"), "Median AUCs differ from the record.")
    require((e2["old_matched"], e2["relaxed"]) == (19, 11)
            and f"{e2['matched_gain_pct']:.2f}" == "-1.00"
            and f"{e2['extended_gain_pct']:.2f}" == "-0.08", "E2 control differs from the record.")


def demonstrate():
    files = verify_manifest()
    verify_claims(DATA)
    recent, example, changed = verify_defense(DATA)
    print(f"Verified {files} files.")
    print(f"E4 wine_quality, fold 0: recommender {example['META_PERF']}; MAJORITY {example['MAJORITY']}.")
    print("Development | SERA gain (%) | MAE change (%)")
    for exp, method, reference, sera, mae in COMPARISONS:
        print(f"{exp} {method} / {reference} | {float(sera):+.2f} | {float(mae):+.2f}")
    print("E4 META_PERF vs. MAJORITY: 266/515 different decisions. Median SERA gain: 0.00%.")
    print("E7 EXPP vs. HET5 convex oracles: EXPP had lower SERA on 83/103 datasets.")
    print("E1/E2: median AUCs of 0.916 and 0.511. The control matched 19 datasets, with an extension to 30.")
    print("E8/E9 | Cohort | Method / reference | SERA gain (%) | MAE change (%)")
    for r in recent:
        print(f"{r['cohort']} | {r['method']} / {r['reference']} | "
              f"{r['sera_gain_pct']:+.2f} | {r['mae_change_pct']:+.2f}")
    print(f"E9: {changed['development']:.2f}% of predictions changed in development.")


def reproduce(output):
    verify_manifest()
    verify_claims(DATA)
    recent, _, _ = verify_defense(DATA)
    output.mkdir(parents=True, exist_ok=False)
    (output / "data").mkdir()
    (output / "paper").mkdir()
    write_defense_table(output / "tabela_e8_e9.csv", recent)
    for name in (*PLOT_INPUTS, *TABLE_INPUTS):
        shutil.copyfile(DATA / name, output / "data" / name)
    shutil.copyfile(ROOT / "paper/make_tables.py", output / "paper/make_tables.py")
    figure_script = output / "make_figures.py"
    shutil.copyfile(FIGURE_SOURCE, figure_script)
    subprocess.run([sys.executable, str(figure_script)], check=True)
    subprocess.run([sys.executable, str(output / "paper/make_tables.py")], check=True)
    for name in TABLE_FILES:
        require((output / "paper" / name).read_bytes() == (ROOT / "paper" / name).read_bytes(),
                f"Generated table or macros differ from the archived files: {name}")
    require(len(list((output / "figures").glob("*.pdf"))) == 4
            and len(list((output / "figures").glob("*.png"))) == 4, "Incomplete set of figures.")
    print(f"Verified tables and figures in {output}")


def audit(workspace, output):
    verify_manifest()
    verify_defense(DATA)
    protocol = workspace / "validation/e4_r2_protocol_before_run.json"
    e4_runs = workspace / "results/e4_2026-11-26_r2"
    require((workspace / "data/meta_ir").is_dir() and protocol.is_file() and e4_runs.is_dir(),
            "Supply the original archive root containing predictions and data/meta_ir.")
    # Point the historical analysis to the archive and the requested output directory.
    sys.path[:0] = [str(SOURCES / "results/ijcnn_2027_revisao"), str(SOURCES)]
    import pandas as pd
    import verificar_revisao as review

    output.mkdir(parents=True, exist_ok=False)
    review.ROOT = review.archive.ROOT = workspace
    review.DATA = output
    review.main()
    for name in AUDIT_FILES:
        actual = pd.read_csv(output / name, float_precision="round_trip")
        expected = pd.read_csv(DATA / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-12,
                                      obj=name)
    shutil.copyfile(DATA / "e4_escolhas_desenvolvimento.csv", output / "e4_escolhas_desenvolvimento.csv")
    actual_choices = read_csv(e4_runs, "recommendations_by_fold.csv")
    released_choices = read_csv(output, "e4_escolhas_desenvolvimento.csv")
    expected_choices = [{key: row[key] for key in released_choices[0]} for row in actual_choices]
    require(released_choices == expected_choices, "Published E4 choices differ from the original record.")
    verify_claims(output)
    receipt = read_json(output, "audit_receipt.json")
    baseline = read_json(DATA, "audit_receipt.json")
    for name in ("prediction_files_E4_E6_E7", "early_prediction_files_E2_E2b",
                 "per_fold_metrics", "direct_contrasts", "oracle_pool_folds",
                 "zero_stack_denominators_across_components"):
        require(receipt[name] == baseline[name], f"Count differs from the archived record: {name}")
    require(receipt["max_normalized_closure_pp"] < 1e-8, "The SERA decomposition closure error exceeds the tolerance.")
    print(f"Archives verified. Recomputed results in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    verify = modes.add_parser("verify", aliases=["verificar"], help="check the artifact and print the central results")
    verify.set_defaults(mode="verify")
    render = modes.add_parser("reproduce", aliases=["reproduzir"], help="regenerate tables and figures from archived summaries")
    render.add_argument("--output", "--saida", type=Path, required=True)
    archive = modes.add_parser("audit", aliases=["auditar"], help="rerun the analysis from locally archived predictions")
    render.set_defaults(mode="reproduce")
    archive.set_defaults(mode="audit")
    archive.add_argument("--archive", "--acervo", type=Path, required=True)
    archive.add_argument("--output", "--saida", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ and args.mode == "audit":
        parser.error("Run the audit with assertions enabled.")
    try:
        if args.mode == "verify":
            demonstrate()
        elif args.mode == "reproduce":
            reproduce(args.output.resolve())
        else:
            audit(args.archive.resolve(), args.output.resolve())
    except (OSError, KeyError, ValueError, AssertionError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Verification or reproduction failed. {error}\n")


if __name__ == "__main__":
    main()
