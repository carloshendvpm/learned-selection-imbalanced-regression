"""Reproduce the review from frozen predictions and ledgers without fitting models."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ijcnn_2027_diagnostico"))
import reanalyse as archive
from e2_analysis import FixedFrontier, family_interval, improvement, loss
from e2b_selective import extended_matched
from e7_analysis import SECONDARY, holm, paired
from e7_relevance_experts import validate_choices

DATA = HERE / "data"
ROOT = archive.ROOT
TOL = dict(rtol=1e-10, atol=1e-12)


def cohort_sums(results, experiment, cohort, metric):
    rows = results[(results.experiment == experiment) & (results.cohort == cohort)]
    return rows.groupby(["dataset", "pipeline"])[metric].sum().unstack("pipeline")


def common_oracles(oracles, results):
    details, summaries = [], []
    for cohort in archive.SECTIONS:
        aligned = oracles[oracles.cohort == cohort].groupby(["dataset", "pool"])[["l_hard", "l_conv"]].sum()
        rf = cohort_sums(results, "E7", cohort, "sera").RF
        denominator = rf.where(rf > 0)
        for oracle in ("l_hard", "l_conv"):
            outcome = aligned[oracle].unstack("pool")
            assert outcome.index.equals(rf.index)
            for pool in ("EXPM", "EXPP"):
                better = outcome[pool]
                baseline = outcome.HET5
                ties = np.isclose(better, baseline, **TOL)
                delta = 100 * (baseline - better) / denominator
                detail = pd.DataFrame(dict(cohort=cohort, dataset=rf.index, pool=pool, oracle=oracle,
                                           sera_specialist=better, sera_het5=baseline, sera_rf=rf,
                                           margin_in_rf_pp=delta, tie=ties))
                details.append(detail)
                summaries.append(dict(cohort=cohort, pool=pool, oracle=oracle, tasks=len(rf),
                                      defined=int(delta.count()), zero_rf=int((rf == 0).sum()),
                                      median_margin_in_rf_pp=float(delta.median()),
                                      specialist_wins=int(((better < baseline) & ~ties).sum()),
                                      ties=int(ties.sum()),
                                      het5_wins=int(((baseline < better) & ~ties).sum())))
    pd.concat(details, ignore_index=True).to_csv(DATA / "oracle_common_by_dataset.csv", index=False)
    pd.DataFrame(summaries).to_csv(DATA / "oracle_common_summary.csv", index=False)


def support_and_testing(results, spec):
    support, fallback, tests = [], [], []
    for cohort in archive.SECTIONS:
        base = archive.folder("E7", cohort)
        recorded = archive.read_json(base / "analysis.json")
        sera = cohort_sums(results, "E7", cohort, "sera")
        mae = cohort_sums(results, "E7", cohort, "abs_sum") / cohort_sums(results, "E7", cohort, "n")
        block = [paired(sera, mae, a, b, spec["family_map"], rank=("sera",)) for a, b in SECONDARY]
        holm(block, "sera")
        for result, expected in zip(block, recorded["subsets"]["all"]["secondary"], strict=True):
            assert (result["method"], result["reference"]) == (expected["method"], expected["reference"])
            for key in ("sera_wilcoxon", "sera_holm"):
                np.testing.assert_allclose(result[key], expected[key], rtol=1e-6, atol=1e-14)
            tests.append(dict(cohort=cohort, subset="all", hypotheses=len(SECONDARY), **result))

        checked_support, checked_fallback = [], []
        for row in archive.csv(DATA / "predictions_manifest.csv").query(
                "experiment == 'E7' and cohort == @cohort").itertuples():
            record = archive.read_json(ROOT / row.choices)
            validate_choices(record, row.rows)
            for method, status in record["fallback"].items():
                checked_fallback.append(dict(dataset=row.dataset, fold=row.fold, pipeline=method, **status))
            for pool, region_support in record["expert_support"].items():
                for region, count in region_support.items():
                    discarded = region not in record["active_experts"][pool]
                    assert discarded == (count < 5)
                    checked_support.append(dict(dataset=row.dataset, fold=row.fold, pool=pool, region=region,
                                                support=count, discarded=discarded))
        s, f = pd.DataFrame(checked_support), pd.DataFrame(checked_fallback)
        for actual, filename, key in [
            (s, "expert_support_by_fold.csv", ["dataset", "fold", "pool", "region"]),
            (f, "fallback_by_fold.csv", ["dataset", "fold", "pipeline"]),
        ]:
            pd.testing.assert_frame_equal(actual.set_index(key).sort_index(),
                                          archive.csv(base / filename).set_index(key).sort_index(),
                                          check_dtype=False, **TOL)
        for pool, rows in s.groupby("pool"):
            support.append(dict(cohort=cohort, pool=pool, component_fold_slots=len(rows),
                                discarded=int(rows.discarded.sum()),
                                folds_with_discard=rows.groupby(["dataset", "fold"]).discarded.any().sum(),
                                total_folds=rows.groupby(["dataset", "fold"]).ngroups))
        for pipeline, rows in f.groupby("pipeline"):
            fallback.append(dict(cohort=cohort, pipeline=pipeline, queries=rows.queries.sum(),
                                 fallback_count=rows["count"].sum()))
    for rows, filename in [(support, "expert_activity.csv"), (fallback, "expert_fallback.csv"),
                           (tests, "e7_wilcoxon_holm_blocks.csv")]:
        pd.DataFrame(rows).to_csv(DATA / filename, index=False)


def reconstruct_e2():
    e2 = ROOT / "results/e2_e3_2026-11-25"
    e2b = ROOT / "results/e2b_2026-11-26"
    task_names = archive.read_json(e2 / "run.json")["datasets"]
    rows = []
    for phase, directory, expected_path in [
        ("E2", e2, e2b / "e2_extended_by_dataset.csv"),
        ("E2b", e2b, e2b / "e2b_by_dataset.csv"),
    ]:
        historic = archive.csv(expected_path).query("arm == 'G3' and budget == 3").set_index("dataset")
        for dataset in task_names:
            frame = pd.concat((archive.csv(directory / f"{dataset}_{fold}.csv.gz") for fold in range(5)))
            assert frame.row.is_unique
            y, phi, rf, static, gate = (frame[col].to_numpy() for col in ["y", "phi", "rf", "static", "G3_3"])
            curve = FixedFrontier(y, phi, rf, static)
            method_sera, method_abs = loss(y, phi, gate)
            match_sera, _ = curve.matched(method_abs)
            extended_sera, alpha, infeasible = extended_matched(curve, method_abs)
            materialized = loss(y, phi, rf + alpha * (static - rf))
            expected = historic.loc[dataset]
            values = [method_sera, method_abs / len(frame), alpha, extended_sera,
                      improvement(method_sera, match_sera), improvement(method_sera, extended_sera)]
            columns = ["sera", "mae", "matched_alpha", "matched_fixed_sera",
                       "matched_gain_registered_pct", "matched_gain_pct"]
            np.testing.assert_allclose(values, expected[columns].to_numpy(dtype=float), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(materialized[0], extended_sera, rtol=1e-9, atol=1e-9)
            minimum = curve.absolute[curve.minimum]
            if infeasible:
                assert method_abs < minimum
            assert infeasible == expected.outside_fixed_mae_range
            rows.append(dict(round=phase, dataset=dataset, observations=len(frame), **dict(zip(columns, values)),
                             feasible=not infeasible, gate_abs_sum=method_abs, min_fixed_abs_sum=minimum,
                             selected_fixed_abs_sum=materialized[1],
                             mae_change_gate_vs_min_pct=-improvement(method_abs, minimum)))
    detail = pd.DataFrame(rows)
    detail.to_csv(DATA / "e2_fixed_control_by_dataset.csv", index=False)
    a = detail[detail["round"] == "E2"].set_index("dataset")
    b = detail[detail["round"] == "E2b"].set_index("dataset")
    recorded = archive.read_json(e2b / "summary.json")
    null_medians = archive.csv(e2b / "placebo_by_dataset.csv").groupby("draw").matched_gain_pct.median()
    exceedances = int((null_medians >= b.matched_gain_pct.median()).sum())
    permutation_p = (1 + exceedances) / (1 + len(null_medians))
    np.testing.assert_allclose(permutation_p, recorded["placebo"]["p"])
    task3 = archive.csv(e2b / "e2_extended_e3/e3_tasks.csv").set_index("dataset")
    e3 = spearmanr(task3.loc[a.index, "auc_oof_best"], a.matched_gain_pct)
    families = task3.family.to_dict()
    return dict(old_matched=int(a.feasible.sum()), relaxed=int((~a.feasible).sum()),
                matched_gain_pct=float(a.matched_gain_registered_pct.median()),
                matched_family_interval=family_interval(a.matched_gain_registered_pct, families),
                extended_gain_pct=float(a.matched_gain_pct.median()), extended_rho=float(e3.statistic),
                e2b_gain_pct=float(b.matched_gain_pct.median()), placebo_p=permutation_p,
                placebo_draws=len(null_medians), placebo_exceedances=exceedances)


def e6_controls(results):
    e6 = cohort_sums(results, "E6", "development", "sera")
    abs_error = cohort_sums(results, "E6", "development", "abs_sum")
    archived = archive.csv(archive.folder("E6", "development") / "hypotheses.csv")
    subgroups = archived[(archived.hypothesis == "HE6-1") & (archived.subset == "gt500")].copy()
    held = archive.csv(archive.folder("E6", "holdout") / "hypotheses.csv")
    pd.concat([subgroups.assign(cohort="development"),
               held[(held.hypothesis == "HE6-1") & (held.subset == "gt500")].assign(cohort="holdout")]).to_csv(
                   DATA / "e6_subgroup_rule.csv", index=False)
    control = archive.csv(archive.folder("E6", "development") / "secondary_contrasts.csv")
    for row in control[control.subset == "all"].itertuples():
        np.testing.assert_allclose(archive.variation(e6[row.method], e6[row.reference]).median(), row.median_gain_pct)
        np.testing.assert_allclose(archive.variation(abs_error[row.method], abs_error[row.reference], -1).median(),
                                   row.median_mae_change_pct)
    control.to_csv(DATA / "e6_archived_secondary.csv", index=False)


def main():
    DATA.mkdir(exist_ok=True)
    archive.DATA = DATA
    spec = archive.read_json(ROOT / archive.PROTOCOLS["E4"])
    for e in ("E6", "E7"):
        protocol = archive.read_json(ROOT / archive.PROTOCOLS[e])
        for key in ("development", "holdout", "family_map", "seed", "outer_splits", "inner_ooF_splits"):
            assert spec[key] == protocol[key]
    assert not set(spec["development"]) & set(spec["holdout"])
    results, corrections, oracles = archive.audit(spec)
    table = archive.compare_archives(results, spec["family_map"], set(spec["examined"]))
    archive.registered_match(table)
    archive.audit_recommendation(results, spec)
    components = archive.diagnostic_tables(corrections, oracles, spec)
    early = archive.earlier()
    archive.write_json("early_results.json", early)
    common_oracles(oracles, results)
    support_and_testing(results, spec)
    e6_controls(results)
    e2 = reconstruct_e2()
    largest = components.loc[components[["alignment_pct", "magnitude_pct"]].abs().max(axis=1).nlargest(10).index]
    largest.to_csv(DATA / "correction_extremes.csv", index=False)
    archive.write_json("audit_receipt.json", {
        "prediction_files_E4_E6_E7": len(archive.csv(DATA / "predictions_manifest.csv")),
        "early_prediction_files_E2_E2b": 2 * 30 * 5,
        "per_fold_metrics": results.groupby("experiment").size().to_dict(),
        "direct_contrasts": len(table),
        "oracle_pool_folds": len(oracles),
        "max_fold_algebraic_closure_abs": float(corrections.closure_error.max()),
        "max_normalized_closure_pp": float(components.closure_pct.max()),
        "zero_stack_denominators_across_components": int((components.sera_stack == 0).sum()),
        "E2": e2,
    })
    print("Verified frozen predictions, controls, subgroup, inference and diagnostics.", flush=True)


if __name__ == "__main__":
    main()
