"""Read-only reanalysis of the existing IJCNN evidence. No estimator is fitted."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from e2_analysis import bayes, family_interval
from e4_des_recommendation import load_filtered, splits

DATA = OUT / "data"
RUNS = {"E4": "e4_2026-11-26_r2", "E6": "e6_2026-11-26", "E7": "e7_2026-11-26"}
PROTOCOLS = {"E4": "validation/e4_r2_protocol_before_run.json",
             "E6": "validation/e6_protocol_before_run.json",
             "E7": "validation/e7_protocol_before_run.json"}
SECTIONS = ("development", "holdout")
ID = ["dataset", "fold", "pipeline"]
METRICS = ["sera", "abs_sum", "square_sum", "rare_abs_sum", "n", "n_rare"]
DOM_TOL = dict(rtol=1e-10, atol=1e-12)


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def write_json(name, value):
    (DATA / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def folder(experiment, cohort):
    root = ROOT / "results" / RUNS[experiment]
    return root if experiment == "E4" and cohort == "development" else root / cohort


def metrics(frame, methods):
    y, phi = frame.y.to_numpy(), frame.phi.to_numpy()
    rare = phi >= .8
    residuals = frame[methods].to_numpy() - y[:, None]
    ae = abs(residuals)
    sq = residuals**2
    return zip(methods, phi @ sq, ae.sum(axis=0), sq.sum(axis=0), ae[rare].sum(axis=0),
               [len(y)] * len(methods), [int(rare.sum())] * len(methods), strict=True)


def variation(a, b, direction=1):
    tie = np.isclose(a, b, **DOM_TOL)
    return (direction * 100 * (b - a) / b.where(b > 0)).where(~tie, 0.)


def json_value(value):
    return float(value) if np.isfinite(value) else None


def contrast(wide_s, wide_m, a, b, family):
    x, y, u, v = wide_s[a], wide_s[b], wide_m[a], wide_m[b]
    gain, change = variation(x, y), variation(u, v, -1)
    g = gain.dropna()
    tie_s, tie_m = np.isclose(x, y, **DOM_TOL), np.isclose(u, v, **DOM_TOL)
    sw, sl = (x < y) & ~tie_s, (x > y) & ~tie_s
    mw, ml = (u < v) & ~tie_m, (u > v) & ~tie_m
    posterior = bayes(g.to_numpy(), rope=.5)
    family_g = g.groupby(g.index.map(family)).mean()
    lo, hi = family_interval(g, family)
    return {
        "method": a, "reference": b, "datasets": len(x), "families": x.index.map(family).nunique(),
        "gain_defined": len(g), "mae_defined": int(change.count()),
        "zero_sera_reference": int((y == 0).sum()), "zero_mae_reference": int((v == 0).sum()),
        "sera_a_median": x.median(), "sera_b_median": y.median(),
        "mae_a_median": u.median(), "mae_b_median": v.median(),
        "sera_gain_pct": g.median(), "mae_change_pct": change.median(),
        "p_loss": posterior[0], "p_rope": posterior[1], "p_win": posterior[2],
        "family_median": family_g.median(), "family_ci_low": lo, "family_ci_high": hi,
        "wins": int((g > 0).sum()), "ties": int((g == 0).sum()), "losses": int((g < 0).sum()),
        "dominates": int(((sw | tie_s) & (mw | tie_m) & (sw | mw)).sum()),
        "dominated": int(((sl | tie_s) & (ml | tie_m) & (sl | ml)).sum()),
    }


def decompose(y, phi, s, g):
    e, d = y - s, g - s
    a = 2 * float(phi @ (e * d))
    m = float(phi @ (d * d))
    l_s, l_g = float(phi @ (e**2)), float(phi @ ((y - g)**2))
    err = abs((a - m) - (l_s - l_g))
    if err > 2e-12 * max(1., l_s, l_g, abs(a), m):
        raise AssertionError("SERA decomposition fails on an archived fold.")
    return a, m, l_s, l_g, err


DECOMP = {
    "E6": [(f"HET5|{label}", "HET5|STACK_SERA")
           for label in ("DESW", "DESWPHI", "DESWPHI_PRIOR")],
    "E7": [(f"EXPP|{label}", "EXPP|STACK_SERA") for label in ("Z_KNN", "Z_RF")],
}


def audit(spec):
    rebuilt, losses, oracle, sources, cohorts = [], [], [], [], []
    for cohort in SECTIONS:
        tasks = spec[cohort]
        family = spec["family_map"]
        for experiment in RUNS:
            base = folder(experiment, cohort)
            audited = read_json(base / "audit.json")
            run = read_json(base / "run_protocol.json")
            assert set(run["datasets"]) == set(tasks) and run["folds"] == 5
            given_hash = run.get("protocol_sha256", run.get("sha256"))
            assert given_hash == digest(ROOT / PROTOCOLS[experiment])
            assert not audited.get("incomplete")
            cohorts.append(dict(experiment=experiment, cohort=cohort,
                                datasets=len(tasks), families=len({family[x] for x in tasks}),
                                folds=len(tasks)*5, seed=spec["seed"],
                                archive=str(base.relative_to(ROOT))))
        for ds in tasks:
            path = ROOT / "data/meta_ir" / (ds + ".csv")
            X, y, ids = load_filtered(path)
            for fold, (train, test) in enumerate(splits(X, 5)):
                frames, info = {}, {}
                for experiment in RUNS:
                    base = folder(experiment, cohort) / "base"
                    pred = base / f"{ds}_{fold}.csv.gz"
                    choices = base / f"{ds}_{fold}_choices.json"
                    got = digest(pred)
                    info[experiment] = record = read_json(choices)
                    assert (record["dataset"], record["fold"], record["prediction_sha256"]) == (ds, fold, got)
                    df = frames[experiment] = csv(pred)
                    np.testing.assert_array_equal(ids[test], df.row)
                    np.testing.assert_array_equal(y[test], df.y)
                    assert df.row.is_unique and np.isfinite(df.to_numpy()).all()
                    assert df.phi.between(0, 1).all()
                    names = [col for col in df if col not in ("row", "y", "phi") and not col.startswith("member:")]
                    sources.append(dict(experiment=experiment, cohort=cohort, dataset=ds, fold=fold,
                                        rows=len(df), pipelines=len(names), prediction=str(pred.relative_to(ROOT)),
                                        prediction_sha256=got, choices=str(choices.relative_to(ROOT)),
                                        choices_sha256=digest(choices)))
                    rebuilt.extend((experiment, cohort, ds, fold, *row) for row in metrics(df, names))
                rev = info["E4"]["relevance"]
                knots = [rev[k] for k in ("lower", "center", "upper")]
                q1, median, q3 = np.quantile(y[train], [.25, .5, .75])
                iqr = q3-q1
                scale = iqr if iqr else np.std(y[train])
                expected = [q1-1.5*iqr, median, q3+1.5*iqr] if iqr else [median-1.5*scale, median, median+1.5*scale]
                np.testing.assert_allclose(knots, expected, rtol=1e-12, atol=1e-12)
                curve = PchipInterpolator(knots, rev["control_values"], extrapolate=False)
                expected_phi = np.clip(curve(np.clip(y[test], knots[0], knots[-1])), 0., 1.)
                np.testing.assert_allclose(frames["E4"].phi, expected_phi, rtol=1e-12, atol=1e-12)
                for experiment in ("E6", "E7"):
                    np.testing.assert_array_equal(frames[experiment].phi, frames["E4"].phi)
                    assert info[experiment]["relevance"] == rev
                    factual = frames[experiment]
                    for a, b in DECOMP[experiment]:
                        terms = decompose(factual.y.to_numpy(), factual.phi.to_numpy(),
                                          factual[b].to_numpy(), factual[a].to_numpy())
                        losses.append((experiment, cohort, ds, fold, a, b, *terms))
                for col in spec["pipelines"]:
                    np.testing.assert_allclose(frames["E4"][col], frames["E6"][col], rtol=0, atol=1e-10)
                for col in ("HET5|STACK_SERA", "HET5|STRETCH"):
                    np.testing.assert_array_equal(frames["E6"][col], frames["E7"][col])
                f = frames["E7"]
                y_f, phi_f = f.y.to_numpy(), f.phi.to_numpy()
                for pool in ("HET5", "EXPM", "EXPP"):
                    members = f[[col for col in f if col.startswith(f"member:{pool}:")]].to_numpy()
                    hard = float(phi_f @ ((members - y_f[:, None])**2).min(axis=1))
                    projection = np.clip(y_f, members.min(axis=1), members.max(axis=1))
                    conv = float(phi_f @ ((projection-y_f)**2))
                    stack = float(phi_f @ ((f[f"{pool}|STACK_SERA"].to_numpy()-y_f)**2))
                    assert conv <= hard + max(1., hard)*1e-10
                    oracle.append((cohort, ds, fold, pool, hard, conv, stack))
        print(f"Audited {cohort}: {len(tasks)} datasets and all three archives.", flush=True)
    results = pd.DataFrame(rebuilt, columns=["experiment", "cohort", *ID, *METRICS])
    oracles = pd.DataFrame(oracle, columns=["cohort", "dataset", "fold", "pool", "l_hard", "l_conv", "stack_sera"])
    for (experiment, cohort), group in results.groupby(["experiment", "cohort"]):
        saved = csv(folder(experiment, cohort) / "base_metrics.csv")
        computed = group.set_index(ID)[METRICS].sort_index()
        expected = saved.set_index(ID)[METRICS].sort_index()
        pd.testing.assert_frame_equal(computed, expected, check_dtype=False, rtol=1e-11, atol=1e-11)
    for cohort, group in oracles.groupby("cohort"):
        k = ["dataset", "fold", "pool"]
        expected = csv(folder("E7", cohort) / "oracle_bounds.csv").set_index(k).sort_index()
        actual = group.drop(columns="cohort").set_index(k).sort_index()
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-11, atol=1e-11)
    pd.DataFrame(sources).to_csv(DATA / "predictions_manifest.csv", index=False)
    pd.DataFrame(cohorts).to_csv(DATA / "cohort_inventory.csv", index=False)
    decomp = pd.DataFrame(losses, columns=["experiment", "cohort", "dataset", "fold", "method", "reference",
                                           "alignment", "magnitude", "sera_stack", "sera_dynamic", "closure_error"])
    return results, decomp, oracles


def comparisons():
    e6 = []
    for pool in ("RF50", "BAG50", "HET5"):
        methods = ["DRS", "DEST", "DESW", "DESWPHI"]
        if pool == "HET5":
            e6 += [(pool+"|"+m, pool+"|"+b) for m in (*methods, "DESWPHI_PRIOR")
                   for b in ("STATIC", "STACK_SERA")]
            e6 += [(pool+"|"+m, pool+"|STATIC") for m in ("STACK_SERA", "STACK_MSE")]
        else:
            e6 += [(pool+"|"+m, pool+"|STATIC") for m in methods]
            e6 += [(pool+"|"+m+"_OOB", pool+"|"+b) for m in ("DRS", "DESW", "DESWPHI") for b in ("STATIC", m)]
    e7 = [("EXPP|STACK_SERA", "RF_PHI"),
          ("EXPP|Z_KNN", "RF_PHI"), ("EXPP|Z_KNN", "EXPP|STACK_SERA"), ("EXPP|Z_KNN", "EXPP|Z_RF"),
          ("EXPP|Z_RF", "RF_PHI"), ("EXPP|Z_RF", "EXPP|STACK_SERA"),
          *((p, "RF") for p in ("RF_PHI", "RF_W", "REBAGG_B", "HET5|STACK_SERA", "HET5|STRETCH",
                                 "EXPP|Z_KNN", "EXPP|Z_RF"))]
    return {"E6": e6, "E7": e7}


def compare_archives(results, family, examined):
    totals = results.groupby(["experiment", "cohort", "dataset", "pipeline"])[METRICS].sum()
    rows = []
    for (experiment, cohort), block in totals.groupby(level=["experiment", "cohort"]):
        b = block.droplevel(["experiment", "cohort"])
        sera, mae = b.sera.unstack(), (b.abs_sum / b.n).unstack()
        n = b.n.unstack().iloc[:, 0]
        groups = {"all": n.index, "not_examined": n.index[~n.index.isin(examined)],
                  "le500": n.index[n <= 500], "gt500": n.index[n > 500]}
        for subset, ids in groups.items():
            for a, ref in comparisons().get(experiment, []):
                stats = contrast(sera.loc[ids], mae.loc[ids], a, ref, family)
                rows.append(dict(experiment=experiment, cohort=cohort, subset=subset, **stats))
    table = pd.DataFrame(rows)
    table.to_csv(DATA / "central_contrasts.csv", index=False)
    return table


def registered_match(table):
    cached = {
        e: read_json(ROOT / "results" / RUNS[e] / "summary.json") for e in ("E6", "E7")
    }
    for phase in SECTIONS:
        for scope in ("all", "not_examined"):
            a = table[(table.cohort == phase) & (table.subset == scope)]
            prior = a[(a.method == "HET5|DESWPHI_PRIOR") & (a.reference == "HET5|STACK_SERA")].iloc[0]
            registered = next(r for r in cached["E6"][phase]["hypotheses"]
                              if r["hypothesis"] == "HE6-1" and r["subset"] == scope)
            fields = {"sera_gain_pct": "median_gain_pct", "mae_change_pct": "median_mae_change_pct",
                      "p_win": "bayes_win", "family_ci_low": "family_ci_low", "family_ci_high": "family_ci_high"}
            for new, old in fields.items():
                np.testing.assert_allclose(prior[new], registered[old], rtol=0, atol=2e-10)
            e7 = cached["E7"][phase]["subsets"][scope]
            for r in (*e7["he7_1"][:2], e7["he7_3"]):
                c = a[(a.method == r["method"]) & (a.reference == r["reference"])].iloc[0]
                for new, old in (("sera_gain_pct", "sera_gain_pct"), ("mae_change_pct", "mae_change_pct"),
                                 ("p_win", "p_knn_or_method"), ("p_rope", "p_rope"), ("p_loss", "p_reference")):
                    np.testing.assert_allclose(c[new], r[old], rtol=0, atol=2e-10)


def audit_recommendation(results, spec):
    rows = []
    for exp, methods in (("E4", ("META_PERF", "MAJORITY", "BEST_AVG", "RF")),
                         ("E6", ("META_PERF_C", "MAJORITY_C", "BEST_AVG_C", "RF"))):
        for cohort in SECTIONS:
            directory = folder(exp, cohort)
            d = results[(results.experiment == exp) & (results.cohort == cohort)].set_index(ID)
            choices = csv(directory / "recommendations_by_fold.csv")
            keys = choices[["dataset", "fold"]]
            expected = {(n, f) for n in spec[cohort] for f in range(5)}
            assert set(keys.itertuples(index=False, name=None)) == expected and not keys.duplicated().any()
            if cohort == "development":
                ledger = read_json(directory / "training_ledger.json")
                families = spec["family_map"]
                verified = {f for f in ledger if set(ledger[f]) == {n for n in spec[cohort] if families[n] != f}}
                assert verified == set(ledger) == {families[n] for n in spec[cohort]}
            archive = csv(directory / "recommendation_by_dataset.csv").set_index(["dataset", "method"])
            for meth in methods:
                join = pd.MultiIndex.from_arrays([keys.dataset, keys.fold, choices[meth]], names=ID)
                groups = d.loc[join].groupby("dataset")[["sera", "abs_sum", "n"]].sum()
                known = archive.xs(meth, level="method").loc[groups.index]
                np.testing.assert_allclose(groups.sera, known.sera, rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(groups.abs_sum / groups.n, known.mae, rtol=1e-11, atol=1e-11)
                rows.extend((exp, cohort, n, meth, v.sera, v.abs_sum / v.n)
                            for n, v in groups.iterrows())
    d = pd.DataFrame(rows, columns=["experiment", "cohort", "dataset", "method", "sera", "mae"])
    d.to_csv(DATA / "recommendations_reconstructed.csv", index=False)


def diagnostic_tables(decomp, oracles, spec):
    family = spec["family_map"]
    exam = set(spec["examined"])
    keys = ["experiment", "cohort", "dataset", "method", "reference"]
    d = decomp.groupby(keys, as_index=False)[["alignment", "magnitude", "sera_stack", "sera_dynamic"]].sum()
    d["max_fold_closure_abs"] = decomp.groupby(keys).closure_error.max().to_numpy()
    denom = d.sera_stack.where(d.sera_stack > 0)
    for col in ("alignment", "magnitude"):
        d[col+"_pct"] = 100*d[col]/denom
    d["gain_pct"] = 100*(d.sera_stack-d.sera_dynamic)/denom
    d["closure_pct"] = (d.alignment_pct-d.magnitude_pct-d.gain_pct).abs()
    assert d.closure_pct.max() < 1e-8
    d["family"] = d.dataset.map(family)
    d["previously_examined"] = d.dataset.isin(exam)
    d.to_csv(DATA / "correction_components_by_dataset.csv", index=False)
    agg = []
    for (exp, phase, method, ref), a in d.groupby(["experiment", "cohort", "method", "reference"]):
        for name, g in (("all", a), ("not_examined", a[~a.previously_examined])):
            valid = g.dropna(subset=["gain_pct"])
            loss = valid.gain_pct < -1e-8
            nonpositive = loss & (valid.alignment_pct <= 0.)
            agg.append(dict(experiment=exp, cohort=phase, method=method, reference=ref, subset=name,
                            n=len(g), defined=len(valid), alignment_median=valid.alignment_pct.median(),
                            magnitude_median=valid.magnitude_pct.median(), gain_median=valid.gain_pct.median(),
                            losses=int(loss.sum()), losses_alignment_nonpositive=int(nonpositive.sum()),
                            losses_positive_alignment_exceeded=int((loss & ~nonpositive).sum()),
                            max_normalized_closure_pp=valid.closure_pct.max()))
    pd.DataFrame(agg).to_csv(DATA / "correction_summary.csv", index=False)
    o = oracles.groupby(["cohort", "dataset", "pool"])[["l_hard", "l_conv", "stack_sera"]].sum().reset_index()
    o["hard_gain_pct"] = variation(o.l_hard, o.stack_sera)
    o["convex_gain_pct"] = variation(o.l_conv, o.stack_sera)
    o.to_csv(DATA / "oracles_by_dataset.csv", index=False)
    out = []
    for (phase, pool), g in o.groupby(["cohort", "pool"]):
        for s, group in (("all", g), ("not_examined", g[~g.dataset.isin(exam)])):
            for kind in ("hard", "convex"):
                gain = group.set_index("dataset")[kind+"_gain_pct"].dropna()
                lo, hi = family_interval(gain, family)
                out.append(dict(cohort=phase, subset=s, pool=pool, oracle=kind, n=len(gain),
                               median_gain_pct=gain.median(), family_ci_low=lo, family_ci_high=hi))
    pd.DataFrame(out).to_csv(DATA / "oracle_summary.csv", index=False)
    return d


def earlier():
    e2 = ROOT / "results/e2_e3_2026-11-25"
    e2b = ROOT / "results/e2b_2026-11-26"
    summary_a, summary_b = (read_json(p / "summary.json") for p in (e2, e2b))
    primary = csv(e2 / "e2_comparisons.csv").query("arm == 'G3' and budget == 3").iloc[0].to_dict()
    extended = csv(e2b / "e2_extended_comparisons.csv").query("arm == 'G3' and budget == 3").iloc[0].to_dict()
    validated = csv(e2b / "e2b_comparisons.csv").query("arm == 'G3' and budget == 3").iloc[0].to_dict()
    a = csv(e2 / "e2_by_dataset.csv").query("arm == 'G3' and budget == 3")
    b = csv(e2b / "e2_extended_by_dataset.csv").query("arm == 'G3' and budget == 3")
    assert (len(a), a.matched_gain_pct.count(), len(b), b.matched_gain_pct.count()) == (30, 19, 30, 30)
    assert set(a.loc[a.matched_gain_pct.isna(), "dataset"]) == set(b.loc[b.outside_fixed_mae_range, "dataset"])
    auc = csv(ROOT / "diagnostics/e1/e1_by_dataset.csv")
    aucs = csv(ROOT / "diagnostics/e1/e1_summary.csv").set_index("metric")
    for key in ("auc_rarity_anchor", "auc_benefit_wercs"):
        np.testing.assert_allclose(auc[key].median(), aucs.loc[key, "median"])
    pairs = [
        ("E2 frozen", primary), ("E2 extended", extended), ("E2b", validated),
    ]
    pd.DataFrame(dict(contrast=n, **v) for n, v in pairs).to_csv(DATA / "early_contrasts.csv", index=False)
    return {
        "e1": {key: aucs.loc[key].to_dict() for key in ("auc_rarity_anchor", "auc_benefit_wercs")},
        "e2": summary_a, "e2_extended": extended, "e2b": summary_b,
        "e3_original": csv(e2 / "e3_spearman.csv").iloc[0].to_dict(),
        "e3_e2_extended": csv(e2b / "e2_extended_e3/e3_spearman.csv").iloc[0].to_dict(),
        "e3_e2b": csv(e2b / "e3_spearman.csv").iloc[0].to_dict(),
        "e2_datasets_with_no_matched_fixed": sorted(a.loc[a.matched_gain_pct.isna(), "dataset"]),
    }


def main():
    DATA.mkdir(exist_ok=True)
    spec = read_json(ROOT / PROTOCOLS["E4"])
    for e in ("E6", "E7"):
        other = read_json(ROOT / PROTOCOLS[e])
        for key in ("development", "holdout", "family_map", "seed", "outer_splits", "inner_ooF_splits"):
            assert spec[key] == other[key]
    assert not set(spec["development"]) & set(spec["holdout"])
    results, decomp, oracles = audit(spec)
    table = compare_archives(results, spec["family_map"], set(spec["examined"]))
    registered_match(table)
    audit_recommendation(results, spec)
    d = diagnostic_tables(decomp, oracles, spec)
    early = earlier()
    write_json("early_results.json", early)
    paths = [*PROTOCOLS.values(), "e4_des_recommendation.py", "e4_meta.py", "e6_heterogeneous.py",
             "e6_meta.py", "e7_relevance_experts.py", "e7_analysis.py", "e2_analysis.py", "e2_rarity.py",
             "e2b_selective.py", "meta_des_experiments.py", "diagnostics/e1/e1_summary.csv",
             "diagnostics/e1/e1_by_dataset.csv", "results/e2_e3_2026-11-25/summary.json",
             "results/e2b_2026-11-26/summary.json", "results/e2b_2026-11-26/e2_extended_e3/e3_spearman.csv",
             "validation/e4_dataset_manifest.csv", "validation/e4_family_map.csv"]
    write_json("audit_receipt.json", {
        "design": "Archived exploratory reanalysis. No fit, search or calibration.",
        "seed": spec["seed"], "folds_per_dataset": spec["outer_splits"],
        "development_datasets": len(spec["development"]), "holdout_datasets": len(spec["holdout"]),
        "development_families": len({spec["family_map"][x] for x in spec["development"]}),
        "holdout_families": len({spec["family_map"][x] for x in spec["holdout"]}),
        "overlapping_families": sorted(set(map(spec["family_map"].get, spec["development"]))
                                       & set(map(spec["family_map"].get, spec["holdout"]))),
        "metrics_reconstructed": results.groupby("experiment").size().to_dict(),
        "prediction_files_verified": len(pd.read_csv(DATA / "predictions_manifest.csv")),
        "oracle_pool_folds_reconstructed": len(oracles),
        "max_decomposition_closure_pp": json_value(d.closure_pct.max()),
        "simultaneous_contrasts": len(table),
        "key_input_hashes": {p: digest(ROOT / p) for p in paths},
    })
    print("All archive, metric, contrast, and algebraic checks passed.", flush=True)


if __name__ == "__main__":
    main()
