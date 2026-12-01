"""Recompute the November 25 diagnostic from complete archived V5 predictions."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2_analysis import family_interval, improvement
from e2_rarity import auc
from meta_des_v4 import EXPERTS


def distance(value, relevance):
    center = relevance["center"]
    return np.where(value >= center, (value-center)/(relevance["upper"]-center),
                    (center-value)/(center-relevance["lower"]))


def threshold_ceiling(score, gain, grouped_ties):
    order = np.argsort(-score)
    values = np.cumsum(gain[order])
    if grouped_ties:
        ranked = score[order]
        values = values[np.r_[ranked[:-1] != ranked[1:], True]]
    return max(0., values.max())


def minimum_correlation(residual):
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = np.corrcoef(residual.T)[np.triu_indices(4, 1)]
    return correlations.min() if np.isfinite(correlations).all() else np.nan


def estimate_weights(predictions, y, relevance):
    if len(y) == 0 or relevance.sum() == 0:
        return np.full(4, .25)
    scale = y.std()+1e-12
    P, target, phi = predictions/scale, y/scale, relevance/relevance.sum()
    weights = np.full(4, .25)
    for _ in range(3000):
        gradient = 2*P.T @ (phi*(P @ weights-target))
        weights = softmax(np.log(weights.clip(min=1e-300))-gradient)
    return weights


def region_diagnostic(folds):
    total = np.zeros((3, 2))
    for k, te in enumerate(folds):
        training = pd.concat(folds[:k]+folds[k+1:])
        P, y, phi, region = (training[EXPERTS].to_numpy(), training.y_true.to_numpy(),
                             training.phi.to_numpy(), training.region.to_numpy())
        global_weights = estimate_weights(P, y, phi)
        test_P = te[EXPERTS].to_numpy()
        pred_global = test_P @ global_weights
        pred_local = pred_global.copy()
        for reg in (0, 1, 2):
            indices = region == reg
            support = phi[indices].sum()
            if support < 3:
                continue
            local = estimate_weights(P[indices], y[indices], phi[indices])
            share = support/(support+10)
            selected = te.region.eq(reg).to_numpy()
            pred_local[selected] = test_P[selected] @ (share*local+(1-share)*global_weights)
        for idx, pred in enumerate((te.static_sera_raw, pred_global, pred_local)):
            error = te.y_true - pred
            total[idx] += [(te.phi*error**2).sum(), abs(error).sum()]
    return dict(local_sera_vs_global=improvement(total[2,0], total[1,0]),
                local_mae_vs_global=-improvement(total[2,1], total[1,1]),
                global_sera_vs_anchor=improvement(total[1,0], total[0,0]))


def figures(data, output):
    palette = ("#2a6f97", "#317f69", "#88597e")
    fig, ax = plt.subplots(figsize=(8.0, 6.9), layout="constrained")
    data = data.sort_values("oracle_half_wercs")
    positions = np.arange(len(data))
    for key, label, color in zip(
        ("oracle_half_wercs", "ceiling_wercs", "v61_vs_fixed"),
        ("Oráculo com meia correção", "Limiar de raridade (otimista)", "V6.1 frente à melhor fixa"), palette,
    ):
        ax.scatter(data[key], positions, label=label, color=color, s=19, alpha=.88)
    ax.axvline(0, color="#64748b", lw=.9)
    ax.set(yticks=positions, yticklabels=data.dataset, xlabel="Redução relativa da SERA (%)")
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Oráculo, limiar de raridade e ganho observado")
    fig.savefig(output / "figura_1_escada.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.5), layout="constrained")
    ax.scatter(data.auc_rarity_anchor, data.auc_benefit_wercs, color=palette[0], s=32, alpha=.85)
    ax.axhline(.5, color="#64748b", lw=.9, ls="--")
    ax.set(xlabel="AUC para detectar raridade", ylabel="AUC para detectar benefício",
           title="Detecção de raridade e de benefício")
    fig.savefig(output / "figura_2_auc.pdf")
    plt.close(fig)


def run(root, v61, output):
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((root / "protocol_before_execution.json").read_text())
    families = json.loads((root / "dataset_source/source_manifest.json").read_text())["family_map"]
    whole_pool = pd.read_csv(root.parent / "diagnostico_oraculo/gains_by_dataset.csv").set_index("dataset")
    v6 = pd.read_csv(v61 / "comparisons_by_dataset.csv")
    v6 = v6[v6.method.eq("selective_budget") & v6.baseline.eq("fixed_budget")].set_index("dataset")
    rows = []
    for dataset in source["datasets"]:
        blocks = []
        for k in range(5):
            path = root / dataset / "seed_101" / f"fold_{k:03d}"
            f = pd.read_csv(path / "predictions.csv.gz", float_precision="round_trip")
            rel = json.loads((path / "result.json").read_text())["relevance"]
            f["ta"] = np.clip(distance(f.static_sera_raw, rel), 0, 1.5)
            f["tw"] = np.clip(distance(f.rf_wercs_full, rel), 0, 1.5)
            rf_dist = distance(f.rf_full, rel)*np.sign(f.rf_full-rel["center"])
            f["region"] = np.where(rf_dist <= -.5, 0, np.where(rf_dist >= .5, 2, 1))
            blocks.append(f)
        df = pd.concat(blocks)
        y, phi, anchor, wercs, ta, tw = [df[k].to_numpy() for k in
            ("y_true", "phi", "static_sera_raw", "rf_wercs_full", "ta", "tw")]
        rare = phi >= .8
        base_loss = phi*(y-anchor)**2
        half = anchor+.5*(wercs-anchor)
        benefit = base_loss-phi*(y-half)**2
        denom = base_loss.sum()
        gains = np.maximum(benefit, 0)
        res = df[EXPERTS].to_numpy()-y[:, None]
        row = dict(dataset=dataset, n=len(y), rare_test=int(rare.sum()),
                   min_rare_fold=min(int((b.phi>=.8).sum()) for b in blocks),
                   oracle_half_wercs=100*gains.sum()/denom,
                   oracle_pool_scaled=whole_pool.loc[dataset, "oracle_pool"],
                   share_oracle_from_rare=100*gains[rare].sum()/gains.sum() if gains.sum() else np.nan,
                   auc_rarity_anchor=auc(rare, ta), auc_benefit_wercs=auc((benefit>0)[phi>0], tw[phi>0]),
                   min_residual_correlation=minimum_correlation(res),
                   min_rare_residual_correlation=minimum_correlation(res[rare]) if rare.sum()>5 else np.nan,
                   v61_vs_fixed=v6.loc[dataset, "sera_gain_pct"], **region_diagnostic(blocks))
        for name, score in (("disagreement", np.abs(wercs-anchor)), ("anchor", ta), ("wercs", tw)):
            row["ceiling_"+name] = 100*threshold_ceiling(score, benefit, True)/denom
            row["legacy_ceiling_"+name] = 100*threshold_ceiling(score, benefit, False)/denom
        rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(output / "e1_by_dataset.csv", index=False)
    cols = data.columns.difference(["dataset"])
    summary = []
    for name in cols:
        series = data.set_index("dataset")[name].dropna()
        low, high = family_interval(series, families)
        summary.append(dict(metric=name, datasets=len(series), median=series.median(),
                            family_bootstrap_low=low, family_bootstrap_high=high))
    pd.DataFrame(summary).to_csv(output / "e1_summary.csv", index=False)
    figures(data, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--v61", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.v61, args.output)
