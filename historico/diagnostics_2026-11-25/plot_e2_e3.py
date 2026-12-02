"""Plot the frozen E2/E3 results without reselecting policies."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"G0": "#4d5967", "G1": "#b85134", "G2": "#8e5b92", "G3": "#007f78"}


def plot(source, output):
    d = pd.read_csv(source/"e2_by_dataset.csv")
    f = pd.read_csv(source/"fixed_frontier.csv")
    t = pd.read_csv(source/"e3_tasks.csv")
    output.mkdir(parents=True, exist_ok=True)
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(output/"figura_3_fronteira.pdf") as pdf:
        for keys in np.array_split(d.dataset.unique(), 2):
            fig, axes = plt.subplots(5, 3, figsize=(11.6, 10.2), layout="constrained")
            for ds, ax in zip(keys, axes.flat, strict=True):
                c = f[f.dataset == ds]
                ax.plot(c.mae_change_vs_rf_pct, c.sera_gain_vs_rf_pct, color=COLORS["G0"], lw=1.25, label="Mistura fixa")
                for arm, group in d[d.dataset == ds].groupby("arm"):
                    ax.scatter(group.mae_change_vs_rf_pct, group.sera_gain_vs_rf_pct,
                               color=COLORS[arm], s=17, marker="x" if arm == "G0" else "o", label=arm)
                ax.axhline(0, color="#e1e6e7", lw=.7)
                ax.axvline(0, color="#e1e6e7", lw=.7)
                ax.set_title(ds, fontsize=9, loc="left")
                ax.tick_params(labelsize=7)
            handles, labels = axes[0][0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper center", ncols=5, frameon=False, fontsize=9)
            fig.supxlabel("General MAE change compared to RF (%)")
            fig.supylabel("SERA reduction against RF (%)")
            pdf.savefig(fig)
            plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.8, 4.2), layout="constrained")
    t = t.dropna(subset=["matched_gain_pct"])
    ax.scatter(t.auc_oof_best, t.matched_gain_pct, color=COLORS["G3"], s=35, alpha=.85)
    ax.axhline(0, color="#8995a1", lw=.9)
    ax.set(xlabel="Best rarity AUC on training OOF predictions", ylabel="SERA gain vs MAE-matched fixed mixture (%)",
           title="Meta-aprendizado entre bases")
    fig.savefig(output/"figura_4_e3.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.source, args.output)
