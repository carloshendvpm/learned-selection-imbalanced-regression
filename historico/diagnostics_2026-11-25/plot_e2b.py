"""Figures for the post hoc E2 sensitivity and E2b round (no reselection)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TEAL, GREY, RUST = "#007f78", "#4d5967", "#b85134"


def plot(e2b, output):
    output.mkdir(parents=True, exist_ok=True)
    detail = pd.read_csv(e2b / "e2_extended_by_dataset.csv")
    tasks = pd.read_csv(e2b / "e2_extended_e3" / "e3_tasks.csv")
    g3 = detail[(detail.arm == "G3") & (detail.budget == 3)].set_index("dataset")
    t = tasks.set_index("dataset").join(g3[["outside_fixed_mae_range"]])
    fig, ax = plt.subplots(figsize=(5.8, 4.0), layout="constrained")
    inside, outside = t[~t.outside_fixed_mae_range], t[t.outside_fixed_mae_range]
    ax.scatter(inside.auc_oof_best, inside.matched_gain_pct, color=TEAL, s=34, alpha=.9,
               label="Mistura fixa com MAE igual existe")
    ax.scatter(outside.auc_oof_best, outside.matched_gain_pct, facecolors="none", edgecolors=RUST, s=40,
               linewidths=1.3, label="Gate abaixo do MAE de toda mistura fixa")
    low = t[t.matched_gain_pct < -20]
    for name, row in low.iterrows():
        ax.annotate(f"{name}: {row.matched_gain_pct:.1f}%".replace(".", ","), (row.auc_oof_best, -19.5),
                    xytext=(-120, 8), textcoords="offset points", fontsize=7.5, color=GREY,
                    arrowprops=dict(arrowstyle="->", color=GREY, lw=.8))
        ax.scatter([row.auc_oof_best], [-19.5], marker="v", color=TEAL, s=34)
    ax.set_ylim(-21, None)
    ax.axhline(0, color="#8995a1", lw=.9)
    ax.set(xlabel="Melhor AUC de raridade no treino OOF",
           ylabel="Ganho de SERA vs. fixa igualada (%)", title="E3 com as 30 bases (métrica estendida)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(output / "figura_4_e3_30_bases.pdf")
    plt.close(fig)

    table = pd.concat([pd.read_csv(e2b / "e2_extended_comparisons.csv").assign(round="E2"),
                       pd.read_csv(e2b / "e2b_comparisons.csv").assign(round="E2b")])
    table = table[table.budget == 3]
    fig, ax = plt.subplots(figsize=(5.8, 3.6), layout="constrained")
    for rnd, marker, color in (("E2", "o", TEAL), ("E2b", "s", RUST)):
        part = table[table["round"] == rnd]
        ax.scatter(part.mae_change_vs_rf_pct, part.sera_gain_vs_rf_pct, marker=marker, color=color, s=46, label=rnd)
        for row in part.itertuples():
            ax.annotate(row.arm, (row.mae_change_vs_rf_pct, row.sera_gain_vs_rf_pct), textcoords="offset points",
                        xytext=(6, 3), fontsize=8, color=color)
    ax.margins(x=.12, y=.14)
    ax.axhline(0, color="#e1e6e7", lw=.8)
    ax.axvline(0, color="#e1e6e7", lw=.8)
    ax.set(xlabel="Variação mediana do MAE geral frente à RF (%)",
           ylabel="Redução mediana de SERA frente à RF (%)", title="Orçamento de +3%: braços do E2 e do E2b")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(output / "figura_5_e2b.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    plot(a.e2b, a.output)
