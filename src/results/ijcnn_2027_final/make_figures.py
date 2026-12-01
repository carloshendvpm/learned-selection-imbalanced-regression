"""Render publication PDFs, Portuguese slide PNGs and exact figure data."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
TEAL, NAVY, PURPLE, WARM = "#006a65", "#14293a", "#614986", "#a14b33"
GREY, GRID = "#526574", "#dbe5e4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 9, "axes.titleweight": "bold", "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": NAVY, "text.color": NAVY, "xtick.color": GREY, "ytick.color": GREY,
    "pdf.fonttype": 42, "savefig.transparent": True,
})
CONTRASTS = pd.read_csv(DATA / "central_contrasts.csv", float_precision="round_trip")
ORACLES = pd.read_csv(DATA / "oracle_common_by_dataset.csv", float_precision="round_trip")
DETAIL = pd.read_csv(DATA / "correction_components_by_dataset.csv", float_precision="round_trip")


def pair(experiment, phase, method, reference, scope="all"):
    rows = CONTRASTS[(CONTRASTS.experiment == experiment) & (CONTRASTS.cohort == phase)
                    & (CONTRASTS.method == method) & (CONTRASTS.reference == reference)
                    & (CONTRASTS.subset == scope)]
    assert len(rows) == 1
    return rows.iloc[0].to_dict()


def choose_language(pt, en, pt_text):
    return pt_text if pt else en


def save(fig, name, pt):
    if pt:
        fig.savefig(FIG / (name + "_pt.png"), dpi=320, bbox_inches="tight", pad_inches=.07)
    else:
        fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=.045,
                    metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def draw_family(ax, pairs, labels, pt, xlim):
    for i, (dev, held) in enumerate(pairs):
        for k, (row, color, marker) in enumerate(((dev, TEAL, "o"), (held, PURPLE, "D"))):
            mid = row["family_median"]
            lo, hi = row["family_ci_low"], row["family_ci_high"]
            y = i + (-.15 if k == 0 else .15)
            ax.errorbar(mid, y, xerr=[[mid-lo], [hi-mid]], fmt=marker, color=color,
                        ms=3.7, lw=1.05, capsize=2)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_ylim(-.43, len(labels)-.57)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.axvline(0, color=GREY, lw=.75)
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.set_xlabel(choose_language(pt, "SERA gain (%)", "Ganho em SERA (%)"))
    ax.tick_params(axis="y", length=0, pad=5)


def cohorts(fig, pt, top):
    handles = [Line2D([], [], marker="o", color=TEAL, lw=0, markersize=4,
                      label=choose_language(pt, "Development (103)", "Desenvolvimento (103)")),
               Line2D([], [], marker="D", color=PURPLE, lw=0, markersize=4,
                      label=choose_language(pt, "Revisited (18)", "Revisitadas (18)"))]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(.5, top),
               ncol=2, fontsize=7.5, handletextpad=.23, columnspacing=1.2)


def comparator(pt):
    pairs = [("HET5|DESWPHI", "HET5|STATIC"),
             ("HET5|DESWPHI", "HET5|STACK_SERA"),
             ("HET5|DESWPHI_PRIOR", "HET5|STACK_SERA")]
    rows = [tuple(pair("E6", phase, a, b) for phase in ("development", "holdout")) for a,b in pairs]
    pd.DataFrame([r for p in rows for r in p]).to_csv(DATA / "figure_comparator.csv", index=False)
    labels = choose_language(pt,
        ["Local vs mean", "Local vs stack", "Stack + local\nvs stack"],
        ["Local vs. média", "Local vs. stacking", "Stacking + local\nvs. stacking"])
    fig, ax = plt.subplots(figsize=(3.48, 1.75 if not pt else 1.93))
    draw_family(ax, rows, labels, pt, (-35, 36))
    ax.set_xticks([-30,-20,-10,0,10,20,30])
    cohorts(fig, pt, .99)
    fig.subplots_adjust(left=.28, right=.98, top=.82, bottom=.22)
    save(fig, "01_comparator", pt)


def tradeoff(pt):
    items = [
        ("RF_PHI", r"RF$_{\phi}$", WARM, "^", (-7, 7), "right"),
        ("RF_W", r"RF$_W$", WARM, "^", (6, 4), "left"),
        ("REBAGG_B", "REBAGG-B", GREY, "s", (8,1), "left"),
        ("HET5|STACK_SERA", "HET5 stack", TEAL, "s", (5,-14), "left"),
        ("HET5|STRETCH", "HET5 Stretch", TEAL, "D", (5,-2), "left"),
        ("EXPP|Z_KNN", "Experts + kNN", PURPLE, "o", (5,-10), "left"),
        ("EXPP|Z_RF", "Experts + RF", PURPLE, "o", (-6,7), "right"),
    ]
    pts = [pair("E7", "development", day[0], "RF") for day in items]
    pd.DataFrame(pts).to_csv(DATA / "figure_tradeoff.csv", index=False)
    fig, ax = plt.subplots(figsize=(3.52, 2.28))
    ax.axvline(0, color=GREY, lw=.7)
    ax.axhline(0, color=GREY, lw=.7)
    ax.axvline(3, color=GREY, linestyle="--", alpha=.65, lw=.75)
    ax.text(4, 24, "+3%", fontsize=6.5, color=GREY)
    ax.grid(color=GRID, lw=.5)
    for r, (_, name, color, shape, offset, horizontal) in zip(pts, items, strict=True):
        x,y = r["mae_change_pct"], r["sera_gain_pct"]
        ax.scatter(x,y, color=color, marker=shape, s=17, zorder=3)
        label = f"{name} [{r['dominates']}/{r['dominated']}]"
        ax.annotate(label, (x,y), xytext=offset, textcoords="offset points",
                    ha=horizontal, va="center", fontsize=6.25, color=NAVY)
    ax.set(xlim=(-4,72), ylim=(-.6,26),
           xlabel=choose_language(pt, "MAE change vs RF (%)", "Variação de MAE vs. RF (%)"),
           ylabel=choose_language(pt, "SERA gain vs RF (%)", "Ganho em SERA vs. RF (%)"))
    ax.set_xticks([0,10,20,30,40,50,60,70])
    ax.set_yticks([0,5,10,15,20,25])
    fig.subplots_adjust(left=.15, right=.985, bottom=.20, top=.96)
    save(fig, "02_sera_mae", pt)


def experts(pt):
    pairs = [
        ("EXPP|Z_KNN", "RF_PHI"), ("EXPP|Z_RF", "RF_PHI"),
        ("EXPP|Z_KNN", "EXPP|STACK_SERA"), ("EXPP|Z_RF", "EXPP|STACK_SERA"),
    ]
    rows = [tuple(pair("E7", phase,a,b) for phase in ("development","holdout")) for a,b in pairs]
    pd.DataFrame([r for p in rows for r in p]).to_csv(DATA / "figure_experts_learned.csv", index=False)
    retrospective = ORACLES[(ORACLES.pool == "EXPP") & (ORACLES.oracle == "l_conv")]
    retrospective.to_csv(DATA / "figure_experts_oracles.csv", index=False)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.22),
                                 gridspec_kw={"width_ratios": [1.37, 1]})
    labels = choose_language(pt,
        [r"kNN vs RF$_{\phi}$", r"Mass RF vs RF$_{\phi}$", "kNN vs EXPP stack", "Mass RF vs EXPP stack"],
        [r"kNN vs. RF$_{\phi}$", r"Massa RF vs. RF$_{\phi}$", "kNN vs. stacking EXPP", "Massa RF vs. stacking EXPP"])
    draw_family(ax, rows, labels, pt, (-40, 45))
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_title(choose_language(pt, "A  Learned routing", "A  Roteamento aprendido"), loc="left", pad=6)

    bx.axvline(0, color=GREY, lw=.75)
    for center, (phase, color) in enumerate((("holdout", PURPLE), ("development", TEAL))):
        subset = retrospective[retrospective.cohort == phase].dropna(subset=["margin_in_rf_pp"])
        x = np.sort(subset.margin_in_rf_pp.to_numpy())
        offsets = np.array([0, -.08, .08, -.16, .16, -.24, .24])
        y = center + np.resize(offsets, len(x))
        bx.scatter(x, y, s=8, color=color, alpha=.52, linewidths=0)
        median = float(np.median(x))
        bx.scatter([median], [center], s=24, marker="D", color=color,
                   edgecolor="white", linewidth=.6, zorder=4)
        label = f"{median:+.2f}"
        bx.annotate(label.replace(".", ",") if pt else label, (median, center),
                    xytext=(0, 13), textcoords="offset points",
                    ha="center", va="bottom", color=color, fontsize=7, weight="bold")
    bx.set_xscale("symlog", linthresh=45)
    bx.set_xlim(min(-220, float(retrospective.margin_in_rf_pp.min()) * 1.25), 77)
    bx.set_ylim(-.4, 1.68)
    ticks = [-200, -50, 0, 50]
    bx.set_xticks(ticks, ["−200", "−50", "0", "50"])
    bx.set_yticks([0, 1], choose_language(pt, ["Revisit.", "Dev."], ["Revisit.", "Desenv."]))
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="x", color=GRID, lw=.55)
    bx.set_axisbelow(True)
    bx.set_title(choose_language(pt, "B  Convex oracle difference", "B  Diferença entre oráculos convexos"),
                 loc="left", pad=6)
    bx.set_xlabel(choose_language(pt, "Margin in RF SERA (pp)", "Diferença em p.p. da SERA da RF"))
    handles = [Line2D([],[],marker="o",color=TEAL,lw=0,markersize=4,
                      label=choose_language(pt,"Development (103)","Desenvolvimento (103)")),
               Line2D([],[],marker="D",color=PURPLE,lw=0,markersize=4,
                      label=choose_language(pt,"Revisited (18)","Revisitadas (18)"))]
    ax.legend(handles=handles,frameon=False,loc="upper center",bbox_to_anchor=(.34,1.42),
              ncol=2,fontsize=7.1,handletextpad=.25,columnspacing=1.)
    fig.subplots_adjust(left=.205, right=.985, bottom=.22, top=.72, wspace=.39)
    save(fig,"03_experts",pt)


def correction(pt):
    mask = (DETAIL.cohort == "development") & DETAIL.method.isin(
        ("HET5|DESWPHI","HET5|DESWPHI_PRIOR","EXPP|Z_KNN","EXPP|Z_RF"))
    d=DETAIL.loc[mask].dropna(subset=["gain_pct"])
    d.to_csv(DATA / "figure_corrections.csv",index=False)
    groups = [("HET5|DESWPHI","DESWPHI"),("HET5|DESWPHI_PRIOR","DESWPHI + prior"),
              ("EXPP|Z_KNN","EXPP + kNN"),("EXPP|Z_RF","EXPP + RF")]
    fig,axes=plt.subplots(2,2,figsize=(6.55,3.75),sharex=True,sharey=True)
    m = max(d.magnitude_pct.max(),abs(d.alignment_pct).max())
    high=10**np.ceil(np.log10(m))
    for ax,(key,title) in zip(axes.flat,groups,strict=True):
        q=d[d.method==key]
        win=q.gain_pct>=-1e-8
        x,y=q.alignment_pct,q.magnitude_pct
        ax.set_xscale("symlog",linthresh=1)
        ax.set_yscale("symlog",linthresh=1)
        ax.scatter(x[win],y[win],s=7,c=TEAL,alpha=.67)
        ax.scatter(x[~win],y[~win],s=7,c=WARM,alpha=.67)
        diag=np.r_[0.,np.geomspace(.01,high,120)]
        ax.plot(diag,diag,color=GREY,lw=.7,ls="--")
        ax.axvline(0,color=GREY,lw=.5,alpha=.7)
        ax.set(xlim=(-high,high),ylim=(-.12,high),title=title)
        ax.set_xticks([-1e4,-1e2,-1,0,1,1e2,1e4])
        ax.grid(color=GRID,lw=.4)
    fig.supylabel(
        choose_language(pt, "Magnitude (% stack SERA)", "Magnitude (% da SERA estática)"),
        x=.025, y=.505, fontsize=8,
    )
    fig.supxlabel(
        choose_language(pt, "Alignment (% stack SERA)", "Alinhamento (% da SERA estática)"),
        x=.55, y=.025, fontsize=8,
    )
    fig.legend(handles=[Line2D([],[],marker="o",color=TEAL,lw=0,markersize=4,label=choose_language(pt,"Gain or tie","Ganho ou empate")),
                        Line2D([],[],marker="o",color=WARM,lw=0,markersize=4,label=choose_language(pt,"Loss","Piora"))],
               loc="upper center",bbox_to_anchor=(.52,1.018),frameon=False,ncol=2,fontsize=7.5)
    fig.subplots_adjust(left=.11,right=.98,top=.87,bottom=.14,wspace=.18,hspace=.42)
    save(fig,"04_corrections",pt)


def main():
    FIG.mkdir(exist_ok=True)
    for fn in (comparator,tradeoff,experts,correction):
        for pt in (False,True):
            fn(pt)


if __name__=="__main__":
    main()
