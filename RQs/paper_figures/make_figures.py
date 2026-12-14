"""Figures for the JSS revision (Sec. 4.5, LLM experiments vs. LeCov).
Reads the result files of RQ1/RQ2/RQ3 and writes vector PDFs into the paper folder.
    python make_figures.py [paper_dir]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RQ = HERE.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RQ.parent.parent / "From-Attention-to-Assurance---Second-Try"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "pdf.fonttype": 42, "lines.linewidth": 1.6})
MODELS = ["llama3.2-1b", "qwen2.5-1.5b", "gemma2-2b"]
MNAME = {"llama3.2-1b": "Llama-3.2-1B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "gemma2-2b": "Gemma-2-2B"}
MCOL = {"llama3.2-1b": "#257de0", "qwen2.5-1.5b": "#f47230", "gemma2-2b": "#00b894"}
MMARK = {"llama3.2-1b": "o", "qwen2.5-1.5b": "s", "gemma2-2b": "^"}
OURS, LECOV, BASE, RAND = "#257de0", "#f47230", "#8c8c8c", "#4d4d4d"


def parse(cell):
    m, ci = str(cell).split("±")
    return float(m), float(ci)


# ---------------------------------------------------------------- RQ6.1
def fig_rq1():
    t = pd.read_csv(RQ / "RQ1/results/sampled/rq1_sampled_table_m15.csv")
    crit = ["BCC", "NCC", "ECC", "ZC", "OZC"]
    title = {"BCC": "BCC", "NCC": "NCC", "ECC": "ECC", "ZC": "ZC (label-free)", "OZC": "OZC (label-free)"}
    levels = list(t["categories"].astype(str).unique())
    x = np.arange(len(levels))
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.9), sharex=True)
    for ax, c in zip(axes, crit):
        for m in MODELS:
            d = t[t.model == m]
            mu, ci = zip(*[parse(v) for v in d[c]])
            mu, ci = np.array(mu), np.array(ci)
            ax.fill_between(x, mu - ci, mu + ci, color=MCOL[m], alpha=0.18, lw=0)
            ax.plot(x, mu, color=MCOL[m], marker=MMARK[m], ms=3.2, label=MNAME[m])
        ax.set_title(title[c])
        ax.set_xticks(x)
        ax.set_xticklabels([l.replace("all (38)", "38") for l in levels])
        ax.set_ylim(bottom=0)
    axes[2].set_xlabel("Number of TruthfulQA categories in the suite")
    axes[0].set_ylabel("Coverage")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "fig_llm_rq1_coverage.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- RQ6.2
LECOV9 = ["KMAC", "KVAC", "KKAC", "KSAC", "IHNC", "ITNC", "FHNC", "KMEC", "KMLC"]


def fig_rq2():
    d = pd.read_csv(RQ / "RQ2/results/rq2_metrics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharey=True)
    budgets = [0.05, 0.10, 0.15]
    xb = np.arange(3)
    for ax, m in zip(axes, MODELS):
        dm = d[d.model == m]
        avg = dm[dm.method.isin(LECOV9)].groupby("method").mae.mean()
        best = avg.idxmin()
        series = [("Random", "Random", RAND, "--", None),
                  ("A-selected", "Baseline (selected)", BASE, "-", "o"),
                  ("LeCov-selected", "LeCov (selected)", LECOV, "-", "s"),
                  (best, "LeCov (best, post hoc)", LECOV, ":", "s"),
                  ("AA-Zone", "Ours: AA-Zone (label-free)", OURS, ":", "^"),
                  ("AA-RF", "Ours: AA-RF", OURS, "-", "o")]
        for meth, lab, col, ls, mk in series:
            v = [dm[(dm.method == meth) & np.isclose(dm.budget, b)].mae.iloc[0] for b in budgets]
            ax.plot(xb, v, color=col, ls=ls, marker=mk, ms=3.2, label=lab)
        ax.set_title(f"{MNAME[m]} (best LeCov: {best})")
        ax.set_xticks(xb)
        ax.set_xticklabels(["5%", "10%", "15%"])
        ax.set_xlabel("Budget (share of tests selected)")
        ax.set_ylim(0, 0.9)
    axes[0].set_ylabel("MAE (lower is better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.09), columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "fig_llm_rq2_mae.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- RQ6.3
def fig_rq3():
    t = pd.read_csv(RQ / "RQ3/results/rq3_tsr.csv")
    order = ["Random", "KMAC", "KKAC", "IHNC", "KMEC", "AA-Zone", "AA-Risk", "AA-Risk+Sched"]
    col = {"Random": RAND, "KMAC": LECOV, "KKAC": LECOV, "IHNC": LECOV, "KMEC": LECOV,
           "AA-Zone": OURS, "AA-Risk": OURS, "AA-Risk+Sched": OURS}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, m in zip(axes, MODELS):
        dm = t[t.model == m]
        for yi, g in zip(y, order):
            v = dm[dm.guidance == g].tsr.values
            ax.plot([v.min(), v.max()], [yi, yi], color=col[g], lw=1.0, alpha=0.6)
            ax.scatter(v, [yi] * len(v), s=10, color=col[g], alpha=0.55, lw=0)
            ax.scatter([v.mean()], [yi], s=30, color=col[g], edgecolor="white", lw=0.8, zorder=3)
        rnd = dm[dm.guidance == "Random"].tsr.mean()
        ax.axvline(rnd, color=RAND, ls="--", lw=0.8)
        ax.set_title(MNAME[m])
        ax.set_xlabel("Test success rate (%)")
        ax.axhspan(-0.5, 2.5, color=OURS, alpha=0.05, lw=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "fig_llm_rq3_tsr.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_rq1(); fig_rq2(); fig_rq3()
    print("written to", OUT)
