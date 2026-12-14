"""RQ3 figure: TSR of each guidance minus Random's TSR in the same model-dataset pair (mean over 3 repeats),
9 pairs per guidance; bar = mean over the pairs. Data: results/rq3_v2/rq3v2_runs.csv.   python make_fig_rq3.py
"""
# Methods:
# 1. Per model-dataset pair, mean test success rate (TSR) over the 3 repeats of each guidance (20 seeds, 60 mutants each).
# 2. Difference to Random's mean TSR in the same pair, in percentage points; one point per pair (9 pairs).
# 3. Bar: mean of the 9 differences; marker shape: dataset.
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[2] / "From-Attention-to-Assurance---Second-Try"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400,
                     "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv(HERE / "results" / "rq3_v2" / "rq3v2_runs.csv")
T = 100 * d.groupby(["model", "dataset", "guidance"]).tsr.mean().unstack()
G = [("IHNC", "LeCov\nIHNC", "#f47230"), ("LeCov-IHNC-Sched", "LeCov IHNC\n(scheduled)", "#f47230"),
     ("AA-Zone", "Ours\nzone coverage", "#257de0"), ("Ours-Risk-Sched", "Ours risk\n(scheduled)", "#257de0")]
MK = {"truthfulqa": ("o", "TruthfulQA"), "triviaqa": ("s", "TriviaQA"), "rtp": ("^", "RealToxicityPrompts")}
fig, ax = plt.subplots(figsize=(4.6, 2.6))
rng = np.random.default_rng(0)
for i, (g, lab, col) in enumerate(G):
    diff = T[g] - T["Random"]
    ax.bar(i, diff.mean(), 0.55, color=col, alpha=0.25, zorder=2)
    ax.text(i, max(diff.max(), 0) + 0.8, f"{diff.mean():+.1f}".replace("-", "−"), ha="center", va="bottom",
            fontsize=7, color=col, fontweight="bold")
    for (m, ds), v in diff.items():
        ax.scatter(i + rng.uniform(-0.15, 0.15), v, marker=MK[ds][0], s=16, color=col, edgecolor="white", lw=0.4, zorder=3)
ax.axhline(0, color="#8c8c8c", lw=0.8, ls="--", zorder=1)
ax.set_xticks(range(len(G))); ax.set_xticklabels([l for _, l, _ in G])
ax.set_ylabel("TSR minus Random\n(percentage points)"); ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
for k, (m, l) in MK.items():
    ax.scatter([], [], marker=m, s=16, color="#777777", label=l)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), title="Dataset", title_fontsize=7)
ax.margins(y=0.08)
for out in (PAPER / "fig_llm_rq3_tsr.pdf", HERE / "results" / "fig_llm_rq3_tsr.pdf"):
    fig.savefig(out)
fig.savefig(HERE / "results" / "fig_llm_rq3_tsr.png", dpi=200); plt.close(fig)
print((T.sub(T["Random"], axis=0)).mean().round(1).to_dict())
