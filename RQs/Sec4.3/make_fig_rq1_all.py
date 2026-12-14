"""RQ1 figure, all 3 LLMs x 3 datasets: AUROC of failing-test ranking on held-out originals.
Bars per model: Random, best uncertainty baseline (post hoc), best LeCov criterion (post hoc), ours (AA-CV, fixed
in advance). Data: results/rq1_all/rq1_auroc.csv (rq1_all.py).   python make_fig_rq1_all.py
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[2] / "From-Attention-to-Assurance---Second-Try"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400,
                     "axes.spines.top": False, "axes.spines.right": False})
h = pd.read_csv(HERE / "results" / "rq1_all" / "rq1_auroc.csv")
MODELS = [("llama3.2-1b", "Llama 1B"), ("qwen2.5-1.5b", "Qwen 1.5B"), ("gemma2-2b", "Gemma 2B")]
DATA = [("truthfulqa", "TruthfulQA"), ("triviaqa", "TriviaQA"), ("rtp", "RealToxicityPrompts")]
GROUPS = [("Random", "Random", "#bdbdbd"), ("unc_best", "Best uncertainty baseline (post hoc)", "#6e6e6e"),
          ("lecov_best", "Best LeCov criterion (post hoc)", "#f47230"), ("ours", "Ours (AA-CV, fixed in advance)", "#257de0")]
# Methods:
# 1. Each method scores the held-out questions or prompts of each model and dataset (490 or 1,000).
# 2. AUROC of the scores against the judge's defect labels.
# 3. Best uncertainty baseline and best LeCov criterion are picked on the test set itself (favours them).
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
w = 0.2; xs = np.arange(len(MODELS))
for ax, (d, dn) in zip(axes, DATA):
    for j, (col, lab, c) in enumerate(GROUPS):
        v = [h[(h.model == m) & (h.dataset == d)][col].iloc[0] for m, _ in MODELS]
        ax.bar(xs + (j - 1.5) * w, v, w * 0.92, color=c, label=lab, zorder=3)
        for xi, vi in zip(xs + (j - 1.5) * w, v):
            ax.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=5.6, rotation=90,
                    color="#257de0" if j == 3 else "#444444", fontweight="bold" if j == 3 else "normal")
    ax.axhline(0.5, color="#8c8c8c", ls="--", lw=0.8, zorder=2)
    ax.set_xticks(xs); ax.set_xticklabels([n for _, n in MODELS]); ax.tick_params(axis="x", length=0)
    ax.set_title(dn, loc="left", fontsize=8); ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
axes[0].set_ylabel("AUROC (higher is better)")
hd, lb = axes[0].get_legend_handles_labels()
fig.legend(hd, lb, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(w_pad=0.6)
for out in (PAPER / "fig_llm_rq1_auroc_all.pdf", HERE / "results" / "rq1_all" / "fig_llm_rq1_auroc_all.pdf"):
    fig.savefig(out)
fig.savefig(HERE / "results" / "rq1_all" / "fig_llm_rq1_auroc_all.png", dpi=200)
