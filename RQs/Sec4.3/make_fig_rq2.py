"""Simpler RQ2 figure for Sec. 4.3: AUROC of failing-test ranking on the held-out TruthfulQA questions.
Bars per model: Random, best uncertainty baseline (chosen on the test set, post hoc), best LeCov criterion (post hoc),
and ours (AA-CV, fixed before testing). Data: ../RQ2/results/rq2_metrics.csv (unchanged RQ2 results).
    python make_fig_rq2.py
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[2] / "From-Attention-to-Assurance---Second-Try"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400,
                     "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv(HERE.parent / "RQ2" / "results" / "rq2_metrics.csv").drop_duplicates(["model", "method"])
MODELS = [("llama3.2-1b", "Llama-3.2-1B"), ("qwen2.5-1.5b", "Qwen2.5-1.5B"), ("gemma2-2b", "Gemma-2-2B")]
BASE = ["DeepGini", "MaxP", "Margin", "muCS-Gini", "muCS-MaxP", "muCS-Margin"]
LECOV = ["KMAC", "KVAC", "KKAC", "KSAC", "IHNC", "ITNC", "FHNC", "KMEC", "KMLC"]
GROUPS = [("Random", "#bdbdbd"), ("Best uncertainty baseline (post hoc)", "#6e6e6e"),
          ("Best LeCov criterion (post hoc)", "#f47230"), ("Ours (AA-CV, fixed in advance)", "#257de0")]
vals = []
for m, _ in MODELS:
    x = d[d.model == m].set_index("method").auroc
    vals.append([x["Random"], x[BASE].max(), x[x.index.isin(LECOV)].max(), x["AA-CV"]])\

vals = np.array(vals)
fig, ax = plt.subplots(figsize=(4.6, 2.5))
w = 0.2; xs = np.arange(len(MODELS))
for j, (lab, col) in enumerate(GROUPS):
    b = ax.bar(xs + (j - 1.5) * w, vals[:, j], w * 0.92, color=col, label=lab, zorder=3)
    for xi, v in zip(xs + (j - 1.5) * w, vals[:, j]):
        ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3,
                color="#257de0" if j == 3 else "#444444", fontweight="bold" if j == 3 else "normal")
ax.axhline(0.5, color="#8c8c8c", ls="--", lw=0.8, zorder=2)
ax.set_xticks(xs); ax.set_xticklabels([n for _, n in MODELS])
ax.set_ylim(0, 1.0); ax.set_ylabel("AUROC (higher is better)")
ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0); ax.tick_params(axis="x", length=0)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
for out in (PAPER / "fig_llm_rq2_auroc.pdf", HERE / "results" / "fig_llm_rq2_auroc.pdf"):
    fig.savefig(out)
fig.savefig(HERE / "results" / "fig_llm_rq2_auroc.png", dpi=200)
print(pd.DataFrame(vals, index=[n for _, n in MODELS], columns=[g for g, _ in GROUPS]).round(3).to_string())
