"""Elbow curves of the zone identification (Sec. 4.2, Appendix B): WSS/BSS against k for every model and dataset,
clipping at 10. Data: results_replicate/rep_clip10_<model>__<dataset>.json (sec42_replicate.py).
    python make_fig_elbow.py
"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[2] / "From-Attention-to-Assurance---Second-Try"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400,
                     "axes.spines.top": False, "axes.spines.right": False})
MODELS = [("llama3.2-1b", "Llama-3.2-1B", "#257de0", "o"), ("qwen2.5-1.5b", "Qwen2.5-1.5B", "#f47230", "s"),
          ("gemma2-2b", "Gemma-2-2B", "#00b894", "^")]
DATA = [("truthfulqa", "TruthfulQA"), ("triviaqa", "TriviaQA"), ("rtp", "RealToxicityPrompts")]
# Methods:
# 1. Original profiling inputs of each model and dataset, selected TAB features, median/IQR scaling clipped to [-10, 10].
# 2. k-means for each k of the grid; WSS/BSS = within- over between-cluster sum of squares.
# 3. Chosen k = elbow (largest distance below the chord of the normalized curve); marked by a ring.
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
for ax, (d, dn) in zip(axes, DATA):
    for m, mn, c, mk in MODELS:
        r = json.load(open(HERE / "results_replicate" / f"rep_clip10_{m}__{d}.json"))
        ks = sorted(int(k) for k in r["elbow_curve"]); ys = [r["elbow_curve"][str(k)] for k in ks]
        ax.plot(ks, ys, color=c, marker=mk, ms=3.5, lw=1.2, label=mn, zorder=3)
        ax.plot([r["k"]], [r["elbow_curve"][str(r["k"])]], marker="o", ms=9, mfc="none", mec=c, mew=1.0, zorder=4)
    ax.set_title(dn, loc="left", fontsize=8); ax.set_xlabel("Number of zones $k$")
    ax.set_xticks([k for k in ks if k != 10]); ax.grid(color="#e6e6e6", lw=0.6, zorder=0); ax.set_ylim(bottom=0)
axes[0].set_ylabel("WSS / BSS (lower is tighter)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
fig.tight_layout(w_pad=1.0)
fig.savefig(PAPER / "fig_sec42_elbow.pdf"); fig.savefig(HERE / "results_replicate" / "fig_sec42_elbow.pdf")
fig.savefig(HERE.parent / "Sec4.4" / "_to_delete" / "_check" / "elbow.png", dpi=200)
