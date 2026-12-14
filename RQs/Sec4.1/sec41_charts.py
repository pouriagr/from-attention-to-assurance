"""Charts of Sec. 4.1 for the LLMs, in the form of the original ViT/BERT figures:
  (1) total importance of each feature type over all heads   (old Fig. total_importance)
  (2) number of features of each type in the top 80%         (old Fig. number_of_attentions)
  (3) importance of each layer                                (old Fig. layers_importance)
Main text: Llama-3.2-1B and Gemma-2-2B on TruthfulQA. Appendix: every model and dataset.
Input: results/sec41_<model>__<dataset>.json (sec41.py run).   python sec41_charts.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"; PAPER = HERE.parents[2] / "From-Attention-to-Assurance---Second-Try"
MODELS = ["llama3.2-1b", "qwen2.5-1.5b", "gemma2-2b"]
MNAME = {"llama3.2-1b": "Llama-3.2-1B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "gemma2-2b": "Gemma-2-2B"}
MCOL = {"llama3.2-1b": "#257de0", "qwen2.5-1.5b": "#f47230", "gemma2-2b": "#00b894"}   # as make_figures.py
MMARK = {"llama3.2-1b": "o", "qwen2.5-1.5b": "s", "gemma2-2b": "^"}
DATASETS = ["truthfulqa", "triviaqa", "rtp"]
DNAME = {"truthfulqa": "TruthfulQA", "triviaqa": "TriviaQA", "rtp": "RealToxicityPrompts"}
# feature types in the order of Table tbl:sec41_features, with FlowChange last; gaps between feature sets
GROUPS = [("Confidence", [("max_weight", "MaxA"), ("avg_row_max", "AvgMaxA")]),
          ("Impact", [("impact_pos", "Positive impact"), ("impact_neg", "Negative impact")]),
          ("Focus", [("entropy", "Entropy")]),
          ("Sparsity", [("sparsity", "Sparsity")]),
          ("DistClass", [(f"anchor_q{i}", f"DistClass $P_{{{q}}}$") for i, q in enumerate([0, 25, 50, 75, 100])]),
          ("DistTokens", [(f"tokens_q{i}", f"DistTokens $P_{{{q}}}$") for i, q in enumerate([0, 25, 50, 75, 100])]),
          ("Balance", [("balance", "Balance")]),
          ("Uniformity", [("uniformity", "Uniformity")]),
          ("FlowChange", [("flow_jsd", "FlowChange (JSD)")])]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "pdf.fonttype": 42, "lines.linewidth": 1.6, "savefig.bbox": "tight", "savefig.dpi": 400,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})


def load(m, d):
    return json.load(open(RES / f"sec41_{m}__{d}.json"))


def positions():
    ys, labels, keys, y = [], [], [], 0.0
    for g, items in GROUPS:
        for k, lab in items:
            ys.append(y); labels.append(lab); keys.append(k); y += 1
        y += 0.45
    return np.array(ys), labels, keys


def bars(ax, vals, color, fmt, total=None):
    ys, _, _ = positions()
    ax.barh(ys, vals, height=0.72, color=color, alpha=0.9, lw=0, zorder=3)
    top = np.argsort(-vals)[:3]
    for i, v in enumerate(vals):
        if v == 0:
            ax.text(0, ys[i], " 0", va="center", ha="left", fontsize=6.3, color="#777777")
        elif i in top:
            ax.text(v, ys[i], " " + fmt(v), va="center", ha="left", fontsize=6.3, color="#333333")
    ax.set_xlim(0, vals.max() * 1.32)
    ax.invert_yaxis() if not ax.yaxis_inverted() else None
    ax.grid(axis="x", zorder=0); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def types_figure(models, d, out):
    ys, labels, keys = positions()
    n = len(models)
    fig, axes = plt.subplots(1, 2 * n, figsize=(7.2, 3.55), sharey=True,
                             gridspec_kw=dict(wspace=0.12 if n == 2 else 0.32))
    for j, m in enumerate(models):
        r = load(m, d)
        imp = 100 * np.array([r["family_importance"][k] for k in keys])
        cnt = np.array([r["family_selected"][k] for k in keys], float)
        a1, a2 = axes[2 * j], axes[2 * j + 1]
        bars(a1, imp, MCOL[m], lambda v: f"{v:.0f}%" if v >= 10 else f"{v:.1f}%")
        bars(a2, cnt, MCOL[m], lambda v: f"{v:,.0f}")
        a1.set_xlabel("importance (%)"); a2.set_xlabel("selected features" if n == 2 else "selected")
        a1.set_title(MNAME[m], pad=4, fontsize=8.5)
        a2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3 if n == 2 else 2, integer=True))
        a1.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    axes[0].set_yticks(ys); axes[0].set_yticklabels(labels)
    fig.savefig(out); fig.savefig(RES / (out.stem + ".png"), dpi=200); plt.close(fig)


def layers_figure(pairs, out, ncols=None, titles=None):
    """pairs: list of panels, each a list of (model, dataset)."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.5 if len(pairs) == 1 else 7.2, 2.4), sharey=True, squeeze=False)
    for ax, panel, title in zip(axes[0], pairs, titles or [None] * len(pairs)):
        for m, d in panel:
            li = np.array(load(m, d)["layer_importance"]); L = len(li)
            rel = li * L / li.sum()                         # 1 = the importance of a layer if all layers were equal
            x = (np.arange(L) + 0.5) / L
            ax.plot(x, rel, color=MCOL[m], marker=MMARK[m], ms=3, lw=1.3, label=f"{MNAME[m]} ({L} layers)")
        ax.axhline(1, color="#8c8c8c", ls="--", lw=0.8, zorder=1)
        ax.set_xlabel("relative depth of the layer"); ax.set_xlim(0, 1)
        ax.grid(True); ax.set_axisbelow(True)
        if title: ax.set_title(title, pad=4)
    axes[0, 0].set_ylabel("layer importance\n(1 = equal share)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=len(l), handlelength=1.6, bbox_to_anchor=(0.5, 1.0))
    lo = min(a.get_ylim()[0] for a in axes[0]); hi = max(a.get_ylim()[1] for a in axes[0])
    axes[0, 0].set_ylim(min(lo, 0.6), max(hi, 1.45))
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.9 if len(pairs) > 1 else 0.9))
    fig.savefig(out); fig.savefig(RES / (out.stem + ".png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main = ["llama3.2-1b", "gemma2-2b"]
    types_figure(main, "truthfulqa", PAPER / "fig_sec41_types_main.pdf")
    layers_figure([[(m, "truthfulqa") for m in main]], PAPER / "fig_sec41_layers_main.pdf")
    for d in DATASETS:
        types_figure(MODELS, d, PAPER / f"fig_sec41_types_{d}.pdf")
    layers_figure([[(m, d) for m in MODELS] for d in DATASETS], PAPER / "fig_sec41_layers_all.pdf",
                  titles=[DNAME[d] for d in DATASETS])
    for f in ["fig_sec41_types_main", "fig_sec41_layers_main", "fig_sec41_types_truthfulqa", "fig_sec41_layers_all"]:
        print(f, (PAPER / f"{f}.pdf").exists())
