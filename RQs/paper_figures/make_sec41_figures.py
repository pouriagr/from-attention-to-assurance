"""Figures of Section 4.1 (attentions' behavior space) for the LLMs, in the paper's style.
Reads experiments/RQs/Sec4.1/results/sec41_<model>__<dataset>.json and writes vector PDFs to the paper folder.
    python make_sec41_figures.py [paper_dir]
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "Sec4.1" / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent.parent / "From-Attention-to-Assurance---Second-Try"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 8, "pdf.fonttype": 42,
                     "axes.edgecolor": "#888888", "axes.linewidth": 0.6})
TEXT, GRAY = "#333333", "#8c8c8c"
MODELS = ["llama3.2-1b", "qwen2.5-1.5b", "gemma2-2b"]
MNAME = {"llama3.2-1b": "Llama-3.2-1B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "gemma2-2b": "Gemma-2-2B"}
MSHORT = {"llama3.2-1b": "Llama", "qwen2.5-1.5b": "Qwen", "gemma2-2b": "Gemma"}
MCOL = {"llama3.2-1b": "#257de0", "qwen2.5-1.5b": "#f47230", "gemma2-2b": "#00b894"}
MMARK = {"llama3.2-1b": "o", "qwen2.5-1.5b": "s", "gemma2-2b": "^"}
DATASETS = ["truthfulqa", "triviaqa", "rtp"]
DNAME = {"truthfulqa": "TruthfulQA", "triviaqa": "TriviaQA", "rtp": "RealToxicityPrompts"}
ARCH = {"llama3.2-1b": (16, 32), "qwen2.5-1.5b": (28, 12), "gemma2-2b": (26, 8)}
ROWS = [("max_weight", "Confidence: $MaxA$"), ("avg_row_max", "Confidence: $AvgMaxA$"),
        ("impact_pos", "Impact: $Impact^{+}$"), ("impact_neg", "Impact: $Impact^{-}$"),
        ("entropy", "Focus: entropy"), ("flow_jsd", "FlowChange: JSD"), ("sparsity", "Sparsity"),
        *[(f"anchor_q{i}", f"DistClass: $P_{{{q}}}$") for i, q in enumerate(["0", "25", "50", "75", "100"])],
        *[(f"tokens_q{i}", f"DistTokens: $P_{{{q}}}$") for i, q in enumerate(["0", "25", "50", "75", "100"])],
        ("balance", "Balance"), ("uniformity", "Uniformity")]
GROUP_BREAKS = [2, 4, 5, 6, 7, 12, 17, 18]          # horizontal separators between feature groups
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe3fa", "#7fb3ef", "#257de0", "#0d3f7a"])
GREENS = LinearSegmentedColormap.from_list("g", ["#ffffff", "#c9f0e6", "#66d4bb", "#00a37f", "#00594a"])


def load():
    return {(m, d): json.load(open(RES / f"sec41_{m}__{d}.json")) for m in MODELS for d in DATASETS}


def matrices(R):
    cols = [(m, d) for d in DATASETS for m in MODELS]
    imp = np.zeros((len(ROWS), len(cols))); sel = np.zeros_like(imp)
    for c, (m, d) in enumerate(cols):
        r = R[(m, d)]; L, H = ARCH[m]; tot = sum(r["family_importance"].values())
        for i, (f, _) in enumerate(ROWS):
            imp[i, c] = 100 * r["family_importance"][f] / tot
            n = L * (L - 1) // 2 if f == "flow_jsd" else L * H
            sel[i, c] = 100 * r["family_selected"][f] / n
    return cols, imp, sel


def heat(ax, M, cols, cmap, title, fmt):
    ax.imshow(M, cmap=cmap, aspect="auto", vmin=0, vmax=M.max())
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=5.2,
                    color="white" if v > 0.62 * M.max() else TEXT)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([MSHORT[m] for m, _ in cols], fontsize=6, rotation=90)
    ax.tick_params(length=0, pad=2)
    for b in GROUP_BREAKS:
        ax.axhline(b - 0.5, color="white", lw=1.6)
    for b in (3, 6):
        ax.axvline(b - 0.5, color="white", lw=2.4)
    for k, d in enumerate(DATASETS):
        ax.text(3 * k + 1, -1.0, DNAME[d] if d != "rtp" else "RealToxicity-\nPrompts", ha="center", va="bottom",
                fontsize=6.2, color=TEXT)
    ax.set_title(title, pad=22, color=TEXT)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_importance(R):
    cols, imp, sel = matrices(R)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 4.25), gridspec_kw=dict(wspace=0.06))
    heat(a1, imp, cols, BLUES, "Share of the total importance (%)", lambda v: f"{v:.1f}")
    heat(a2, sel, cols, GREENS, "Share of the type's features selected (%)", lambda v: f"{v:.0f}")
    a1.set_yticks(range(len(ROWS))); a1.set_yticklabels([lab for _, lab in ROWS], fontsize=6.3)
    a2.set_yticks([])
    fig.savefig(OUT / "fig_sec41_importance.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / "preview" / "fig_sec41_importance.png", dpi=170, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_layers(R):
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.05), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, d in zip(axes, DATASETS):
        for m in MODELS:
            li = R[(m, d)]["layer_importance"]
            L = ARCH[m][0]
            v = np.array(li, float)
            rel = v / v.sum() * L                      # 1 = uniform share
            x = (np.arange(1, L + 1) - 0.5) / L
            ax.plot(x, rel, color=MCOL[m], marker=MMARK[m], ms=2.6, lw=1.2, label=MNAME[m])
        ax.axhline(1, color=GRAY, ls="--", lw=0.8)
        ax.set_title(DNAME[d], color=TEXT, pad=3)
        ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=6.3)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=6.3, length=2)
    axes[0].set_ylabel("importance relative\nto a uniform share", fontsize=6.8)
    axes[1].set_xlabel("relative depth of the layer (0 = first layer, 1 = last layer)", fontsize=6.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.1), fontsize=6.8)
    fig.savefig(OUT / "fig_sec41_layers.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / "preview" / "fig_sec41_layers.png", dpi=170, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    R = load(); (HERE / "preview").mkdir(exist_ok=True)
    fig_importance(R); fig_layers(R)
    print("written to", OUT)
