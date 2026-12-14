"""KS figure for Sec. 4.3 (as the original Fig. coverage): per-suite error inside each criterion's area (Coverage
Error) vs the overall error (Sample Error), 1,000 suites, TruthfulQA, 3 models x NCC/BCC/ECC. Data: results/ks.
    python make_fig_ks.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; KS = HERE / "results" / "ks"
PAPER = HERE.parents[2] / "From-Attention-to-Assurance---Second-Try"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#666666", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
MODELS = [("llama3.2-1b", "Llama-3.2-1B"), ("qwen2.5-1.5b", "Qwen2.5-1.5B"), ("gemma2-2b", "Gemma-2-2B")]
CRIT = ["Ours-NCC", "Ours-BCC", "Ours-ECC"]
fig, axes = plt.subplots(3, 3, figsize=(7.2, 5.6))
for i, (m, mn) in enumerate(MODELS):
    z = np.load(KS / f"suites_{m}__truthfulqa.npz"); t = pd.read_csv(KS / f"ks_{m}__truthfulqa.csv").set_index("area")
    for j, c in enumerate(CRIT):
        ax = axes[i, j]; s, e = 100 * z["Sample Error"], 100 * z[c]
        lo, hi = min(s.min(), e.min()), max(s.max(), e.max()); xx = np.linspace(lo - 2, hi + 2, 300)
        for v, col, lab in ((s, "#f47230", "overall error (Sample Error)"), (e, "#257de0", "error in the area (Coverage Error)")):
            k = gaussian_kde(v)(xx); ax.fill_between(xx, k, color=col, alpha=0.25, lw=0); ax.plot(xx, k, color=col, lw=1.1, label=lab)
        r = t.loc[c]; p = r.ks_p
        ptxt = "KS p < 1e-300" if p == 0 else f"KS p = {p:.0e}".replace("e-0", "e-")
        right = np.median(s) < (xx[0] + xx[-1]) / 2              # put the note on the emptier side
        txt = f"{ptxt}\nlift {100*r.lift:+.1f} pts\n[{100*r.lift_lo:+.1f}, {100*r.lift_hi:+.1f}]"
        ax.text(0.98 if right else 0.02, 0.97, txt.replace("-", "\u2212").replace("e\u2212", "e-"),
                transform=ax.transAxes, va="top", ha="right" if right else "left", fontsize=6.5, color="#333333")
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        if i == 0: ax.set_title(c.replace("Ours-", ""), pad=3)
        if j == 0: ax.set_ylabel(mn)
        if i == 2: ax.set_xlabel("error per suite (%)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.0, w_pad=0.8)
for out in (PAPER / "fig_ks_coverage_llm.pdf", HERE / "results" / "fig_ks_coverage_llm.pdf"): fig.savefig(out)
fig.savefig(HERE / "results" / "fig_ks_coverage_llm.png", dpi=200)
