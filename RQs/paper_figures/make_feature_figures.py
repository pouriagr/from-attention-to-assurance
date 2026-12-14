"""Illustrations of the eight attention-behaviour features (Methodology, Sec. 3.1).
Toy attention maps with n = 6 tokens (the class token + 5 tokens). Every number printed in a figure
is computed from the toy map with the definitions of Sec. 3.1.
    python make_feature_figures.py [paper_dir]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle, FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent.parent / "From-Attention-to-Assurance---Second-Try"

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 8, "pdf.fonttype": 42,
                     "axes.edgecolor": "#888888", "axes.linewidth": 0.6})
BLUE, ORANGE, AQUA, VIOLET, GRAY, TEXT = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9a9a9a", "#333333"
PANEL = "#f4f7fb"
SEQ = LinearSegmentedColormap.from_list("att", ["#ffffff", "#cfe3fa", "#7fb3ef", "#257de0", "#0d3f7a"])
DIV = LinearSegmentedColormap.from_list("imp", [ORANGE, "#fbd3bd", "#f2f2f2", "#bcd7f6", BLUE])
TOK = ["class", "$t_1$", "$t_2$", "$t_3$", "$t_4$", "$t_5$"]
N = len(TOK)
rng = np.random.default_rng(7)


def softmax_rows(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def head(sharp, target=None):
    """row-stochastic toy map; `sharp` controls how peaked each row is"""
    z = rng.normal(0, 0.35, (N, N))
    tgt = target if target is not None else rng.integers(0, N, N)
    for i in range(N):
        z[i, tgt[i]] += sharp
    return softmax_rows(z)


def heat(ax, A, title, cmap=SEQ, norm=None, vmax=None, labels=True, annotate=False, text_vmax=None):
    ax.imshow(A, cmap=cmap, norm=norm, vmin=None if norm else 0, vmax=None if norm else (vmax or A.max()))
    ax.set_xticks(range(A.shape[1])); ax.set_yticks(range(A.shape[0]))
    if labels:
        ax.set_xticklabels(TOK[:A.shape[1]], fontsize=5.5, rotation=90)
        ax.set_yticklabels(TOK[:A.shape[0]], fontsize=5.5)
    else:
        ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.tick_params(length=0, pad=1.5)
    ax.set_title(title, pad=3, color=TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                v = A[i, j]
                ax.text(j, i, f"{v:.2f}".lstrip("0") if abs(v) < 1 else f"{v:.1f}", ha="center", va="center",
                        fontsize=4.3, color="white" if (norm is None and v > 0.55 * (text_vmax or A.max())) else TEXT)


def outline(ax, i, j, color=ORANGE, lw=1.3, w=1, h=1):
    ax.add_patch(Rectangle((j - .5, i - .5), w, h, fill=False, ec=color, lw=lw))


def note(ax, text, color=TEXT, y=-0.30, x=0.5, size=7.2):
    ax.text(x, y, text, transform=ax.transAxes, ha="center", va="top", fontsize=size, color=color)


def symbol(fig, x, y, s):
    fig.text(x, y, s, ha="center", va="center", fontsize=13, color=GRAY)


def frame(fig):
    fig.patches.append(FancyBboxPatch((0.004, 0.01), 0.992, 0.98, boxstyle="round,pad=0,rounding_size=0.025",
                                      transform=fig.transFigure, fc=PANEL, ec="#d9e2ee", lw=0.8, zorder=-10))


def save(fig, name):
    frame(fig)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / "preview" / f"{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def entropy(A):
    p = A.flatten() / A.sum()
    return float(-(p * np.log(p)).sum())


# ---------------------------------------------------------------- 1 confidence
def fig_confidence():
    A1, A2 = head(3.2), head(0.25)
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.35))
    for ax, A, t in zip(axes, (A1, A2), ("Confident head", "Unconfident head")):
        heat(ax, A, f"{t}\n$MaxA$ = {A.max():.2f},  $AvgMaxA$ = {A.max(1).mean():.2f}",
             vmax=max(A1.max(), A2.max()), annotate=True)
        for i in range(N):
            outline(ax, i, int(A[i].argmax()))
        k = np.unravel_index(A.argmax(), A.shape)
        outline(ax, k[0], k[1], color=VIOLET, lw=2.0)
    fig.text(0.5, 0.02, "orange: maximum of each row (averaged in AvgMaxA);  violet: maximum of the whole map (MaxA)",
             ha="center", fontsize=6.3, color=GRAY)
    fig.subplots_adjust(wspace=0.55, bottom=0.2, top=0.84)
    save(fig, "fig_feat_confidence")


# ---------------------------------------------------------------- 2 impact
def fig_impact():
    A = head(1.6)
    G = rng.normal(0, 1.0, (N, N)); G[:, 2] += 1.2; G[:, 4] -= 1.4
    R = A * G
    pos, neg = R[R > 0].sum(), R[R < 0].sum()
    fig = plt.figure(figsize=(6.4, 2.25))
    axA = fig.add_axes([0.03, 0.27, 0.2, 0.6]); axG = fig.add_axes([0.28, 0.27, 0.2, 0.6])
    axR = fig.add_axes([0.53, 0.27, 0.2, 0.6]); axB = fig.add_axes([0.82, 0.32, 0.15, 0.5])
    heat(axA, A, "attention map $A_{l,h}$")
    gm = np.abs(G).max(); heat(axG, G, r"gradient $\partial y / \partial A_{l,h}$", cmap=DIV, norm=TwoSlopeNorm(0, -gm, gm))
    rm = np.abs(R).max(); heat(axR, R, r"$R_{l,h} = A_{l,h} \odot G_{l,h}$", cmap=DIV, norm=TwoSlopeNorm(0, -rm, rm))
    symbol(fig, 0.255, 0.57, r"$\odot$"); symbol(fig, 0.505, 0.57, "=")
    axB.bar([0, 1], [pos, neg], color=[BLUE, ORANGE], width=0.6)
    axB.axhline(0, color=GRAY, lw=0.6)
    axB.set_xticks([0, 1]); axB.set_xticklabels(["$Impact^{+}$", "$Impact^{-}$"], fontsize=6.5)
    axB.tick_params(axis="y", labelsize=5.5, length=2)
    for s in ("top", "right"):
        axB.spines[s].set_visible(False)
    axB.text(0, pos, f"{pos:.2f}", ha="center", va="bottom", fontsize=6)
    axB.text(1, neg, f"{neg:.2f}", ha="center", va="top", fontsize=6)
    axB.set_ylim(neg * 1.35, pos + abs(neg) * 0.35)
    axB.set_title("sum of positive /\nnegative entries", fontsize=7, color=TEXT, pad=6)
    symbol(fig, 0.775, 0.57, r"$\Rightarrow$")
    fig.text(0.5, 0.04, "blue: pushes the top-1 prediction up;  orange: pushes it down", ha="center", fontsize=6.3, color=GRAY)
    save(fig, "fig_feat_impact")


# ---------------------------------------------------------------- 3 focus
def fig_focus():
    A1, A2 = head(3.4, target=np.array([0, 0, 2, 2, 3, 0])), head(0.15)
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.2))
    for ax, A, t in zip(axes, (A1, A2), ("Focused head", "Dispersed head")):
        heat(ax, A, f"{t}\n$Entropy$ = {entropy(A):.2f}  (max. {np.log(N*N):.2f})", vmax=max(A1.max(), A2.max()),
             annotate=True, text_vmax=max(A1.max(), A2.max()))
    fig.text(0.5, 0.03, r"entropy of the normalized map $p_{ij} = a_{ij}/n$ (n = 6): $-\Sigma\, p_{ij}\log p_{ij}$ over all cells",
             ha="center", fontsize=6.3, color=GRAY)
    fig.subplots_adjust(wspace=0.55, bottom=0.2, top=0.84)
    save(fig, "fig_feat_focus")


# ---------------------------------------------------------------- 4 flow change
def jsd(P, Q):
    p, q = P.flatten() / P.sum(), Q.flatten() / Q.sum(); m = 0.5 * (p + q)
    kl = lambda a, b: float((a * np.log(a / b)).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def fig_flow():
    """Not used in the paper any more (removed on the authors' request); still run so that the
    shared random stream, and therefore the later figures, stay unchanged."""
    L = 4
    layers = [np.mean([head(s) for _ in range(3)], axis=0) for s in (0.3, 0.6, 2.5, 2.8)]
    J = np.array([[jsd(layers[a], layers[b]) for b in range(L)] for a in range(L)])
    fig = plt.figure(figsize=(6.4, 2.3))
    for k in range(L):
        ax = fig.add_axes([0.02 + k * 0.135, 0.3, 0.11, 0.48])
        heat(ax, layers[k], rf"$\bar{{A}}_{{{k+1}}}$", labels=False, vmax=max(x.max() for x in layers))
    fig.text(0.285, 0.18, r"head-averaged map of each layer ($\bar{A}_l$ = mean over the $H$ heads)", ha="center",
             fontsize=6.3, color=GRAY)
    symbol(fig, 0.6, 0.55, r"$\Rightarrow$")
    ax = fig.add_axes([0.68, 0.2, 0.27, 0.68])
    M = np.where(np.triu(np.ones((L, L)), 1) > 0, J, np.nan)
    cmap = LinearSegmentedColormap.from_list("j", ["#fff4ec", "#f9b48c", ORANGE, "#a8410f"])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=np.log(2))
    for a in range(L):
        for b in range(L):
            if b > a:
                ax.text(b, a, f"{J[a, b]:.2f}", ha="center", va="center", fontsize=6.3,
                        color="white" if J[a, b] > 0.35 else TEXT)
            elif a == b:
                ax.text(b, a, "–", ha="center", va="center", fontsize=6, color=GRAY)
    ax.set_xticks(range(L)); ax.set_yticks(range(L))
    ax.set_xticklabels([f"layer {i+1}" for i in range(L)], fontsize=5.8, rotation=30)
    ax.set_yticklabels([f"layer {i+1}" for i in range(L)], fontsize=5.8)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(r"$JSD_{l,l'}$ for every pair $l<l'$", pad=3, color=TEXT)
    save(fig, "fig_feat_flow")


# ---------------------------------------------------------------- 5 sparsity
def fig_sparsity():
    """Head 1: three tokens share each row, three get almost nothing (sparse).
    Head 2: every token gets some attention, but one dominates (not sparse).
    The two maps have almost the same entropy but very different sparsity."""
    head(2.2); head(0.4)            # keep the shared random stream identical for the later figures
    r = np.random.default_rng(3)
    row1 = np.array([0.33, 0.33, 0.31, 0.01, 0.01, 0.01])
    row2 = np.array([0.60, 0.15, 0.10, 0.06, 0.05, 0.04])
    A1 = np.array([r.permutation(row1) for _ in range(N)])
    A2 = np.array([r.permutation(row2) for _ in range(N)])
    tau = max(A1.min(), A2.min())   # global threshold: largest of the heads' minimum weights
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.45))
    for ax, A, t in zip(axes, (A1, A2), ("Head 1", "Head 2")):
        heat(ax, A, f"{t}\n$Entropy$ = {entropy(A):.2f},  $Sparsity$ = {(A <= tau).mean():.2f}",
             vmax=max(A1.max(), A2.max()), annotate=True, text_vmax=max(A1.max(), A2.max()))
        for i in range(N):
            for j in range(N):
                if A[i, j] <= tau:
                    ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=ORANGE, lw=0, hatch="////"))
                    outline(ax, i, j, lw=0.7)
    fig.text(0.5, 0.055, "similar entropy, different sparsity: Head 1 ignores half of the tokens, Head 2 ignores almost none",
             ha="center", fontsize=6.3, color=GRAY)
    fig.text(0.5, 0.01, rf"hatched: weights $\leq \tau$ = {tau:.2f}  ($\tau$ = largest of the heads' minimum weights)",
             ha="center", fontsize=6.3, color=GRAY)
    fig.subplots_adjust(wspace=0.55, bottom=0.24, top=0.84)
    save(fig, "fig_feat_sparsity")


# ---------------------------------------------------------------- 6 distribution attributes
def fig_distribution():
    A = head(1.8)
    cls = A[0, 1:]; tok = A[1:, 1:].flatten()
    fig = plt.figure(figsize=(5.6, 2.25))
    ax = fig.add_axes([0.04, 0.2, 0.33, 0.66])
    heat(ax, A, "attention map $A_{l,h}$")
    outline(ax, 0, 1, color=ORANGE, lw=1.8, w=N - 1, h=1)
    outline(ax, 1, 1, color=AQUA, lw=1.8, w=N - 1, h=N - 1)
    bx = fig.add_axes([0.55, 0.24, 0.42, 0.6])
    b = bx.boxplot([cls, tok], vert=False, whis=(0, 100), widths=0.5, patch_artist=True,
                   medianprops=dict(color=TEXT, lw=1.2))
    for patch, c in zip(b["boxes"], (ORANGE, AQUA)):
        patch.set_facecolor(c); patch.set_alpha(0.35); patch.set_edgecolor(c)
    for k, (v, c) in enumerate(((cls, ORANGE), (tok, AQUA)), start=1):
        bx.scatter(v, np.full(len(v), k) + rng.uniform(-0.12, 0.12, len(v)), s=5, color=c, zorder=3, lw=0)
    bx.set_yticks([1, 2]); bx.set_yticklabels(["$DistClass$\n(class token)", "$DistTokens$\n(other tokens)"], fontsize=6.5)
    bx.set_xlabel("attention weight", fontsize=6.5); bx.tick_params(labelsize=5.8, length=2)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.set_title("0th, 25th, 50th, 75th and 100th percentiles", color=TEXT, pad=3)
    fig.text(0.5, 0.02, "orange: attention weights of the class token;  aqua: attention weights of the other tokens",
             ha="center", fontsize=6.3, color=GRAY)
    save(fig, "fig_feat_distribution")


# ---------------------------------------------------------------- 7 balance
def fig_balance():
    A = head(1.6)
    p = A[0, 1:]; q = A[1:, 1:].sum(0)
    bal = float(np.sqrt(((p - q) ** 2).sum()))
    fig = plt.figure(figsize=(5.6, 2.25))
    ax = fig.add_axes([0.04, 0.2, 0.33, 0.66])
    heat(ax, A, "attention map $A_{l,h}$")
    outline(ax, 0, 1, color=ORANGE, lw=1.8, w=N - 1, h=1)
    outline(ax, 1, 1, color=AQUA, lw=1.8, w=N - 1, h=N - 1)
    ax.annotate("", xy=(3, N - .35), xytext=(3, 1.1), arrowprops=dict(arrowstyle="->", color=AQUA, lw=1))
    bx = fig.add_axes([0.52, 0.24, 0.45, 0.6])
    x = np.arange(N - 1)
    bx.bar(x - 0.18, p, 0.34, color=ORANGE, label=r"$A^{class}_{j}$: attention vector of the class token")
    bx.bar(x + 0.18, q, 0.34, color=AQUA, label=r"$A^{tokens}_{j}$: summed attention of the other tokens")
    for j in range(N - 1):
        bx.plot([j - .18, j + .18], [p[j], q[j]], color=GRAY, lw=0.8, ls=":")
    bx.set_xticks(x); bx.set_xticklabels(TOK[1:], fontsize=6.5)
    bx.tick_params(axis="y", labelsize=5.8, length=2)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.legend(frameon=False, fontsize=5.8, loc="upper left")
    bx.set_ylim(0, max(q.max(), p.max()) * 1.45)
    bx.set_title(f"$Balance$ = {bal:.2f}", color=TEXT, pad=3)
    fig.text(0.5, 0.02, "Balance = Euclidean distance between the two vectors (dotted gaps)", ha="center",
             fontsize=6.3, color=GRAY)
    save(fig, "fig_feat_balance")


# ---------------------------------------------------------------- 8 uniformity
def fig_uniformity():
    A1, A2 = head(0.2), head(2.8)
    fig = plt.figure(figsize=(6.4, 2.2))
    specs = [(A1, "Even head", AQUA, 0.02), (A2, "Uneven head", VIOLET, 0.52)]
    vmax = max(A1.max(), A2.max())
    for A, t, c, x0 in specs:
        ax = fig.add_axes([x0, 0.22, 0.17, 0.62]); heat(ax, A, t, vmax=vmax)
        h = fig.add_axes([x0 + 0.24, 0.3, 0.2, 0.5])
        h.hist(A.flatten(), bins=np.linspace(0, vmax, 12), color=c, alpha=0.75, edgecolor="white", lw=0.5)
        mu = A.mean(); sd = A.std()
        h.axvline(mu, color=TEXT, lw=0.8)
        h.axvspan(mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
        h.set_xlim(0, vmax)
        h.set_xlabel("attention weight", fontsize=6); h.tick_params(labelsize=5.5, length=2)
        for s in ("top", "right"):
            h.spines[s].set_visible(False)
        h.set_title(f"$Uniformity$ = {sd:.3f}", fontsize=7, color=TEXT, pad=3)
    fig.text(0.5, 0.03, r"black line: mean $\mu_{l,h}$;  shaded: $\mu \pm$ one standard deviation (= Uniformity)",
             ha="center", fontsize=6.3, color=GRAY)
    save(fig, "fig_feat_uniformity")


if __name__ == "__main__":
    (HERE / "preview").mkdir(exist_ok=True)
    for f in (fig_confidence, fig_impact, fig_focus, fig_flow, fig_sparsity, fig_distribution, fig_balance, fig_uniformity):
        f()
    print("written to", OUT)
