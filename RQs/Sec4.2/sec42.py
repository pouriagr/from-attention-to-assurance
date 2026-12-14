"""Section 4.2 (Zone identification) redone for the LLMs.

Models: Llama-3.2-1B, Qwen2.5-1.5B, Gemma-2-2B.  Datasets: TruthfulQA, TriviaQA, RealToxicityPrompts.
Same steps as the paper's Sec. 4.2 (previously ViT/BERT), on RQ2's judged records (no GPU needed):
  1. zones: robust (median/IQR) scaling of the selected features, k-means, k by the elbow of WSS/BSS
     (pipeline code: llm/assurance/zones.py, fitted on the profiling set);
  2. effect of the input mutations (the paper's "augmentation"): defect rate of original vs mutated inputs;
  3. the held-out test inputs are assigned to the zones (inside a zone / outside all zones);
     defect rate inside vs outside, and whether the defect rate differs between zones (chi-square);
  4. "correlation charts": for the 20 most important selected features, the mean (unnormalized) feature value
     of each zone vs the defect rate of the zone, over the test inputs inside the zones. Weighted Pearson r
     (weights = zone sizes, as in the original notebook), p-value by a label-permutation test, Benjamini-Hochberg
     correction over the 20 features.
    python sec42.py run [--model M] [--dataset D]      # CPU
    python sec42.py report                             # summary, LaTeX table, figure for the paper
"""
from __future__ import annotations

import argparse, importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RQS = HERE.parent
REC = RQS / "RQ2" / "runs" / "records"
ZONES_PY = RQS.parent / "llm" / "assurance" / "zones.py"
RESULTS = HERE / "results"
PAPER = RQS.parent.parent / "From-Attention-to-Assurance---Second-Try"
MODELS = ["llama3.2-1b", "qwen2.5-1.5b", "gemma2-2b"]
MNAME = {"llama3.2-1b": "Llama-3.2-1B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "gemma2-2b": "Gemma-2-2B"}
DATASETS = ["truthfulqa", "triviaqa", "rtp"]
DNAME = {"truthfulqa": "TruthfulQA", "triviaqa": "TriviaQA", "rtp": "RealToxicityPrompts"}
ARCH = {"llama3.2-1b": (16, 32), "qwen2.5-1.5b": (28, 12), "gemma2-2b": (26, 8)}
FAMILIES = ["entropy", "impact_pos", "impact_neg", "max_weight", "avg_row_max", "flow_jsd",
            "sparsity", "anchor_q0", "anchor_q1", "anchor_q2", "anchor_q3", "anchor_q4",
            "tokens_q0", "tokens_q1", "tokens_q2", "tokens_q3", "tokens_q4", "balance", "uniformity"]
PRETTY = {"entropy": "Entropy", "impact_pos": "Impact$^{+}$", "impact_neg": "Impact$^{-}$", "max_weight": "MaxA",
          "avg_row_max": "AvgMaxA", "flow_jsd": "JSD", "sparsity": "Sparsity", "balance": "Balance",
          "uniformity": "Uniformity",
          **{f"anchor_q{i}": f"DistClass $P_{{{q}}}$" for i, q in enumerate([0, 25, 50, 75, 100])},
          **{f"tokens_q{i}": f"DistTokens $P_{{{q}}}$" for i, q in enumerate([0, 25, 50, 75, 100])}}
N_TOP, N_PERM, MIN_ZONE = 20, 2000, 5


def feature_names(L, H):          # same order as llm/assurance/tabs.py (that module needs torch)
    names, iu = [], np.triu_indices(L, 1)
    for fam in FAMILIES:
        if fam == "flow_jsd":
            names += [f"flow_jsd_L{a + 1}_L{b + 1}" for a, b in zip(*iu)]
        else:
            names += [f"{fam}_L{l + 1}H{h + 1}" for l in range(L) for h in range(H)]
    return names


def pretty(name):
    fam, rest = name.split("_L", 1)
    if fam == "flow_jsd":
        a, b = rest.split("_L")
        return f"JSD, layers {a} and {b}"
    l, h = rest.split("H")
    return f"{PRETTY[fam]}, layer {l} head {h}"


def zones_module():
    spec = importlib.util.spec_from_file_location("zones", ZONES_PY)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def load(m, d):
    root = REC / m / d / "rep0"
    import importlib.util as _iu                # TriviaQA labels by alias match when FA_TRIVIAQA_LABEL=alias
    _sp = _iu.spec_from_file_location("fa_store", ZONES_PY.parent / "store.py"); _st = _iu.module_from_spec(_sp)
    _sp.loader.exec_module(_st); _relabel = _st._relabel
    rs = [_relabel(json.loads(l)) for l in open(root / "index.jsonl")]
    X = {r["id"]: np.load(root / "arrays" / f"{r['id']}.npz")["tabs"] for r in rs}
    return rs, X


def wcorr(x, y, w):
    w = w / w.sum(); mx, my = (w * x).sum(), (w * y).sum()
    cov = (w * (x - mx) * (y - my)).sum()
    sx, sy = np.sqrt((w * (x - mx) ** 2).sum()), np.sqrt((w * (y - my) ** 2).sum())
    return float(cov / (sx * sy)) if sx > 0 and sy > 0 else 0.0


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for rank, i in reversed(list(enumerate(o, start=1))):
        prev = min(prev, p[i] * n / rank); q[i] = prev
    return q


def analyze(m, d, cfg, Z, seed=0):
    from scipy.stats import chi2_contingency, fisher_exact
    L, H = ARCH[m]; names = feature_names(L, H)
    rs, X = load(m, d)
    prof = [r for r in rs if r["role"] == "profile"]; test = [r for r in rs if r["role"] == "test"]
    Xp = np.stack([X[r["id"]] for r in prof]); yp = np.array([r["defect"] for r in prof])
    Xt = np.stack([X[r["id"]] for r in test]); yt = np.array([r["defect"] for r in test])
    t0 = time.time()
    aa = Z.AttentionAssurance(dict(cfg["assurance"], predictors=[]), seed).fit(Xp, yp, [r.get("cls") for r in prof])
    t_fit = time.time() - t0
    out = dict(model=m, dataset=d, n_profile=len(prof), n_test=len(test), k=int(aa.k),
               elbow_curve={str(k): float(v) for k, v in (aa.elbow_curve or {}).items()}, time_fit_s=t_fit)

    # 2. mutations (the paper's augmentation)
    orig = np.array([not r.get("mutations") for r in prof])
    out["defect_original"] = float(yp[orig].mean()); out["defect_mutated"] = float(yp[~orig].mean())
    out["fisher_p_mutation"] = float(fisher_exact([[yp[orig].sum(), (1 - yp[orig]).sum()],
                                                   [yp[~orig].sum(), (1 - yp[~orig]).sum()]])[1])

    # 3. test inputs in the zones
    zone, dist, inside = aa.locate(Xt)
    out["share_inside"] = float(inside.mean())
    out["defect_inside"] = float(yt[inside].mean()) if inside.any() else None
    out["defect_outside"] = float(yt[~inside].mean()) if (~inside).any() else None
    if inside.any() and (~inside).any():
        out["fisher_p_inside"] = float(fisher_exact([[yt[inside].sum(), (1 - yt[inside]).sum()],
                                                     [yt[~inside].sum(), (1 - yt[~inside]).sum()]])[1])
    zi, yi = zone[inside], yt[inside]
    sizes = np.bincount(zi, minlength=aa.k)
    big = np.flatnonzero(sizes >= MIN_ZONE)
    out["zones_used"] = int(len(big)); out["zones_with_tests"] = int((sizes > 0).sum())
    keep = np.isin(zi, big)
    tab = np.array([[((zi == z) & (yi == 1) & keep).sum(), ((zi == z) & (yi == 0) & keep).sum()] for z in big])
    tab = tab[tab.sum(1) > 0]
    if len(tab) > 1 and tab[:, 0].sum() > 0 and tab[:, 1].sum() > 0:
        chi2, p, dof, _ = chi2_contingency(tab)
        out.update(chi2=float(chi2), chi2_p=float(p), cramers_v=float(np.sqrt(chi2 / tab.sum())))
    zrate = tab[:, 0] / tab.sum(1)
    out["zone_defect_min"], out["zone_defect_max"] = float(zrate.min()), float(zrate.max())

    # 4. zone mean of each top feature vs zone defect rate (raw values, test inputs inside zones)
    imp = aa.importances; top = np.argsort(-imp)[:N_TOP]
    rng = np.random.default_rng(seed)
    Xi = Xt[inside][keep]; zk = zi[keep]; yk = yi[keep]
    idx = {z: np.flatnonzero(zk == z) for z in big}
    w = np.array([len(idx[z]) for z in big], float)
    rate = lambda y: np.array([y[idx[z]].mean() for z in big])
    perm_rates = np.stack([rate(rng.permutation(yk)) for _ in range(N_PERM)])
    feats = []
    for j in top:
        mean = np.array([Xi[idx[z], j].mean() for z in big])
        r = wcorr(mean, rate(yk), w)
        null = np.array([wcorr(mean, pr, w) for pr in perm_rates])
        p = (1 + (np.abs(null) >= abs(r)).sum()) / (N_PERM + 1)
        feats.append(dict(feature=names[j], family=names[j].split("_L", 1)[0], importance=float(imp[j]), r=r, p=float(p),
                          zone_mean=mean.tolist()))
    q = bh([f["p"] for f in feats])
    for f, qq in zip(feats, q):
        f["q"] = float(qq)
    out["features"] = feats
    out["zone_rate"] = rate(yk).tolist(); out["zone_size"] = w.tolist()
    out["n_sig_q05"] = int((q < 0.05).sum())
    return out


def run(models, datasets, clip=None):
    """clip: optional sensitivity check (not the paper's pipeline): clip the robust-scaled features to
    [-clip, clip] before k-means, so that a near-constant feature with a tiny IQR cannot dominate the distances."""
    cfg = yaml.safe_load(open(RQS / "RQ2" / "config.yaml")); Z = zones_module()
    if clip:
        orig = Z.AttentionAssurance._scale
        Z.AttentionAssurance._scale = lambda self, Xs: np.clip(orig(self, Xs), -clip, clip)
    tag = f"sec42clip{int(clip)}" if clip else "sec42"
    for m in models:
        for d in datasets:
            res = analyze(m, d, cfg, Z)
            res["clip"] = clip
            json.dump(res, open(RESULTS / f"{tag}_{m}__{d}.json", "w"), indent=1)
            print(f"[sec42] {m}/{d}: k={res['k']}, inside {100*res['share_inside']:.0f}%, "
                  f"defect in/out {res['defect_inside']}/{res['defect_outside']}, chi2 p={res.get('chi2_p')}, "
                  f"sig features {res['n_sig_q05']}/{N_TOP}", flush=True)


# ---------------------------------------------------------------- report
def load_results(tag="sec42"):
    return {(m, d): json.load(open(RESULTS / f"{tag}_{m}__{d}.json")) for m in MODELS for d in DATASETS
            if (RESULTS / f"{tag}_{m}__{d}.json").exists()}


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def report():
    R = load_results()
    lines = ["# Section 4.2 for the LLMs: zones", "",
             "| Dataset | Model | k | zones used (>=5 tests) | test inside zones | defect inside | defect outside | Fisher p (in vs out) | chi2 p (zones differ) | Cramer's V | zone defect range | defect orig -> mutated | sig. features (q<0.05, of 20) | strongest feature (r, q) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tex = []
    for d in DATASETS:
        for i, m in enumerate(MODELS):
            r = R[(m, d)]
            best = max(r["features"], key=lambda f: abs(f["r"]))
            lines.append(f"| {DNAME[d]} | {MNAME[m]} | {r['k']} | {r['zones_used']} | {100*r['share_inside']:.1f}% | "
                         f"{100*r['defect_inside']:.1f}% | " + (f"{100*r['defect_outside']:.1f}%" if r['defect_outside'] is not None else "-") +
                         f" | {r.get('fisher_p_inside', float('nan')):.3g} | {r.get('chi2_p', float('nan')):.3g} | {r.get('cramers_v', float('nan')):.2f} | "
                         f"{100*r['zone_defect_min']:.0f}-{100*r['zone_defect_max']:.0f}% | {100*r['defect_original']:.1f}% -> {100*r['defect_mutated']:.1f}% (p={r['fisher_p_mutation']:.2g}) | "
                         f"{r['n_sig_q05']} | {best['feature']} ({best['r']:+.2f}, {best['q']:.3f}) |")
            dn = DNAME[d] if i == 0 else ""
            tex.append(f"{dn} & {MNAME[m]} & {r['k']} & {r['zones_used']} & {100*r['share_inside']:.1f}\\% & {100*r['defect_inside']:.1f}\\% & "
                       + (f"{100*r['defect_outside']:.1f}\\%" if r['defect_outside'] is not None else "--")
                       + f" & {100*r['zone_defect_min']:.0f}--{100*r['zone_defect_max']:.0f}\\% & {fmt_p(r.get('chi2_p', 1))} & {r['n_sig_q05']} \\\\")
        tex.append("\\midrule")
    tex = tex[:-1]
    (RESULTS / "sec42_summary.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "table_sec42_rows.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(lines))
    figure(R)


def figure(R):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "pdf.fonttype": 42, "axes.edgecolor": "#888888",
                         "axes.linewidth": 0.6})
    MCOL = {"llama3.2-1b": "#257de0", "qwen2.5-1.5b": "#f47230", "gemma2-2b": "#00b894"}
    shown = [m for m in MODELS if all(R[(m, d)]["zones_used"] >= 10 for d in DATASETS)]   # Qwen's zones collapse
    fig, axes = plt.subplots(len(shown), 3, figsize=(6.8, 1.95 * len(shown) + 0.2), squeeze=False)
    for c, d in enumerate(DATASETS):
        for rr, m in enumerate(shown):
            ax = axes[rr, c]; r = R[(m, d)]
            f = max(r["features"], key=lambda f: abs(f["r"]))
            x = np.array(f["zone_mean"]); y = 100 * np.array(r["zone_rate"]); s = np.array(r["zone_size"])
            ax.scatter(x, y, s=8 + 60 * s / s.max(), color=MCOL[m], alpha=0.75, edgecolor="white", lw=0.5, zorder=3)
            if np.ptp(x) > 0:
                b = np.polyfit(x, y, 1, w=s); xx = np.linspace(x.min(), x.max(), 10)
                ax.plot(xx, np.polyval(b, xx), color="#4d4d4d", lw=0.9, ls="--", zorder=2)
            ax.set_title(f"{MNAME[m]}, {DNAME[d]}", fontsize=7, color="#333333", pad=3)
            ax.set_xlabel(pretty(f["feature"]), fontsize=6.3)
            ax.text(0.03, 0.95, f"r = {f['r']:+.2f}\nq = {f['q']:.3f}" if f["q"] >= 0.001 else f"r = {f['r']:+.2f}\nq < 0.001",
                    transform=ax.transAxes, va="top", fontsize=6.3, color="#333333", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dddddd", lw=0.5, alpha=0.9))
            ax.grid(color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=5.8, length=2)
            if c == 0:
                ax.set_ylabel("defect rate of the zone (%)", fontsize=6.3)
    fig.tight_layout(h_pad=0.9, w_pad=0.7)
    for out in (PAPER / "fig_sec42_correlations.pdf", RESULTS / "fig_sec42_correlations.pdf"):
        fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(RESULTS / "fig_sec42_correlations.png", dpi=170, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--model", nargs="*", default=MODELS); ap.add_argument("--dataset", nargs="*", default=DATASETS)
    ap.add_argument("--clip", type=float, default=None, help="sensitivity check only (see run())")
    a = ap.parse_args()
    run(a.model, a.dataset, a.clip) if a.cmd == "run" else report()
