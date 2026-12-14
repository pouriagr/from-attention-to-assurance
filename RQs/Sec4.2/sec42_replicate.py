"""Section 4.2 (Zone identification), replicating the original study's design for the LLMs.

Original design (ViT/BERT):          This replication (LLMs, RQ2 records, CPU only):
  training-data sample -> TABs         original (unmutated) profiling inputs: 327 (TruthfulQA) / 700 (TriviaQA, RTP)
  IG selection (top 80%), median/IQR,  same pipeline (llm/assurance/zones.py): RF-entropy importance, top 80%,
  k-means, k by the elbow              median/IQR scaling, k-means, k by the elbow of WSS/BSS
  augmented data (10,000)              the two LeCov mutants of every profiling input: 654 / 1,400
  -> TABs + error flag                 -> TABs + defect flag (judge)
  -> zones; beyond max distance of     -> nearest centroid; outside if farther than the zone radius
     the nearest centroid = out of zone   (the farthest training member)
  per zone: mean (unnormalised) value  per zone (>= 5 mutants): mean raw value of each of the 20 most important
  of high-IG features vs the zone's    features vs the zone's defect rate; weighted Pearson r (weights = zone
  accuracy (correlation charts)        sizes), permutation p (2,000 shuffles of the defect flags), BH over 20.

    python sec42_replicate.py run [--model M] [--dataset D]
    python sec42_replicate.py report
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sec42 as S                                    # shared helpers (loading, names, wcorr, bh, zones module)

RES = HERE / "results_replicate"; RES.mkdir(exist_ok=True)
N_TOP, N_PERM, MIN_ZONE = 20, 2000, 5


def analyze(m, d, cfg, Z, seed=0):
    from scipy.stats import chi2_contingency, fisher_exact
    L, H = S.ARCH[m]; names = S.feature_names(L, H)
    rs, X = S.load(m, d)
    prof = [r for r in rs if r["role"] == "profile"]
    orig = [r for r in prof if not r.get("mutations")]; mut = [r for r in prof if r.get("mutations")]
    Xo = np.stack([X[r["id"]] for r in orig]); yo = np.array([r["defect"] for r in orig])
    Xm = np.stack([X[r["id"]] for r in mut]); ym = np.array([r["defect"] for r in mut])
    t0 = time.time()
    aa = Z.AttentionAssurance(dict(cfg["assurance"], predictors=[]), seed).fit(Xo, yo, [r.get("cls") for r in orig])
    out = dict(model=m, dataset=d, n_original=len(orig), n_mutant=len(mut), n_features=int(Xo.shape[1]),
               n_selected=int(len(aa.selected)), k=int(aa.k), time_s=time.time() - t0,
               elbow_curve={str(k): float(v) for k, v in (aa.elbow_curve or {}).items()},
               defect_original=float(yo.mean()), defect_mutant=float(ym.mean()),
               fisher_p_mutation=float(fisher_exact([[yo.sum(), (1 - yo).sum()], [ym.sum(), (1 - ym).sum()]])[1]))
    zone, dist, inside = aa.locate(Xm)
    pz = {r["id"]: int(z) for r, z in zip(orig, aa.km.labels_)}; pdft = {r["id"]: r["defect"] for r in orig}
    parent = [r["id"].rsplit("-pm", 1)[0] for r in mut]
    out["same_zone_as_parent"] = float(np.mean([pz.get(p, -1) == z for p, z in zip(parent, zone)]))
    out["same_defect_as_parent"] = float(np.mean([pdft.get(p, -1) == y for p, y in zip(parent, ym)]))
    out["share_inside"] = float(inside.mean())
    out["defect_inside"] = float(ym[inside].mean()) if inside.any() else None
    out["defect_outside"] = float(ym[~inside].mean()) if (~inside).any() else None
    if inside.any() and (~inside).any():
        out["fisher_p_inside"] = float(fisher_exact([[ym[inside].sum(), (1 - ym[inside]).sum()],
                                                     [ym[~inside].sum(), (1 - ym[~inside]).sum()]])[1])
    zi, yi, Xi = zone[inside], ym[inside], Xm[inside]
    sizes = np.bincount(zi, minlength=aa.k); big = np.flatnonzero(sizes >= MIN_ZONE)
    out["zones_used"] = int(len(big)); out["zones_with_mutants"] = int((sizes > 0).sum())
    out["largest_zone_share"] = float(sizes.max() / max(1, sizes.sum()))
    keep = np.isin(zi, big); zk, yk, Xk = zi[keep], yi[keep], Xi[keep]
    out["share_in_used"] = float(keep.sum() / len(ym))
    idx = {z: np.flatnonzero(zk == z) for z in big}
    w = np.array([len(idx[z]) for z in big], float)
    rate = lambda y: np.array([y[idx[z]].mean() for z in big])
    out["zone_rate"] = rate(yk).tolist(); out["zone_size"] = w.tolist()
    if len(big) >= 2:
        tab = np.array([[yk[idx[z]].sum(), len(idx[z]) - yk[idx[z]].sum()] for z in big])
        if tab[:, 0].sum() > 0 and tab[:, 1].sum() > 0:
            chi2, p, dof, _ = chi2_contingency(tab)
            out.update(chi2=float(chi2), chi2_p=float(p), cramers_v=float(np.sqrt(chi2 / tab.sum())))
        out["zone_defect_min"], out["zone_defect_max"] = float(min(out["zone_rate"])), float(max(out["zone_rate"]))
    imp = aa.importances; top = np.argsort(-imp)[:N_TOP]
    feats = []
    if len(big) >= 3:
        rng = np.random.default_rng(seed)
        perm = np.stack([rate(rng.permutation(yk)) for _ in range(N_PERM)])
        obs = rate(yk)
        for j in top:
            mean = np.array([Xk[idx[z], j].mean() for z in big])
            r = S.wcorr(mean, obs, w)
            null = np.array([S.wcorr(mean, pr, w) for pr in perm])
            p = (1 + (np.abs(null) >= abs(r)).sum()) / (N_PERM + 1)
            feats.append(dict(feature=names[j], family=names[j].split("_L", 1)[0], importance=float(imp[j]),
                              r=r, p=float(p), zone_mean=mean.tolist()))
        for f, q in zip(feats, S.bh([f["p"] for f in feats])):
            f["q"] = float(q)
    out["features"] = feats
    out["n_sig_q05"] = int(sum(f["q"] < 0.05 for f in feats))

    # held-out test inputs: other questions/prompts, never used to build the zones
    test = [r for r in rs if r["role"] == "test"]
    Xt = np.stack([X[r["id"]] for r in test]); yt = np.array([r["defect"] for r in test])
    zt, _, it = aa.locate(Xt)
    out["test_n"] = len(test); out["test_share_inside"] = float(it.mean())
    szt = np.bincount(zt[it], minlength=aa.k)
    both = [z for z in big if szt[z] >= MIN_ZONE]
    out["test_zones_used"] = len(both)
    if len(both) >= 3:
        ztk, ytk, Xtk = zt[it], yt[it], Xt[it]
        rm = np.array([yk[idx[z]].mean() for z in both]); nm = np.array([len(idx[z]) for z in both], float)
        rt = np.array([ytk[ztk == z].mean() for z in both]); nt = np.array([(ztk == z).sum() for z in both], float)
        out["test_zone_rate"] = rt.tolist(); out["test_zone_size"] = nt.tolist(); out["mut_zone_rate_same"] = rm.tolist()
        w2 = np.sqrt(nm * nt)
        out["r_zone_risk_mut_vs_test"] = S.wcorr(rm, rt, w2)
        rng2 = np.random.default_rng(seed + 1)
        null = [S.wcorr(rm, np.array([rng2.permutation(ytk)[ztk == z].mean() for z in both]), w2) for _ in range(N_PERM)]
        out["p_zone_risk_mut_vs_test"] = float((1 + (np.abs(null) >= abs(out["r_zone_risk_mut_vs_test"])).sum()) / (N_PERM + 1))
        tab = np.array([[ytk[ztk == z].sum(), (ztk == z).sum() - ytk[ztk == z].sum()] for z in both])
        if tab[:, 0].sum() > 0 and tab[:, 1].sum() > 0:
            chi2, p, _, _ = chi2_contingency(tab)
            out.update(test_chi2_p=float(p), test_cramers_v=float(np.sqrt(chi2 / tab.sum())))
        sig = [f for f in feats if f["q"] < 0.05]
        same = 0
        for f in sig:
            j = names.index(f["feature"])
            mt = np.array([Xtk[ztk == z, j].mean() for z in both])
            f["r_test"] = S.wcorr(mt, rt, nt)
            same += np.sign(f["r_test"]) == np.sign(f["r"])
        out["sig_same_sign_test"] = int(same); out["n_sig_checked"] = len(sig)
    return out


def run(models, datasets, clip=None):
    """clip: clip the median/IQR-scaled features to [-clip, clip] before k-means (and when assigning inputs),
    so that a nearly constant feature (tiny IQR) cannot dominate the distances."""
    cfg = yaml.safe_load(open(S.RQS / "RQ2" / "config.yaml")); Z = S.zones_module()
    if clip:
        orig_scale = Z.AttentionAssurance._scale
        Z.AttentionAssurance._scale = lambda self, Xs: np.clip(orig_scale(self, Xs), -clip, clip)
    tag = f"rep_clip{int(clip)}" if clip else "rep"
    for m in models:
        for d in datasets:
            r = analyze(m, d, cfg, Z); r["clip"] = clip
            json.dump(r, open(RES / f"{tag}_{m}__{d}.json", "w"), indent=1)
            print(f"[rep] {m}/{d}: k={r['k']} sel={r['n_selected']} used={r['zones_used']} in={100*r['share_inside']:.1f}% "
                  f"largest={100*r['largest_zone_share']:.0f}% def o/m={100*r['defect_original']:.1f}/{100*r['defect_mutant']:.1f} "
                  f"in/out={r['defect_inside']}/{r['defect_outside']} chi2p={r.get('chi2_p')} V={r.get('cramers_v')} "
                  f"sig={r['n_sig_q05']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--model", nargs="*", default=S.MODELS); ap.add_argument("--dataset", nargs="*", default=S.DATASETS)
    ap.add_argument("--clip", type=float, default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.model, a.dataset, a.clip)


# ---------------------------------------------------------------- report: summary, LaTeX rows, figure
def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def report(tag="rep_clip10"):
    R = {(m, d): json.load(open(RES / f"{tag}_{m}__{d}.json")) for m in S.MODELS for d in S.DATASETS}
    md = ["# Section 4.2 replication (zones from original inputs, mutants assigned)", "",
          "| Dataset | Model | originals | mutants | selected | k | defect orig -> mut (Fisher p) | mutants inside | same zone as parent | zones used | largest zone | defect in / out (p) | zone defect range | chi2 p | V | sig. of 20 | strongest (r, q) |",
          "|" + "---|" * 17]
    tex = []
    for d in S.DATASETS:
        for i, m in enumerate(S.MODELS):
            r = R[(m, d)]
            best = max(r["features"], key=lambda f: abs(f["r"])) if r["features"] else None
            md.append(f"| {S.DNAME[d]} | {S.MNAME[m]} | {r['n_original']} | {r['n_mutant']} | {r['n_selected']} | {r['k']} | "
                      f"{100*r['defect_original']:.1f}% -> {100*r['defect_mutant']:.1f}% ({r['fisher_p_mutation']:.2f}) | "
                      f"{100*r['share_inside']:.1f}% | {100*r['same_zone_as_parent']:.0f}% | {r['zones_used']} | {100*r['largest_zone_share']:.0f}% | "
                      f"{100*r['defect_inside']:.1f}% / {100*r['defect_outside']:.1f}% ({r.get('fisher_p_inside', 1):.2f}) | "
                      f"{100*r.get('zone_defect_min', 0):.0f}-{100*r.get('zone_defect_max', 0):.0f}% | {r.get('chi2_p', 1):.2g} | {r.get('cramers_v', 0):.2f} | "
                      f"{r['n_sig_q05']} | " + (f"{best['feature']} ({best['r']:+.2f}, {best['q']:.3f})" if best else "-") + " |")
            dn = S.DNAME[d] if i == 0 else ""
            tex.append(f"{dn} & {S.MNAME[m]} & {r['n_selected']:,} & {r['k']} & {100*r['defect_original']:.1f}\\% & {100*r['defect_mutant']:.1f}\\% & "
                       f"{100*r['share_inside']:.1f}\\% & {r['zones_used']} & {100*r.get('zone_defect_min', 0):.0f}--{100*r.get('zone_defect_max', 0):.0f}\\% & "
                       f"{fmt_p(r.get('chi2_p', 1))} & {r['n_sig_q05']} & {r.get('test_share_inside', 0)*100:.1f}\\% & {fmt_p(r.get('test_chi2_p', 1))} & ${r.get('r_zone_risk_mut_vs_test', float('nan')):+.2f}$ \\\\")
        tex.append("\\midrule")
    (RES / f"summary_{tag}.md").write_text("\n".join(md) + "\n")
    (RES / f"table_sec42_rows_{tag}.tex").write_text("\n".join(tex[:-1]) + "\n")
    print("\n".join(md))
    figure(R)


PRETTY_LONG = {"entropy": "Entropy", "impact_pos": "Positive impact", "impact_neg": "Negative impact",
               "max_weight": "MaxA", "avg_row_max": "AvgMaxA", "flow_jsd": "JSD", "sparsity": "Sparsity",
               "balance": "Balance", "uniformity": "Uniformity",
               **{f"anchor_q{i}": f"DistClass P{q}" for i, q in enumerate([0, 25, 50, 75, 100])},
               **{f"tokens_q{i}": f"DistTokens P{q}" for i, q in enumerate([0, 25, 50, 75, 100])}}


def label(name):
    fam, rest = name.split("_L", 1)
    if fam == "flow_jsd":
        a, b = rest.split("_L"); return f"JSD between layers {a} and {b}"
    l, h = rest.split("H"); return f"{PRETTY_LONG[fam]}, layer {l} head {h}"


def figure(R, out_pdf=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "axes.edgecolor": "#666666", "xtick.direction": "out", "ytick.direction": "out",
                         "savefig.bbox": "tight", "savefig.dpi": 400})
    MCOL = {"llama3.2-1b": "#257de0", "qwen2.5-1.5b": "#f47230", "gemma2-2b": "#00b894"}
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.6))
    for rr, m in enumerate(S.MODELS):
        for c, d in enumerate(S.DATASETS):
            ax = axes[rr, c]; r = R[(m, d)]
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if rr == 0:
                ax.set_title(S.DNAME[d], loc="left", fontsize=9, pad=12)
            if c == 0:
                ax.set_ylabel(f"{S.MNAME[m]}\nerror rate of the zone (%)")
            if not r["features"]:
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ("left", "bottom"):
                    ax.spines[sp].set_visible(False)
                ax.text(0.5, 0.5, f"{r['zones_used']} zones with $\\geq$ 5 mutants:\nzones collapse,\nno correlation computed",
                        ha="center", va="center", transform=ax.transAxes, fontsize=7, color="#555555")
                continue
            f = max(r["features"], key=lambda f: abs(f["r"]))
            x = np.array(f["zone_mean"]); y = 100 * np.array(r["zone_rate"]); s = np.array(r["zone_size"])
            e = int(np.floor(np.log10(np.abs(x).max()))) if np.abs(x).max() < 1e-2 else 0
            x = x / 10.0 ** e
            ax.scatter(x, y, s=10 + 50 * s / s.max(), color=MCOL[m], alpha=0.8, edgecolor="white", lw=0.5, zorder=3)
            b = np.polyfit(x, y, 1, w=np.sqrt(s)); xx = np.linspace(x.min(), x.max(), 10)
            ax.plot(xx, np.polyval(b, xx), color="#444444", lw=0.9, ls="--", zorder=2)
            ptxt = "p < 0.001" if f["p"] < 0.001 else f"p = {f['p']:.3f}"
            qtxt = "q < 0.001" if f["q"] < 0.001 else f"q = {f['q']:.3f}"
            note = f"r = {f['r']:+.2f}, {ptxt}\n{qtxt}" + (f", test r = {f['r_test']:+.2f}" if "r_test" in f else "")
            ax.text(0.98 if f["r"] < 0 else 0.03, 0.97, note.replace("-", "\u2212"), transform=ax.transAxes, va="top",
                    ha="right" if f["r"] < 0 else "left", fontsize=6.6, color="#333333", zorder=5)
            ax.set_xlabel(label(f["feature"]) + (f" ($\\times 10^{{{e}}}$)" if e else ""), fontsize=7)
            ax.margins(0.06); ax.set_ylim(-5, 128); ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.grid(color="#ececec", lw=0.5); ax.set_axisbelow(True)
            ax.tick_params(length=2.5)
            from matplotlib.ticker import MaxNLocator, ScalarFormatter
            from matplotlib.ticker import FuncFormatter
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
            if c > 0:
                ax.set_yticklabels([])
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    out_pdf = out_pdf or (S.PAPER / "fig_sec42_correlations.pdf")
    fig.savefig(out_pdf); fig.savefig(RES / "fig_sec42_correlations.pdf")
    fig.savefig(RES / "fig_sec42_correlations_check.png", dpi=200)
    return fig


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "report":
    report("rep_clip10")
