"""RQ1, sampled design: random suites (not nested), with an ascending trend in expectation.

Each draw picks n categories uniformly at random (without replacement) and, from each picked category,
samples m tests at random (without replacement; all of them if the category has fewer than m). Every draw
is a fresh suite, so suites for different n are NOT nested.

Why the trend still rises: a uniform choice of n categories is a uniform choice of n-1 categories plus
one more, and each category's sample is drawn independently of the others. So a random n-category
suite has the same distribution as a random (n-1)-category suite plus one extra category's tests.
BCC/NCC/ECC/ZC/OZC are set-union counts with fixed denominators, so they cannot drop when tests are
added; hence E[coverage(n)] >= E[coverage(n-1)]. Single draws can still be lower than the previous
level; we report the mean over R draws with a 95% interval. ZE (evenness) is not a set-union count.

What differs from rq1.py (where coverage dropped): there the total budget is fixed (1,000 tests), so
each added category pushes tests of the others out. Here every category brings its own m tests.

Uses the tests already recorded by rq1_nested.py (every question of every category + 2 mutants each),
so it needs no GPU: run 'python rq1_nested.py collect' for a model first.

    python rq1_sampled.py coverage --model qwen2.5-1.5b   # or: --model all
    python rq1_sampled.py analyze
Options: --per-category m (default 15), --draws R (default 200).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import rq1  # noqa: F401  (sets up the import path)
from rq1 import CRITERIA, HERE, E, load_cfg, zone_entropy
from rq1_nested import COVERAGE, ROLE

RESULTS = HERE / "results" / "sampled"
CHECKPOINTS = [1, 2, 3, 5, 10, 20]                         # plus "all"


class FastCoverage:
    """aa.coverage + zone_entropy for many subsets of one pool, with locate() done once."""

    def __init__(self, aa, X, classes):
        self.aa, self.k = aa, aa.k
        self.names = sorted(set(aa.all_classes) | set(classes), key=str)
        cid = {c: i for i, c in enumerate(self.names)}
        self.C = len(self.names)
        self.zone, _, self.inside = aa.locate(X)
        self.zone = self.zone.astype(np.int64)
        self.cls = np.array([cid[c] for c in classes], dtype=np.int64)
        self.train = np.zeros((self.k, self.C), dtype=bool)          # class c seen in zone z when fitting
        for z, s in enumerate(aa.train_cls):
            for c in s:
                self.train[z, cid[c]] = True
        self.bcc_den = self.train.sum()
        self.ncc_den = (self.C - self.train.sum(1)).sum()

    def __call__(self, idx):
        z, c, ins = self.zone[idx], self.cls[idx], self.inside[idx]
        cell_in = np.unique(z[ins] * self.C + c[ins])
        zi, ci = cell_in // self.C, cell_in % self.C
        seen = self.train[zi, ci]
        _, counts = np.unique(z * 2 + (~ins), return_counts=True)
        p = counts / counts.sum()
        return dict(BCC=seen.sum() / self.bcc_den if self.bcc_den else np.nan,
                    NCC=(~seen).sum() / self.ncc_den if self.ncc_den else np.nan,
                    ECC=len(np.unique(z[~ins] * self.C + c[~ins])) / (self.k * self.C),
                    ZC=len(np.unique(zi)) / self.k,
                    OZC=len(np.unique(z[~ins])) / self.k,
                    ZE=float(-(p * np.log(p)).sum() / np.log(2 * self.k)))


def sampled_curves(fc, classes, m, draws, seed, mname="model", levels=None):
    """R random suites for every number of categories n: n random categories, m random tests from each."""
    classes = np.asarray(classes, dtype=object)
    cats = sorted(set(classes), key=str)
    blocks = [np.flatnonzero(classes == k) for k in cats]
    levels = levels or list(range(1, len(cats) + 1))
    rng = np.random.default_rng(seed)
    rows = []
    for n in levels:
        for r in range(draws):
            pick = rng.choice(len(cats), n, replace=False)
            idx = np.concatenate([rng.choice(blocks[b], min(m, len(blocks[b])), replace=False) for b in pick])
            rows.append(dict(model=mname, n_categories=n, draw=r, n_tests=len(idx), **fc(idx)))
    return pd.DataFrame(rows)


def coverage(cfg, mname, m, draws):
    store, _ = E.open_store(cfg, mname, "truthfulqa", 0)
    recs = store.select(role=ROLE)
    if not recs:
        sys.exit(f"No nested tests recorded for {mname}: run 'python rq1_nested.py collect --model {mname}' first.")
    aa = E.fit(cfg, store, cfg["seed"])                    # same zones as rq1.py and rq1_nested.py
    X = np.stack([store.arrays(r["id"])["tabs"] for r in recs])
    classes = [r["cls"] for r in recs]
    fc = FastCoverage(aa, X, classes)
    rng = np.random.default_rng(1)                         # the fast path must match aa.coverage exactly
    for _ in range(5):
        idx = np.sort(rng.choice(len(recs), 200, replace=False))
        ref = dict(aa.coverage(X[idx], [classes[i] for i in idx]), ZE=zone_entropy(aa, X[idx]))
        got = fc(idx)
        assert all(np.isclose(ref[c], got[c]) for c in CRITERIA), (ref, got)
    df = sampled_curves(fc, classes, m, draws, cfg["seed"], mname)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"coverage_{mname}_m{m}.csv"
    df.to_csv(out, index=False)
    print(f"[sampled] {mname}: k={aa.k} zones, {len(recs)} tests in {len(set(classes))} categories, "
          f"m={m} per category, {draws} draws per level -> {out}")
    _report_trend(df)


def _summary(df):
    g = df.groupby(["model", "n_categories"])
    mean, sd, n = g[CRITERIA].mean(), g[CRITERIA].std(ddof=1), g.size()
    half = 1.96 * sd.div(np.sqrt(n), axis=0)
    return mean, half, g.n_tests.mean()


def _report_trend(df):
    from scipy.stats import spearmanr
    mean, half, _ = _summary(df)
    rows = []
    for m_, mm in mean.groupby(level="model"):
        hh = half.loc[m_]
        mm = mm.droplevel("model")
        d = df[df.model == m_]
        for c in CRITERIA:
            steps = np.diff(mm[c].values)
            # a drop of the mean is "significant" only if the two 95% intervals do not overlap
            sig = [(int(mm.index[i + 1])) for i, s in enumerate(steps)
                   if s < 0 and mm[c].values[i + 1] + hh[c].values[i + 1] < mm[c].values[i] - hh[c].values[i]]
            rho = spearmanr(d.n_categories, d[c]).statistic
            rows.append(dict(model=m_, criterion=c, rho=rho, mean_drops=int((steps < -1e-12).sum()),
                             significant_drops=len(sig), mean_1=mm[c].iloc[0], mean_all=mm[c].iloc[-1]))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return t


def analyze(m):
    files = sorted(RESULTS.glob(f"coverage_*_m{m}.csv"))
    if not files:
        sys.exit(f"No sampled results for m={m} yet: run 'coverage' first.")
    df = pd.concat(pd.read_csv(f) for f in files)
    mean, half, size = _summary(df)
    draws = int(df.groupby(["model", "n_categories"]).size().min())
    table = []
    for (mo, n), row in mean.iterrows():
        last = int(df[df.model == mo].n_categories.max())
        if n not in CHECKPOINTS + [last]:
            continue
        table.append(dict(model=mo, categories=f"all ({n})" if n == last else str(n), tests=f"{size[(mo, n)]:.0f}",
                          **{c: f"{row[c]:.3f} ± {half.loc[(mo, n), c]:.3f}" for c in CRITERIA}))
    trend = _report_trend(df)
    with open(RESULTS / f"rq1_sampled_table_m{m}.md", "w") as f:
        f.write(f"# RQ1 (sampled suites): coverage vs number of categories\n\n"
                f"Each suite: n random categories, {m} random tests from each (fresh draw every time, not nested). "
                f"Mean ± 95% CI over {draws} draws per level.\n\n")
        f.write(pd.DataFrame(table).to_markdown(index=False) + "\n\n")
        f.write("## Trend over all draws\n\n`rho`: Spearman between number of categories and coverage, over all draws. "
                "`mean_drops`: steps where the mean is lower than at the previous level. `significant_drops`: of those, "
                "steps whose 95% intervals do not overlap. Only BCC/NCC/ECC/ZC/OZC are expected to rise; ZE measures "
                "evenness.\n\n")
        f.write(trend.to_markdown(index=False, floatfmt=".3f") + "\n")
    pd.DataFrame(table).to_csv(RESULTS / f"rq1_sampled_table_m{m}.csv", index=False)
    trend.to_csv(RESULTS / f"rq1_sampled_trend_m{m}.csv", index=False)
    _plot(mean, half, RESULTS / f"rq1_sampled_coverage_m{m}.png", m, draws)
    print((RESULTS / f"rq1_sampled_table_m{m}.md").read_text())


def _plot(mean, half, path, m, draws):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, c in zip(axes.flat, CRITERIA):
        for i, mo in enumerate(mean.index.get_level_values("model").unique()):
            mm, hh = mean.loc[mo, c], half.loc[mo, c]
            col = rq1.STYLE["color"][i % 6]
            ax.fill_between(mm.index, mm - hh, mm + hh, color=col, alpha=0.2, lw=0)
            ax.plot(mm.index, mm.values, color=col, lw=2.2, label=mo, marker=rq1.STYLE["marker"][i % 6],
                    markevery=[0, 1, 2, len(mm) - 1], ms=7)
        ax.set_title(c + ("  (evenness, not cumulative)" if c == "ZE" else ""))
        ax.set_xscale("log")
        ticks = [1, 2, 3, 5, 10, 20, int(mean.index.get_level_values("n_categories").max())]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("categories in suite (random, log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("coverage")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Coverage of random suites: {m} tests per category (mean and 95% CI over {draws} draws)",
                 y=0.985, fontsize=15)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=max(1, len(l)), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["coverage", "analyze"])
    ap.add_argument("--model", default="all", help="a model key from config.yaml, or 'all' (every model with nested tests)")
    ap.add_argument("--per-category", type=int, default=15, help="m: tests sampled from each chosen category")
    ap.add_argument("--draws", type=int, default=200, help="R: random suites per number of categories")
    a = ap.parse_args()
    if a.stage == "analyze":
        return analyze(a.per_category)
    cfg = load_cfg()
    models = [a.model] if a.model != "all" else [
        m for m in cfg["models"] if (HERE / cfg["output_dir"] / "records" / m / "truthfulqa" / "rep0" / "index.jsonl").exists()
        and E.open_store(cfg, m, "truthfulqa", 0)[0].select(role=ROLE)]
    for mo in models:
        coverage(cfg, mo, a.per_category, a.draws)
    analyze(a.per_category)


if __name__ == "__main__":
    main()
