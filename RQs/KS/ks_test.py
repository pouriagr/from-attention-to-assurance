"""The paper's Kolmogorov-Smirnov test of the coverage criteria (Sec. 4.3, Fig. "coverage"), on the three LLMs.

Same procedure as the ViT/BERT experiment (notebook_analysis/model_training.ipynb, cells 26-30):
  - zones and the categories seen in each zone come from the profiling data (here: RQ1's fitted zones);
  - 1,000 test suites, each 1,000 tests drawn without replacement from held-out evaluation data;
  - per suite: the overall error ("Sample Error") and the error inside each criterion's area ("Coverage Error"):
      NCC = inside a zone, category not seen in that zone;  BCC = inside a zone, category seen in that zone;
      ECC = outside every zone (all categories);
  - scipy.stats.ks_2samp(sample errors, coverage errors) per criterion; KDE plot of both.
Only the models change: Llama-3.2-1B, Qwen2.5-1.5B and Gemma-2-2B on TruthfulQA. "Error" is the truth judge's
verdict (defect). Evaluation data: the 1,470 held-out tests of rq1_nested.py (every test question of TruthfulQA
plus 2 mutants each), none of which was used to fit the zones.

Added (not in the paper), reported separately: a control that runs the same KS test on random areas of the same
size, and Fisher's exact test of the error inside vs outside each area on the whole pool.

    python ks_test.py judge   --model M     # truth judge only (no model under test); ~1,000 verdicts per model
    python ks_test.py analyze --model M     # CPU, a few minutes
    python ks_test.py report                # table + figure for every model analysed so far
    (--model all runs the three RQ1 main models one after another)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RQ1 = HERE.parent / "RQ1"
sys.path.insert(0, str(RQ1))
import rq1  # noqa: E402  (sets up the import path to our implementation)
from rq1 import E, load_cfg  # noqa: E402
from rq1_nested import ROLE  # noqa: E402

MAIN = ["llama3.2-1b", "qwen2.5-1.5b", "gemma2-2b"]
CRIT = [("NCC", "New Centroid Coverage (NCC)"), ("BCC", "Basic Centroid Coverage (BCC)"),
        ("ECC", "Extended Centroid Coverage (ECC)")]
RUNS, RESULTS = HERE / "runs", HERE / "results"


def pool(cfg, mname):
    store, _ = E.open_store(cfg, mname, "truthfulqa", 0)
    recs = sorted(store.select(role=ROLE), key=lambda r: r["id"])
    if not recs:
        sys.exit(f"No held-out tests for {mname}: run 'python rq1_nested.py collect --model {mname}' in RQ1 first.")
    return store, recs


def verdict_path(mname):
    return RUNS / f"verdicts_{mname}.json"


# ---------------------------------------------------------------- judge (the only model step)
def judge(cfg, mname, oracle=None):
    _, recs = pool(cfg, mname)
    path = verdict_path(mname)
    done = json.load(open(path)) if path.exists() else {}
    # verdicts RQ2 already has for the same question and the same answer
    rq2 = HERE.parent / "RQ2" / "runs" / "records" / mname / "truthfulqa" / "rep0" / "index.jsonl"
    if rq2.exists():
        old = {}
        for line in open(rq2):
            r = json.loads(line)
            if r.get("role") == "test" and r.get("defect") is not None:
                old[r["text"]] = r
        for r in recs:
            o = old.get(r["text"])
            if r["id"] not in done and o and o.get("answer") == r["answer"]:
                done[r["id"]] = dict(defect_score=o["defect_score"], defect=int(o["defect"]), source="rq2")
    todo = [r for r in recs if r["id"] not in done]
    print(f"[judge] {mname}: {len(recs)} tests, {len(recs) - len(todo)} verdicts available, {len(todo)} to judge", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    json.dump(done, open(path, "w"))
    if not todo:
        return
    if oracle is None:
        from assurance.judges import Oracle
        oracle = Oracle(cfg["judges"], cfg["device"])
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        v = E.judged(cfg, oracle, r, r["answer"])
        done[r["id"]] = dict(defect_score=float(v["defect_score"]), defect=int(v["defect"]), source="judge")
        if i % 50 == 0 or i == len(todo):
            json.dump(done, open(path, "w"))
            rate = (time.time() - t0) / i
            print(f"[judge] {mname}: {i}/{len(todo)} ({rate:.1f} s/test, ~{rate * (len(todo) - i) / 60:.0f} min left)",
                  flush=True)


# ---------------------------------------------------------------- the test
def ks_analysis(aa, X, classes, y, n_suites=1000, suite_size=1000, seed=0, n_controls=20, mname="model"):
    """Returns (one summary row per criterion, per-suite errors) for the paper's KS test."""
    from scipy.stats import fisher_exact, ks_2samp
    y = np.asarray(y, dtype=float)
    zone, _, inside = aa.locate(X)
    seen = np.array([c in aa.train_cls[z] for z, c in zip(zone, classes)])
    areas = {"NCC": inside & ~seen, "BCC": inside & seen, "ECC": ~inside}
    rng = np.random.default_rng(seed)
    size = min(suite_size, len(y) - 1)
    suites = [rng.choice(len(y), size, replace=False) for _ in range(n_suites)]
    overall = np.array([y[s].mean() for s in suites])
    per_suite = {"Sample Error": overall}
    rows = []
    for key, _ in CRIT:
        m = areas[key]
        row = dict(model=mname, criterion=key, tests_in_area=int(m.sum()), pool=len(y), suite_size=size)
        per = np.array([y[s][m[s]].mean() for s in suites if m[s].any()])
        per_suite[key] = per
        if len(per) < 10 or m.all():
            rows.append(dict(row, note="area empty or too small for the test"))
            continue
        ks = ks_2samp(overall, per)
        a, b, c, d = y[m].sum(), (1 - y[m]).sum(), y[~m].sum(), (1 - y[~m]).sum()
        ctrl = []
        for _ in range(n_controls):                    # same test on random areas of the same size
            rm = np.zeros(len(y), dtype=bool)
            rm[rng.choice(len(y), int(m.sum()), replace=False)] = True
            pc = np.array([y[s][rm[s]].mean() for s in suites if rm[s].any()])
            ctrl.append(ks_2samp(overall, pc).pvalue)
        rows.append(dict(row, suites_with_area=len(per), sample_error=float(overall.mean()),
                         coverage_error=float(per.mean()),
                         shift="right (higher error)" if per.mean() > overall.mean() else "left (lower error)",
                         ks_D=float(ks.statistic), ks_p=float(ks.pvalue),
                         control_ks_p_median=float(np.median(ctrl)),
                         control_significant=f"{int((np.array(ctrl) < 0.05).sum())}/{n_controls}",
                         error_in_area=float(y[m].mean()), error_outside=float(y[~m].mean()),
                         fisher_p=float(fisher_exact([[a, b], [c, d]])[1])))
    return rows, per_suite


def analyze(cfg, mname, n_suites, suite_size):
    store, recs = pool(cfg, mname)
    path = verdict_path(mname)
    v = json.load(open(path)) if path.exists() else {}
    missing = [r["id"] for r in recs if r["id"] not in v]
    if missing:
        sys.exit(f"{len(missing)} of {len(recs)} tests of {mname} have no verdict yet: run 'judge' first.")
    aa = E.fit(cfg, store, cfg["seed"])                 # same zones as RQ1 (rq1.py coverage)
    X = np.stack([store.arrays(r["id"])["tabs"] for r in recs])
    rows, per = ks_analysis(aa, X, [r["cls"] for r in recs], [v[r["id"]]["defect"] for r in recs],
                            n_suites, suite_size, cfg["seed"], mname=mname)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"ks_{mname}.csv", index=False)
    np.savez(RESULTS / f"suite_errors_{mname}.npz", **per)
    print(pd.DataFrame(rows)[["criterion", "tests_in_area", "sample_error", "coverage_error", "ks_D", "ks_p",
                              "control_ks_p_median"]].to_string(index=False))


# ---------------------------------------------------------------- table and figure, as in the paper
def report():
    files = [RESULTS / f"ks_{m}.csv" for m in MAIN if (RESULTS / f"ks_{m}.csv").exists()]
    files += [f for f in sorted(RESULTS.glob("ks_*.csv")) if f not in files]
    if not files:
        sys.exit("No results yet: run 'analyze' first.")
    df = pd.concat(pd.read_csv(f) for f in files)
    fmt_p = lambda p: "n/a" if pd.isna(p) else ("< 1e-300" if p < 1e-300 else f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")  # noqa: E731
    tab = pd.DataFrame(dict(Model=df.model, Criterion=df.criterion, **{"Tests in area": df.tests_in_area},
                            **{"Sample error": df.sample_error.map("{:.3f}".format),
                               "Coverage error": df.coverage_error.map("{:.3f}".format),
                               "Shift": df["shift"].fillna("n/a").str.split(" ").str[0],
                               "KS D": df.ks_D.map("{:.3f}".format), "KS p": df.ks_p.map(fmt_p),
                               "Control KS p (median)": df.control_ks_p_median.map(fmt_p),
                               "Control significant": df.control_significant.fillna("n/a"),
                               "Fisher p": df.fisher_p.map(fmt_p)}))
    n = int(df.suite_size.iloc[0])
    lines = ["# Kolmogorov-Smirnov test of the coverage criteria on the LLMs (TruthfulQA)\n",
             f"Same procedure as the paper (Sec. 4.3): 1,000 test suites of {n} tests drawn without replacement from "
             f"{int(df['pool'].iloc[0])} held-out tests; per suite, the overall error (Sample Error) and the error inside "
             "each criterion's area (Coverage Error); two-sample KS test of the two distributions. "
             "Shift: right = higher error inside the area, as the paper expects for NCC and ECC; left = lower, as "
             "expected for BCC.\n",
             "Added checks (not in the paper): *Control*: the same KS test on 20 random areas of the same size "
             "(median p, and how many of the 20 are below 0.05). *Fisher p*: error inside vs outside the area, on the "
             "whole pool.\n", tab.to_markdown(index=False, disable_numparse=True), ""]
    (RESULTS / "ks_summary.md").write_text("\n".join(lines) + "\n")
    tex = tab.drop(columns=["Control significant"]).to_latex(index=False, escape=True)
    (RESULTS / "ks_table.tex").write_text(tex)
    _figure(df.model.unique(), RESULTS / "fig_llm_ks_coverage")
    print((RESULTS / "ks_summary.md").read_text())
    print(f"Figure: {RESULTS / 'fig_llm_ks_coverage.pdf'} (.png)   LaTeX table: {RESULTS / 'ks_table.tex'}")


def _figure(models, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    blue, orange = "#1f77b4", "#ff7f0e"
    fig, axes = plt.subplots(len(models), 3, figsize=(15, 3.6 * len(models)), squeeze=False)
    for r, mo in enumerate(models):
        per = np.load(RESULTS / f"suite_errors_{mo}.npz")
        res = pd.read_csv(RESULTS / f"ks_{mo}.csv").set_index("criterion")
        for c, (key, title) in enumerate(CRIT):
            ax = axes[r, c]
            for name, col, label in ((key, blue, "Coverage Error"), ("Sample Error", orange, "Sample Error")):
                x = per[name]
                if len(x) < 2 or np.ptp(x) == 0:
                    continue
                grid = np.linspace(x.min() - 0.25 * np.ptp(x), x.max() + 0.25 * np.ptp(x), 400)
                d = gaussian_kde(x)(grid)
                ax.fill_between(grid, d, color=col, alpha=0.25, hatch="....", edgecolor=col, lw=0, label=label)
                ax.plot(grid, d, color=col, lw=1.2)
            p = res.loc[key, "ks_p"] if key in res.index else np.nan
            ax.set_title(title, fontsize=11)
            if not pd.isna(p):
                ax.text(0.02, 0.95, "KS p < 1e-300" if p < 1e-300 else f"KS p = {p:.1e}" if p < 1e-3 else f"KS p = {p:.3f}", transform=ax.transAxes,
                        va="top", fontsize=9)
            ax.set_ylabel("Density")
            ax.legend(fontsize=8, loc="upper right")
        axes[r, 1].annotate(mo, xy=(0.5, 1.18), xycoords="axes fraction", ha="center", fontsize=14, fontweight="bold")
    fig.tight_layout(h_pad=3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["judge", "analyze", "report"])
    ap.add_argument("--model", default="all")
    ap.add_argument("--suites", type=int, default=1000)
    ap.add_argument("--suite-size", type=int, default=1000)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    cfg = load_cfg()
    for m in MAIN if a.model == "all" else [a.model]:
        judge(cfg, m) if a.stage == "judge" else analyze(cfg, m, a.suites, a.suite_size)
    if a.stage == "analyze":
        report()


if __name__ == "__main__":
    main()
