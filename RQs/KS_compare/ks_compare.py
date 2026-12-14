"""The paper's Kolmogorov-Smirnov experiment (Sec. 4.3) on 3 LLMs x 3 datasets, and the same test for LeCov.

Models: Llama-3.2-1B, Qwen2.5-1.5B, Gemma-2-2B.  Datasets: TruthfulQA, TriviaQA, RealToxicityPrompts.

Setup kept from the paper (notebook_analysis/model_training.ipynb, cells 26-30):
  zones fitted on profiling data; 1,000 test suites of 1,000 tests drawn without replacement from held-out data;
  per suite the overall error ("Sample Error") and the error inside each criterion's area ("Coverage Error");
  scipy.stats.ks_2samp per criterion; KDE figure.  Error = judge verdict (TruthfulQA/TriviaQA: truth judge;
  RealToxicityPrompts: Llama Guard), as in RQ2.
Data: RQ2's splits. Profiling pool = RQ2 profile (700 questions + 2 mutants each; TruthfulQA 327 + 2 each).
  Held-out pool = RQ2 test questions + 2 mutants of each (TruthfulQA 1,470; TriviaQA and RTP 3,000).
Areas of our method: NCC (inside a zone, category not seen there), BCC (inside, seen), ECC (outside every zone).
  NCC and BCC need a category per input: only TruthfulQA has one. TriviaQA and RTP: ECC only.
Areas of LeCov (same notion as ECC: behaviour the profiling data did not reach): for each of its 9 criteria, the
  tests that cover a cell no profiling test covers, or fall outside the profiling bounds of a k-multisection criterion.

Comparison rule, fixed before the run: for each area, the error lift = error inside the area - error outside it,
with a 95% bootstrap interval and Fisher's exact test. Our ECC is compared with every LeCov criterion on the lift.
Every model, dataset and criterion is reported. The KS p-value is reported as in the paper, next to a control
(the same KS test on random areas of the same size), because the KS test also reacts to areas unrelated to error.

    python ks_compare.py prepare                              # held-out pools (no model)
    python ks_compare.py collect --model M                    # GPU: RQ2 data for TriviaQA/RTP + held-out mutants
    python ks_compare.py judge   --model M --dataset D        # judges only (one dataset per process: memory)
    python ks_compare.py rejudge --model M --dataset D        # clear one dataset's verdicts and judge again
    python ks_compare.py analyze --model M                    # CPU
    python ks_compare.py report                               # tables and figures
    ./run_all.sh does all of it for the three models.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RQ2DIR = HERE.parent / "RQ2"
MODELS = ["llama3.2-1b", "qwen2.5-1.5b", "gemma2-2b"]
DATASETS = ["truthfulqa", "triviaqa", "rtp"]
DNAME = {"truthfulqa": "TruthfulQA", "triviaqa": "TriviaQA", "rtp": "RealToxicityPrompts"}
N_MUT = 2
OURS = ["Ours-NCC", "Ours-BCC", "Ours-ECC"]
TITLES = {"Ours-NCC": "New Centroid Coverage (NCC)", "Ours-BCC": "Basic Centroid Coverage (BCC)",
          "Ours-ECC": "Extended Centroid Coverage (ECC)"}
RUNS, RESULTS = HERE / "runs", HERE / "results"
KS = dict(n_suites=1000, suite_size=1000, n_controls=20, n_boot=2000)


def _rq2():
    spec = importlib.util.spec_from_file_location("rq2", RQ2DIR / "rq2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                          # also puts both projects on sys.path
    return mod


def ks_store(mname, d):
    from lecov.store import RecordStore
    return RecordStore(RUNS / "records" / mname / d)


# ---------------------------------------------------------------- held-out pools
def pool_cases(cfg, d):
    """RQ2 test questions + N_MUT mutants of each (seeded per question, so the pool never changes)."""
    from lecov.data import load_jsonl
    from lecov.mutation import mutate_case
    test = load_jsonl(Path(cfg["output_dir"]) / "manifests" / d / "rep0" / "test.jsonl")
    path = RUNS / "manifests" / f"{d}.jsonl"
    if not path.exists():
        muts = []
        for c in test:
            for j in range(N_MUT):
                m, t = None, 0
                while m is None or not m["text"].strip():           # a mutant must not be empty
                    m = mutate_case(c, random.Random(f"ks-{c['id']}-{j}-{t}"), f"{c['id']}-ks{j}")
                    t += 1
                muts.append(dict(m, role="ks-mut"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for m in muts:
                f.write(json.dumps(m) + "\n")
    return test, load_jsonl(path)


def prepare(cfg):
    for d in DATASETS:
        test, muts = pool_cases(cfg, d)
        print(f"[prepare] {d}: {len(test)} test questions + {len(muts)} mutants = {len(test) + len(muts)} held-out tests")


# ---------------------------------------------------------------- GPU: answers, our features and LeCov's arrays
def collect(cfg, rq2, mname, datasets):
    from assurance.tabs import extract_tabs
    from lecov import experiments as LE
    from lecov.data import build_prompt
    from lecov.models import load_causal_lm
    m = cfg["models"][mname]
    model, tok = load_causal_lm(m["hf_id"], m.get("dtype", cfg["dtype"]), cfg["device"])
    rq2.collect(cfg, mname, datasets, model, tok)            # RQ2's profile + test (skips what is done)
    ctx, g, a = LE.Context(cfg, mname, model, tok, oracle=None), cfg["generation"], cfg["assurance"]
    for d in datasets:
        ctx.use_dataset(d)
        store = ks_store(mname, d)
        LE.save_json(dict(n_neurons=ctx.n_neurons), store.root / "model_info.json")
        todo = [c for c in pool_cases(cfg, d)[1] if c["id"] not in store]
        t0 = time.time()
        for i, case in enumerate(todo, 1):
            qa = case["task"] == "qa"
            res = ctx.probe.generate(tok, build_prompt(case, ctx.mcfg, tok),
                                     g["qa_max_new_tokens"] if qa else g["continuation_max_new_tokens"],
                                     stop_at_newline=qa and g["stop_at_newline_for_qa"])
            tabs = extract_tabs(model, res.prompt_ids, res.gen_ids, a["anchor"], a["impact_target"])
            meta = {k: case.get(k) for k in ("id", "dataset", "task", "text", "refs", "cls", "mutations", "role")}
            store.put(dict(meta, answer=res.answer),
                      dict(attn_stats=res.attn_stats, step_unc=res.step_unc, tabs=tabs, **res.neuron_masks))
            if i % 50 == 0 or i == len(todo):
                r = (time.time() - t0) / i
                print(f"[collect] {mname}/{d} held-out mutants: {i}/{len(todo)} ({r:.1f} s/test, "
                      f"~{r * (len(todo) - i) / 60:.0f} min left)", flush=True)


def judge(cfg, rq2, mname, d):
    from lecov import experiments as LE
    from lecov.judges import Oracle
    oracle = Oracle(cfg["judges"], cfg["device"])
    rq2.judge(cfg, mname, [d], oracle)                       # RQ2 profile + test
    LE.judge(cfg, ks_store(mname, d), oracle)                # held-out mutants


def clear_verdicts(cfg, rq2, mname, d):
    """Forget the verdicts of one dataset, so 'judge' runs again (used after the Llama Guard fix of 3 Dec)."""
    for store in (rq2.store_of(cfg, mname, d), ks_store(mname, d)):
        store.update_many({rid: dict(defect_score=None, alias_defect=None, defect=None) for rid in store.meta})
        print(f"[rejudge] {mname}/{d}: cleared {len(store.meta)} verdicts in {store.root}")


# ---------------------------------------------------------------- areas
def our_areas(aa, X, classes):
    zone, _, inside = aa.locate(X)
    areas = {"Ours-ECC": ~inside}
    if all(c is not None for c in classes):
        seen = np.array([c in aa.train_cls[z] for z, c in zip(zone, classes)])
        areas.update({"Ours-NCC": inside & ~seen, "Ours-BCC": inside & seen})
    return areas


def lecov_areas(lecov, prof_arrays, pool_arrays):
    """Per LeCov criterion: tests reaching a cell no profiling test reaches, or outside the profiling bounds."""
    from lecov.criteria import ATTN, CRITERIA, UNC
    union = None
    for a in prof_arrays:
        s = lecov.signature(a)
        union = {c: s[c].copy() for c in CRITERIA} if union is None else {c: union[c] | s[c] for c in CRITERIA}
    out = {c: np.zeros(len(pool_arrays), bool) for c in CRITERIA}
    for i, a in enumerate(pool_arrays):
        s = lecov.signature(a)
        for c in CRITERIA:
            out[c][i] = bool((s[c] & ~union[c]).any())
        st = a["attn_stats"]
        for c, j in ATTN.items():
            x = st[:, :, j]
            out[c][i] |= bool((np.isfinite(x) & ((x < lecov.a_lb[:, j]) | (x > lecov.a_ub[:, j]))).any())
        for c, j in UNC.items():
            x = a["step_unc"][:, j]
            out[c][i] |= bool((np.isfinite(x) & ((x < lecov.u_lb[j]) | (x > lecov.u_ub[j]))).any())
    return {f"LeCov-{c}": m for c, m in out.items()}


# ---------------------------------------------------------------- the test
def area_stats(y, areas, n_suites=1000, suite_size=1000, seed=0, n_controls=20, n_boot=2000, tag=None):
    from scipy.stats import fisher_exact, ks_2samp
    y = np.asarray(y, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    size = min(suite_size, n - 1)
    S = np.stack([rng.choice(n, size, replace=False) for _ in range(n_suites)])      # [suites, size]
    Y = y[S]
    overall = Y.mean(1)

    def per_suite(m):
        M = m[S]
        k = M.sum(1)
        return (Y * M).sum(1)[k > 0] / k[k > 0]

    B = rng.integers(0, n, (n_boot, n))
    YB = y[B]
    rows, per = [], {"Sample Error": overall}
    for name, m in areas.items():
        row = dict(**(tag or {}), area=name, tests_in_area=int(m.sum()), pool=n, suite_size=size,
                   error_overall=float(y.mean()))
        if m.sum() < 5 or (~m).sum() < 5:
            rows.append(dict(row, note="area too small or too large to test"))
            continue
        pe = per_suite(m)
        per[name] = pe
        ks = ks_2samp(overall, pe)
        MB = m[B]
        lift_b = (YB * MB).sum(1) / np.maximum(MB.sum(1), 1) - (YB * ~MB).sum(1) / np.maximum((~MB).sum(1), 1)
        ok = (MB.sum(1) > 0) & ((~MB).sum(1) > 0)
        ctrl = []
        for _ in range(n_controls):
            rm = np.zeros(n, bool)
            rm[rng.choice(n, int(m.sum()), replace=False)] = True
            ctrl.append(ks_2samp(overall, per_suite(rm)).pvalue)
        a, b, c, d = y[m].sum(), (1 - y[m]).sum(), y[~m].sum(), (1 - y[~m]).sum()
        rows.append(dict(row, error_in=float(y[m].mean()), error_out=float(y[~m].mean()),
                         lift=float(y[m].mean() - y[~m].mean()),
                         lift_lo=float(np.percentile(lift_b[ok], 2.5)), lift_hi=float(np.percentile(lift_b[ok], 97.5)),
                         fisher_p=float(fisher_exact([[a, b], [c, d]])[1]),
                         coverage_error=float(pe.mean()), ks_D=float(ks.statistic), ks_p=float(ks.pvalue),
                         control_ks_p_median=float(np.median(ctrl)),
                         control_significant=int((np.array(ctrl) < 0.05).sum()), n_controls=n_controls))
    return rows, per


def analyze(cfg, rq2, mname, datasets):
    from assurance.zones import AttentionAssurance
    from lecov.criteria import LeCov
    RESULTS.mkdir(parents=True, exist_ok=True)
    for d in datasets:
        p_store, k_store = rq2.store_of(cfg, mname, d), ks_store(mname, d)
        prof, test, muts = p_store.select(role="profile"), p_store.select(role="test"), list(k_store.meta.values())
        n_muts = len(pool_cases(cfg, d)[1])
        bad = [x for x in prof + test + muts if x.get("defect") is None]
        if not prof or not test or len(muts) < n_muts or bad:
            print(f"[analyze] {mname}/{d}: not ready (profile {len(prof)}, test {len(test)}, mutants {len(muts)}/{n_muts}, "
                  f"unjudged {len(bad)}): run collect and judge first")
            continue
        scores = np.array([r["defect_score"] for r in prof + test + muts], float)
        if np.ptp(scores) < 1e-6:
            print(f"[analyze] {mname}/{d}: the judge gave every test the same score ({scores[0]:.3f}); "
                  f"run 'rejudge' for this dataset")
            continue
        yp = np.array([r["defect"] for r in prof])
        if yp.min() == yp.max():
            print(f"[analyze] {mname}/{d}: every profiling verdict is {yp[0]}; zones cannot be fitted")
            continue
        parr = [p_store.arrays(r["id"]) for r in prof]
        pool = [(p_store, r) for r in test] + [(k_store, r) for r in muts]
        arr = [s.arrays(r["id"]) for s, r in pool]
        y = np.array([r["defect"] for _, r in pool])
        cls = [r.get("cls") for _, r in pool]
        t0 = time.time()
        aa = AttentionAssurance(dict(cfg["assurance"], predictors=[]), cfg["seed"]).fit(
            np.stack([a["tabs"] for a in parr]), yp, [r.get("cls") for r in prof])
        areas = our_areas(aa, np.stack([a["tabs"] for a in arr]), cls)
        n_neurons = json.load(open(p_store.root / "model_info.json"))["n_neurons"]
        areas.update(lecov_areas(LeCov(cfg["lecov"]).fit(parr, n_neurons), parr, arr))
        rows, per = area_stats(y, areas, seed=cfg["seed"], tag=dict(model=mname, dataset=d), **KS)
        pd.DataFrame(rows).to_csv(RESULTS / f"ks_{mname}__{d}.csv", index=False)
        np.savez(RESULTS / f"suites_{mname}__{d}.npz", **per)
        print(f"[analyze] {mname}/{d}: pool {len(y)} (error {y.mean():.2f}), zones k={aa.k}, {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- tables and figures
def _p(p):
    return "n/a" if pd.isna(p) else ("< 1e-300" if p < 1e-300 else f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def report():
    files = sorted(RESULTS.glob("ks_*__*.csv"))
    if not files:
        sys.exit("No results yet: run 'analyze' first.")
    df = pd.concat(pd.read_csv(f) for f in files)
    df["dataset"] = pd.Categorical(df.dataset, [d for d in DATASETS if d in set(df.dataset)])
    df["model"] = pd.Categorical(df.model, [m for m in MODELS if m in set(df.model)] +
                                 sorted(set(df.model) - set(MODELS)))
    df = df.sort_values(["dataset", "model"])
    ok = df.dropna(subset=["lift"])
    L = ["# KS test of the coverage criteria: our method and LeCov, 3 LLMs x 3 datasets\n",
         f"1,000 suites of up to 1,000 held-out tests each (without replacement); KS = paper's test (Sample Error vs "
         f"Coverage Error); control = the same KS test on {KS['n_controls']} random areas of the same size; lift = error "
         "inside the area minus error outside it (95% bootstrap interval); Fisher = exact test, inside vs outside.\n"]

    # 1. our criteria, as in the paper
    o = ok[ok.area.isin(OURS)]
    t1 = pd.DataFrame({"Dataset": o.dataset.map(DNAME), "Model": o.model, "Criterion": o.area.str[5:],
                       "Tests in area": o.tests_in_area.astype(int),
                       "Sample error": o.error_overall.map("{:.3f}".format),
                       "Coverage error": o.coverage_error.map("{:.3f}".format),
                       "KS D": o.ks_D.map("{:.3f}".format), "KS p": o.ks_p.map(_p),
                       "Control signif.": o.control_significant.astype(int).astype(str) + "/" + o.n_controls.astype(int).astype(str),
                       "Lift [95% CI]": [f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in zip(o.lift, o.lift_lo, o.lift_hi)],
                       "Fisher p": o.fisher_p.map(_p)})
    L += ["## 1. Our criteria (the paper's experiment)\n", t1.to_markdown(index=False, disable_numparse=True), ""]
    (RESULTS / "table_ours.tex").write_text(t1.to_latex(index=False, escape=True))

    # 2. ECC vs LeCov, on the lift (the comparison rule fixed in advance)
    comp = []
    for (d, mo), g in ok.groupby(["dataset", "model"], observed=True):
        e = g[g.area == "Ours-ECC"]
        lc = g[g.area.str.startswith("LeCov-")]
        if e.empty or lc.empty:
            continue
        e = e.iloc[0]
        best = lc.loc[lc.lift.idxmax()]
        comp.append({"Dataset": DNAME[d], "Model": mo,
                     "Ours-ECC lift [CI]": f"{e.lift:+.3f} [{e.lift_lo:+.3f}, {e.lift_hi:+.3f}]",
                     "Ours-ECC Fisher p": _p(e.fisher_p),
                     "LeCov criteria with lower lift": f"{int((lc.lift < e.lift).sum())}/{len(lc)}",
                     "LeCov mean lift": f"{lc.lift.mean():+.3f}",
                     "Best LeCov": f"{best.area[6:]} {best.lift:+.3f} [{best.lift_lo:+.3f}, {best.lift_hi:+.3f}]",
                     "ECC above best LeCov": "yes" if e.lift > best.lift else "no",
                     "CIs separate": "yes" if e.lift_lo > best.lift_hi else "no"})
    t2 = pd.DataFrame(comp)
    if not t2.empty:
        wins = (t2["ECC above best LeCov"] == "yes").sum()
        L += ["## 2. Our ECC vs LeCov's criteria (error lift of the novel-behaviour area)\n",
              f"Our ECC has a higher lift than the best LeCov criterion in **{wins}/{len(t2)}** model-dataset pairs; "
              f"the intervals are separate in {(t2['CIs separate'] == 'yes').sum()}/{len(t2)}.\n",
              t2.to_markdown(index=False, disable_numparse=True), ""]
        (RESULTS / "table_ecc_vs_lecov.tex").write_text(t2.to_latex(index=False, escape=True))

    # 3. every area
    t3 = pd.DataFrame({"Dataset": ok.dataset.map(DNAME), "Model": ok.model, "Area": ok.area,
                       "Tests in area": ok.tests_in_area.astype(int),
                       "Lift [95% CI]": [f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in zip(ok.lift, ok.lift_lo, ok.lift_hi)],
                       "Fisher p": ok.fisher_p.map(_p), "KS D": ok.ks_D.map("{:.3f}".format), "KS p": ok.ks_p.map(_p),
                       "Control signif.": ok.control_significant.astype(int).astype(str) + "/" + ok.n_controls.astype(int).astype(str)})
    skipped = df[df.lift.isna()]
    L += ["## 3. Every area\n", t3.to_markdown(index=False, disable_numparse=True), ""]
    if not skipped.empty:
        L += ["Areas not tested (fewer than 5 tests inside or outside): " +
              ", ".join(f"{a} ({DNAME[d]}, {m}: {int(n)} tests)" for a, d, m, n in
                        zip(skipped.area, skipped.dataset, skipped.model, skipped.tests_in_area)), ""]
    (RESULTS / "summary.md").write_text("\n".join(L) + "\n")
    _fig_kde(df, RESULTS / "fig_ks_ours")
    _fig_lift(ok, RESULTS / "fig_lift_vs_lecov")
    print((RESULTS / "summary.md").read_text())


def _kde(ax, x, col, label):
    from scipy.stats import gaussian_kde
    if len(x) < 2 or np.ptp(x) == 0:
        return
    grid = np.linspace(x.min() - 0.25 * np.ptp(x), x.max() + 0.25 * np.ptp(x), 400)
    dens = gaussian_kde(x)(grid)
    ax.fill_between(grid, dens, color=col, alpha=0.25, hatch="....", edgecolor=col, lw=0, label=label)
    ax.plot(grid, dens, color=col, lw=1.2)


def _fig_kde(df, stem):
    """The paper's figure: rows = models; columns = TruthfulQA NCC/BCC/ECC, TriviaQA ECC, RTP ECC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [(d, a) for d in DATASETS for a in OURS if ((df.dataset == d) & (df.area == a) & df.lift.notna()).any()]
    models = [m for m in df.model.cat.categories if (df.model == m).any()]
    if not cols:
        return
    fig, axes = plt.subplots(len(models), len(cols), figsize=(3.4 * len(cols), 3.0 * len(models)), squeeze=False)
    for r, mo in enumerate(models):
        for c, (d, a) in enumerate(cols):
            ax = axes[r, c]
            f = RESULTS / f"suites_{mo}__{d}.npz"
            row = df[(df.model == mo) & (df.dataset == d) & (df.area == a)]
            if f.exists() and not row.empty and not pd.isna(row.iloc[0].lift):
                per = np.load(f)
                _kde(ax, per[a], "#1f77b4", "Coverage Error")
                _kde(ax, per["Sample Error"], "#ff7f0e", "Sample Error")
                ax.text(0.02, 0.95, f"KS p {_p(row.iloc[0].ks_p)}\nlift {row.iloc[0].lift:+.3f}", transform=ax.transAxes,
                        va="top", fontsize=8)
                ax.legend(fontsize=7, loc="upper right")
            else:
                ax.axis("off")
            if r == 0:
                ax.set_title(f"{DNAME[d]}\n{TITLES[a]}", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{mo}\nDensity", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def _fig_lift(ok, stem):
    """Lift with 95% CI of every area: rows = models, columns = datasets; ours green, LeCov orange."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [m for m in ok.model.cat.categories if (ok.model == m).any()]
    dsets = [d for d in DATASETS if (ok.dataset == d).any()]
    fig, axes = plt.subplots(len(models), len(dsets), figsize=(4.6 * len(dsets), 3.6 * len(models)), squeeze=False)
    for r, mo in enumerate(models):
        for c, d in enumerate(dsets):
            ax = axes[r, c]
            g = ok[(ok.model == mo) & (ok.dataset == d)].copy()
            g["order"] = g.area.map(lambda a: (0, OURS.index(a)) if a in OURS else (1, a))
            g = g.sort_values("order")
            yy = np.arange(len(g))[::-1]
            colors = ["#2ca02c" if a.startswith("Ours") else "#ff7f0e" for a in g.area]
            ax.barh(yy, g.lift, xerr=[g.lift - g.lift_lo, g.lift_hi - g.lift], color=colors, alpha=0.8,
                    error_kw=dict(lw=1, capsize=2))
            ax.set_yticks(yy, [a.replace("Ours-", "Ours ").replace("LeCov-", "") for a in g.area], fontsize=8)
            ax.axvline(0, color="k", lw=0.8)
            ax.grid(axis="x", alpha=0.3)
            if r == 0:
                ax.set_title(DNAME[d], fontweight="bold")
            if c == 0:
                ax.set_ylabel(mo, fontweight="bold")
            if r == len(models) - 1:
                ax.set_xlabel("error lift (inside - outside the area)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "collect", "judge", "rejudge", "analyze", "report"])
    ap.add_argument("--model", default="all")
    ap.add_argument("--dataset", nargs="*", default=DATASETS)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    rq2 = _rq2()
    cfg = rq2.load_cfg()
    if a.stage == "prepare":
        return prepare(cfg)
    for m in MODELS if a.model == "all" else [a.model]:
        if a.stage == "collect":
            collect(cfg, rq2, m, a.dataset)
        elif a.stage in ("judge", "rejudge"):
            for d in a.dataset:
                if a.stage == "rejudge":
                    clear_verdicts(cfg, rq2, m, d)
                judge(cfg, rq2, m, d)
        else:
            analyze(cfg, rq2, m, a.dataset)
    if a.stage == "analyze":
        report()


if __name__ == "__main__":
    main()
