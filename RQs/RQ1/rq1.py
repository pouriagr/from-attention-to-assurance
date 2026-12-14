"""RQ1 on our method.  python rq1.py {prepare|collect|judge|coverage|analyze|smoke} [--model M]"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
LLM = HERE.parents[1] / "llm"
sys.path[:0] = [str(LLM), str(LLM / "tests")]
from assurance import experiments as E  # noqa: E402

CRITERIA = ["BCC", "NCC", "ECC", "ZC", "OZC", "ZE"]
ORDER = {"1": 1, "2": 2, "3": 3, "all": 4}


def load_cfg(path=HERE / "config.yaml"):
    cfg = yaml.safe_load(open(path))
    cfg["output_dir"] = str(HERE / cfg["output_dir"])
    return cfg


def prepare(cfg):
    from assurance.data import load_dataset_cases
    from assurance.prepare import prepare_manifests
    prepare_manifests(cfg, {"truthfulqa": load_dataset_cases("truthfulqa", cfg["datasets"]["truthfulqa"])})


def collect(cfg, mname, model=None, tok=None):
    if model is None:
        from assurance.models import load_causal_lm
        m = cfg["models"][mname]
        model, tok = load_causal_lm(m["hf_id"], m.get("dtype", cfg["dtype"]), cfg["device"])
    E.collect(E.Context(cfg, mname, model, tok, oracle=None), "truthfulqa", 0, parts=("profile", "rq1"))


def judge(cfg, mname, oracle=None):
    """Judges the profiling pool only; the RQ1 suites need no labels."""
    if oracle is None:
        from assurance.judges import Oracle
        oracle = Oracle(cfg["judges"], cfg["device"])
    store, _ = E.open_store(cfg, mname, "truthfulqa", 0)
    todo = [r for r in store.select(role="profile") if r.get("defect_score") is None]
    for i in range(0, len(todo), 100):
        store.update_many({r["id"]: E.judged(cfg, oracle, r, r["answer"]) for r in todo[i:i + 100]})
        print(f"[judge] {mname}: {min(i + 100, len(todo))}/{len(todo)}", flush=True)


def zone_entropy(aa, X):
    """Label-free: how evenly the suite spreads over the zones (in- and out-of-zone kept apart); 0..1."""
    zone, _, inside = aa.locate(X)
    _, counts = np.unique(zone * 2 + (~inside), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / np.log(2 * aa.k))


def coverage(cfg, mname, results):
    store, _ = E.open_store(cfg, mname, "truthfulqa", 0)
    aa = E.fit(cfg, store, cfg["seed"])
    rows = []
    for role in sorted({r["role"] for r in store.meta.values() if r["role"].startswith("rq1-") and r["role"].count("-") == 2}):
        _, nc, rep = role.split("-")
        recs = store.select(role=role)
        X = E.tabs_of(store, recs)
        rows.append(dict(model=mname, n_categories=nc, rep=int(rep), n_tests=len(recs),
                         n_classes=len({r["cls"] for r in recs}),
                         **aa.coverage(X, [r["cls"] for r in recs]), ZE=zone_entropy(aa, X)))
    (results / "coverage").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results / "coverage" / f"{mname}.csv", index=False)
    prof = store.select(role="profile")
    E.save_json(dict(model=mname, n_profile=len(prof), profile_error_rate=float(np.mean([r["defect"] for r in prof])),
                     k=aa.k, n_features=len(aa.importances), n_selected=len(aa.selected)),
                results / "fit" / f"{mname}.json")


def analyze(results):
    from scipy.stats import spearmanr
    if not list((results / "coverage").glob("*.csv")):
        sys.exit("No coverage results yet: run 'judge' and 'coverage' for at least one model first.")
    df = pd.concat(pd.read_csv(f, dtype={"n_categories": str}) for f in sorted((results / "coverage").glob("*.csv")))
    df["x"] = df.n_categories.map(ORDER)
    table, trend = [], []
    for (m, nc), g in df.groupby(["model", "x"]):
        table.append(dict(model=m, categories=[k for k, v in ORDER.items() if v == nc][0], suites=len(g),
                          **{c: f"{g[c].mean():.3f} ± {g[c].std(ddof=1) if len(g) > 1 else 0:.3f}" for c in CRITERIA}))
    for m, g in df.groupby("model"):
        for c in CRITERIA:
            y = g[c].astype(float)
            ok = y.notna()
            means = g[ok].groupby("x")[c].mean()
            rho, p = spearmanr(g.x[ok], y[ok]) if ok.sum() > 2 and y[ok].std() > 0 else (np.nan, np.nan)
            trend.append(dict(model=m, criterion=c, rho=rho, p_value=p,
                              monotone=bool(len(means) == 4 and np.all(np.diff(means.values) >= 0)),
                              coverage_1_cat=means.get(1, np.nan), coverage_all=means.get(4, np.nan)))
    pd.DataFrame(table).to_csv(results / "rq1_table.csv", index=False)
    pd.DataFrame(trend).to_csv(results / "rq1_trend.csv", index=False)
    _plot(df, results / "rq1_coverage.png")
    fits = [json.load(open(f)) for f in sorted((results / "fit").glob("*.json"))]
    with open(results / "rq1_table.md", "w") as f:
        f.write("# RQ1: coverage vs number of categories (mean ± sd over suites)\n\n")
        f.write(pd.DataFrame(table).to_markdown(index=False) + "\n\n## Trend (Spearman over all suites)\n\n")
        f.write(pd.DataFrame(trend).to_markdown(index=False, floatfmt=".3f") + "\n\n## Zones\n\n")
        f.write(pd.DataFrame(fits).to_markdown(index=False, floatfmt=".3f") + "\n")
    print((results / "rq1_table.md").read_text())


STYLE = {"marker": ["o", "s", "^", "D", "v", "P"], "color": ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]}


def _plot(df, path):
    """Overview (1, 2, 3, all; log scale for BCC/NCC/ECC) and a zoom on 1-3 categories."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold"})
    n_all = int(df.loc[df.x == 4, "n_classes"].max()) if "n_classes" in df else None
    for zoom, out in ((False, path), (True, path.with_name(path.stem + "_zoom.png"))):
        d = df[df.x <= 3] if zoom else df
        xs = sorted(d.x.unique())
        labels = {1: "1", 2: "2", 3: "3", 4: f"all ({n_all})" if n_all else "all"}
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for ax, c in zip(axes.flat, CRITERIA):
            for i, (m, g) in enumerate(d.groupby("model")):
                s = g.groupby("x")[c].agg(["mean", "std"])
                ax.errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker=STYLE["marker"][i % 6], ms=8, lw=2.2,
                            capsize=4, color=STYLE["color"][i % 6], label=m)
            if not zoom and c in ("BCC", "NCC", "ECC"):
                from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(c)
            ax.set_xticks(xs, [labels[x] for x in xs])
            ax.margins(x=0.08, y=0.12)
            ax.grid(alpha=0.3, which="both")
        for ax in axes[1]:
            ax.set_xlabel("categories in seed set")
        for ax in axes[:, 0]:
            ax.set_ylabel("coverage" + (" (log scale)" if not zoom else ""))
        axes[1, 0].set_ylabel("coverage")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.suptitle("Zoom: 1 to 3 categories" if zoom else "Coverage vs number of categories", y=0.985, fontsize=15)
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=len(l), frameon=False, fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(out, dpi=220)
        plt.close(fig)


def smoke():
    """Whole RQ1 flow on a tiny random model, offline, in a temporary folder."""
    import tiny
    from assurance.judges import Oracle
    from assurance.prepare import prepare_manifests
    with tempfile.TemporaryDirectory() as tmp:
        cfg = load_cfg()
        cfg.update(output_dir=tmp, device="cpu", models={"tiny": {"hf_id": None, "chat": False}})
        cfg["datasets"] = {"truthfulqa": {"task": "qa", "n_test": None}}
        cfg["split"] = dict(cfg["split"], profile_fraction=0.5, max_profile_originals=60, mutants_per_profile_seed=1)
        cfg["generation"] = dict(cfg["generation"], qa_max_new_tokens=6)
        cfg["rq1"] = dict(cfg["rq1"], n_seeds=10, n_tests=30, repeats=2)
        cfg["assurance"] = dict(cfg["assurance"], elbow_k_grid=[2, 3, 4, 6, 8])
        prepare_manifests(cfg, {"truthfulqa": tiny.datasets()["truthfulqa"]})
        tok = tiny.tokenizer()
        collect(cfg, "tiny", tiny.model(len(tok)), tok)
        judge(cfg, "tiny", Oracle(cfg["judges"], stub=tiny.judge))
        res = Path(tmp) / "results"
        coverage(cfg, "tiny", res)
        analyze(res)
        assert (res / "rq1_coverage.png").exists() and (res / "rq1_coverage_zoom.png").exists()
    print("RQ1 SMOKE TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "collect", "judge", "coverage", "analyze", "smoke"])
    ap.add_argument("--model")
    a = ap.parse_args()
    if a.stage == "smoke":
        return smoke()
    cfg = load_cfg()
    results = HERE / "results"
    {"prepare": lambda: prepare(cfg), "collect": lambda: collect(cfg, a.model), "judge": lambda: judge(cfg, a.model),
     "coverage": lambda: coverage(cfg, a.model, results), "analyze": lambda: analyze(results)}[a.stage]()


if __name__ == "__main__":
    main()
