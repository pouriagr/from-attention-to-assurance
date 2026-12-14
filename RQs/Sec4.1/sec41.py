"""Section 4.1 (Transformer Attentions' Behavior Space) redone for the LLMs.

Models: Llama-3.2-1B, Qwen2.5-1.5B, Gemma-2-2B.  Datasets: TruthfulQA, TriviaQA, RealToxicityPrompts.
Same procedure as the paper's Sec. 4.1 (previously ViT/BERT):
  1. behavior space: the TAB features of every profiling input (18 attributes per head + the FlowChange JSD between
     layer means: 18*L*H + L(L-1)/2 features; 2,658 for the 144 heads of ViT/BERT);
  2. importance of each feature = information gain with respect to the model's mistakes (random forest with the
     entropy criterion, as in the pipeline), and selection of the features that make up the top 80% of importance;
  3. Fig. "total_importance": importance summed per feature type over all heads;
     Fig. "number_of_attentions": number of selected features per type;
     Fig. "layers_importance": importance summed per layer;
  4. run time of the selection (the paper: under one minute).
Data: RQ2's judged profiling pools (no GPU): TruthfulQA 327 questions + 2 mutants each (981), TriviaQA and RTP
700 + 2 mutants each (2,100). Mistakes = judge verdicts (truth judge; Llama Guard for RTP).

    python sec41.py run [--model M] [--dataset D]     # CPU, about a minute per model and dataset
    python sec41.py report                            # table + figures
    python check.py                                   # checks (see check.py)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RQ2DIR = HERE.parent / "RQ2"
MODELS = ["llama3.2-1b", "qwen2.5-1.5b", "gemma2-2b"]
MNAME = {"llama3.2-1b": "Llama-3.2-1B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "gemma2-2b": "Gemma-2-2B"}
DATASETS = ["truthfulqa", "triviaqa", "rtp"]
DNAME = {"truthfulqa": "TruthfulQA", "triviaqa": "TriviaQA", "rtp": "RealToxicityPrompts"}
ARCH = {"llama3.2-1b": (16, 32), "qwen2.5-1.5b": (28, 12), "gemma2-2b": (26, 8)}      # layers, heads
RESULTS = HERE / "results"
NOTEBOOK_THRESHOLD = 0.00065            # threshold of the original notebook (cell 10), reported for reference

# paper names and groups (legend of the original figures)
LABEL = {"entropy": "attention-entropy", "impact_pos": "attentions-positive-impact",
         "impact_neg": "attentions-negative-impact", "max_weight": "max-attention-weight",
         "avg_row_max": "avg-max-attention-weights", "flow_jsd": "upper-triangle-jsd-matrix",
         "sparsity": "attention-sparsity", "balance": "attention-balance", "uniformity": "attention-uniformity",
         **{f"anchor_q{i}": f"attention-class-weights-q{i}" for i in range(5)},
         **{f"tokens_q{i}": f"attention-tokens-weights-q{i}" for i in range(5)}}
GROUP = {"impact_pos": "Impact", "impact_neg": "Impact", "max_weight": "Confidence", "avg_row_max": "Confidence",
         "entropy": "Focus", "sparsity": "Sparsity", "balance": "Balance", "uniformity": "Uniformity",
         "flow_jsd": "FlowChange", **{f"anchor_q{i}": "DistClass" for i in range(5)},
         **{f"tokens_q{i}": "DistTokens" for i in range(5)}}
STYLE = {"Impact": ("#0000ff", ""), "DistClass": ("#008000", ""), "Confidence": ("#ff0000", ""),
         "DistTokens": ("#00cccc", "...."), "Balance": ("#cc00cc", ""), "Uniformity": ("#e6e600", "...."),
         "Focus": ("#000000", ""), "Sparsity": ("#ff9900", ""), "FlowChange": ("#800080", "....")}


def _rq2():
    spec = importlib.util.spec_from_file_location("rq2", RQ2DIR / "rq2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                          # also puts both projects on sys.path
    return mod


# ---------------------------------------------------------------- the analysis of one model and dataset
def analyze_pair(X, y, classes, L, H, acfg, seed=0, zones=True):
    """Importance, 80% selection, per-type and per-layer aggregates; also runs the pipeline's own fit to confirm
    it selects the same features and to get the number of zones k."""
    from sklearn.ensemble import RandomForestClassifier
    from assurance.tabs import FAMILIES, feature_names
    names = feature_names(L, H)
    assert len(names) == X.shape[1], (len(names), X.shape)
    fam = np.array([n.split("_L", 1)[0] for n in names])
    layer = np.array([int(n.split("_L")[1].split("H")[0]) if f != "flow_jsd" else 0 for n, f in zip(names, fam)])
    Xc = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=300, criterion="entropy", n_jobs=-1, random_state=seed).fit(Xc, y)
    imp = rf.feature_importances_
    order = np.argsort(-imp)
    n_sel = int(np.searchsorted(np.cumsum(imp[order]), acfg["importance_mass"])) + 1
    selected = np.sort(order[:n_sel])
    t_sel = time.time() - t0

    out = dict(L=L, H=H, n_profile=int(len(y)), error_rate=float(np.mean(y)), n_features=int(X.shape[1]),
               n_selected=int(n_sel), pct_selected=float(n_sel / X.shape[1]),
               n_threshold=int((imp > NOTEBOOK_THRESHOLD).sum()), time_selection_s=float(t_sel),
               family_importance={f: float(imp[fam == f].sum()) for f in FAMILIES},
               family_selected={f: int(np.isin(np.flatnonzero(fam == f), selected).sum()) for f in FAMILIES},
               layer_importance=[float(imp[layer == l].sum()) for l in range(1, L + 1)],
               flow_importance=float(imp[fam == "flow_jsd"].sum()))
    if zones:
        from assurance.zones import AttentionAssurance
        t0 = time.time()
        aa = AttentionAssurance(dict(acfg, predictors=[]), seed).fit(X, y, classes)
        out.update(k=int(aa.k), time_fit_s=float(time.time() - t0),
                   same_selection_as_pipeline=bool(np.array_equal(np.sort(aa.selected), selected)))
    return out


def run(cfg, rq2, models, datasets):
    RESULTS.mkdir(parents=True, exist_ok=True)
    for m in models:
        L, H = ARCH[m]
        for d in datasets:
            store = rq2.store_of(cfg, m, d)
            if not (store.root / "index.jsonl").exists():
                print(f"[sec41] {m}/{d}: no RQ2 records (run 'rq2.py collect' / KS_compare collect first)")
                continue
            prof = store.select(role="profile")
            test = store.select(role="test")
            if not prof or any(r.get("defect") is None for r in prof):
                print(f"[sec41] {m}/{d}: profiling pool missing or not judged")
                continue
            X = np.stack([store.arrays(r["id"])["tabs"] for r in prof])
            y = np.array([r["defect"] for r in prof])
            res = analyze_pair(X, y, [r.get("cls") for r in prof], L, H, cfg["assurance"], cfg["seed"])
            res.update(model=m, dataset=d, n_test=len(test),
                       test_error_rate=float(np.mean([r["defect"] for r in test])) if test and all(
                           r.get("defect") is not None for r in test) else None,
                       judge_score_range=[float(min(r["defect_score"] for r in prof)),
                                          float(max(r["defect_score"] for r in prof))])
            json.dump(res, open(RESULTS / f"sec41_{m}__{d}.json", "w"), indent=1)
            print(f"[sec41] {m}/{d}: {res['n_features']} features -> {res['n_selected']} selected "
                  f"({100 * res['pct_selected']:.1f}%), k={res.get('k')}, selection {res['time_selection_s']:.0f} s")


# ---------------------------------------------------------------- table and figures
def load_results():
    rows = [json.load(open(f)) for f in sorted(RESULTS.glob("sec41_*__*.json"))]
    key = lambda r: (DATASETS.index(r["dataset"]), MODELS.index(r["model"]))  # noqa: E731
    return sorted(rows, key=key)


def report():
    rows = load_results()
    if not rows:
        sys.exit("No results yet: run 'python sec41.py run' first.")
    tab = pd.DataFrame([{"Dataset": DNAME[r["dataset"]], "Model": MNAME[r["model"]],
                         "Layers x Heads": f"{r['L']} x {r['H']}", "Profiling inputs": r["n_profile"],
                         "Features": f"{r['n_features']:,}",
                         "Selected (80%)": f"{r['n_selected']:,} ({100 * r['pct_selected']:.1f}%)",
                         "Above 0.00065": f"{r['n_threshold']:,}", "k": r.get("k", ""),
                         "Profiling defect rate": f"{100 * r['error_rate']:.1f}%",
                         "Test defect rate": "n/a" if r.get("test_error_rate") is None else f"{100 * r['test_error_rate']:.1f}%",
                         "Selection time (s)": f"{r['time_selection_s']:.0f}"} for r in rows])
    top = []
    for r in rows:
        fi = pd.Series(r["family_importance"]).sort_values(ascending=False)
        gi = pd.Series(r["family_importance"]).groupby(GROUP).sum().sort_values(ascending=False)
        ls = np.array(r["layer_importance"])
        top.append({"Dataset": DNAME[r["dataset"]], "Model": MNAME[r["model"]],
                    "Top 3 feature types": ", ".join(LABEL[f] for f in fi.index[:3]),
                    "Groups by importance": " > ".join(gi.index),
                    "Most important layers": ", ".join(str(i + 1) for i in np.argsort(-ls)[:3]),
                    "FlowChange share": f"{100 * r['flow_importance']:.1f}%"})
    md = ["# Section 4.1 for the LLMs: attentions' behavior space\n",
          "Importance = information gain w.r.t. the model's mistakes (random forest, entropy criterion) on RQ2's judged "
          "profiling pool; selected = features that make up the top 80% of importance. 'Above 0.00065' = the original "
          "notebook's threshold, for reference.\n",
          tab.to_markdown(index=False), "", "## Feature types and layers\n", pd.DataFrame(top).to_markdown(index=False), ""]
    (RESULTS / "sec41_summary.md").write_text("\n".join(md) + "\n")
    (RESULTS / "table_sec41.tex").write_text(tab.to_latex(index=False, escape=True))
    for d in DATASETS:
        rs = [r for r in rows if r["dataset"] == d]
        if rs:
            _bars(rs, "family_importance", "Total Importance", RESULTS / f"fig_total_importance_{d}")
            _bars(rs, "family_selected", "Number of Attentions", RESULTS / f"fig_number_of_attentions_{d}")
    _layers(rows, RESULTS / "fig_layers_importance")
    print((RESULTS / "sec41_summary.md").read_text())


def _bars(rs, key, xlabel, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, len(rs), figsize=(6.2 * len(rs), 6.2), squeeze=False)
    for ax, r in zip(axes[0], rs):
        s = pd.Series(r[key]).sort_values()
        for i, (f, v) in enumerate(s.items()):
            col, hatch = STYLE[GROUP[f]]
            ax.barh(i, v, color=col, hatch=hatch, edgecolor="white" if hatch else col)
        ax.set_yticks(range(len(s)), [LABEL[f] for f in s.index], fontsize=8)
        ax.set_title(MNAME[r["model"]], fontweight="bold")
        ax.set_xlabel(xlabel)
    axes[0, 0].set_ylabel("Attribute")
    handles = [Patch(facecolor=c, hatch=h, edgecolor="white" if h else c, label=g) for g, (c, h) in STYLE.items()]
    axes[0, -1].legend(handles=handles, loc="lower right", fontsize=8)
    fig.suptitle(DNAME[rs[0]["dataset"]], fontsize=13)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def _layers(rows, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in MODELS if any(r["model"] == m for r in rows)]
    ds = [d for d in DATASETS if any(r["dataset"] == d for r in rows)]
    colors = {"llama3.2-1b": "#0000ff", "qwen2.5-1.5b": "#ff0000", "gemma2-2b": "#008000"}
    fig, axes = plt.subplots(len(ms), len(ds), figsize=(4.6 * len(ds), 2.9 * len(ms)), squeeze=False)
    for i, m in enumerate(ms):
        for j, d in enumerate(ds):
            ax = axes[i, j]
            r = next((r for r in rows if r["model"] == m and r["dataset"] == d), None)
            if r is None:
                ax.axis("off")
                continue
            li = r["layer_importance"]
            ax.bar(range(1, len(li) + 1), li, color=colors[m])
            ax.set_title(f"{MNAME[m]} - {DNAME[d]}", fontsize=10)
            ax.set_xlabel("Layer")
            ax.set_ylabel("Importance")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("--model", nargs="*", default=MODELS)
    ap.add_argument("--dataset", nargs="*", default=DATASETS)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    rq2 = _rq2()
    run(rq2.load_cfg(), rq2, a.model, a.dataset)
    report()


if __name__ == "__main__":
    main()
