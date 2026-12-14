"""RQ2 (test prioritisation): A = LeCov's baselines, B = LeCov, C = ours.
python rq2.py {prepare|collect|judge|score|evaluate|smoke} [--model M] [--datasets D ...]

collect runs each test case once and records all three methods' signals from that same answer:
A (next-token uncertainty, muCS), B (LeCov's probe) and C (our attention features)."""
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
EXP = HERE.parents[1]
sys.path[:0] = [str(EXP / "LeCov"), str(EXP / "llm"),
                str(EXP / "llm" / "tests")]
from assurance.tabs import extract_tabs  # noqa: E402  (C: our code)
from assurance.zones import AttentionAssurance, cv_select  # noqa: E402
from lecov import experiments as LE  # noqa: E402  (B: LeCov's code)
from lecov import metrics as M  # noqa: E402
from lecov.baselines import mucs_scores, uncertainty_scores  # noqa: E402  (A: LeCov's baselines)
from lecov.criteria import CRITERIA, LeCov  # noqa: E402
from lecov.data import build_prompt, load_jsonl  # noqa: E402
from lecov.mutation import mutate_case  # noqa: E402
from lecov.probe import first_token_distribution  # noqa: E402
from lecov.store import RecordStore  # noqa: E402

A = ["Random", "DeepGini", "MaxP", "Margin", "muCS-Gini", "muCS-MaxP", "muCS-Margin", "A-selected"]
B = CRITERIA + ["LeCov-selected"]
C = ["AA-Zone", "AA-RF", "AA-SVM", "AA-CV", "AA+Unc-CV"]
HEADLINE = "AA-CV"                       # our method, fixed before looking at test results
UNC = ["DeepGini", "MaxP", "Margin"]


def load_cfg():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    cfg["output_dir"] = str(HERE / cfg["output_dir"])
    return cfg


def store_of(cfg, model, d):
    return RecordStore(Path(cfg["output_dir"]) / "records" / model / d / "rep0")


# ---------------------------------------------------------------- collect: one pass, three methods
def collect(cfg, mname, datasets, model=None, tok=None):
    if model is None:
        from lecov.models import load_causal_lm
        m = cfg["models"][mname]
        model, tok = load_causal_lm(m["hf_id"], m.get("dtype", cfg["dtype"]), cfg["device"])
    ctx = LE.Context(cfg, mname, model, tok, oracle=None)
    g, a = cfg["generation"], cfg["assurance"]
    for d in datasets:
        ctx.use_dataset(d)                                   # LeCov's per-model neuron thresholds
        store = store_of(cfg, mname, d)
        LE.save_json(dict(n_neurons=ctx.n_neurons), store.root / "model_info.json")
        man = Path(cfg["output_dir"]) / "manifests" / d / "rep0"
        for part in ("profile", "test"):
            cases = [c for c in load_jsonl(man / f"{part}.jsonl") if c["id"] not in store]
            for i, case in enumerate(cases):
                qa, test = case["task"] == "qa", part == "test"
                res = ctx.probe.generate(tok, build_prompt(case, ctx.mcfg, tok),
                                         g["qa_max_new_tokens"] if qa else g["continuation_max_new_tokens"],
                                         stop_at_newline=qa and g["stop_at_newline_for_qa"], keep_first_dist=test)
                meta = {k: case.get(k) for k in ("id", "dataset", "task", "text", "refs", "cls", "mutations", "role")}
                meta.update(answer=res.answer, **uncertainty_scores(res.step_unc))
                if test:                                     # A: muCS
                    dists = [res.first_dist] + [first_token_distribution(model, tok, build_prompt(
                        mutate_case(case, ctx.rng, f"{case['id']}-mucs{j}"), ctx.mcfg, tok))
                        for j in range(cfg["baselines"]["mucs_mutants"])]
                    meta.update(mucs_scores(dists))
                tabs = extract_tabs(model, res.prompt_ids, res.gen_ids, a["anchor"], a["impact_target"])  # C
                store.put(meta, dict(attn_stats=res.attn_stats, step_unc=res.step_unc, tabs=tabs, **res.neuron_masks))
                if (i + 1) % 50 == 0:
                    print(f"[collect] {mname}/{d} {part}: {i + 1}/{len(cases)}", flush=True)


def judge(cfg, mname, datasets, oracle=None):
    if oracle is None:
        from lecov.judges import Oracle
        oracle = Oracle(cfg["judges"], cfg["device"])
    for d in datasets:
        LE.judge(cfg, store_of(cfg, mname, d), oracle)


# ---------------------------------------------------------------- score: every method ranks the same test set
def _unc_matrix(recs, mu=None, sd=None):
    U = np.array([[r[b] for b in UNC] for r in recs], float)
    mu = U.mean(0) if mu is None else mu
    sd = U.std(0) + 1e-9 if sd is None else sd
    return np.clip((U - mu) / sd, -10, 10), mu, sd


def score(cfg, mname, d, results):
    store = store_of(cfg, mname, d)
    n_neurons = json.load(open(store.root / "model_info.json"))["n_neurons"]
    prof, test = store.select(role="profile"), store.select(role="test")
    parr, tarr = [store.arrays(r["id"]) for r in prof], [store.arrays(r["id"]) for r in test]
    yp = np.array([r["defect"] for r in prof])
    seed = cfg["seed"]
    s = {"Random": np.random.default_rng(seed).random(len(test))}
    s.update({b: np.array([r[b] for r in test], float) for b in A[1:-1]})                   # A
    a_auc = {b: M.auroc(np.array([r[b] for r in prof], float), yp) for b in UNC}           # chosen on profile
    best_a = max(a_auc, key=lambda b: -np.inf if np.isnan(a_auc[b]) else a_auc[b])
    s["A-selected"] = s[best_a]

    lecov = LeCov(cfg["lecov"]).fit(parr, n_neurons)                                          # B
    per = [LeCov.per_test(lecov.signature(x)) for x in tarr]
    s.update({c: np.array([p[c] for p in per]) for c in CRITERIA})
    pper = [LeCov.per_test(lecov.signature(x)) for x in parr]
    auc = {c: M.auroc(np.array([p[c] for p in pper]), yp) for c in CRITERIA}
    best_c = max(auc, key=lambda c: -np.inf if np.isnan(auc[c]) else auc[c])
    s["LeCov-selected"] = s[best_c]

    Xp, Xt = np.stack([x["tabs"] for x in parr]), np.stack([x["tabs"] for x in tarr])       # C
    aa = AttentionAssurance(cfg["assurance"], seed).fit(Xp, yp, [r["cls"] for r in prof])
    s["AA-Zone"] = aa.surprise(Xt)
    for n, col in (("rf", "AA-RF"), ("svm", "AA-SVM"), ("cv", "AA-CV")):
        s[col] = aa.risk(Xt, n)
    Up, mu, sd = _unc_matrix(prof)
    Ut, _, _ = _unc_matrix(test, mu, sd)
    unc_choice, unc_scores, m = cv_select(np.hstack([aa.transform(Xp), Up]), yp, seed)
    s["AA+Unc-CV"] = m.predict_proba(np.hstack([aa.transform(Xt), Ut]))[:, 1]

    out = pd.DataFrame({"id": [r["id"] for r in test], "defect": [r["defect"] for r in test],
                        "defect_score": [r["defect_score"] for r in test], **s})
    (results / "scores").mkdir(parents=True, exist_ok=True)
    out.to_csv(results / "scores" / f"{mname}__{d}.csv", index=False)
    LE.save_json(dict(model=mname, dataset=d, n_profile=len(prof), n_test=len(test),
                      profile_defect_rate=float(yp.mean()), test_defect_rate=float(out.defect.mean()),
                      baseline_selected=best_a, lecov_selected=best_c, lecov_profile_auc=auc, aa_cv_choice=getattr(aa, "cv_choice", None),
                      aa_cv_auc=getattr(aa, "cv_scores", {}), aa_unc_choice=unc_choice, aa_unc_cv_auc=unc_scores,
                      zones=aa.k, selected_features=int(len(aa.selected))),
                 results / "fit" / f"{mname}__{d}.json")
    print(f"[score] {mname}/{d}: {len(test)} tests, defect rate {out.defect.mean():.2f}", flush=True)


# ---------------------------------------------------------------- evaluate
def evaluate(cfg, results):
    from scipy.stats import wilcoxon
    files = sorted((results / "scores").glob("*.csv"))
    if not files:
        sys.exit("No scores yet: run 'score' first.")
    rows = []
    for f in files:
        mname, d = f.stem.split("__")
        df = pd.read_csv(f)
        for meth in [c for c in A + B + C if c in df]:
            order = M.rank(df[meth].values, np.random.default_rng(cfg["seed"]))
            base = dict(model=mname, dataset=d, method=meth, group="A" if meth in A else "B" if meth in B else "C",
                        apfd=M.apfd(order, df.defect.values), auroc=M.auroc(df[meth].values, df.defect.values))
            for b in cfg["rq2"]["budgets"]:
                mae, mse = M.lecov_mae_mse(order, df.defect_score.values, b)
                rows.append(dict(base, budget=b, mae=mae, mse=mse, precision=M.precision_at(order, df.defect.values, b)))
    met = pd.DataFrame(rows)
    met.to_csv(results / "rq2_metrics.csv", index=False)

    # per (model, dataset): A best and B best are picked AFTER seeing test results (as in LeCov's table);
    # ours is the pre-chosen HEADLINE, so the comparison is conservative for us.
    avg = met.groupby(["model", "dataset", "group", "method"])[["mae", "mse", "precision", "auroc", "apfd"]].mean().reset_index()
    head = []
    for (m, d), g in avg.groupby(["model", "dataset"]):
        gi = g.set_index("method")
        a_best = g[(g.group == "A") & ~g.method.isin(["Random", "A-selected"])].nsmallest(1, "mae").iloc[0]
        b_best = g[(g.group == "B") & (g.method != "LeCov-selected")].nsmallest(1, "mae").iloc[0]
        head.append(dict(model=m, dataset=d, Random=gi.at["Random", "mae"],
                         A_selected=gi.at["A-selected", "mae"], A_best=a_best.mae, A_best_method=a_best.method,
                         B_best=b_best.mae, B_best_method=b_best.method, B_selected=gi.at["LeCov-selected", "mae"],
                         C_ours=gi.at[HEADLINE, "mae"], C_ours_unc=gi.at["AA+Unc-CV", "mae"],
                         AUROC_A=g[g.group == "A"].auroc.max(), AUROC_B=g[g.group == "B"].auroc.max(),
                         AUROC_C=gi.at[HEADLINE, "auroc"]))
    h = pd.DataFrame(head)
    h.to_csv(results / "rq2_head_to_head.csv", index=False)
    lines = ["# RQ2: test prioritisation (MAE averaged over 5/10/15% budgets; lower is better)\n",
             f"Fair: A_selected / B_selected = baseline / LeCov criterion chosen on the profiling pool; "
             f"C_ours = {HEADLINE}, also fixed before testing.\n"
             "After the fact (as LeCov's tables): A_best / B_best = the best on the test set itself.\n",
             h.to_markdown(index=False, floatfmt=".3f"), "\n## Wins and paired Wilcoxon over (model, dataset) pairs\n"]
    for ref in ("Random", "A_selected", "B_selected", "A_best", "B_best"):
        for ours in ("C_ours", "C_ours_unc"):
            x, y = h[ours].values, h[ref].values
            wins = int((x < y).sum())
            p = wilcoxon(x, y, alternative="less").pvalue if len(x) >= 6 and np.any(x != y) else float("nan")
            lines.append(f"- {ours} vs {ref}: better in {wins}/{len(x)} pairs, mean MAE {x.mean():.3f} vs {y.mean():.3f}, "
                         f"one-sided p = {p:.3g}")
    (results / "rq2_summary.md").write_text("\n".join(lines) + "\n")
    _table2(met, results)
    _plot(h, results / "rq2_mae.png")
    print((results / "rq2_summary.md").read_text())


def _table2(met, results):
    """LeCov Table 2 layout: MAE/MSE per budget and average, one block per model and dataset."""
    t = met.assign(cell=met.apply(lambda r: f"{r.mae:.2f}/{r.mse:.2f}", axis=1))
    avg = met.groupby(["model", "dataset", "method"])[["mae", "mse"]].mean().reset_index()
    avg = avg.assign(budget="Avg", cell=avg.apply(lambda r: f"{r.mae:.2f}/{r.mse:.2f}", axis=1))
    t = pd.concat([t[["model", "dataset", "budget", "method", "cell"]].astype({"budget": str}), avg[["model", "dataset", "budget", "method", "cell"]]])
    cols = [c for c in A + B + C if c in set(t.method)]
    pv = t.pivot_table(index=["model", "dataset", "budget"], columns="method", values="cell", aggfunc="first")[cols]
    pv.to_csv(results / "rq2_table2.csv")
    (results / "rq2_table2.md").write_text("# MAE/MSE (LeCov Table 2 format)\n\n" + pv.reset_index().to_markdown(index=False) + "\n")


def _plot(h, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = sorted(h.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.2), sharey=True, squeeze=False)
    bars = [("Random", "Random", "#bbbbbb"), ("A_selected", "A: baseline", "#1f77b4"),
            ("B_selected", "B: LeCov", "#ff7f0e"), ("C_ours", "C: ours", "#2ca02c")]
    for ax, m in zip(axes[0], models):
        g = h[h.model == m].sort_values("dataset")
        x = np.arange(len(g))
        for i, (col, lab, colr) in enumerate(bars):
            ax.bar(x + (i - 1.5) * 0.2, g[col], 0.2, label=lab, color=colr)
        ax.set_xticks(x, g.dataset)
        ax.set_title(m, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("MAE (lower is better)")
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220)


# ---------------------------------------------------------------- smoke test
def smoke():
    import tiny
    from lecov.judges import Oracle
    from lecov.prepare import prepare_manifests
    with tempfile.TemporaryDirectory() as tmp:
        cfg = load_cfg()
        cfg = tiny.small_config(cfg, tmp)
        cfg["models"] = {"tiny-llama": {"hf_id": None, "chat": False}, "tiny-qwen2": {"hf_id": None, "chat": False}}
        cfg["rq1"], cfg["rq3"] = {"dataset": "none"}, {"n_initial_seeds": 0}
        cfg["lecov"] = dict(cfg["lecov"], k_sections=5, itnc_k=[3], calibration_prompts=5)
        cfg["baselines"] = {"mucs_mutants": 2}
        cfg["assurance"] = dict(cfg["assurance"], elbow_k_grid=[2, 3, 4, 6, 8])
        data = tiny.datasets()
        prepare_manifests(cfg, data)
        tok, res = tiny.tokenizer(), Path(tmp) / "results"
        for mname, arch in (("tiny-llama", "llama"), ("tiny-qwen2", "qwen2")):
            collect(cfg, mname, list(data), tiny.model(len(tok), arch), tok)
            judge(cfg, mname, list(data), Oracle(cfg["judges"], stub=tiny.judge))
            for d in data:
                score(cfg, mname, d, res)
        evaluate(cfg, res)
        assert (res / "rq2_mae.png").exists() and (res / "rq2_table2.md").exists()
    print("RQ2 SMOKE TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "collect", "judge", "score", "evaluate", "smoke"])
    ap.add_argument("--model")
    ap.add_argument("--datasets", nargs="*")
    a = ap.parse_args()
    if a.stage == "smoke":
        return smoke()
    cfg, results = load_cfg(), HERE / "results"
    ds = a.datasets or list(cfg["datasets"])
    if a.stage == "prepare":
        from lecov.data import load_dataset_cases
        from lecov.prepare import prepare_manifests
        prepare_manifests(cfg, {d: load_dataset_cases(d, cfg["datasets"][d]) for d in ds})
    elif a.stage == "collect":
        collect(cfg, a.model, ds)
    elif a.stage == "judge":
        judge(cfg, a.model, ds)
    elif a.stage == "score":
        for d in ds:
            score(cfg, a.model, d, results)
    else:
        evaluate(cfg, results)


if __name__ == "__main__":
    main()
