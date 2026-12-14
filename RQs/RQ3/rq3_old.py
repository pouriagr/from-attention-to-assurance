"""RQ3 (coverage-guided testing, LeCov Algorithm 1): Random vs LeCov's criteria vs ours.
python rq3.py {run|evaluate|smoke} [--model M] [--datasets D ...] [--guidance G ...]

Every guidance runs the same loop from the same seeds; only the rule "keep this passing mutant as a new
seed?" differs. Each mutant is answered and judged once and shared by all guidances.
Needs RQ2's collect + judge for the same model and dataset (profiling data and settings come from RQ2)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rq2", HERE.parent / "RQ2" / "rq2.py")
rq2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rq2)                              # also puts both projects on sys.path

from assurance.tabs import extract_tabs  # noqa: E402  (ours)
from assurance.zones import AATracker, AttentionAssurance, make_predictor  # noqa: E402
from lecov import experiments as LE  # noqa: E402  (LeCov)
from lecov.cgt import random_guidance, run_cgt  # noqa: E402
from lecov.criteria import CRITERIA, LeCov, LeCovTracker  # noqa: E402
from lecov.data import build_prompt, load_jsonl  # noqa: E402
from lecov.store import RecordStore  # noqa: E402

OURS = "AA-Risk"                                           # our headline guidance, fixed in advance


def load_cfg():
    cfg = rq2.load_cfg()                                   # RQ2's settings, so both RQs match
    cfg.update(yaml.safe_load(open(HERE / "config.yaml")))
    cfg["rq2_runs"], cfg["output_dir"] = cfg["output_dir"], str(HERE / "runs")
    return cfg


def names(cfg):
    g = cfg["guidance"]
    return g["baseline"] + g["lecov"] + g["ours"]


# ---------------------------------------------------------------- fit both methods on RQ2's profiling pool
def fit(cfg, p_store):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    prof = p_store.select(role="profile")
    parr = [p_store.arrays(r["id"]) for r in prof]
    yp = np.array([r["defect"] for r in prof])
    n_neurons = json.load(open(p_store.root / "model_info.json"))["n_neurons"]
    lecov = LeCov(cfg["lecov"]).fit(parr, n_neurons)
    Xp = np.stack([x["tabs"] for x in parr])
    aa = AttentionAssurance(dict(cfg["assurance"], predictors=["cv"]), cfg["seed"]).fit(Xp, yp, [r["cls"] for r in prof])
    if "cv" not in aa.predictors:                          # profiling pool has a single class
        return lecov, aa, (lambda tabs: 0.0), 1.0
    Z, k = aa.transform(Xp), int(min(5, np.bincount(yp).min()))
    risk = aa.predictors["cv"].predict_proba(Z)[:, 1] if k < 2 else cross_val_predict(
        make_predictor(aa.cv_choice, cfg["seed"]), Z, yp, method="predict_proba",
        cv=StratifiedKFold(k, shuffle=True, random_state=cfg["seed"]))[:, 1]
    tau = float(np.quantile(risk[yp == 0], cfg["rq3"]["risk_quantile"]))
    return lecov, aa, (lambda tabs: float(aa.risk(tabs, "cv")[0])), tau


# ---------------------------------------------------------------- one execution per distinct mutant
def make_executor(cfg, ctx, store, p_store, lecov, aa, risk_fn):
    g, a = cfg["generation"], cfg["assurance"]
    light, last = {}, [None, None]

    def execute(case):
        key = hashlib.md5(case["text"].encode()).hexdigest()
        if key in light:
            return light[key]
        if key not in store:
            old = p_store.meta.get(case.get("id"))
            if old and old.get("defect") is not None and old["text"] == case["text"]:   # seed already run in RQ2
                store.put(dict(old, id=key), p_store.arrays(old["id"]))
            else:
                qa = case["task"] == "qa"
                res = ctx.probe.generate(ctx.tok, build_prompt(case, ctx.mcfg, ctx.tok),
                                         g["qa_max_new_tokens"] if qa else g["continuation_max_new_tokens"],
                                         stop_at_newline=qa and g["stop_at_newline_for_qa"])
                tabs = extract_tabs(ctx.model, res.prompt_ids, res.gen_ids, a["anchor"], a["impact_target"])
                meta = dict(id=key, text=case["text"], origin=case.get("origin"), cls=case.get("cls"),
                            answer=res.answer, **LE.judged(cfg, ctx.oracle, case, res.answer))
                store.put(meta, dict(attn_stats=res.attn_stats, step_unc=res.step_unc, tabs=tabs, **res.neuron_masks))
        meta, tabs = store.meta[key], store.arrays(key)["tabs"]
        light[key] = dict(key=key, failed=meta["defect"] == 1, defect_score=meta["defect_score"],
                          cell=aa.cell(tabs, case.get("cls")), risk=risk_fn(tabs))
        return light[key]

    def sig(res):                                          # LeCov coverage signature, loaded on demand
        if last[0] != res["key"]:
            last[:] = [res["key"], lecov.signature(store.arrays(res["key"]))]
        return last[1]

    return execute, sig


def guidance(name, cfg, rng, sig, tau):
    """Returns (is_new, add, pick). Only AA-Risk+Sched also changes which queued test is mutated next."""
    noop = (lambda res: None)
    if name == "Random":
        return (*random_guidance(cfg["rq3"]["random_enqueue_prob"], rng), None)
    if name in CRITERIA:
        tr = LeCovTracker(name)
        return (lambda res: tr.new_coverage(sig(res))), (lambda res: tr.add(sig(res))), None
    if name == "AA-Zone":                                  # paper: a new BCC / NCC / ECC cell
        tr = AATracker()
        return (lambda res: tr.new_coverage(res["cell"])), (lambda res: tr.add(res["cell"])), None
    if name == "AA-Risk":                                  # online error predictor: keep near-failing mutants
        return (lambda res: res["risk"] >= tau), noop, None
    if name == "AA-Risk+Sched":                            # ... and mutate riskier queued tests more often
        return (lambda res: res["risk"] >= tau), noop, \
               (lambda qres, r: r.choices(range(len(qres)), weights=[q["risk"] + 1e-3 for q in qres])[0])
    raise ValueError(name)


def run(cfg, mname, datasets, only=None, model=None, tok=None, oracle=None, results=HERE / "results"):
    cfg2, r3 = dict(cfg, output_dir=cfg["rq2_runs"]), cfg["rq3"]
    ready = [d for d in datasets if (Path(cfg["rq2_runs"]) / "records" / mname / d / "rep0" / "index.jsonl").exists()]
    for d in set(datasets) - set(ready):
        print(f"[skip] {mname}/{d}: run RQ2's collect and judge for it first.")
    if not ready:
        return
    if model is None:
        from lecov.judges import Oracle
        from lecov.models import load_causal_lm
        m = cfg["models"][mname]
        model, tok = load_causal_lm(m["hf_id"], m.get("dtype", cfg["dtype"]), cfg["device"])
        oracle = Oracle(cfg["judges"], cfg["device"])
    ctx = LE.Context(cfg2, mname, model, tok, oracle)
    for d in ready:
        p_store = rq2.store_of(cfg2, mname, d)
        if any(r.get("defect") is None for r in p_store.meta.values()):
            print(f"[skip] {mname}/{d}: RQ2's judge has not finished for it.")
            continue
        ctx.use_dataset(d)                                 # same LeCov neuron thresholds as RQ2
        lecov, aa, risk_fn, tau = fit(cfg, p_store)
        tests = load_jsonl(Path(cfg["rq2_runs"]) / "manifests" / d / "rep0" / "test.jsonl")
        if r3["seeds"] == "passing":
            tests = [c for c in tests if p_store.meta.get(c["id"], {}).get("defect") == 0]
        random.Random(cfg["seed"]).shuffle(tests)
        seeds = tests[: r3["n_seeds"]]
        store = RecordStore(Path(cfg["output_dir"]) / "records" / mname / d)
        execute, sig = make_executor(cfg, ctx, store, p_store, lecov, aa, risk_fn)
        LE.save_json(dict(model=mname, dataset=d, n_seeds=len(seeds), seeds=r3["seeds"], budget=r3["budget"],
                          risk_threshold=tau, predictor=getattr(aa, "cv_choice", None), zones=aa.k),
                     results / "fit" / f"{mname}__{d}.json")
        out = results / "runs" / f"{mname}__{d}.json"
        runs = json.load(open(out)) if out.exists() else []
        done = {(r["guidance"], r["rep"]) for r in runs}
        for rep in range(r3["repeats"]):
            for name in only or names(cfg):
                if (name, rep) in done:
                    continue
                is_new, add, pick = guidance(name, cfg, random.Random(cfg["seed"] + rep), sig, tau)
                r = run_cgt(seeds, execute, is_new, add, r3, name, cfg["seed"] + rep, LE.log, pick)
                runs.append(dict(r, model=mname, dataset=d, rep=rep))
                LE.save_json(runs, out)
                print(f"[rq3] {mname}/{d} rep{rep} {name}: TSR={100 * r['tsr']:.1f}%", flush=True)


# ---------------------------------------------------------------- evaluate
def evaluate(cfg, results):
    from scipy.stats import wilcoxon
    files = sorted((results / "runs").glob("*.json"))
    if not files:
        sys.exit("No runs yet: use 'run' first.")
    g = cfg["guidance"]
    df = pd.DataFrame([dict(model=r["model"], dataset=r["dataset"], guidance=r["guidance"], rep=r["rep"],
                            group="LeCov" if r["guidance"] in CRITERIA else "ours" if r["guidance"].startswith("AA") else "baseline",
                            tsr=100 * r["tsr"], failures=r["n_failures"], failed_seeds=r["failed_origins"],
                            queue_size=r["queue_size"]) for f in files for r in json.load(open(f))])
    df.to_csv(results / "rq3_tsr.csv", index=False)
    lines = ["# RQ3: coverage-guided testing\n",
             f"LeCov_avg = mean of its criteria (LeCov's Avg_Cri); LeCov_best = its best criterion per row, chosen "
             f"after the fact; ours = {OURS} (fixed in advance). AA-Risk+Sched also changes which test is mutated next.\n"]
    tables = {}
    for metric, title in (("tsr", "Test success rate, % (higher is better)"),
                          ("failed_seeds", "Distinct seeds with at least one failing mutant (higher is better)")):
        t = df.groupby(["model", "dataset", "guidance"])[metric].mean().unstack("guidance")
        lec = [c for c in t.columns if c in CRITERIA]
        t = t[[c for c in names(cfg) + [c for c in CRITERIA if c not in g["lecov"]] if c in t.columns]]
        t.insert(len(g["baseline"]) + len(lec), "LeCov_avg", t[lec].mean(axis=1))
        t.insert(len(g["baseline"]) + len(lec) + 1, "LeCov_best", t[lec].max(axis=1))
        tables[metric] = t
        lines += [f"## {title}\n", t.reset_index().to_markdown(index=False, floatfmt=".1f"), ""]
    t = tables["tsr"]
    t.reset_index().to_csv(results / "rq3_head_to_head.csv", index=False)
    lines.append(f"## Wins and paired Wilcoxon over {len(t)} (model, dataset) pairs, TSR\n")
    for ours in [c for c in g["ours"] if c in t]:
        for ref in [c for c in ("Random", "LeCov_avg", "IHNC", "LeCov_best") if c in t]:
            x, y = t[ours].values, t[ref].values
            p = f"{wilcoxon(x, y, alternative='greater').pvalue:.3g}" if len(x) >= 6 and np.any(x != y) else "n/a (< 6 pairs)"
            lines.append(f"- {ours} vs {ref}: better in {int((x > y).sum())}/{len(x)}, mean TSR {x.mean():.1f} vs {y.mean():.1f}, "
                         f"one-sided p = {p}")
    (results / "rq3_summary.md").write_text("\n".join(lines) + "\n")
    _plot(t, results / "rq3_tsr.png")
    print((results / "rq3_summary.md").read_text())


def _plot(t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bars = [(c, lab, col) for c, lab, col in (("Random", "Random", "#bbbbbb"), ("LeCov_avg", "LeCov (average)", "#ffbb78"),
                                              ("LeCov_best", "LeCov (best, after the fact)", "#ff7f0e"),
                                              ("AA-Zone", "ours: AA-Zone", "#98df8a"), ("AA-Risk", "ours: AA-Risk", "#2ca02c"),
                                              ("AA-Risk+Sched", "ours: AA-Risk+Sched", "#1b6e1b")) if c in t]
    t = t.reset_index()
    models = sorted(t.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        gdf = t[t.model == m].sort_values("dataset")
        x, w = np.arange(len(gdf)), 0.8 / len(bars)
        for i, (c, lab, col) in enumerate(bars):
            ax.bar(x + (i - (len(bars) - 1) / 2) * w, gdf[c], w, label=lab, color=col)
        ax.set_xticks(x, gdf.dataset)
        ax.set_title(m, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("test success rate (%)")
    axes[0, -1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)


# ---------------------------------------------------------------- smoke test
def smoke():
    import tiny
    from lecov.judges import Oracle
    from lecov.prepare import prepare_manifests
    with tempfile.TemporaryDirectory() as tmp:
        cfg = tiny.small_config(load_cfg(), Path(tmp) / "rq3")
        cfg["rq2_runs"] = str(Path(tmp) / "rq2")
        cfg["rq1"] = {"dataset": "none"}
        cfg["rq3"] = dict(cfg["rq3"], n_seeds=6, budget=12, repeats=2)
        cfg["lecov"] = dict(cfg["lecov"], k_sections=5, itnc_k=[3], calibration_prompts=5)
        cfg["baselines"] = {"mucs_mutants": 1}
        cfg["assurance"] = dict(cfg["assurance"], elbow_k_grid=[2, 3, 4, 6, 8])
        cfg2 = dict(cfg, output_dir=cfg["rq2_runs"])
        prepare_manifests(cfg2, {"truthfulqa": tiny.datasets()["truthfulqa"]})
        tok = tiny.tokenizer()
        model, oracle, res = tiny.model(len(tok)), Oracle(cfg["judges"], stub=tiny.judge), Path(tmp) / "results"
        rq2.collect(cfg2, "tiny-llama", ["truthfulqa"], model, tok)
        rq2.judge(cfg2, "tiny-llama", ["truthfulqa"], oracle)
        run(cfg, "tiny-llama", ["truthfulqa", "rtp"], ["Random", "IHNC"], model, tok, oracle, res)   # partial run
        run(cfg, "tiny-llama", ["truthfulqa"], None, model, tok, oracle, res)                         # resume
        runs = json.load(open(res / "runs" / "tiny-llama__truthfulqa.json"))
        assert len(runs) == len(names(cfg)) * 2 and all(0 <= r["tsr"] <= 1 for r in runs)
        evaluate(cfg, res)
        assert (res / "rq3_tsr.png").exists()
    print("RQ3 SMOKE TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "evaluate", "smoke"])
    ap.add_argument("--model")
    ap.add_argument("--datasets", nargs="*", default=["truthfulqa"])
    ap.add_argument("--guidance", nargs="*")
    a = ap.parse_args()
    if a.stage == "smoke":
        return smoke()
    cfg = load_cfg()
    if a.stage == "run":
        run(cfg, a.model, a.datasets, a.guidance)
    else:
        evaluate(cfg, HERE / "results")


if __name__ == "__main__":
    main()
