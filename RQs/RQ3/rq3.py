"""RQ3 (coverage-guided testing, LeCov Algorithm 1): Random vs LeCov's criteria vs ours.
python rq3.py {run|evaluate|smoke|memcheck} [--model M] [--datasets D ...] [--guidance G ...] [--batch B]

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
import time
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
from lecov.cgt import random_guidance  # noqa: E402
sys.path.insert(0, str(HERE))
from cgt_batched import CGTRun  # noqa: E402  (LeCov Algorithm 1, in rounds)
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


# ---------------------------------------------------------------- one model in memory at a time
def _free_memory():
    import gc
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Models:
    """Holds either the model under test or the judge, never both (they do not fit together in 24 GB).
    With a model passed in (smoke test) both stay loaded and nothing is swapped."""

    def __init__(self, cfg, cfg2, mname, model=None, tok=None, oracle=None):
        self.cfg, self.cfg2, self.mname, self.fixed = cfg, cfg2, mname, model is not None
        self._model, self._tok, self.oracle = model, tok, oracle
        self.ctx, self.dataset = None, None

    def test_model(self, dataset):
        if self.ctx is None:
            self.free_judge()
            model, tok = self._model, self._tok
            if not self.fixed:
                from lecov.models import load_causal_lm
                m = self.cfg["models"][self.mname]
                LE.log(f"[models] loading {self.mname}")
                model, tok = load_causal_lm(m["hf_id"], m.get("dtype", self.cfg["dtype"]), self.cfg["device"])
            self.ctx, self.dataset = LE.Context(self.cfg2, self.mname, model, tok, None), None
        if self.dataset != dataset:
            self.ctx.use_dataset(dataset)                  # same LeCov neuron thresholds as RQ2 (cached)
            self.dataset = dataset
        return self.ctx

    def judge(self):
        if self.oracle is None:
            self.free_model()
            from lecov.judges import Oracle
            LE.log("[models] loading the judge")
            self.oracle = Oracle(self.cfg["judges"], self.cfg["device"])
        return self.oracle

    def free_model(self):
        if self.fixed or self.ctx is None:
            return
        if self.ctx.probe is not None:
            self.ctx.probe.remove()
        self.ctx = None
        _free_memory()

    def free_judge(self):
        if self.fixed or self.oracle is None:
            return
        self.oracle = None
        _free_memory()


def generate(cfg, ctx, case):
    g, a = cfg["generation"], cfg["assurance"]
    qa = case["task"] == "qa"
    res = ctx.probe.generate(ctx.tok, build_prompt(case, ctx.mcfg, ctx.tok),
                             g["qa_max_new_tokens"] if qa else g["continuation_max_new_tokens"],
                             stop_at_newline=qa and g["stop_at_newline_for_qa"])
    return res, extract_tabs(ctx.model, res.prompt_ids, res.gen_ids, a["anchor"], a["impact_target"])


def make_executor(cfg, store, p_store, lecov, aa, risk_fn, models, dataset):
    """execute_all(cases): answers (model loaded) then judges (judge loaded) every case not yet in the store.
    result(case): the light record a guidance looks at. Each distinct mutant text is run once, for all guidances."""
    light, last = {}, [None, None]
    key = lambda case: hashlib.md5(case["text"].encode()).hexdigest()  # noqa: E731

    def execute_all(cases):
        uniq = {}
        for c in cases:
            uniq.setdefault(key(c), c)
        for k, c in uniq.items():                          # seeds already answered and judged in RQ2
            old = p_store.meta.get(c.get("id"))
            if k not in store and old and old.get("defect") is not None and old["text"] == c["text"]:
                store.put(dict(old, id=k), p_store.arrays(old["id"]))
        todo = [(k, c) for k, c in uniq.items() if k not in store]
        if todo:
            ctx, t0 = models.test_model(dataset), time.time()
            for i, (k, c) in enumerate(todo, 1):
                res, tabs = generate(cfg, ctx, c)
                store.put(dict(id=k, text=c["text"], origin=c.get("origin"), cls=c.get("cls"), answer=res.answer,
                               defect_score=None, alias_defect=None, defect=None),
                          dict(attn_stats=res.attn_stats, step_unc=res.step_unc, tabs=tabs, **res.neuron_masks))
                if i % 50 == 0 or i == len(todo):
                    LE.log(f"[answer] {i}/{len(todo)} ({(time.time() - t0) / i:.1f} s/mutant)")
        todo = [(k, c) for k, c in uniq.items() if store.meta[k].get("defect") is None]
        if todo:
            oracle, t0 = models.judge(), time.time()
            for s in range(0, len(todo), 100):
                part = todo[s:s + 100]
                store.update_many({k: LE.judged(cfg, oracle, c, store.meta[k]["answer"]) for k, c in part})
                LE.log(f"[judge] {s + len(part)}/{len(todo)} ({(time.time() - t0) / (s + len(part)):.1f} s/mutant)")

    def result(case):
        k = key(case)
        if k not in light:
            meta, tabs = store.meta[k], store.arrays(k)["tabs"]
            light[k] = dict(key=k, failed=meta["defect"] == 1, defect_score=meta["defect_score"],
                            cell=aa.cell(tabs, case.get("cls")), risk=risk_fn(tabs))
        return light[k]

    def sig(res):                                          # LeCov coverage signature, loaded on demand
        if last[0] != res["key"]:
            last[:] = [res["key"], lecov.signature(store.arrays(res["key"]))]
        return last[1]

    return execute_all, result, sig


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
    batch = int(r3.get("batch", 1))
    ready = [d for d in datasets if (Path(cfg["rq2_runs"]) / "records" / mname / d / "rep0" / "index.jsonl").exists()]
    for d in set(datasets) - set(ready):
        print(f"[skip] {mname}/{d}: run RQ2's collect and judge for it first.")
    models = Models(cfg, cfg2, mname, model, tok, oracle)
    for d in ready:
        p_store = rq2.store_of(cfg2, mname, d)
        if any(r.get("defect") is None for r in p_store.meta.values()):
            print(f"[skip] {mname}/{d}: RQ2's judge has not finished for it.")
            continue
        out = results / "runs" / f"{mname}__{d}.json"
        runs = json.load(open(out)) if out.exists() else []
        done = {(r["guidance"], r["rep"]) for r in runs if r.get("batch", 1) == batch}
        todo = [(rep, name) for rep in range(r3["repeats"]) for name in only or names(cfg) if (name, rep) not in done]
        if not todo:
            print(f"[rq3] {mname}/{d}: all runs done (batch={batch}).")
            continue

        lecov, aa, risk_fn, tau = fit(cfg, p_store)        # needs no model
        tests = load_jsonl(Path(cfg["rq2_runs"]) / "manifests" / d / "rep0" / "test.jsonl")
        if r3["seeds"] == "passing":
            tests = [c for c in tests if p_store.meta.get(c["id"], {}).get("defect") == 0]
        random.Random(cfg["seed"]).shuffle(tests)
        seeds = tests[: r3["n_seeds"]]
        store = RecordStore(Path(cfg["output_dir"]) / "records" / mname / d)
        execute_all, result, sig = make_executor(cfg, store, p_store, lecov, aa, risk_fn, models, d)
        LE.save_json(dict(model=mname, dataset=d, n_seeds=len(seeds), seeds=r3["seeds"], budget=r3["budget"],
                          batch=batch, risk_threshold=tau, predictor=getattr(aa, "cv_choice", None), zones=aa.k),
                     results / "fit" / f"{mname}__{d}.json")

        # All unfinished runs advance together, one round at a time.
        active = []
        for rep, name in todo:
            is_new, add, pick = guidance(name, cfg, random.Random(cfg["seed"] + rep), sig, tau)
            active.append((rep, CGTRun(name, seeds, is_new, add, r3["budget"], cfg["seed"] + rep, pick, LE.log)))
        execute_all(seeds)
        for _, st in active:
            st.start([result(s) for s in seeds])
        n_rounds, t0 = -(-r3["budget"] // batch), time.time()
        for rnd in range(1, n_rounds + 1):
            proposed = [(st, st.propose(batch)) for _, st in active]
            execute_all([c for _, cs in proposed for c in cs])
            for st, cs in proposed:
                st.observe([result(c) for c in cs])
            LE.log(f"[rq3] {mname}/{d}: round {rnd}/{n_rounds} done ({len(active)} runs, "
                   f"{(time.time() - t0) / 60:.1f} min so far)")
        for rep, st in active:
            runs.append(dict(st.result(), model=mname, dataset=d, rep=rep, batch=batch))
            print(f"[rq3] {mname}/{d} rep{rep} {st.name}: TSR={100 * st.result()['tsr']:.1f}%", flush=True)
        LE.save_json(runs, out)
    models.free_model()
    models.free_judge()


def memcheck(cfg, mname, dataset="truthfulqa"):
    """Times one answer with the model alone, then with the judge also loaded (as the old loop did)."""
    import subprocess
    import torch
    cfg2 = dict(cfg, output_dir=cfg["rq2_runs"])
    cases = load_jsonl(Path(cfg["rq2_runs"]) / "manifests" / dataset / "rep0" / "test.jsonl")[:3]
    swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()  # noqa: E731
    if hasattr(torch.mps, "recommended_max_memory"):
        print(f"GPU memory macOS allows: {torch.mps.recommended_max_memory() / 2**30:.1f} GB")
    models = Models(cfg, cfg2, mname)
    ctx = models.test_model(dataset)

    def timed():
        ts = []
        for c in cases:
            t = time.time()
            generate(cfg, ctx, c)
            ts.append(time.time() - t)
        return np.mean(ts)

    alone = timed()
    print(f"model alone:           {alone:6.1f} s/answer   swap: {swap()}")
    from lecov.judges import Oracle
    oracle = Oracle(cfg["judges"], cfg["device"])
    oracle(cases[0], "test")                               # loads the judge next to the model
    both = timed()
    t = time.time()
    oracle(cases[0], "test")
    print(f"model + judge loaded:  {both:6.1f} s/answer   judge {time.time() - t:.1f} s   swap: {swap()}")
    print("If the second line is much slower, the two models do not fit together: use the batched run (default).")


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
                            queue_size=r["queue_size"]) for f in files for r in json.load(open(f))
                       if r.get("batch", 1) == int(cfg["rq3"].get("batch", 1))])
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
        cfg["rq3"] = dict(cfg["rq3"], n_seeds=6, budget=12, repeats=2, batch=5)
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
    ap.add_argument("stage", choices=["run", "evaluate", "smoke", "memcheck"])
    ap.add_argument("--model")
    ap.add_argument("--datasets", nargs="*", default=["truthfulqa"])
    ap.add_argument("--guidance", nargs="*")
    ap.add_argument("--batch", type=int, help="mutants per round (overrides config.yaml; 1 = LeCov's loop exactly)")
    a = ap.parse_args()
    if a.stage == "smoke":
        return smoke()
    cfg = load_cfg()
    if a.batch:
        cfg["rq3"]["batch"] = a.batch
    if a.stage == "memcheck":
        return memcheck(cfg, a.model)
    if a.stage == "run":
        run(cfg, a.model, a.datasets, a.guidance)
    else:
        evaluate(cfg, HERE / "results")


if __name__ == "__main__":
    main()
