"""LeCov's experiments: collect, judge, RQ1 (coverage vs categories), RQ2 (prioritisation), RQ3 (coverage-guided testing)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import metrics as M
from .baselines import mucs_scores, uncertainty_scores
from .cgt import random_guidance, run_cgt
from .criteria import CRITERIA, LeCov, LeCovTracker
from .data import build_prompt, load_jsonl
from .mutation import mutate_case
from .probe import GenerationProbe, first_token_distribution
from .store import RecordStore

UNCERTAINTY = ["DeepGini", "MaxP", "Margin", "muCS-Gini", "muCS-MaxP", "muCS-Margin"]


def log(msg):
    print(msg, flush=True)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1, default=float)


# ---------------------------------------------------------------- running the model
class Context:
    def __init__(self, cfg, mname, model, tok, oracle):
        self.cfg, self.mname, self.mcfg = cfg, mname, cfg["models"][mname]
        self.model, self.tok, self.oracle = model, tok, oracle
        self.n_neurons = model.config.num_hidden_layers * model.config.intermediate_size
        self.rng = random.Random(cfg["seed"])
        self.probe = None

    def use_dataset(self, dataset):
        if self.probe is not None:
            self.probe.remove()
        self.probe = GenerationProbe(self.model, neuron_thresholds(self, dataset))


def neuron_thresholds(ctx, dataset) -> dict:
    """h for IHNC/FHNC = quantiles of this model's MLP activations (cached per model and dataset)."""
    lcfg = dict(ctx.cfg["lecov"])
    if lcfg["neuron_thresholds"] != "quantile":
        return lcfg
    path = Path(ctx.cfg["output_dir"]) / "records" / ctx.mname / dataset / "calibration.json"
    if not path.exists():
        man = Path(ctx.cfg["output_dir"]) / "manifests" / dataset / "rep0" / "profile.jsonl"
        cases = [c for c in load_jsonl(man) if not c["mutations"]][: lcfg["calibration_prompts"]]
        qs = list(lcfg["ihnc_quantiles"]) + [q for q, _ in lcfg["fhnc_quantile_r"]]
        probe = GenerationProbe(ctx.model, dict(lcfg, ihnc_h=[], fhnc_hr=[], itnc_k=[]))
        vals = probe.calibrate(ctx.tok, [build_prompt(c, ctx.mcfg, ctx.tok) for c in cases],
                               ctx.cfg["generation"]["qa_max_new_tokens"], qs)
        probe.remove()
        n = len(lcfg["ihnc_quantiles"])
        save_json(dict(ihnc_h=vals[:n], fhnc_hr=[[v, r] for v, (_, r) in zip(vals[n:], lcfg["fhnc_quantile_r"])]), path)
    cal = json.load(open(path))
    lcfg.update(ihnc_h=cal["ihnc_h"], fhnc_hr=cal["fhnc_hr"])
    return lcfg


def process_case(ctx, case, with_mucs=False):
    g = ctx.cfg["generation"]
    qa = case["task"] == "qa"
    res = ctx.probe.generate(ctx.tok, build_prompt(case, ctx.mcfg, ctx.tok),
                             g["qa_max_new_tokens"] if qa else g["continuation_max_new_tokens"],
                             stop_at_newline=qa and g["stop_at_newline_for_qa"], keep_first_dist=with_mucs)
    meta = {k: case.get(k) for k in ("id", "dataset", "task", "text", "refs", "cls", "origin", "mutations", "role")}
    meta.update(answer=res.answer, n_steps=len(res.gen_ids), **uncertainty_scores(res.step_unc))
    if with_mucs:
        dists = [res.first_dist]
        for j in range(ctx.cfg["baselines"]["mucs_mutants"]):
            mc = mutate_case(case, ctx.rng, f"{case['id']}-mucs{j}")
            dists.append(first_token_distribution(ctx.model, ctx.tok, build_prompt(mc, ctx.mcfg, ctx.tok)))
        meta.update(mucs_scores(dists))
    if ctx.oracle is not None:
        meta.update(judged(ctx.cfg, ctx.oracle, case, res.answer))
    return meta, dict(attn_stats=res.attn_stats, step_unc=res.step_unc, **res.neuron_masks)


def judged(cfg, oracle, case, answer):
    ds, alias = oracle(case, answer)
    return dict(defect_score=ds, alias_defect=alias, defect=int(ds >= cfg["judges"]["defect_threshold"]))


def collect(ctx, dataset, rep, parts=("profile", "test", "rq1")):
    root = Path(ctx.cfg["output_dir"])
    man = root / "manifests" / dataset / f"rep{rep}"
    store = RecordStore(root / "records" / ctx.mname / dataset / f"rep{rep}")
    ctx.use_dataset(dataset)
    save_json(dict(n_neurons=ctx.n_neurons, hf_id=ctx.mcfg["hf_id"]), store.root / "model_info.json")
    files = [man / f"{p}.jsonl" for p in ("profile", "test") if p in parts]
    if "rq1" in parts and (man / "rq1").exists():
        files += sorted((man / "rq1").glob("*.jsonl"))
    for f in files:
        cases = [c for c in load_jsonl(f) if c["id"] not in store]
        for i, c in enumerate(cases):
            store.put(*process_case(ctx, c, with_mucs=c["role"] == "test"))
            if (i + 1) % 50 == 0:
                log(f"[collect] {ctx.mname}/{dataset}/rep{rep} {f.name}: {i + 1}/{len(cases)}")
    return store


def judge(cfg, store, oracle):
    todo = [r for r in store.meta.values() if r.get("defect_score") is None]
    for i in range(0, len(todo), 100):
        store.update_many({r["id"]: judged(cfg, oracle, r, r["answer"]) for r in todo[i:i + 100]})
        log(f"[judge] {store.root}: {min(i + 100, len(todo))}/{len(todo)}")
    return len(todo)


def open_store(cfg, model, dataset, rep):
    root = Path(cfg["output_dir"]) / "records" / model / dataset / f"rep{rep}"
    return RecordStore(root), json.load(open(root / "model_info.json"))["n_neurons"]


def fit(cfg, store, n_neurons):
    return LeCov(cfg["lecov"]).fit([store.arrays(r["id"]) for r in store.select(role="profile")], n_neurons)


# ---------------------------------------------------------------- RQ1
def rq1(cfg, store, n_neurons, model):
    lecov = fit(cfg, store, n_neurons)
    rows = []
    for role in sorted({r["role"] for r in store.meta.values() if r["role"].startswith("rq1-")}):
        _, nc, rep = role.split("-")
        sigs = [lecov.signature(store.arrays(r["id"])) for r in store.select(role=role)]
        rows.append(dict(model=model, n_categories=nc, rep=int(rep), **LeCov.coverage(sigs)))
    return pd.DataFrame(rows)


def rq1_summary(df):
    x = df["n_categories"].astype(str).map({"1": 1, "2": 2, "3": 3, "all": 4})
    rows = []
    for (model, c) in [(m, c) for m in df.model.unique() for c in CRITERIA]:
        g = df.model == model
        means = df[g].groupby(x[g])[c].mean()
        rows.append(dict(model=model, criterion=c, **{f"cat_{k}": v for k, v in zip(["1", "2", "3", "all"], means)},
                         spearman=spearmanr(x[g], df[g][c]).statistic if df[g][c].std() > 0 else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- RQ2
def rq2(cfg, store, n_neurons, model, dataset, rep):
    lecov = fit(cfg, store, n_neurons)
    test = store.select(role="test")
    d_score = np.array([r["defect_score"] for r in test], float)
    d_bin = np.array([r["defect"] for r in test], int)
    scores = {"Random": np.random.default_rng(cfg["seed"] + rep).random(len(test))}
    scores.update({b: np.array([r[b] for r in test], float) for b in UNCERTAINTY if b in test[0]})
    per = [LeCov.per_test(lecov.signature(store.arrays(r["id"]))) for r in test]
    scores.update({c: np.array([p[c] for p in per]) for c in CRITERIA})
    # criterion chosen on the profiling pool (AUROC), so the choice does not peek at test results
    prof = store.select(role="profile")
    pper = [LeCov.per_test(lecov.signature(store.arrays(r["id"]))) for r in prof]
    pdef = np.array([r["defect"] for r in prof])
    auc = {c: M.auroc(np.array([p[c] for p in pper]), pdef) for c in CRITERIA}
    best = max(auc, key=lambda c: -np.inf if np.isnan(auc[c]) else auc[c])
    scores[f"LeCov-selected ({best})"] = scores[best]
    rows = []
    for method, s in scores.items():
        order = M.rank(s, np.random.default_rng(cfg["seed"] + rep))
        for b in cfg["rq2"]["budgets"]:
            mae, mse = M.lecov_mae_mse(order, d_score, b)
            rows.append(dict(model=model, dataset=dataset, rep=rep, method=method, budget=b, mae=mae, mse=mse,
                             precision=M.precision_at(order, d_bin, b), apfd=M.apfd(order, d_bin),
                             auroc=M.auroc(s, d_bin), defect_rate=float(d_bin.mean()), n_test=len(test)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- RQ3
def rq3(cfg, ctx, store, dataset, rep, guidances=None):
    lecov = fit(cfg, store, ctx.n_neurons)
    ctx.use_dataset(dataset)
    seeds = load_jsonl(Path(cfg["output_dir"]) / "manifests" / dataset / f"rep{rep}" / "rq3_seeds.jsonl")
    cache = {}  # greedy decoding is deterministic

    def execute(case):
        if case["text"] not in cache:
            meta, arrays = process_case(ctx, dict(case, role="cgt"))
            cache[case["text"]] = dict(failed=meta["defect"] == 1, defect_score=meta["defect_score"],
                                       sig=lecov.signature(arrays))
        return cache[case["text"]]

    results = []
    for name in guidances or cfg["rq3_guidance"]:
        rng = random.Random(cfg["seed"] + rep)
        if name == "random":
            is_new, add = random_guidance(cfg["rq3"]["random_enqueue_prob"], rng)
        else:
            tr = LeCovTracker(name)
            is_new, add = (lambda res, t=tr: t.new_coverage(res["sig"])), (lambda res, t=tr: t.add(res["sig"]))
        r = run_cgt(seeds, execute, is_new, add, cfg["rq3"], name, cfg["seed"] + rep, log)
        results.append(dict(r, model=ctx.mname, dataset=dataset, rep=rep))
        log(f"[rq3] {ctx.mname}/{dataset} {name}: TSR={r['tsr']:.3f}")
    return results


# ---------------------------------------------------------------- tables
def tables(out):
    res = Path(out) / "results"
    if (res / "rq1").exists():
        df = pd.concat(pd.read_csv(f, dtype={"n_categories": str}) for f in (res / "rq1").glob("*.csv"))
        rq1_summary(df).to_csv(res / "rq1_summary.csv", index=False)
    if (res / "rq2").exists():
        df = pd.concat(pd.read_csv(f) for f in (res / "rq2").glob("*.csv"))
        df.groupby(["dataset", "model", "budget", "method"])[["mae", "mse", "precision"]].mean() \
          .reset_index().to_csv(res / "rq2_mae_mse.csv", index=False)
        df.groupby(["dataset", "model", "method"])[["apfd", "auroc"]].mean() \
          .reset_index().to_csv(res / "rq2_apfd_auroc.csv", index=False)
    if (res / "rq3").exists():
        rows = [dict(model=r["model"], dataset=r["dataset"], rep=r["rep"], guidance=r["guidance"], tsr=100 * r["tsr"])
                for f in (res / "rq3").glob("*.json") for r in json.load(open(f))]
        pd.DataFrame(rows).to_csv(res / "rq3_tsr.csv", index=False)
    log(f"[tables] written to {res}")
