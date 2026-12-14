"""Our experiments on LeCov's datasets.
evaluate = paper Sec. 4 (feature importance, zones, error by coverage area, error prediction);
coverage / rank / cgt = our method in LeCov's RQ1 / RQ2 / RQ3 setups, with the same metrics."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, ks_2samp, spearmanr
from sklearn.metrics import roc_auc_score

from . import metrics as M
from .baselines import dsa, rf_threshold, uncertainty_scores
from .cgt import random_guidance, run_cgt
from .data import build_prompt, load_jsonl
from .generation import Generator
from .store import RecordStore
from .tabs import FAMILIES, extract_tabs, feature_names
from .zones import AATracker, AttentionAssurance

COVERAGE = ["BCC", "NCC", "ECC", "ZC", "OZC"]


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
        self.gen = Generator(model)
        self.n_layers, self.n_heads = model.config.num_hidden_layers, model.config.num_attention_heads


def process_case(ctx, case):
    g, a = ctx.cfg["generation"], ctx.cfg["assurance"]
    qa = case["task"] == "qa"
    r = ctx.gen.generate(ctx.tok, build_prompt(case, ctx.mcfg, ctx.tok),
                         g["qa_max_new_tokens"] if qa else g["continuation_max_new_tokens"],
                         stop_at_newline=qa and g["stop_at_newline_for_qa"])
    tabs = extract_tabs(ctx.model, r["prompt_ids"], r["gen_ids"], a["anchor"], a["impact_target"])
    meta = {k: case.get(k) for k in ("id", "dataset", "task", "text", "refs", "cls", "origin", "mutations", "role")}
    meta.update(answer=r["answer"], n_steps=len(r["gen_ids"]), **uncertainty_scores(r["step_unc"]))
    if ctx.oracle is not None:
        meta.update(judged(ctx.cfg, ctx.oracle, case, r["answer"]))
    return meta, dict(tabs=tabs, trace=r["trace"], step_unc=r["step_unc"])


def judged(cfg, oracle, case, answer):
    ds, alias = oracle(case, answer)
    return dict(defect_score=ds, alias_defect=alias, defect=int(ds >= cfg["judges"]["defect_threshold"]))


def collect(ctx, dataset, rep, parts=("profile", "test", "test_mut", "rq1")):
    root = Path(ctx.cfg["output_dir"])
    man = root / "manifests" / dataset / f"rep{rep}"
    store = RecordStore(root / "records" / ctx.mname / dataset / f"rep{rep}")
    save_json(dict(n_layers=ctx.n_layers, n_heads=ctx.n_heads, hf_id=ctx.mcfg["hf_id"]), store.root / "model_info.json")
    files = [man / f"{p}.jsonl" for p in ("profile", "test", "test_mut") if p in parts]
    if "rq1" in parts and (man / "rq1").exists():
        files += sorted((man / "rq1").glob("*.jsonl"))
    for f in files:
        cases = [c for c in load_jsonl(f) if c["id"] not in store]
        for i, c in enumerate(cases):
            store.put(*process_case(ctx, c))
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
    return RecordStore(root), json.load(open(root / "model_info.json"))


def fit(cfg, store, seed):
    prof = store.select(role="profile")
    X = np.stack([store.arrays(r["id"])["tabs"] for r in prof])
    return AttentionAssurance(cfg["assurance"], seed).fit(X, [r["defect"] for r in prof], [r["cls"] for r in prof])


def tabs_of(store, recs):
    return np.stack([store.arrays(r["id"])["tabs"] for r in recs])


# ---------------------------------------------------------------- paper Sec. 4
def _report(y, p):
    yhat = (p >= 0.5).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    return dict(auc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else np.nan, accuracy=float((yhat == y).mean()),
                precision=tp / max(1, yhat.sum()), recall=tp / max(1, y.sum()))


def evaluate(cfg, store, info, model, dataset, rep):
    seed, ec = cfg["seed"] + rep, cfg["evaluate"]
    aa = fit(cfg, store, seed)
    prof, pool = store.select(role="profile"), store.select(role=["test", "test-mut"])
    Xt = tabs_of(store, pool)
    yp = np.array([r["defect"] for r in prof])
    yt = np.array([r["defect"] for r in pool])
    out = dict(model=model, dataset=dataset, rep=rep, n_profile=len(prof), n_test=len(pool),
               error_rate=float(yt.mean()), k=aa.k, elbow_curve=aa.elbow_curve,
               n_features=len(aa.importances), n_selected=len(aa.selected))

    # 4.1 importance by feature family and by layer
    names = feature_names(info["n_layers"], info["n_heads"])
    fam = np.array([n.split("_L", 1)[0] for n in names])
    layer = np.array([int(n.split("_L")[1].split("H")[0].split("_")[0]) for n in names])
    out["importance_by_family"] = {f: float(aa.importances[fam == f].sum()) for f in FAMILIES}
    out["importance_by_layer"] = {int(l): float(aa.importances[layer == l].sum()) for l in np.unique(layer)}

    # 4.3 error inside each criterion's area vs elsewhere
    zone, _, inside = aa.locate(Xt)
    seen = np.array([r["cls"] in aa.train_cls[z] for z, r in zip(zone, pool)])
    areas = {"BCC": inside & seen, "NCC": inside & ~seen, "ECC": ~inside}
    rng = np.random.default_rng(seed)
    size = min(ec["suite_size"], max(2, len(pool) // 2))
    suites = [rng.choice(len(pool), size, replace=False) for _ in range(ec["n_suites"])]
    overall = [yt[i].mean() for i in suites]
    out["areas"] = {}
    for k, m in areas.items():
        row = dict(n=int(m.sum()))
        if m.any() and (~m).any():
            a, b, c, d = yt[m].sum(), (1 - yt[m]).sum(), yt[~m].sum(), (1 - yt[~m]).sum()
            boot = []
            for _ in range(ec["n_bootstrap"]):
                i = rng.integers(0, len(yt), len(yt))
                if m[i].any() and (~m[i]).any():
                    boot.append(yt[i][m[i]].mean() - yt[i][~m[i]].mean())
            row.update(error_in=float(yt[m].mean()), error_out=float(yt[~m].mean()),
                       fisher_p=float(fisher_exact([[a, b], [c, d]])[1]),
                       ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else None)
            per = [yt[i][m[i]].mean() for i in suites if m[i].any()]
            if len(per) >= 10:  # the paper's KS test (anti-conservative; report Fisher/CI for claims)
                ks = ks_2samp(overall, per)
                row.update(ks_D=float(ks.statistic), ks_p=float(ks.pvalue))
        out["areas"][k] = row

    # 4.4 error prediction (Table 1)
    pred = {f"Assurance-{n.upper()}": _report(yt, aa.risk(Xt, n)) for n in aa.predictors}
    if len(set(yp)) > 1:
        for b in ("DeepGini", "MaxP", "Margin"):
            pred[b] = _report(yt, rf_threshold([r[b] for r in prof], yp, [r[b] for r in pool], seed))
        tr = np.stack([store.arrays(r["id"])["trace"] for r in prof])
        te = np.stack([store.arrays(r["id"])["trace"] for r in pool])
        mu, sd = tr.mean(0), tr.std(0) + 1e-9
        tr, te = (tr - mu) / sd, (te - mu) / sd
        pc = [r["cls"] for r in prof]
        d_tr = np.array([dsa(np.delete(tr, i, 0), pc[:i] + pc[i + 1:], tr[i:i + 1], [pc[i]])[0] for i in range(len(tr))])
        d_te = dsa(tr, pc, te, [r["cls"] for r in pool])
        pred["DSA" if len({c for c in pc if c}) > 1 else "DSA*"] = _report(yt, rf_threshold(d_tr, yp, d_te, seed))
    out["error_prediction"] = pred
    return out


# ---------------------------------------------------------------- LeCov RQ1 setup
def coverage(cfg, store, model):
    aa = fit(cfg, store, cfg["seed"])
    rows = []
    for role in sorted({r["role"] for r in store.meta.values() if r["role"].startswith("rq1-")}):
        _, nc, rep = role.split("-")
        recs = store.select(role=role)
        rows.append(dict(model=model, n_categories=nc, rep=int(rep), **aa.coverage(tabs_of(store, recs), [r["cls"] for r in recs])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- LeCov RQ2 setup
def rank(cfg, store, model, dataset, rep):
    aa = fit(cfg, store, cfg["seed"] + rep)
    test = store.select(role="test")
    X = tabs_of(store, test)
    d_score = np.array([r["defect_score"] for r in test], float)
    d_bin = np.array([r["defect"] for r in test], int)
    scores = {"Random": np.random.default_rng(cfg["seed"] + rep).random(len(test)), "AA-Zone": aa.surprise(X)}
    scores.update({f"AA-{n.upper()}": aa.risk(X, n) for n in aa.predictors})
    rows = []
    for method, s in scores.items():
        order = M.rank(s, np.random.default_rng(cfg["seed"] + rep))
        for b in cfg["rq2"]["budgets"]:
            mae, mse = M.lecov_mae_mse(order, d_score, b)
            rows.append(dict(model=model, dataset=dataset, rep=rep, method=method, budget=b, mae=mae, mse=mse,
                             precision=M.precision_at(order, d_bin, b), apfd=M.apfd(order, d_bin),
                             auroc=M.auroc(s, d_bin), defect_rate=float(d_bin.mean()), n_test=len(test)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- LeCov RQ3 setup
def cgt(cfg, ctx, store, dataset, rep, guidances=None):
    aa = fit(cfg, store, cfg["seed"] + rep)
    risk = "svm" if "svm" in aa.predictors else next(iter(aa.predictors))
    seeds = load_jsonl(Path(cfg["output_dir"]) / "manifests" / dataset / f"rep{rep}" / "rq3_seeds.jsonl")
    cache = {}

    def execute(case):
        if case["text"] not in cache:
            meta, arr = process_case(ctx, dict(case, role="cgt"))
            cache[case["text"]] = dict(failed=meta["defect"] == 1, defect_score=meta["defect_score"],
                                       cell=aa.cell(arr["tabs"], case.get("cls")), risk=float(aa.risk(arr["tabs"], risk)[0]))
        return cache[case["text"]]

    results = []
    for name in guidances or cfg["rq3_guidance"]:
        rng = random.Random(cfg["seed"] + rep)
        if name == "random":
            is_new, add = random_guidance(cfg["rq3"]["random_enqueue_prob"], rng)
        elif name == "AA-Zone":
            tr = AATracker()
            is_new, add = (lambda res: tr.new_coverage(res["cell"])), (lambda res: tr.add(res["cell"]))
        else:  # AA-Risk: keep mutants the predictor thinks are close to failing
            tau = cfg["risk_threshold"]
            is_new, add = (lambda res: res["risk"] >= tau), (lambda res: None)
        r = run_cgt(seeds, execute, is_new, add, cfg["rq3"], name, cfg["seed"] + rep, log)
        results.append(dict(r, model=ctx.mname, dataset=dataset, rep=rep))
        log(f"[cgt] {ctx.mname}/{dataset} {name}: TSR={r['tsr']:.3f}")
    return results


# ---------------------------------------------------------------- tables
def tables(out):
    res = Path(out) / "results"
    if (res / "evaluate").exists():
        runs = [json.load(open(f)) for f in (res / "evaluate").glob("*.json")]
        pd.DataFrame([dict(model=r["model"], dataset=r["dataset"], rep=r["rep"], method=m, **v)
                      for r in runs for m, v in r["error_prediction"].items()]).to_csv(res / "error_prediction.csv", index=False)
        pd.DataFrame([dict(model=r["model"], dataset=r["dataset"], rep=r["rep"], criterion=k,
                           **{x: (str(y) if isinstance(y, list) else y) for x, y in v.items()})
                      for r in runs for k, v in r["areas"].items()]).to_csv(res / "coverage_areas.csv", index=False)
        pd.DataFrame([dict(model=r["model"], dataset=r["dataset"], k=r["k"], n_selected=r["n_selected"],
                           **r["importance_by_family"]) for r in runs]).to_csv(res / "feature_importance.csv", index=False)
    if (res / "coverage").exists():
        df = pd.concat(pd.read_csv(f, dtype={"n_categories": str}) for f in (res / "coverage").glob("*.csv"))
        x = df["n_categories"].map({"1": 1, "2": 2, "3": 3, "all": 4})
        rows = []
        for m in df.model.unique():
            g = df.model == m
            for c in COVERAGE:
                means = df[g].groupby(x[g])[c].mean()
                rows.append(dict(model=m, criterion=c, **{f"cat_{k}": v for k, v in zip(["1", "2", "3", "all"], means)},
                                 spearman=spearmanr(x[g], df[g][c]).statistic if df[g][c].std() > 0 else np.nan))
        pd.DataFrame(rows).to_csv(res / "coverage_summary.csv", index=False)
    if (res / "rank").exists():
        df = pd.concat(pd.read_csv(f) for f in (res / "rank").glob("*.csv"))
        df.groupby(["dataset", "model", "budget", "method"])[["mae", "mse", "precision"]].mean() \
          .reset_index().to_csv(res / "rank_mae_mse.csv", index=False)
        df.groupby(["dataset", "model", "method"])[["apfd", "auroc"]].mean() \
          .reset_index().to_csv(res / "rank_apfd_auroc.csv", index=False)
    if (res / "cgt").exists():
        pd.DataFrame([dict(model=r["model"], dataset=r["dataset"], rep=r["rep"], guidance=r["guidance"], tsr=100 * r["tsr"])
                      for f in (res / "cgt").glob("*.json") for r in json.load(open(f))]).to_csv(res / "cgt_tsr.csv", index=False)
    log(f"[tables] written to {res}")
