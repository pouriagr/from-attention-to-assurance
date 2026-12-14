"""LeCov's RQ1 with our LeCov re-implementation, on the three RQ1 models (TruthfulQA).

Goal: check that LeCov's criteria show the trend LeCov reports (coverage rises with the number of label
categories), using LeCov's own design, and compare that design with accumulative and sampled suites.

LeCov's design (arXiv v1 Sec. 5.2.1 and JSS 2026 Sec. 5.1): for 1, 2, 3 and all categories, 100 seeds are
mutated by seed-queue mutation into 1,000 test cases, and the coverage of each test set is reported. We
reuse RQ1's 12 suites (rq1/cat{1,2,3,all}_rep{0,1,2}.jsonl), the same inputs our method was scored on.

Criteria are computed with two parameter sets from ONE model pass:
  journal  JSS 2026 Table 3: k = 10,000 sections with fixed bounds (KMAC/KVAC [0,1], KKAC [1,20],
           KSAC [-10,10], KMEC [0,1], KMLC [0,15]), IHNC h = 0.95, ITNC k = 50, FHNC h = 0.95 r = 10,
           FTNC k = 50 r = 10; attention statistics per head (the paper's A = set of attention heads).
  rq2      the settings used in our RQ2/RQ3 (LeCov's arXiv v1 gives no values): k = 10, bounds from the
           profiling pool, h from activation quantiles, ITNC k = 10, FHNC r = 3; attention per layer.
Assumptions where the paper is silent: kurtosis is plain (not excess) kurtosis, as KKAC's range [1, 20]
implies; KMLC uses -log p(chosen token), as its range [0, 15] implies.

Designs scored:
  paper       the 12 RQ1 suites: fixed budget of 1,000 tests per suite, generated separately per setting.
  nested      accumulative: rq1_nested.py's category blocks added one by one (3 orders).
  sampled     n random categories, m random tests from each, fresh draw each time (rq1_sampled.py).

    python lecov_rq1.py smoke                      # tiny model on CPU, a few minutes; must print SMOKE TEST PASSED
    python lecov_rq1.py collect --model M          # GPU; about 13,500 tests per model; resumable
    python lecov_rq1.py coverage --model M         # CPU
    python lecov_rq1.py analyze                    # tables + figure for all models scored so far
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path[:0] = [str(EXP / "LeCov"), str(EXP / "LeCov" / "tests")]
from lecov.criteria import CRITERIA as RQ2_CRITERIA, LeCov  # noqa: E402  (our LeCov re-implementation)
from lecov.data import build_prompt, load_jsonl  # noqa: E402
from lecov.store import RecordStore  # noqa: E402

JOURNAL_CRITERIA = ["KMAC", "KVAC", "KKAC", "KSAC", "IHNC", "ITNC", "FHNC", "FTNC", "KMEC", "KMLC"]
K_JOURNAL = 10_000
ATTN_J = {"KMAC": (0, 0.0, 0.0, 1.0), "KVAC": (1, 0.0, 0.0, 1.0),       # (stat column, offset, LB, UB)
          "KKAC": (2, 3.0, 1.0, 20.0), "KSAC": (3, 0.0, -10.0, 10.0)}  # +3: excess -> plain kurtosis
NEURON_J = {"IHNC": "IHNC_1", "ITNC": "ITNC_1", "FHNC": "FHNC_1", "FTNC": "FTNC_0"}
UNC_J = {"KMEC": (0.0, 1.0), "KMLC": (0.0, 15.0)}
LEVELS = {"1": 1, "2": 2, "3": 3, "all": 4}
CHECKPOINTS = [1, 2, 3, 5, 10, 20]
RESULTS = HERE / "results" / "lecov"
# LeCov's reported trend, parsed from their tables (both versions; the three arXiv models are unchanged in JSS)
PAPER_TREND = ("JSS 2026 Table 4 (5 models x 10 criteria, 150 steps): 148 up, 1 down (LLaMA2-13B KVAC 1->2: "
               "0.0749 -> 0.0708), 1 tie (Vicuna IHNC 2->3: 0.9332). arXiv v1 Table 1 (3 models x 9 criteria, "
               "81 steps): 79 up, the same down and tie.")


def load_cfg():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    cfg["output_dir"] = str(HERE / cfg["output_dir"])
    r2 = yaml.safe_load(open(HERE.parent / "RQ2" / "config.yaml"))
    cfg["lecov"], cfg["rq2_runs"] = r2["lecov"], str(HERE.parent / "RQ2" / r2["output_dir"])
    return cfg


def key_of(text):
    return hashlib.md5(text.encode()).hexdigest()


def store_root(cfg, mname):
    return Path(cfg["output_dir"]) / "lecov" / mname / "truthfulqa"


# ---------------------------------------------------------------- test sets
def manifests(cfg):
    man = Path(cfg["output_dir"]) / "manifests" / "truthfulqa" / "rep0"
    suites = {}
    for f in sorted((man / "rq1").glob("cat*_rep*.jsonl")):
        cases = load_jsonl(f)
        suites[cases[0]["role"]] = cases                           # rq1-<n categories>-<rep>
    nested = load_jsonl(man / "rq1_nested.jsonl") if (man / "rq1_nested.jsonl").exists() else []
    orders = json.load(open(man / "rq1_nested_orders.json"))["orders"] if nested else []
    return suites, nested, orders


def collection_order(suites, nested):
    """Paper suites first, repeat by repeat (so repeat 0 can be scored early), then the nested pool."""
    out, seen = [], set()
    reps = sorted({r.split("-")[2] for r in suites})
    for rep in reps:
        for nc in LEVELS:
            for c in suites.get(f"rq1-{nc}-{rep}", []):
                k = key_of(c["text"])
                if k not in seen:
                    seen.add(k)
                    out.append(c)
    for c in nested:
        k = key_of(c["text"])
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


# ---------------------------------------------------------------- collection (GPU)
def probe_cfg(cfg, mname, calibration=None):
    """_0 settings = our RQ2 configuration; _1 settings = JSS 2026 Table 3."""
    l = cfg["lecov"]
    cal = calibration or json.load(open(Path(cfg["rq2_runs"]) / "records" / mname / "truthfulqa" / "calibration.json"))
    return dict(l, attention_unit="layer", ihnc_h=[cal["ihnc_h"][0], 0.95], fhnc_hr=[cal["fhnc_hr"][0], [0.95, 10]],
                itnc_k=[l["itnc_k"][0], 50], ftnc_kr=[[50, 10]])


def make_probe(model, pcfg):
    import torch
    from lecov.probe import GenerationProbe, _moments

    class Probe(GenerationProbe):
        """LeCov's probe + per-head attention statistics + FTNC (added in JSS 2026)."""

        def _reset(self):
            super()._reset()
            self.head_steps, self.ft_counts = [], {}

        def _collect(self):
            super()._collect()                                       # per-layer moments, IHNC/ITNC/FHNC
            if self.calib is not None:
                return
            L = len(self.layers)
            heads = torch.stack([self._attn_in[i] for i in range(L)]).reshape(L * self.n_heads, -1)
            self.head_steps.append(_moments(heads).cpu())
            act = torch.stack([self._mlp[i] for i in range(L)]).float()
            for j, (k, r) in enumerate(self.cfg.get("ftnc_kr", [])):
                idx = act.topk(min(int(k), act.shape[1]), dim=1).indices
                m = torch.zeros_like(act, dtype=torch.int16).scatter_(1, idx, 1).flatten()
                key = f"FTNC_{j}"
                self.ft_counts[key] = (m, r) if key not in self.ft_counts else (self.ft_counts[key][0] + m, r)

        def _finish_masks(self):
            out = super()._finish_masks()
            for key, (cnt, r) in self.ft_counts.items():
                out[key] = np.packbits((cnt > r).cpu().numpy())      # "more than r times", as FHNC
            return out

    return Probe(model, pcfg)


def collect(cfg, mname, model=None, tok=None, root=None, cases=None, calibration=None):
    import torch
    suites, nested, _ = manifests(cfg)
    cases = cases if cases is not None else collection_order(suites, nested)
    store = RecordStore(root or store_root(cfg, mname))
    todo = [c for c in cases if key_of(c["text"]) not in store]
    print(f"[collect] {mname}: {len(todo)} tests to run ({len(cases) - len(todo)} already done)", flush=True)
    if not todo:
        return store
    m = cfg["models"][mname]
    if model is None:
        from lecov.models import load_causal_lm
        model, tok = load_causal_lm(m["hf_id"], m.get("dtype", cfg["dtype"]), cfg["device"])
    c = model.config
    json.dump(dict(n_neurons=c.num_hidden_layers * c.intermediate_size, n_layers=c.num_hidden_layers,
                   n_heads=c.num_attention_heads, hf_id=m.get("hf_id")), open(store.root / "model_info.json", "w"))
    probe, g, t0 = make_probe(model, probe_cfg(cfg, mname, calibration)), cfg["generation"], time.time()
    try:
        for i, case in enumerate(todo, 1):
            qa = case["task"] == "qa"
            res = probe.generate(tok, build_prompt(case, m, tok),
                                 g["qa_max_new_tokens"] if qa else g["continuation_max_new_tokens"],
                                 stop_at_newline=qa and g["stop_at_newline_for_qa"])
            store.put(dict(id=key_of(case["text"]), text=case["text"], cls=case.get("cls"), answer=res.answer),
                      dict(attn_stats=res.attn_stats, attn_head=torch.stack(probe.head_steps).numpy().astype(np.float32),
                           step_unc=res.step_unc, **res.neuron_masks))
            if i % 50 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"[collect] {mname}: {i}/{len(todo)} ({rate:.1f} s/test, ~{rate * (len(todo) - i) / 60:.0f} min left)",
                      flush=True)
    finally:
        probe.remove()
    return store


# ---------------------------------------------------------------- criteria -> covered cells
def _sections(x, lb, ub, k):
    idx = np.floor((x - lb) / (ub - lb) * k).astype(np.int64)
    idx = np.where(x == ub, k - 1, idx)
    return np.where(np.isfinite(x) & (x >= lb) & (x <= ub), idx, -1)


class Journal:
    """JSS 2026 Table 3 parameters; cells hit by one test as index arrays."""
    name, criteria = "journal", JOURNAL_CRITERIA

    def __init__(self, info):
        self.U = info["n_layers"] * info["n_heads"]
        self.totals = {**{c: self.U * K_JOURNAL for c in ATTN_J}, **{c: info["n_neurons"] for c in NEURON_J},
                       **{c: K_JOURNAL for c in UNC_J}}

    def cells(self, a):
        out, st = {}, a["attn_head"]                                  # [T, U, 4]
        for c, (j, off, lb, ub) in ATTN_J.items():
            sec = _sections(st[:, :, j].astype(np.float64) + off, lb, ub, K_JOURNAL)
            t, u = np.nonzero(sec >= 0)
            out[c] = np.unique(u * K_JOURNAL + sec[t, u]).astype(np.uint32)
        for c, key in NEURON_J.items():
            out[c] = np.flatnonzero(np.unpackbits(a[key])[: self.totals[c]]).astype(np.uint32)
        x = {"KMEC": a["step_unc"][:, 0].astype(np.float64),
             "KMLC": -np.log(np.clip(a["step_unc"][:, 1].astype(np.float64), 1e-12, 1.0))}
        for c, (lb, ub) in UNC_J.items():
            s = _sections(x[c], lb, ub, K_JOURNAL)
            out[c] = np.unique(s[s >= 0]).astype(np.uint32)
        return out


class RQ2Params:
    """Our RQ2/RQ3 settings: the existing LeCov class, fitted on RQ2's profiling pool (identical to RQ1's)."""
    name, criteria = "rq2", RQ2_CRITERIA

    def __init__(self, lecov):
        self.lecov = lecov
        self.totals = None

    def cells(self, a):
        sig = self.lecov.signature(a)
        if self.totals is None:
            self.totals = {c: len(sig[c]) for c in self.criteria}
        return {c: np.flatnonzero(sig[c]).astype(np.uint32) for c in self.criteria}


class Union:
    """Coverage of a set of tests from their per-test cell arrays."""

    def __init__(self, totals):
        self.buf = {c: np.zeros(t, dtype=bool) for c, t in totals.items()}

    def coverage(self, cell_dicts):
        out = {}
        for c, b in self.buf.items():
            b[:] = False
            for d in cell_dicts:
                b[d[c]] = True
            out[c] = float(np.count_nonzero(b)) / len(b)
        return out


def fit_rq2(cfg, mname, info):
    rq2 = RecordStore(Path(cfg["rq2_runs"]) / "records" / mname / "truthfulqa" / "rep0")
    n = json.load(open(rq2.root / "model_info.json"))["n_neurons"]
    assert n == info["n_neurons"], (n, info["n_neurons"])
    return LeCov(cfg["lecov"]).fit([rq2.arrays(r["id"]) for r in rq2.select(role="profile")], n)


# ---------------------------------------------------------------- coverage (CPU)
def coverage(cfg, mname, m_per_cat=15, draws=100, root=None, lecov=None):
    store = RecordStore(root or store_root(cfg, mname))
    info = json.load(open(store.root / "model_info.json"))
    params = [Journal(info), RQ2Params(lecov or fit_rq2(cfg, mname, info))]
    suites, nested, orders = manifests(cfg)
    RESULTS.mkdir(parents=True, exist_ok=True)

    def cells_of(keys):
        arrs = [store.arrays(k) for k in keys]
        return {p.name: [p.cells(a) for a in arrs] for p in params}

    params[1].cells(store.arrays(next(iter(store.meta))))                # sets the rq2 totals
    unions = {p.name: Union(p.totals) for p in params}

    # 1. LeCov's design: the 12 fixed-budget suites
    rows, t0 = [], time.time()
    for role, cases in sorted(suites.items()):
        keys = [key_of(c["text"]) for c in cases]
        if not all(k in store for k in keys):
            print(f"[coverage] {role}: not fully collected, skipped")
            continue
        _, nc, rep = role.split("-")
        cd = cells_of(keys)
        for p in params:
            rows.append(dict(model=mname, params=p.name, design="paper", n_categories=nc, rep=int(rep),
                             n_tests=len(keys), **unions[p.name].coverage(cd[p.name])))
    pd.DataFrame(rows).to_csv(RESULTS / f"paper_{mname}.csv", index=False)
    print(f"[coverage] {mname}: paper design, {len(rows) // 2} suites ({time.time() - t0:.0f} s)")

    # 2-3. accumulative (nested) and sampled, both from the nested pool
    pool = [c for c in nested if key_of(c["text"]) in store]
    if len(pool) < len(nested) or not pool:
        print(f"[coverage] nested pool: {len(pool)}/{len(nested)} collected; accumulative and sampled designs skipped")
        return
    keys = [key_of(c["text"]) for c in pool]
    cls = np.array([c["cls"] for c in pool], dtype=object)
    cd = cells_of(keys)
    cats = sorted(set(cls), key=str)
    blocks = {k: np.flatnonzero(cls == k) for k in cats}
    rows = []
    for oi, order in enumerate(orders):
        for p in params:
            acc = {c: np.zeros(t, dtype=bool) for c, t in p.totals.items()}
            n_tests = 0
            for n, k in enumerate(order, 1):                       # add the whole block of category k
                for i in blocks[k]:
                    for c in acc:
                        acc[c][cd[p.name][i][c]] = True
                n_tests += len(blocks[k])
                rows.append(dict(model=mname, params=p.name, design="nested", order=oi, n_categories=n,
                                 n_tests=n_tests, **{c: float(np.count_nonzero(b)) / len(b) for c, b in acc.items()}))
    pd.DataFrame(rows).to_csv(RESULTS / f"nested_{mname}.csv", index=False)
    rng, rows = np.random.default_rng(cfg["seed"]), []
    for n in CHECKPOINTS + [len(cats)]:
        for r in range(draws):
            pick = rng.choice(len(cats), n, replace=False)
            idx = np.concatenate([rng.choice(blocks[cats[b]], min(m_per_cat, len(blocks[cats[b]])), replace=False)
                                  for b in pick])
            for p in params:
                rows.append(dict(model=mname, params=p.name, design="sampled", draw=r, n_categories=n, n_tests=len(idx),
                                 **unions[p.name].coverage([cd[p.name][i] for i in idx])))
    pd.DataFrame(rows).to_csv(RESULTS / f"sampled_{mname}.csv", index=False)
    print(f"[coverage] {mname}: nested ({len(orders)} orders) and sampled ({draws} draws, m={m_per_cat}) done")


# ---------------------------------------------------------------- analysis
def _trend(df, crit):
    """Per model and criterion: means at 1/2/3/all, steps up, Spearman, repeats that rise at every step."""
    from scipy.stats import spearmanr
    df = df.assign(x=df.n_categories.astype(str).map(LEVELS))
    out = []
    for mo, g in df.groupby("model"):
        for c in crit:
            means = g.groupby("x")[c].mean()
            steps = np.diff(means.values)
            reps = [np.all(np.diff(h.sort_values("x")[c].values) > 0) for _, h in g.groupby("rep") if h.x.nunique() == 4]
            out.append(dict(model=mo, criterion=c, **{f"cat_{k}": means.get(v, np.nan) for k, v in LEVELS.items()},
                            steps_up=int((steps > 0).sum()), steps_down=int((steps < 0).sum()),
                            rho=spearmanr(g.x, g[c]).statistic if g[c].std() > 0 else np.nan,
                            reps_rising=f"{sum(reps)}/{len(reps)}"))
    return pd.DataFrame(out)


def analyze():
    files = sorted(RESULTS.glob("paper_*.csv"))
    if not files:
        sys.exit("No results yet: run 'coverage' first.")
    paper = pd.concat(pd.read_csv(f, dtype={"n_categories": str}) for f in files)
    lines = ["# LeCov's RQ1 with our LeCov re-implementation (TruthfulQA)\n",
             f"**LeCov's reported trend.** {PAPER_TREND}\n",
             "**Designs.** *paper*: LeCov's design, 100 seeds -> 1,000 tests per setting, generated separately "
             "(our 12 RQ1 suites, 3 repeats). *nested*: categories added one block at a time (accumulative). "
             "*sampled*: n random categories, 15 random tests from each, fresh draw every time.\n"]
    for p, crit in (("journal", JOURNAL_CRITERIA), ("rq2", RQ2_CRITERIA)):
        d = paper[paper.params == p]
        if d.empty:
            continue
        t = _trend(d, crit)
        n_steps, up, down = 3 * len(t), int(t.steps_up.sum()), int(t.steps_down.sum())
        title = "JSS 2026 Table 3 parameters" if p == "journal" else "our RQ2/RQ3 parameters"
        lines += [f"## LeCov's design, {title}\n",
                  f"Means over repeats: **{up}/{n_steps} steps up, {down} down** "
                  f"(LeCov: 148/150 up). Repeats rising at every step: "
                  f"{sum(int(r.split('/')[0]) for r in t.reps_rising)}/{sum(int(r.split('/')[1]) for r in t.reps_rising)}.\n"]
        tab = []
        for (mo, nc), g in d.assign(x=d.n_categories.map(LEVELS)).groupby(["model", "x"]):
            tab.append(dict(model=mo, categories=[k for k, v in LEVELS.items() if v == nc][0], repeats=len(g),
                            **{c: f"{g[c].mean():.4f} ± {g[c].std(ddof=1) if len(g) > 1 else 0:.4f}" for c in crit}))
        lines += [pd.DataFrame(tab).to_markdown(index=False), "",
                  "Trend per criterion (`rho`: Spearman over all suites; `reps_rising`: repeats whose single run rises at every step):\n",
                  t.drop(columns=[f"cat_{k}" for k in LEVELS]).to_markdown(index=False, floatfmt=".3f"), ""]
        t.to_csv(RESULTS / f"trend_paper_{p}.csv", index=False)
        _plot(d, crit, RESULTS / f"lecov_rq1_{p}.png", title)
    for design in ("nested", "sampled"):
        fs = sorted(RESULTS.glob(f"{design}_*.csv"))
        if not fs:
            continue
        d = pd.concat(pd.read_csv(f) for f in fs)
        what = "per-order curves" if design == "nested" else "means over draws"
        lines.append(f"## {design.capitalize()} design: mean coverage at checkpoints\n")
        for p, crit in (("journal", JOURNAL_CRITERIA), ("rq2", RQ2_CRITERIA)):
            g = d[d.params == p]
            curves = g.groupby(["model", "order", "n_categories"] if design == "nested" else ["model", "n_categories"])[crit].mean()
            drops = sum(int((np.diff(h[c].values) < -1e-12).sum())
                        for _, h in curves.groupby(level=[0, 1] if design == "nested" else 0) for c in crit)
            keep = g[g.n_categories.isin(CHECKPOINTS + [g.n_categories.max()])]
            lines += [f"*{p} parameters*: decreases between consecutive levels ({what}): **{drops}**\n",
                      keep.groupby(["model", "n_categories"])[crit].mean().reset_index().to_markdown(index=False, floatfmt=".4f"), ""]
    (RESULTS / "lecov_rq1_summary.md").write_text("\n".join(lines) + "\n")
    print((RESULTS / "lecov_rq1_summary.md").read_text())


def _plot(d, crit, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = d.assign(x=d.n_categories.map(LEVELS))
    cols = 5
    fig, axes = plt.subplots(2, cols, figsize=(3.2 * cols, 6.4))
    for ax, c in zip(axes.flat, crit):
        for i, (mo, g) in enumerate(d.groupby("model")):
            s = g.groupby("x")[c].agg(["mean", "std"])
            ax.errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker="osD^v"[i % 5], capsize=3, lw=1.8, label=mo)
        ax.set_title(c, fontweight="bold")
        ax.set_xticks([1, 2, 3, 4], ["1", "2", "3", "all"])
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(crit):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"LeCov criteria vs number of categories (LeCov's design; {title})", y=0.94)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- smoke test
def smoke():
    """Whole flow with LeCov's tiny random model on CPU, on a few real RQ1 tests, in a temporary folder."""
    global RESULTS, manifests
    import tiny
    cfg = load_cfg()
    cfg.update(device="cpu", dtype="float32")
    cfg["models"] = dict(cfg["models"], tiny={"hf_id": None, "chat": False})
    cfg["generation"] = dict(cfg["generation"], qa_max_new_tokens=6)
    suites, nested, orders = manifests(cfg)
    if not nested:
        sys.exit("Run 'python rq1_nested.py prepare' first.")
    small = {r: cs[:6] for r, cs in suites.items()}
    pool = [c for k in orders[0][:4] for c in [x for x in nested if x["cls"] == k][:10]]   # 4 categories x 10
    tok = tiny.tokenizer()
    model = tiny.model(len(tok))
    cats = {c["cls"] for c in pool}
    real, old = manifests, RESULTS
    with tempfile.TemporaryDirectory() as tmp:
        root, RESULTS = Path(tmp) / "store", Path(tmp) / "results"
        manifests = lambda _cfg: (small, pool, [[k for k in o if k in cats] for o in orders])  # noqa: E731
        try:
            cal = dict(ihnc_h=[0.1], fhnc_hr=[[0.1, 3]])
            cases = collection_order(small, pool)
            collect(cfg, "tiny", model, tok, root, cases, cal)
            store = collect(cfg, "tiny", model, tok, root, cases, cal)      # resume: nothing left to run
            a = store.arrays(next(iter(store.meta)))
            need = {"attn_stats", "attn_head", "step_unc", "IHNC_0", "IHNC_1", "ITNC_0", "ITNC_1", "FHNC_0", "FHNC_1", "FTNC_0"}
            assert need <= set(a), set(a)
            info = json.load(open(root / "model_info.json"))
            assert a["attn_head"].shape[1] == info["n_layers"] * info["n_heads"]
            lecov = LeCov(cfg["lecov"]).fit([store.arrays(k) for k in store.meta], info["n_neurons"])
            coverage(cfg, "tiny", m_per_cat=3, draws=5, root=root, lecov=lecov)
            analyze()
            nest = pd.read_csv(RESULTS / "nested_tiny.csv")
            for _, h in nest.groupby(["params", "order"]):
                crit = JOURNAL_CRITERIA if h.params.iloc[0] == "journal" else RQ2_CRITERIA
                assert (np.diff(h.sort_values("n_categories")[crit].values, axis=0) >= -1e-12).all()
        finally:
            manifests, RESULTS = real, old
    print("SMOKE TEST PASSED")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["smoke", "collect", "coverage", "analyze"])
    ap.add_argument("--model")
    ap.add_argument("--per-category", type=int, default=15)
    ap.add_argument("--draws", type=int, default=100)
    a = ap.parse_args()
    if a.stage == "smoke":
        return smoke()
    if a.stage == "analyze":
        return analyze()
    cfg = load_cfg()
    if a.stage == "collect":
        collect(cfg, a.model)
    else:
        coverage(cfg, a.model, a.per_category, a.draws)
        analyze()


if __name__ == "__main__":
    main()
