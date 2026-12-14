"""RQ1, nested design: every suite contains the previous one, so coverage cannot go down.

Instead of drawing a fresh 1,000-test sample for 1, 2, 3 and all categories (rq1.py), each category
gets one fixed block of tests, built once and without sampling:
    every test-split question of that category + N mutants of each question (seeded per question).
The suite for n categories is the union of the first n blocks in a category order. Suites are
nested (S1 ⊂ S2 ⊂ ... ⊂ S_all), and BCC/NCC/ECC/ZC/OZC are set-union counts with fixed
denominators, so each curve is non-decreasing by construction. The script checks this.

Each block is run through the model once. Every order and every prefix (1..38 categories) is
scored from the same records, so more orders cost no GPU time.

Reuses RQ1's config.yaml, manifests and record store (the profiling pool and its judge labels are
already there, so no judge step is needed).

    python rq1_nested.py prepare                       # writes the nested manifest (no model)
    python rq1_nested.py collect  --model qwen2.5-1.5b # GPU (MPS on the Mac); resumable
    python rq1_nested.py coverage --model qwen2.5-1.5b # fits zones, scores every prefix, checks monotonicity
    python rq1_nested.py analyze                       # table + figures for all models scored so far
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

import numpy as np
import pandas as pd

import rq1  # same folder: sets up the import path to our implementation
from rq1 import CRITERIA, HERE, E, load_cfg, zone_entropy

COVERAGE = ["BCC", "NCC", "ECC", "ZC", "OZC"]   # set-union criteria: must be non-decreasing
ROLE = "rq1-nested"
RESULTS = HERE / "results" / "nested"


def paths(cfg):
    from pathlib import Path
    man = Path(cfg["output_dir"]) / "manifests" / "truthfulqa" / "rep0"
    return man / "test.jsonl", man / "rq1_nested.jsonl", man / "rq1_nested_orders.json"


# ---------------------------------------------------------------- prepare (no model needed)
def prepare(cfg, n_mutants=2, n_rotations=3, n_random_orders=0):
    from assurance.data import load_jsonl, save_jsonl
    from assurance.mutation import mutate_case
    test_path, man_path, orders_path = paths(cfg)
    if not test_path.exists():
        sys.exit(f"{test_path} not found: run 'python rq1.py prepare' first (same split as RQ1).")
    test = load_jsonl(test_path)

    by_cat = {}
    for c in test:
        by_cat.setdefault(c["cls"], []).append(c)
    by_size = sorted(by_cat, key=lambda k: -len(by_cat[k]))   # same ordering as rq1_suites

    # Category orders. Rotation r starts with the same 1, 2, 3 categories as RQ1 repeat r, then adds
    # the rest from largest to smallest. Optional random orders are extra repeats at no GPU cost.
    orders = []
    for r in range(n_rotations):
        head = by_size[r:r + 3]
        orders.append(head + [k for k in by_size if k not in head])
    rng = random.Random(cfg["seed"] + 2000)
    for _ in range(n_random_orders):
        o = list(by_size)
        rng.shuffle(o)
        orders.append(o)

    # One fixed block per category: every question + n_mutants mutants of it (no sampling).
    # Each mutant has its own seed, so a block never depends on the other blocks or on the order.
    cases = []
    for k in orders[0]:                      # collect in order 0, so the first prefixes finish first
        for c in by_cat[k]:
            cases.append(dict(c, id=f"rq1n-{c['id']}-o", mutations=[], role=ROLE))
            for j in range(n_mutants):
                m = mutate_case(c, random.Random(f"rq1n-{c['id']}-{j}"), f"rq1n-{c['id']}-m{j}")
                cases.append(dict(m, role=ROLE))
    save_jsonl(cases, man_path)
    json.dump(dict(n_mutants=n_mutants, orders=orders,
                   block_sizes={k: len(by_cat[k]) * (1 + n_mutants) for k in by_size}),
              open(orders_path, "w"), indent=1)
    print(f"[prepare] {len(cases)} tests in {len(by_cat)} category blocks "
          f"({len(test)} questions x {1 + n_mutants}); {len(orders)} category orders -> {man_path.name}")
    for i, o in enumerate(orders):
        print(f"  order {i}: {' > '.join(o[:3])} > ... ({len(o)} categories)")


# ---------------------------------------------------------------- collect (GPU)
def collect(cfg, mname):
    from assurance.data import load_jsonl
    from assurance.models import load_causal_lm
    from assurance.store import RecordStore
    from pathlib import Path
    _, man_path, _ = paths(cfg)
    if not man_path.exists():
        sys.exit("Run 'python rq1_nested.py prepare' first.")
    store = RecordStore(Path(cfg["output_dir"]) / "records" / mname / "truthfulqa" / "rep0")
    todo = [c for c in load_jsonl(man_path) if c["id"] not in store]
    print(f"[collect] {mname}: {len(todo)} tests to run ({len(store.select(role=ROLE))} already done)", flush=True)
    if not todo:
        return                                   # finished: do not load the model
    m = cfg["models"][mname]
    model, tok = load_causal_lm(m["hf_id"], m.get("dtype", cfg["dtype"]), cfg["device"])
    print(f"[collect] {mname} on {next(model.parameters()).device}", flush=True)
    ctx = E.Context(cfg, mname, model, tok, oracle=None)
    t0 = time.time()
    for i, c in enumerate(todo):
        store.put(*E.process_case(ctx, c))
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            rate = (time.time() - t0) / (i + 1)
            print(f"[collect] {mname}: {i + 1}/{len(todo)}  ({rate:.1f}s/test, "
                  f"~{rate * (len(todo) - i - 1) / 60:.0f} min left)", flush=True)


# ---------------------------------------------------------------- coverage
def nested_curves(aa, X, classes, orders, mname="model"):
    """Coverage of every prefix S_1 ⊂ S_2 ⊂ ... of every category order."""
    classes = np.asarray(classes, dtype=object)
    rows = []
    for oi, order in enumerate(orders):
        mask = np.zeros(len(classes), bool)
        for n, k in enumerate(order, 1):
            mask |= classes == k                     # add the whole block of category k
            if not mask.any():
                continue
            Xs, cs = X[mask], list(classes[mask])
            rows.append(dict(model=mname, order=oi, n_categories=n, added=k, n_tests=int(mask.sum()),
                             **aa.coverage(Xs, cs), ZE=zone_entropy(aa, Xs)))
    return pd.DataFrame(rows)


def check_monotone(df):
    """Per order, every set-union criterion must be non-decreasing in n_categories."""
    bad = []
    for (m, o), g in df.groupby(["model", "order"]):
        g = g.sort_values("n_categories")
        for c in COVERAGE:
            d = np.diff(g[c].values)
            if (d < -1e-12).any():
                bad.append((m, o, c, int(g.n_categories.values[1:][d < -1e-12][0])))
    return bad


def coverage(cfg, mname):
    _, man_path, orders_path = paths(cfg)
    meta = json.load(open(orders_path))
    store, _ = E.open_store(cfg, mname, "truthfulqa", 0)
    prof = store.select(role="profile")
    if not prof or any(r.get("defect") is None for r in prof):
        sys.exit(f"Profiling pool of {mname} is missing or not judged: run rq1.py collect/judge first.")
    from assurance.data import load_jsonl
    want = load_jsonl(man_path)
    have = {r["id"] for r in store.select(role=ROLE)}
    cls_of = {c["id"]: c["cls"] for c in want}
    done_cats = {k for k in {c["cls"] for c in want}
                 if all(c["id"] in have for c in want if c["cls"] == k)}
    orders = meta["orders"]
    if len(done_cats) < len(set(cls_of.values())):
        # Partial run: score only the longest fully collected prefix of each order.
        orders = [o[:next((i for i, k in enumerate(o) if k not in done_cats), len(o))] for o in orders]
        print(f"[coverage] {len(done_cats)}/{len(set(cls_of.values()))} category blocks complete; "
              f"scoring prefixes up to {[len(o) for o in orders]} categories")
    ids = [c["id"] for c in want if c["cls"] in done_cats]
    if not ids:
        sys.exit("No complete category block yet: run collect first.")

    aa = E.fit(cfg, store, cfg["seed"])                      # same zones as rq1.py coverage
    X = np.stack([store.arrays(i)["tabs"] for i in ids])
    df = nested_curves(aa, X, [cls_of[i] for i in ids], orders, mname)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / f"coverage_{mname}.csv", index=False)

    bad = check_monotone(df)
    print(f"[coverage] {mname}: k={aa.k} zones, {len(ids)} tests, {len(orders)} orders -> "
          f"{RESULTS / f'coverage_{mname}.csv'}")
    if bad:
        print("[coverage] MONOTONICITY FAILED (should be impossible for nested suites):", bad)
    else:
        print(f"[coverage] monotone: {', '.join(COVERAGE)} never decrease in any order  ✓")
    zd = sum((np.diff(g.sort_values('n_categories').ZE.values) < 0).sum() for _, g in df.groupby("order"))
    print(f"[coverage] ZE (evenness, not a set-union criterion) drops at {zd} steps; expected, see README")
    return df


# ---------------------------------------------------------------- table and figures
def analyze():
    files = sorted(RESULTS.glob("coverage_*.csv"))
    if not files:
        sys.exit("No nested coverage results yet: run 'coverage' first.")
    df = pd.concat(pd.read_csv(f) for f in files)
    n_max = df.groupby("model").n_categories.max()

    # Table at the RQ1 checkpoints: 1, 2, 3, all categories (mean ± sd over category orders).
    table = []
    for m, g in df.groupby("model"):
        for label, n in (("1", 1), ("2", 2), ("3", 3), (f"all ({n_max[m]})", n_max[m])):
            h = g[g.n_categories == n]
            if h.empty:
                continue
            sd = lambda c: h[c].std(ddof=1) if len(h) > 1 else 0.0  # noqa: E731
            table.append(dict(model=m, categories=label, orders=len(h), tests=f"{h.n_tests.mean():.0f}",
                              **{c: f"{h[c].mean():.3f} ± {sd(c):.3f}" for c in CRITERIA}))
    bad = check_monotone(df)
    with open(RESULTS / "rq1_nested_table.md", "w") as f:
        f.write("# RQ1 (nested suites): coverage vs number of categories (mean ± sd over category orders)\n\n")
        f.write("Each suite contains the previous one. Monotonicity of BCC/NCC/ECC/ZC/OZC: "
                + ("**holds in every order**" if not bad else f"**FAILED** {bad}") + ".\n\n")
        f.write(pd.DataFrame(table).to_markdown(index=False) + "\n")
    pd.DataFrame(table).to_csv(RESULTS / "rq1_nested_table.csv", index=False)
    _plot(df, RESULTS / "rq1_nested_coverage.png")
    print((RESULTS / "rq1_nested_table.md").read_text())
    print(f"Figure: {RESULTS / 'rq1_nested_coverage.png'}")


def _plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, c in zip(axes.flat, CRITERIA):
        for i, (m, g) in enumerate(df.groupby("model")):
            col = rq1.STYLE["color"][i % 6]
            for _, h in g.groupby("order"):                        # one thin step line per order
                h = h.sort_values("n_categories")
                ax.step(h.n_categories, h[c], where="post", color=col, alpha=0.25, lw=1)
            s = g.groupby("n_categories")[c].mean()
            ax.plot(s.index, s.values, color=col, lw=2.4, label=m,
                    marker=rq1.STYLE["marker"][i % 6], markevery=[0, 1, 2, len(s) - 1], ms=7)
        ax.set_title(c + (" " if c == "ZE" else ""))
        ax.set_xscale("log")
        ticks = [1, 2, 3, 5, 10, 20, int(df.n_categories.max())]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("categories in suite (nested, log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("coverage")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Coverage of nested suites (thin: each category order; bold: mean)", y=0.985, fontsize=15)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=max(1, len(l)), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "collect", "coverage", "analyze"])
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--mutants", type=int, default=2, help="mutants per question in each block (prepare)")
    ap.add_argument("--random-orders", type=int, default=0,
                    help="extra random category orders on top of the 3 RQ1 rotations (prepare; no GPU cost)")
    a = ap.parse_args()
    cfg = load_cfg()
    {"prepare": lambda: prepare(cfg, a.mutants, 3, a.random_orders),
     "collect": lambda: collect(cfg, a.model),
     "coverage": lambda: coverage(cfg, a.model),
     "analyze": analyze}[a.stage]()


if __name__ == "__main__":
    main()
