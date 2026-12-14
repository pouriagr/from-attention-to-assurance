"""RQ3 v2: coverage-guided testing in LeCov's design (Algorithm 1), with a fair test of risk-guided scheduling.

Design (fixed BEFORE running; see the plan of 11 Dec 2026):
  * Seeds: per repeat, 30 questions/prompts drawn at random from the held-out test pool, passing or failing
    (LeCov's setting; its Random baseline reaches 25-61% TSR, i.e. about the model's error rate).
  * Queue: literal DeQueue of Algorithm 1 (a test is removed when it is mutated); when the queue is empty it is
    refilled with the seeds (LeCov is silent on this). A failing mutant goes to the defect set, a passing mutant is
    enqueued only if the guidance says so. Rounds of 30 mutants (model under test and judge alternate in memory).
  * Guidances, Algorithm 1 with FIFO queue: Random (p = 0.5), LeCov IHNC, ours AA-Zone (reduced set, 11 Dec).
  * Scheduled variants (queue ordered by a priority, highest first):
      - Ours-Risk-Sched: enqueue a passing mutant whose predicted error risk >= tau (median risk of the passing
        profiling inputs); dequeue the queued test with the highest predicted risk.
      - LeCov-IHNC-Sched: enqueue a mutant with new IHNC coverage; dequeue the queued test with the largest
        coverage gain (IHNC: LeCov's best criterion in its own RQ3).
  * Headline (fixed in advance): Ours-Risk-Sched vs LeCov (best and mean of its criteria, incl. LeCov-IHNC-Sched)
    and Random; TSR; paired Wilcoxon over the model-dataset pairs (mean over 5 repeats).
  * Secondary: distinct seeds with a failure; new defects = failures whose seed passed originally.
  * Normalization with clipping (RQ2/config.yaml assurance.clip = 10). 20 seeds, budget 60, 3 repeats, rounds of 20
    (reduced on 11 Dec to run in a few hours; all repeats advance together).

    python rq3_v2.py smoke                               # CPU, fake model: checks the queue and scheduling logic
    python rq3_v2.py check --model M --dataset D         # CPU: fits LeCov and our method
    python rq3_v2.py run --model M --datasets D ...      # GPU (Mac)
    python rq3_v2.py evaluate                            # CPU: summary, table rows, figure
"""
from __future__ import annotations
import argparse, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "rq3_v2"
N_SEEDS, BUDGET, REPEATS, BATCH = 20, 60, 3, 20         # reduced (11 Dec): a few hours on the Mac
ALG1 = ["Random", "IHNC", "AA-Zone"]
SCHED = ["LeCov-IHNC-Sched", "Ours-Risk-Sched"]
NAMES = ALG1 + SCHED
LECOV = ["IHNC", "LeCov-IHNC-Sched"]
HEADLINE = "Ours-Risk-Sched"


def _r3():
    spec = importlib.util.spec_from_file_location("rq3", HERE.parent / "RQ3" / "rq3.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- one run (one guidance, one repeat)
class CGTRunV2:
    """Algorithm 1 with a literal DeQueue. prio(res) -> priority for scheduled variants (None: FIFO).
    gain(res) -> (is_new: bool, priority: float, add: callable)."""

    def __init__(self, name, seeds, seed_results, decide, budget, seed, scheduled, mutate, log=print):
        self.name, self.seeds, self.decide, self.budget = name, list(seeds), decide, budget
        self.rng, self.seed, self.scheduled, self.mutate, self.log = random.Random(seed), seed, scheduled, mutate, log
        self.seed_res = list(seed_results)
        self.queue = []                                   # [case, priority]
        self.failures, self.origins, self.history, self.refills = 0, set(), [], 0
        self.i, self._pending = 0, []
        for c, r in zip(self.seeds, self.seed_res):      # initial coverage, not charged to the budget
            new, pri, add = decide(r)
            add()
            self.queue.append([c, pri])

    def _take(self):
        if not self.queue:
            self.refills += 1
            for c, r in zip(self.seeds, self.seed_res):
                self.queue.append([c, self.decide(r, peek=True)[1]])
        if self.scheduled:
            j = max(range(len(self.queue)), key=lambda k: (self.queue[k][1], -k))
        else:
            j = 0
        return self.queue.pop(j)[0]

    def propose(self, n):
        out = []
        for i in range(self.i, min(self.i + n, self.budget)):
            parent = self._take()
            child = self.mutate(parent, self.rng, f"cgt2-{self.name}-{self.seed}-{i}")
            if not child["text"].strip():
                child = self.mutate(self.seeds[self.rng.randrange(len(self.seeds))], self.rng, child["id"])
            out.append(child)
        self._pending = out
        return out

    def observe(self, results):
        for child, res in zip(self._pending, results):
            enq = False
            if res["failed"]:
                self.failures += 1
                self.origins.add(child.get("origin"))
            else:
                new, pri, add = self.decide(res)
                if new:
                    add(); self.queue.append([child, pri]); enq = True
            self.history.append(dict(i=self.i, text=child["text"], origin=child.get("origin"),
                                     failed=bool(res["failed"]), defect_score=res.get("defect_score"),
                                     risk=res.get("risk"), enqueued=enq))
            self.i += 1
        self._pending = []

    def result(self, seed_failed):
        new_def = sum(1 for h in self.history if h["failed"] and not seed_failed.get(h["origin"], True))
        return dict(guidance=self.name, seed=self.seed, tsr=self.failures / self.budget, n_failures=self.failures,
                    failed_origins=len(self.origins), new_defects=new_def, refills=self.refills,
                    queue_size=len(self.queue), history=self.history)


def deciders(name, cfg, rng, sig, tau, criteria_tracker, aa_tracker, random_guidance):
    """decide(res, peek=False) -> (is_new, priority, add)."""
    noop = lambda: None                                              # noqa: E731
    if name == "Random":
        p = cfg["rq3"]["random_enqueue_prob"]
        return (lambda res, peek=False: (rng.random() < p if not peek else True, 0.0, noop)), False
    if name in ("KMAC", "KKAC", "IHNC", "KMEC", "LeCov-IHNC-Sched"):
        crit = "IHNC" if name == "LeCov-IHNC-Sched" else name
        tr = criteria_tracker(crit)

        def d(res, peek=False):
            v = sig(res)[crit]
            gain = float(v.sum()) if tr.acc is None else float((v & ~tr.acc).sum())
            return gain > 0, gain, (lambda: tr.add(sig(res)))
        return d, name == "LeCov-IHNC-Sched"
    if name == "AA-Zone":
        tr = aa_tracker()
        return (lambda res, peek=False: (tr.new_coverage(res["cell"]), 0.0, (lambda: tr.add(res["cell"])))), False
    if name in ("AA-Risk", "Ours-Risk-Sched"):
        return (lambda res, peek=False: (res["risk"] >= tau, float(res["risk"]), noop)), name == "Ours-Risk-Sched"
    raise ValueError(name)


# ---------------------------------------------------------------- driver
def run(cfg, R3, mname, datasets, executor=None, models=None, log=print):
    from lecov.criteria import LeCovTracker
    from assurance.zones import AATracker
    from lecov.cgt import random_guidance  # noqa: F401  (Random is reimplemented above with the same p)
    from lecov.mutation import mutate_case
    from lecov.data import load_jsonl
    from lecov.store import RecordStore
    cfg2 = dict(cfg, output_dir=cfg.get("rq2_runs"))
    if models is None and executor is None:
        models = R3.Models(cfg, cfg2, mname)
    for d in datasets:
        out = RES / "runs" / f"{mname}__{d}.json"; out.parent.mkdir(parents=True, exist_ok=True)
        runs = json.load(open(out)) if out.exists() else []
        done = {(r["guidance"], r["rep"]) for r in runs}
        todo_reps = [rep for rep in range(REPEATS) if any((n, rep) not in done for n in NAMES)]
        if not todo_reps:
            log(f"[rq3v2] {mname}/{d}: all runs done"); continue
        if executor is None:
            p_store = R3.rq2.store_of(cfg2, mname, d)
            lecov, aa, risk_fn, tau = R3.fit(cfg, p_store)
            store = RecordStore(Path(cfg["output_dir"]) / "records" / mname / d)
            execute_all, result, sig = R3.make_executor(cfg, store, p_store, lecov, aa, risk_fn, models, d)
            pool = load_jsonl(Path(cfg["rq2_runs"]) / "manifests" / d / "rep0" / "test.jsonl")
            verdict = {c["id"]: p_store.meta.get(c["id"], {}).get("defect") for c in pool}
        else:
            execute_all, result, sig, tau, pool, verdict = executor(d)
        pool = [c for c in pool if verdict.get(c["id"]) is not None]
        active, seed_failed = [], {}
        for rep in todo_reps:
            seeds = random.Random(cfg["seed"] * 1000 + rep).sample(pool, N_SEEDS)
            seed_failed[rep] = {c["id"]: bool(verdict[c["id"]]) for c in seeds}
            execute_all(seeds)
            sres = [result(s) for s in seeds]
            for name in NAMES:
                if (name, rep) in done:
                    continue
                dec, sched = deciders(name, cfg, random.Random(cfg["seed"] + 7919 * rep + sum(map(ord, name))),
                                      sig, tau, LeCovTracker, AATracker, None)
                active.append((rep, CGTRunV2(name, seeds, sres, dec, BUDGET, cfg["seed"] + rep, sched, mutate_case, log)))
        t0, n_rounds = time.time(), -(-BUDGET // BATCH)
        for rnd in range(n_rounds):                    # every unfinished run of every repeat advances together
            proposed = [(st, st.propose(BATCH)) for _, st in active]
            execute_all([c for _, cs in proposed for c in cs])
            for st, cs in proposed:
                st.observe([result(c) for c in cs])
            log(f"[rq3v2] {mname}/{d}: round {rnd + 1}/{n_rounds} ({len(active)} runs, {(time.time() - t0) / 60:.1f} min)")
        for rep, st in active:
            r = st.result(seed_failed[rep]); r.update(model=mname, dataset=d, rep=rep,
                                                      seeds_failing=int(sum(seed_failed[rep].values())))
            runs.append(r)
            log(f"[rq3v2] {mname}/{d} rep{rep} {st.name}: TSR={100 * r['tsr']:.1f}% "
                f"new={r['new_defects']} seeds-with-failure={r['failed_origins']}")
        json.dump(runs, open(out, "w"))
    if models is not None:
        models.free_model(); models.free_judge()


# ---------------------------------------------------------------- evaluation
def evaluate():
    import pandas as pd
    from scipy.stats import wilcoxon
    rows = []
    for f in sorted((RES / "runs").glob("*.json")):
        for r in json.load(open(f)):
            rows.append({k: v for k, v in r.items() if k != "history"})
    if not rows:
        sys.exit("no runs yet")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "rq3v2_runs.csv", index=False)
    g = df.groupby(["model", "dataset", "guidance"]).agg(tsr=("tsr", "mean"), tsr_sd=("tsr", "std"),
                                                         new=("new_defects", "mean"), seeds=("failed_origins", "mean"),
                                                         n=("rep", "count")).reset_index()
    g.to_csv(RES / "rq3v2_summary.csv", index=False)
    T = g.pivot_table(index=["model", "dataset"], columns="guidance", values="tsr")
    lines = ["# RQ3 v2 (LeCov design): mean TSR (%) over repeats", "", (100 * T).round(1).to_markdown(), ""]
    T["LeCov_avg"] = T[[c for c in LECOV if c in T]].mean(1); T["LeCov_best"] = T[[c for c in LECOV if c in T]].max(1)
    for comp in ["Random", "LeCov_avg", "LeCov_best", "IHNC", "LeCov-IHNC-Sched", "AA-Zone"]:
        if HEADLINE in T and comp in T:
            a, b = T[HEADLINE], T[comp]; ok = a.notna() & b.notna()
            p = wilcoxon(a[ok], b[ok], alternative="greater").pvalue if ok.sum() >= 6 else float("nan")
            lines.append(f"- {HEADLINE} vs {comp}: better in {(a[ok] > b[ok]).sum()}/{ok.sum()} pairs, "
                         f"mean TSR {100 * a[ok].mean():.1f} vs {100 * b[ok].mean():.1f}, one-sided Wilcoxon p = {p:.3g}")
    N = g.pivot_table(index=["model", "dataset"], columns="guidance", values="new")
    S = g.pivot_table(index=["model", "dataset"], columns="guidance", values="seeds")
    lines += ["", "## New defects (failures from seeds that passed originally), mean", "", N.round(1).to_markdown(),
              "", "## Distinct seeds with a failure, mean", "", S.round(1).to_markdown()]
    (RES / "rq3v2_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- smoke test (no model)
def smoke():
    """Fake executor: failure probability rises with a hidden 'risk'; checks resumability, queue and scheduling."""
    import types
    rng0 = np.random.default_rng(0)
    pool = [dict(id=f"q{i}", text=f"question number {i} about topic {i % 7}", origin=f"q{i}", cls=None) for i in range(200)]
    base = {c["id"]: rng0.uniform(0, 1) for c in pool}
    verdict = {c["id"]: int(base[c["id"]] > 0.6) for c in pool}
    memo = {}

    def executor(d):
        def execute_all(cases): pass

        def result(case):
            k = case["text"]
            if k not in memo:
                r = min(1, max(0, base.get(case.get("origin"), 0.5) + rng0.normal(0, 0.15)))
                memo[k] = dict(key=k, failed=bool(rng0.random() < r ** 2), defect_score=r, risk=r,
                               cell=(int(r * 5), None))
            return memo[k]

        def sig(res):
            v = np.zeros(64, bool); v[sum(map(ord, res["key"])) % 64] = True; v[int(res["risk"] * 63)] = True
            return {c: v for c in ["KMAC", "KKAC", "IHNC", "KMEC"]}
        return execute_all, result, sig, 0.5, pool, verdict
    global RES, REPEATS
    import tempfile; RES = Path(tempfile.mkdtemp()) / "rq3_v2_smoke"; REPEATS = 2
    cfg = dict(seed=0, rq3=dict(random_enqueue_prob=0.5))
    sys.modules.setdefault("lecov.cgt", types.SimpleNamespace(random_guidance=None))
    run(cfg, None, "fake", ["fake"], executor=executor, log=lambda *a: None)
    run(cfg, None, "fake", ["fake"], executor=executor, log=lambda *a: None)       # resume: nothing to do
    runs = json.load(open(RES / "runs" / "fake__fake.json"))
    assert len(runs) == len(NAMES) * REPEATS, len(runs)
    t = {}
    for r in runs:
        t.setdefault(r["guidance"], []).append(r["tsr"])
        assert len(r["history"]) == BUDGET
    print({k: round(100 * np.mean(v), 1) for k, v in t.items()})
    assert np.mean(t["Ours-Risk-Sched"]) > np.mean(t["Random"]), "risk scheduling should help on the fake model"
    print("RQ3 v2 SMOKE TEST PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["smoke", "check", "run", "evaluate"])
    ap.add_argument("--model"); ap.add_argument("--dataset", default="truthfulqa")
    ap.add_argument("--datasets", nargs="*", default=["truthfulqa"])
    a = ap.parse_args()
    if a.stage == "smoke":
        sys.path[:0] = [str(HERE.parents[1] / "LeCov"), str(HERE.parents[1] / "llm")]
        smoke(); sys.exit()
    R3 = _r3(); cfg = R3.load_cfg()
    assert cfg["assurance"].get("clip") == 10, "clipping must be on"
    if a.stage == "check":
        cfg2 = dict(cfg, output_dir=cfg["rq2_runs"]); t0 = time.time()
        lecov, aa, risk_fn, tau = R3.fit(cfg, R3.rq2.store_of(cfg2, a.model, a.dataset))
        print(f"[check] {a.model}/{a.dataset}: k={aa.k}, predictor {getattr(aa, 'cv_choice', None)}, tau {tau:.3f}, "
              f"{time.time() - t0:.0f} s")
    elif a.stage == "run":
        run(cfg, R3, a.model, a.datasets, log=R3.LE.log)
    else:
        evaluate()
