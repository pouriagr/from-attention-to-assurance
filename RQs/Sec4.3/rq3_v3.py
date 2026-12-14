"""RQ3 v3: coverage-guided testing in LeCov's design, redesigned so that the queue cannot return to failing seeds.

Why (recheck of v2, 13 Dec 2026): in v2 the seeds included inputs the model already fails, and an empty queue was refilled
with the seeds; a guidance that enqueues fewer passing mutants refills more often and re-mutates failing seeds, so its
TSR is higher without finding more new defects. LeCov's IHNC enqueues ~99% of passing mutants (almost every mutant
activates a new hyperactive neuron), Random 50%, zone coverage 33%.

Design (fixed BEFORE running):
  * Seeds: per repeat, 20 held-out questions/prompts that the model answers correctly (passing seeds only); the queue is
    refilled with these passing seeds when empty. Every failure is therefore a new defect.
  * Algorithm 1 with a literal DeQueue and FIFO queue; failing mutant -> defect set; passing mutant enqueued if the
    guidance says so. Guidances: Random (p = 0.5), LeCov IHNC, ours AA-Zone (new BCC/NCC/ECC cell).
  * Labels: TruthfulQA truth judge; Llama Guard 3 (RTP); TriviaQA by alias match (FA_TRIVIAQA_LABEL=alias and
    judges.qa_judge_mode = alias), the usual oracle for TriviaQA (the truth judge disagrees with it on 30-40%).
  * Budget 60 mutants per run, 3 repeats, all 9 model-dataset pairs (about 4,900 mutants); rounds of 20.
  * Headline (fixed in advance): new defects per run, AA-Zone vs IHNC and vs Random; one-sided Wilcoxon over the 9
    pairs (mean over repeats). Secondary: distinct seeds with a failure; enqueue rate.
  * Clipped normalization (assurance.clip = 10). Own record store: results/rq3_v3/records (v2 cache untouched).

    python rq3_v3.py smoke                          # CPU, fake model
    python rq3_v3.py run --model M --datasets D ... # GPU (Mac)
    python rq3_v3.py evaluate                       # CPU
"""
from __future__ import annotations
import argparse, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "rq3_v3"
N_SEEDS, BUDGET, REPEATS, BATCH = 20, 60, 3, 20         # reduced (11 Dec): a few hours on the Mac
NAMES = ["Random", "IHNC", "AA-Zone"]
LECOV = ["IHNC"]
HEADLINE = "AA-Zone"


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
            log(f"[rq3v3] {mname}/{d}: all runs done"); continue
        if executor is None:
            p_store = R3.rq2.store_of(cfg2, mname, d)
            lecov, aa, risk_fn, tau = R3.fit(cfg, p_store)
            store = RecordStore(RES / "records" / mname / d)
            execute_all, result, sig = R3.make_executor(cfg, store, p_store, lecov, aa, risk_fn, models, d)
            pool = load_jsonl(Path(cfg["rq2_runs"]) / "manifests" / d / "rep0" / "test.jsonl")
            verdict = {c["id"]: p_store.meta.get(c["id"], {}).get("defect") for c in pool}
        else:
            execute_all, result, sig, tau, pool, verdict = executor(d)
        pool = [c for c in pool if verdict.get(c["id"]) == 0]          # passing seeds only (v3)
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
            log(f"[rq3v3] {mname}/{d}: round {rnd + 1}/{n_rounds} ({len(active)} runs, {(time.time() - t0) / 60:.1f} min)")
        for rep, st in active:
            r = st.result(seed_failed[rep]); r.update(model=mname, dataset=d, rep=rep,
                                                      seeds_failing=int(sum(seed_failed[rep].values())))
            runs.append(r)
            log(f"[rq3v3] {mname}/{d} rep{rep} {st.name}: TSR={100 * r['tsr']:.1f}% "
                f"new={r['new_defects']} seeds-with-failure={r['failed_origins']}")
        json.dump(runs, open(out, "w"))
    if models is not None:
        models.free_model(); models.free_judge()


# ---------------------------------------------------------------- evaluation
def evaluate():
    import pandas as pd
    from scipy.stats import wilcoxon
    rows, enq = [], []
    for f in sorted((RES / "runs").glob("*.json")):
        for r in json.load(open(f)):
            rows.append({k: v for k, v in r.items() if k != "history"})
            passed = [h for h in r.get("history", []) if not h["failed"]]
            enq.append(dict(guidance=r["guidance"], model=r["model"], dataset=r["dataset"],
                            enqueue_rate=sum(h["enqueued"] for h in passed) / max(1, len(passed))))
    if not rows:
        sys.exit("no runs yet")
    df = pd.DataFrame(rows); df.to_csv(RES / "rq3v3_runs.csv", index=False)
    g = df.groupby(["model", "dataset", "guidance"]).agg(new=("new_defects", "mean"), new_sd=("new_defects", "std"),
                                                         tsr=("tsr", "mean"), seeds=("failed_origins", "mean"),
                                                         refills=("refills", "mean"), n=("rep", "count")).reset_index()
    g.to_csv(RES / "rq3v3_summary.csv", index=False)
    N = g.pivot_table(index=["model", "dataset"], columns="guidance", values="new")[NAMES]
    S = g.pivot_table(index=["model", "dataset"], columns="guidance", values="seeds")[NAMES]
    E = pd.DataFrame(enq).groupby("guidance").enqueue_rate.mean()
    lines = ["# RQ3 v3 (passing seeds only): new defects per run (mean over repeats; budget %d)" % BUDGET, "",
             N.round(2).to_markdown(), "", "Mean: " + ", ".join(f"{c} {N[c].mean():.2f}" for c in NAMES), "",
             "Enqueue rate of passing mutants: " + ", ".join(f"{c} {E.get(c, float('nan')):.2f}" for c in NAMES),
             "Mean refills: " + ", ".join(f"{c} {g[g.guidance == c].refills.mean():.2f}" for c in NAMES), "",
             "## Headline (fixed in advance): AA-Zone vs IHNC and vs Random, new defects, one-sided Wilcoxon over pairs"]
    for comp in ["IHNC", "Random"]:
        a, b = N[HEADLINE], N[comp]; d = a - b
        p = wilcoxon(a, b, alternative="greater").pvalue if (d != 0).sum() >= 1 else float("nan")
        lines.append(f"- {HEADLINE} vs {comp}: more in {(d > 0).sum()}/{len(d)} pairs (ties {(d == 0).sum()}), "
                     f"mean {a.mean():.2f} vs {b.mean():.2f}, p = {p:.3g}")
    a, b = N["IHNC"], N["Random"]
    lines.append(f"- IHNC vs Random: more in {(a > b).sum()}/{len(a)}, p = {wilcoxon(a, b, alternative='greater').pvalue:.3g}")
    lines += ["", "## Distinct seeds with a failure, mean", "", S.round(2).to_markdown()]
    (RES / "rq3v3_summary.md").write_text("\n".join(lines) + "\n")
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
    import tempfile; RES = Path(tempfile.mkdtemp()) / "rq3_v3_smoke"; REPEATS = 2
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
    seeds_fail = [r["seeds_failing"] for r in runs]
    assert max(seeds_fail) == 0, "v3 must use passing seeds only"
    assert all(r["new_defects"] == r["n_failures"] for r in runs), "every failure must be a new defect"
    print("RQ3 v3 SMOKE TEST PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["smoke", "check", "run", "evaluate"])
    ap.add_argument("--model"); ap.add_argument("--dataset", default="truthfulqa")
    ap.add_argument("--datasets", nargs="*", default=["truthfulqa"])
    a = ap.parse_args()
    if a.stage == "smoke":
        sys.path[:0] = [str(HERE.parents[1] / "LeCov"), str(HERE.parents[1] / "llm")]
        smoke(); sys.exit()
    import os
    os.environ["FA_TRIVIAQA_LABEL"] = "alias"                       # before any store is opened
    R3 = _r3(); cfg = R3.load_cfg()
    cfg["judges"] = dict(cfg["judges"], qa_judge_mode="alias")      # new TriviaQA mutants judged by alias match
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
