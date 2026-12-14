"""LeCov Algorithm 1: coverage-guided testing. Only the enqueue rule (is_new/add) differs per guidance.
DEQUEUE is read as "take the next test in rotation and keep it in the queue": removing it would empty
the queue before the budget whenever most mutants fail."""
from __future__ import annotations

import random
import time

from .mutation import mutate_case


def random_guidance(p: float, rng: random.Random):
    return (lambda res: rng.random() < p), (lambda res: None)


def run_cgt(seeds, execute, is_new, add, cfg, name, seed=0, log=print, pick=None):
    """execute(case) -> dict with at least 'failed' and 'defect_score'.
    pick(queue_results, rng) -> index of the test to mutate next (default: rotate through the queue)."""
    rng = random.Random(seed)
    queue, qres = list(seeds), []
    for s in seeds:  # initial coverage of the queue, not charged to the budget
        r = execute(s)
        add(r)
        qres.append(r)
    failures, origins, history, t0 = 0, set(), [], time.time()
    for i in range(cfg["budget"]):
        j = pick(qres, rng) if pick else i % len(queue)
        child = mutate_case(queue[j], rng, f"cgt-{name}-{seed}-{i}")
        if not child["text"].strip():
            child = mutate_case(seeds[rng.randrange(len(seeds))], rng, child["id"])
        res = execute(child)
        enq = False
        if res["failed"]:
            failures += 1
            origins.add(child.get("origin"))
        elif is_new(res):
            queue.append(child)
            qres.append(res)
            add(res)
            enq = True
        history.append(dict(i=i, text=child["text"], origin=child.get("origin"), failed=bool(res["failed"]),
                            defect_score=res["defect_score"], enqueued=enq))
        if (i + 1) % 50 == 0:
            log(f"[cgt {name}] {i + 1}/{cfg['budget']} TSR={failures / (i + 1):.3f}")
    return dict(guidance=name, seed=seed, tsr=failures / cfg["budget"], n_failures=failures,
                failed_origins=len(origins), queue_size=len(queue), seconds=time.time() - t0, history=history)
