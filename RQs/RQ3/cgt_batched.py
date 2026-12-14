"""LeCov Algorithm 1 run in rounds, so the model under test and the judge never share memory.

LeCov's loop (lecov/cgt.py: run_cgt) answers and judges one mutant before it mutates the next. On a 24 GB
Mac the model under test and the 7B judge do not fit in GPU memory together, so every step swaps.
Here each run proposes `batch` mutants from its current queue, all of them are answered (model loaded),
then judged (judge loaded), then fed back in order. All guidances advance together, so one round costs one
model load and one judge load for every guidance.

The random stream, the rotation through the queue, the empty-text fallback and the enqueue rule are those
of run_cgt. The only change is that a mutant enqueued during a round can be picked from the next round on.
With batch=1 the result is identical to run_cgt (checked in tests).
"""
from __future__ import annotations

import random
import time

from lecov.mutation import mutate_case


class CGTRun:
    """One guidance, one repeat. Call start(seed_results), then propose(n) / observe(results) in rounds."""

    def __init__(self, name, seeds, is_new, add, budget, seed=0, pick=None, log=print):
        self.name, self.seeds, self.is_new, self.add, self.budget = name, list(seeds), is_new, add, budget
        self.seed, self.pick, self.log = seed, pick, log
        self.rng = random.Random(seed)
        self.queue, self.qres = list(seeds), []
        self.failures, self.origins, self.history = 0, set(), []
        self.i, self.seconds, self._pending = 0, 0.0, []

    @property
    def done(self):
        return self.i >= self.budget

    def start(self, seed_results):
        for r in seed_results:                 # initial coverage of the queue, not charged to the budget
            self.add(r)
            self.qres.append(r)

    def propose(self, n):
        """The next min(n, remaining) mutants, drawn from the queue as it is now."""
        t0, out = time.time(), []
        for i in range(self.i, min(self.i + n, self.budget)):
            j = self.pick(self.qres, self.rng) if self.pick else i % len(self.queue)
            child = mutate_case(self.queue[j], self.rng, f"cgt-{self.name}-{self.seed}-{i}")
            if not child["text"].strip():
                child = mutate_case(self.seeds[self.rng.randrange(len(self.seeds))], self.rng, child["id"])
            out.append(child)
        self._pending = out
        self.seconds += time.time() - t0
        return out

    def observe(self, results):
        """results[k] is the executed result of the k-th proposed mutant (needs 'failed', 'defect_score')."""
        t0 = time.time()
        for child, res in zip(self._pending, results):
            enq = False
            if res["failed"]:
                self.failures += 1
                self.origins.add(child.get("origin"))
            elif self.is_new(res):
                self.queue.append(child)
                self.qres.append(res)
                self.add(res)
                enq = True
            self.history.append(dict(i=self.i, text=child["text"], origin=child.get("origin"),
                                     failed=bool(res["failed"]), defect_score=res["defect_score"], enqueued=enq))
            self.i += 1
            if self.i % 50 == 0:
                self.log(f"[cgt {self.name} rep-seed {self.seed}] {self.i}/{self.budget} "
                         f"TSR={self.failures / self.i:.3f}")
        self._pending = []
        self.seconds += time.time() - t0

    def result(self):
        return dict(guidance=self.name, seed=self.seed, tsr=self.failures / self.budget, n_failures=self.failures,
                    failed_origins=len(self.origins), queue_size=len(self.queue), seconds=self.seconds,
                    history=self.history)
