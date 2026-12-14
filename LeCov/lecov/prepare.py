"""Builds identical manifests in both projects: profiling pool, held-out test set, test mutants,
RQ1 suites and RQ3 seeds. Same config + seed => same files."""
from __future__ import annotations

import random
from pathlib import Path

from .data import save_jsonl, split_cases
from .mutation import mutate_case, seed_queue_mutation


def prepare_manifests(cfg: dict, cases_by_dataset: dict, log=print):
    out = Path(cfg["output_dir"]) / "manifests"
    for name, cases in cases_by_dataset.items():
        for rep in range(cfg["n_split_repeats"]):
            seed = cfg["seed"] + rep
            rng = random.Random(seed)
            profile, test = split_cases(cases, cfg["datasets"][name], cfg["split"], seed)
            pool = []
            for c in profile:
                pool.append(dict(c, role="profile"))
                for j in range(cfg["split"]["mutants_per_profile_seed"]):
                    pool.append(dict(mutate_case(c, rng, f"{c['id']}-pm{j}"), role="profile"))
            d = out / name / f"rep{rep}"
            save_jsonl(pool, d / "profile.jsonl")
            save_jsonl([dict(c, role="test") for c in test], d / "test.jsonl")
            save_jsonl([dict(mutate_case(c, rng, f"{c['id']}-tm{j}"), role="test-mut")
                        for c in test for j in range(cfg["split"]["mutants_per_test_seed"])], d / "test_mut.jsonl")
            save_jsonl(test[: cfg["rq3"]["n_initial_seeds"]], d / "rq3_seeds.jsonl")
            if name == cfg["rq1"]["dataset"] and rep == 0:
                rq1_suites(cfg, test, d / "rq1")
        log(f"[prepare] {name}: {len(cases)} cases")


def rq1_suites(cfg, test, d: Path):
    """LeCov RQ1: 100 seeds from 1, 2, 3 or all categories -> 1,000 mutants per suite."""
    r1 = cfg["rq1"]
    by_cat = {}
    for c in test:
        by_cat.setdefault(c["cls"], []).append(c)
    by_size = sorted(by_cat, key=lambda k: -len(by_cat[k]))
    for rep in range(r1["repeats"]):
        rng = random.Random(1000 + rep)
        for nc in r1["category_counts"]:
            if nc == "all":
                chosen = list(by_cat)
                seeds = [rng.choice(by_cat[k]) for k in chosen]
            else:
                start = rep % max(1, len(by_size) - nc + 1)
                chosen = by_size[start:start + int(nc)]
                seeds = []
            pool = [c for k in chosen for c in by_cat[k]]
            seeds += [rng.choice(pool) for _ in range(max(0, r1["n_seeds"] - len(seeds)))]
            tests = seed_queue_mutation(seeds, r1["n_tests"], rng, f"rq1-{nc}-{rep}")
            save_jsonl([dict(t, role=f"rq1-{nc}-{rep}") for t in tests], d / f"cat{nc}_rep{rep}.jsonl")
