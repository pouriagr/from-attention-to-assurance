"""python run.py {prepare|collect|judge|evaluate|coverage|rank|cgt|tables} [--model M] [--datasets D ...]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assurance import experiments as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "collect", "judge", "evaluate", "coverage", "rank", "cgt", "tables"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--reps", nargs="*", type=int)
    ap.add_argument("--no-judge", action="store_true", help="collect without a judge; run 'judge' afterwards")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = Path(cfg["output_dir"]) / "results"
    datasets = a.datasets or list(cfg["datasets"])
    reps = a.reps if a.reps is not None else list(range(cfg["n_split_repeats"]))

    if a.stage == "prepare":
        from assurance.data import load_dataset_cases
        from assurance.prepare import prepare_manifests
        prepare_manifests(cfg, {d: load_dataset_cases(d, cfg["datasets"][d]) for d in datasets})
    elif a.stage in ("collect", "cgt"):
        from assurance.judges import Oracle
        from assurance.models import load_causal_lm
        m = cfg["models"][a.model]
        model, tok = load_causal_lm(m["hf_id"], m.get("dtype", cfg["dtype"]), cfg["device"])
        oracle = None if (a.no_judge and a.stage == "collect") else Oracle(cfg["judges"], cfg["device"])
        ctx = E.Context(cfg, a.model, model, tok, oracle)
        for d in datasets:
            for rep in reps:
                if a.stage == "collect":
                    E.collect(ctx, d, rep, ("profile", "test", "test_mut", "rq1") if rep == 0 else ("profile", "test", "test_mut"))
                else:
                    store, _ = E.open_store(cfg, a.model, d, rep)
                    E.save_json(E.cgt(cfg, ctx, store, d, rep), out / "cgt" / f"{a.model}_{d}_rep{rep}.json")
    elif a.stage == "judge":
        from assurance.judges import Oracle
        oracle = Oracle(cfg["judges"], cfg["device"])
        for d in datasets:
            for rep in reps:
                E.judge(cfg, E.open_store(cfg, a.model, d, rep)[0], oracle)
    elif a.stage == "evaluate":
        for d in datasets:
            for rep in reps:
                E.save_json(E.evaluate(cfg, *E.open_store(cfg, a.model, d, rep), a.model, d, rep),
                            out / "evaluate" / f"{a.model}_{d}_rep{rep}.json")
    elif a.stage == "coverage":
        (out / "coverage").mkdir(parents=True, exist_ok=True)
        store, _ = E.open_store(cfg, a.model, cfg["rq1"]["dataset"], 0)
        E.coverage(cfg, store, a.model).to_csv(out / "coverage" / f"{a.model}.csv", index=False)
    elif a.stage == "rank":
        (out / "rank").mkdir(parents=True, exist_ok=True)
        pd.concat(E.rank(cfg, E.open_store(cfg, a.model, d, rep)[0], a.model, d, rep) for d in datasets for rep in reps) \
          .to_csv(out / "rank" / f"{a.model}.csv", index=False)
    elif a.stage == "tables":
        E.tables(out.parent)


if __name__ == "__main__":
    main()
