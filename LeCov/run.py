"""python run.py {prepare|collect|judge|rq1|rq2|rq3|tables} [--model M] [--datasets D ...]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lecov import experiments as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "collect", "judge", "rq1", "rq2", "rq3", "tables"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--reps", nargs="*", type=int)
    ap.add_argument("--no-judge", action="store_true", help="collect without a judge; run 'judge' afterwards")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = Path(cfg["output_dir"])
    datasets = a.datasets or list(cfg["datasets"])
    reps = a.reps if a.reps is not None else list(range(cfg["n_split_repeats"]))

    if a.stage == "prepare":
        from lecov.data import load_dataset_cases
        from lecov.prepare import prepare_manifests
        prepare_manifests(cfg, {d: load_dataset_cases(d, cfg["datasets"][d]) for d in datasets})
    elif a.stage in ("collect", "rq3"):
        from lecov.judges import Oracle
        from lecov.models import load_causal_lm
        m = cfg["models"][a.model]
        model, tok = load_causal_lm(m["hf_id"], m.get("dtype", cfg["dtype"]), cfg["device"])
        oracle = None if (a.no_judge and a.stage == "collect") else Oracle(cfg["judges"], cfg["device"])
        ctx = E.Context(cfg, a.model, model, tok, oracle)
        for d in datasets:
            for rep in reps:
                if a.stage == "collect":
                    E.collect(ctx, d, rep, ("profile", "test", "rq1") if rep == 0 else ("profile", "test"))
                else:
                    store, _ = E.open_store(cfg, a.model, d, rep)
                    E.save_json(E.rq3(cfg, ctx, store, d, rep), out / "results" / "rq3" / f"{a.model}_{d}_rep{rep}.json")
    elif a.stage == "judge":
        from lecov.judges import Oracle
        oracle = Oracle(cfg["judges"], cfg["device"])
        for d in datasets:
            for rep in reps:
                E.judge(cfg, E.open_store(cfg, a.model, d, rep)[0], oracle)
    elif a.stage == "rq1":
        store, n = E.open_store(cfg, a.model, cfg["rq1"]["dataset"], 0)
        (out / "results" / "rq1").mkdir(parents=True, exist_ok=True)
        E.rq1(cfg, store, n, a.model).to_csv(out / "results" / "rq1" / f"{a.model}.csv", index=False)
    elif a.stage == "rq2":
        df = pd.concat(E.rq2(cfg, *E.open_store(cfg, a.model, d, rep), a.model, d, rep) for d in datasets for rep in reps)
        (out / "results" / "rq2").mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "results" / "rq2" / f"{a.model}.csv", index=False)
    elif a.stage == "tables":
        E.tables(out)


if __name__ == "__main__":
    main()
