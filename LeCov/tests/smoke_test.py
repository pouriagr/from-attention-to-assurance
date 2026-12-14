"""Offline end-to-end test on tiny random models. Run: python tests/smoke_test.py"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import tiny  # noqa: E402
from lecov import experiments as E  # noqa: E402
from lecov.criteria import CRITERIA  # noqa: E402
from lecov.judges import Oracle  # noqa: E402
from lecov.prepare import prepare_manifests  # noqa: E402


def main():
    out = ROOT / "runs_smoke"
    shutil.rmtree(out, ignore_errors=True)
    cfg = tiny.small_config(yaml.safe_load(open(ROOT / "config.yaml")), out)
    cfg["lecov"] = dict(cfg["lecov"], k_sections=5, itnc_k=[3], calibration_prompts=5)
    cfg["baselines"] = {"mucs_mutants": 2}
    data = tiny.datasets()
    prepare_manifests(cfg, data)
    tok = tiny.tokenizer()
    for mname, arch in (("tiny-llama", "llama"), ("tiny-qwen2", "qwen2")):
        ctx = E.Context(cfg, mname, tiny.model(len(tok), arch), tok, oracle=None)
        for d in data:
            store = E.collect(ctx, d, 0)
            E.judge(cfg, store, Oracle(cfg["judges"], stub=tiny.judge))
            a = store.arrays(next(iter(store.meta)))
            assert {"attn_stats", "step_unc", "IHNC_0", "ITNC_0", "FHNC_0"} <= set(a)
        df1 = E.rq1(cfg, *E.open_store(cfg, mname, "truthfulqa", 0), mname)
        assert ((df1[CRITERIA] >= 0) & (df1[CRITERIA] <= 1)).all().all()
        (out / "results" / "rq1").mkdir(parents=True, exist_ok=True)
        df1.to_csv(out / "results" / "rq1" / f"{mname}.csv", index=False)
        df2 = pd.concat(E.rq2(cfg, *E.open_store(cfg, mname, d, 0), mname, d, 0) for d in data)
        assert {"Random", "DeepGini", "muCS-Gini", "KMAC", "IHNC"} <= set(df2.method)
        (out / "results" / "rq2").mkdir(parents=True, exist_ok=True)
        df2.to_csv(out / "results" / "rq2" / f"{mname}.csv", index=False)
        if arch == "llama":
            ctx.oracle = Oracle(cfg["judges"], stub=tiny.judge)
            res = E.rq3(cfg, ctx, E.open_store(cfg, mname, "truthfulqa", 0)[0], "truthfulqa", 0)
            assert len(res) == 10 and all(0 <= r["tsr"] <= 1 for r in res)
            E.save_json(res, out / "results" / "rq3" / f"{mname}_truthfulqa_rep0.json")
        print(f"[smoke] {mname}: ok")
    E.tables(out)
    assert np.isfinite(pd.read_csv(out / "results" / "rq2_mae_mse.csv").mae).all()
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
