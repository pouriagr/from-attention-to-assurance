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
from assurance import experiments as E  # noqa: E402
from assurance.judges import Oracle  # noqa: E402
from assurance.prepare import prepare_manifests  # noqa: E402


def main():
    out = ROOT / "runs_smoke"
    shutil.rmtree(out, ignore_errors=True)
    cfg = tiny.small_config(yaml.safe_load(open(ROOT / "config.yaml")), out)
    cfg["assurance"] = dict(cfg["assurance"], elbow_k_grid=[2, 3, 4, 6, 8])
    cfg["evaluate"] = dict(n_suites=200, suite_size=40, n_bootstrap=300)
    data = tiny.datasets()
    prepare_manifests(cfg, data)
    tok = tiny.tokenizer()
    res = out / "results"
    for mname, arch in (("tiny-llama", "llama"), ("tiny-qwen2", "qwen2")):
        ctx = E.Context(cfg, mname, tiny.model(len(tok), arch), tok, oracle=None)
        L, H = ctx.n_layers, ctx.n_heads
        for d in data:
            store = E.collect(ctx, d, 0)
            E.judge(cfg, store, Oracle(cfg["judges"], stub=tiny.judge))
            a = store.arrays(next(iter(store.meta)))
            assert a["tabs"].shape == (18 * L * H + L * (L - 1) // 2,) and np.isfinite(a["tabs"]).all()
            ev = E.evaluate(cfg, *E.open_store(cfg, mname, d, 0), mname, d, 0)
            assert {"Assurance-RF", "Assurance-SVM", "DeepGini"} <= set(ev["error_prediction"])
            E.save_json(ev, res / "evaluate" / f"{mname}_{d}_rep0.json")
        (res / "coverage").mkdir(parents=True, exist_ok=True)
        E.coverage(cfg, E.open_store(cfg, mname, "truthfulqa", 0)[0], mname).to_csv(res / "coverage" / f"{mname}.csv", index=False)
        (res / "rank").mkdir(parents=True, exist_ok=True)
        df = pd.concat(E.rank(cfg, E.open_store(cfg, mname, d, 0)[0], mname, d, 0) for d in data)
        assert {"Random", "AA-RF", "AA-SVM", "AA-Zone"} <= set(df.method)
        df.to_csv(res / "rank" / f"{mname}.csv", index=False)
        if arch == "llama":
            ctx.oracle = Oracle(cfg["judges"], stub=tiny.judge)
            r = E.cgt(cfg, ctx, E.open_store(cfg, mname, "truthfulqa", 0)[0], "truthfulqa", 0)
            assert len(r) == 3 and all(0 <= x["tsr"] <= 1 for x in r)
            E.save_json(r, res / "cgt" / f"{mname}_truthfulqa_rep0.json")
        print(f"[smoke] {mname}: ok")
    E.tables(out)
    print(pd.read_csv(res / "coverage_areas.csv")[["model", "dataset", "criterion", "n", "fisher_p", "ks_p"]].head(6).to_string())
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
