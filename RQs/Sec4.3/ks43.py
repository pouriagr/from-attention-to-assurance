"""Sec. 4.3, KS test of the coverage criteria, rerun with the clipped normalization (paper Sec. 3.2).

Same experiment and code as ../KS_compare/ks_compare.py (analyze + report): zones fitted on RQ2's profiling pool;
1,000 suites of 1,000 held-out tests (RQ2 test questions + 2 mutants each), drawn without replacement; KS test of
the per-suite overall error vs the error inside each criterion's area; control = same KS test on 20 random areas of
the same size; lift = error inside - error outside the area, 95% bootstrap CI, Fisher's exact test; our NCC/BCC/ECC
and LeCov's nine criteria. Only change: the pipeline now clips the robust z-scores to [-10, 10]
(RQ2/config.yaml assurance.clip = 10). The stored model answers, verdicts and attention data are reused.

    python ks43.py analyze [--model M] [--dataset D]
    python ks43.py report
Results: results/ks/ (same files as KS_compare/results).
"""
import argparse, importlib.util, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ks_compare", HERE.parent / "KS_compare" / "ks_compare.py")
K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K)
K.RESULTS = HERE / "results" / "ks"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["analyze", "report"])
    ap.add_argument("--radius-q", type=float, default=None)
    ap.add_argument("--model", nargs="*", default=K.MODELS); ap.add_argument("--dataset", nargs="*", default=K.DATASETS)
    a = ap.parse_args()
    rq2 = K._rq2(); cfg = rq2.load_cfg()
    assert cfg["assurance"].get("clip") == 10, "clipping must be on (RQ2/config.yaml assurance.clip)"
    if a.radius_q:                       # option (a): zone radius = quantile of member distances
        cfg["assurance"] = dict(cfg["assurance"], radius_quantile=a.radius_q)
        K.RESULTS = HERE / "results" / f"ks_q{int(round(a.radius_q * 100))}"
    if a.stage == "analyze":
        for m in a.model:
            K.analyze(cfg, rq2, m, a.dataset)
    else:
        K.report()
