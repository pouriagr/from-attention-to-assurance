"""Sec. 4.3 / RQ3 (coverage-guided testing), rerun with the clipped normalization on 3 LLMs x 3 datasets.

Same algorithm and code as ../RQ3/rq3.py (LeCov's Algorithm 1, batched rounds; Random, LeCov KMAC/KKAC/IHNC/KMEC,
ours AA-Zone/AA-Risk/AA-Risk+Sched). Changes, all fixed BEFORE this run:
  - clipped robust z-scores (RQ2/config.yaml assurance.clip = 10), as in the paper's Sec. 3.2;
  - 5 repeats instead of 2; all three datasets (RQ2's TriviaQA and RTP data are collected and judged);
  - results in ./results/rq3 (the old, unclipped runs in ../RQ3/results are not mixed in).
Headline comparison, fixed in advance (as in rq3.py): AA-Risk vs LeCov (mean of its criteria, and IHNC) and Random,
test success rate (TSR), paired Wilcoxon over model-dataset pairs. All guidances are reported.
Model answers and verdicts already stored in ../RQ3/runs are reused (a mutant is answered and judged only once).

    python rq3_clip.py check --model M --dataset D     # CPU only: fits LeCov and our method, prints k, threshold
    python rq3_clip.py run --model M --datasets D ...  # GPU (Mac): model under test + judge
    python rq3_clip.py evaluate                        # CPU
"""
import argparse, importlib.util, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "rq3"
spec = importlib.util.spec_from_file_location("rq3", HERE.parent / "RQ3" / "rq3.py")
R3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(R3)
REPEATS = 5

def cfg_():
    cfg = R3.load_cfg()
    assert cfg["assurance"].get("clip") == 10, "clipping must be on (RQ2/config.yaml assurance.clip)"
    cfg["rq3"]["repeats"] = REPEATS
    return cfg

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["check", "run", "evaluate"])
    ap.add_argument("--model"); ap.add_argument("--dataset", default="truthfulqa")
    ap.add_argument("--datasets", nargs="*", default=["truthfulqa"])
    a = ap.parse_args(); cfg = cfg_()
    if a.stage == "check":
        cfg2 = dict(cfg, output_dir=cfg["rq2_runs"])
        t0 = time.time()
        lecov, aa, risk_fn, tau = R3.fit(cfg, R3.rq2.store_of(cfg2, a.model, a.dataset))
        print(f"[check] {a.model}/{a.dataset}: zones k={aa.k}, selected {len(aa.selected)}, predictor "
              f"{getattr(aa, 'cv_choice', None)}, risk threshold {tau:.3f}, {time.time() - t0:.0f} s")
    elif a.stage == "run":
        R3.run(cfg, a.model, a.datasets, results=RES)
    else:
        R3.evaluate(cfg, RES)
