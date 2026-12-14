# Section 4.3: coverage criteria (KS test) and comparison with the state of the art (RQ1-RQ3)

All zone-based results use the clipped normalization of paper Sec. 3.2 (robust z-scores clipped to [-10, 10]),
now part of the pipeline: `llm/assurance/zones.py` (`_scale`) with `clip: 10` in
`RQ2/config.yaml` and `RQ1/config.yaml` (`assurance`). No model is run again for the KS test, RQ1 or RQ2: the stored
answers, verdicts and attention data are reused.

| Part | Script | Output | Where it runs |
|---|---|---|---|
| KS test (paper's Sec. 4.3 experiment), ours + LeCov, 3 LLMs x 3 datasets | `ks43.py analyze`, `ks43.py report` (wraps `../KS_compare/ks_compare.py`) | `results/ks/` (`summary.md`, `ks_*.csv`, `suites_*.npz`) | CPU |
| KS figure for the paper (TruthfulQA, 3 models x NCC/BCC/ECC) | `make_fig_ks.py` | `fig_ks_coverage_llm.pdf` | CPU |
| RQ1 (clipped) | `../RQ1/rq1.py coverage/analyze`, `../RQ1/rq1_sampled.py coverage/analyze` | `../RQ1/results/` (previous files kept outside the repo) | CPU |
| RQ2 (unchanged results, as the authors asked) | `make_fig_rq2.py` | `fig_llm_rq2_auroc.pdf` (simpler figure) | CPU |
| RQ3 (clipped, 3 datasets, 5 repeats) | `rq3_clip.py check/run/evaluate`, `run_rq3_all.sh` | `results/rq3/` | GPU (Mac) |

## Results so far
- **KS test:** KS p < 1e-10 for every criterion, model and dataset, but 19-20 of 20 random areas of the same size are
  significant too, so the KS p-value alone is not informative (the suites overlap heavily). Error lift (inside - outside):
  not significant in 13/15 cases; Gemma-2-2B/TruthfulQA: ECC +11.1 points (p = 0.007), BCC -5.2 points (p = 0.047).
  LeCov's novel-coverage areas: mean lift per pair -0.09 to +0.08; our ECC above LeCov's best criterion (post hoc) in 0/9.
- **RQ1 (clipped):** LeCov's design: BCC/NCC/ECC rho 0.84-0.97 (p < 0.01); ZC/OZC higher with all categories but only
  Gemma ZC significant. Finer design: all five measures rise (rho 0.93-0.99 and 0.83-0.94), no significant drops.
- **RQ2 (unchanged):** AA-CV AUROC 0.77-0.83 vs <= 0.60 for LeCov's best criterion and the best baseline (post hoc).
  Caveat (yellow in the paper): LeCov's signals in a trained classifier reached 0.78/0.77/0.83 in the 6 Dec check.
- **RQ3:** waiting for the Mac run (`./run_rq3_all.sh`, ~2-3 days, resumable). The paper shows the old 2-repeat
  TruthfulQA results in yellow as preliminary.

## RQ3 on the Mac
```bash
cd ~/Documents/Fathiyeh/experiments/RQs/Sec4.3
./run_rq3_all.sh                  # or: MODELS="llama3.2-1b" ./run_rq3_all.sh
```
Headline fixed before the run: AA-Risk vs LeCov (mean of criteria, IHNC) and Random, TSR, paired Wilcoxon over the
model-dataset pairs. `rq3_clip.py check` (CPU) was run for Llama/TruthfulQA (k = 40, hgb, threshold 0.034) and
Gemma/RTP (k = 40, svm, threshold 0.082).

## RQ3 v2 (11 Dec): LeCov's design + fair scheduling -- supersedes run_rq3_all.sh
Why: our old RQ3 seeded only with questions the model answers correctly; a mutant of such a question fails 7-29%
of the time (RQ2 data), a mutant of a failing question 66-84%. LeCov's Random baseline (25-61% TSR) shows it seeds
with all questions. v2 (`rq3_v2.py`, fixed before running):
- seeds: 30 random held-out questions per repeat (passing or failing); literal DeQueue; refill from seeds when empty;
- Algorithm-1 guidances: Random, KMAC, KKAC, IHNC, KMEC, AA-Zone, AA-Risk;
- scheduled: Ours-Risk-Sched (enqueue risk >= tau, mutate the riskiest queued test) and LeCov-IHNC-Sched
  (enqueue new IHNC coverage, mutate the test with the largest coverage gain);
- headline: Ours-Risk-Sched vs LeCov (best/mean) and Random, TSR, Wilcoxon over pairs; secondary: new defects
  (from seeds that passed), distinct seeds with a failure. 5 repeats, budget 300, clipping on.
Checks (CPU): `python rq3_v2.py smoke` passes; real-data check for Llama/TruthfulQA (fit, 30 seeds, risk of failing
seeds 0.42 vs passing 0.13).
Run on the Mac: `./run_rq3_v2.sh` (~3 days, resumable) -> `results/rq3_v2/`; then `python rq3_v2.py evaluate`.
- **Reduced (11 Dec, authors' request, before any run):** 5 guidances (Random, IHNC, AA-Zone, LeCov-IHNC-Sched,
  Ours-Risk-Sched), 20 seeds, budget 60, 3 repeats, rounds of 20, all repeats advance together.
  ~30-40 min per model-dataset pair, ~5 h in total. Headline unchanged.

### RQ3 v2 results (run on the Mac, 12 Dec; `results/rq3_v2/`, figure `make_fig_rq3.py`)
Mean TSR over 9 model-dataset pairs (3 repeats each): AA-Zone 35.8%, Ours-Risk-Sched (headline) 34.1%, Random 33.1%,
LeCov IHNC 29.4%, LeCov IHNC scheduled 27.6%. One-sided Wilcoxon over the 9 pairs: AA-Zone > both LeCov variants 9/9
(p = 0.002), > Random 7/9 (p = 0.008); Ours-Risk-Sched > LeCov IHNC 7/9 (p = 0.02), > LeCov scheduled 9/9 (p = 0.002),
> Random 5/9 (p = 0.39). LeCov below Random in 9/9. New defects per run 4.8-5.7 (small differences).
Paper: RQ3 paragraph, Table tbl:llm_rq3 and Fig. fig:llm_rq3 replaced (green); threats updated.

## Round 23 (13 Dec)
- **RQ1 on all 9 pairs**: `rq1_all.py score|report` (reuses `RQ2/rq2.py score`; k = 20 zones; AA+Unc-CV skipped),
  `make_fig_rq1_auroc_all.py` -> `fig_llm_rq1_auroc_all.pdf`. Results `results/rq1_all/` (`rq1_summary.md`).
  AA-CV AUROC 0.77-0.84 (mean 0.81) vs best LeCov criterion 0.44-0.67 (0.58), best uncertainty baseline 0.45-0.63 (0.55),
  Random 0.48-0.56; AA-CV better in 9/9 pairs against each (Wilcoxon p = 0.002).
- **KS option (a)**: `ks43.py analyze --radius-q 0.95` (zone radius = 95th percentile of member distances; new optional
  `assurance.radius_quantile` in zones.py, default unchanged). Results `results/ks_q95/`. ECC lift significant and
  positive in 2/9 pairs only (Llama and Gemma on TruthfulQA), below LeCov's best lift in every pair -> option (b):
  the KS analysis moved to Appendix C. (`results/ks_q90/` is a partial run of the 90th percentile, not used.)

## Round 29 (13 Dec): recheck of RQ3 and of the LeCov implementation
- Loop = LeCov Algorithm 1 (literal DeQueue; failing mutant -> defect set; passing mutant enqueued on new coverage).
  Refill of an empty queue with the seeds is our choice (LeCov is silent).
- Share of passing mutants enqueued (from results/rq3_v2/runs/*.json histories): IHNC 99%, IHNC-Sched 99%,
  Risk-Sched 69%, Random 50%, AA-Zone 33%. Mean refills: AA-Zone 2.0, Random 2.0, Risk 1.7, IHNC 1.2.
  Spearman(refills, TSR) over runs = 0.39 (p = 2.5e-6): TSR mostly reflects re-mutation of failing seeds.
- IHNC coverage on RQ2 records (1,000 inputs): IHNC_0 (q 0.999) 45-55% of neurons; IHNC_1 (q 0.99) 85-97%
  (LeCov reports 72-99%); with either, 90-97% of late tests still add new coverage -> IHNC enqueues ~everything.
- New defects per run (mean over 9 pairs): AA-Zone 5.6, Risk 5.7, IHNC 5.3, IHNC-Sched 4.8, Random 5.0;
  one-sided Wilcoxon over pairs p = 0.11-0.29 (no significant difference).

## RQ3 v3 results (run on the Mac 14 Dec, 00:26-03:53; results/rq3_v3/)
Passing seeds only, Random / LeCov IHNC / AA-Zone, 20 seeds, 60 mutants, 3 repeats, 9 pairs (81 runs).
New defects per run (mean over pairs): Random 7.56, IHNC 8.19, AA-Zone 7.33; TSR 12.6 / 13.6 / 12.2%.
Headline fixed in advance (AA-Zone > IHNC and > Random): NOT supported (1/9, p = 0.95; 4/9, p = 0.75).
IHNC > Random 6/9 (p = 0.16); IHNC > AA-Zone 7/9 (p = 0.06); Friedman p = 0.15. Enqueue rates: IHNC 1.00, Random 0.47,
AA-Zone 0.29. SD between repeats 2.8 new defects. Figure: make_fig_rq3_v3.py -> fig_llm_rq3_newdef.pdf.
