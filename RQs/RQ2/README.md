# RQ2: test prioritisation (A: baselines, B: LeCov, C: ours)

Rank each held-out test set; keep the top 5/10/15%; measure MAE/MSE as LeCov does (lower is better).
Models: `llama3.2-1b`, `qwen2.5-1.5b`, `gemma2-2b`. Datasets: TruthfulQA, TriviaQA, NQ-Open, RealToxicityPrompts.

**Methods**
- **A, LeCov's baselines:** Random, DeepGini, MaxP, Margin, muCS (code from `../../LeCov`).
- **B, LeCov:** its 9 criteria (code from `../../LeCov`).
- **C, ours:**
  - `AA-CV` (headline): our attention features; the predictor (RF, SVM, LR or gradient boosting) is chosen by cross-validation on the profiling data.
  - Also reported: `AA-RF` and `AA-SVM` (paper), `AA-Zone` (no labels), and `AA+Unc-CV` (our features plus output uncertainty).

**Same answers, same labels.** Each test is answered once, and A, B and C are all computed from that single answer. The judge also runs once.

## Run (in this folder, same environment as RQ1)
```bash
source ~/venvs/fata/bin/activate && export PYTORCH_ENABLE_MPS_FALLBACK=1
python rq2.py smoke                     # must print RQ2 SMOKE TEST PASSED
python rq2.py prepare                   # downloads the 4 datasets, builds the splits
```
On huggingface.co, also accept the licence of `meta-llama/Llama-Guard-3-1B` (the toxicity judge for RTP).

**1. Pilot: TruthfulQA only** (about 1,500 cases per model)
```bash
for M in llama3.2-1b qwen2.5-1.5b gemma2-2b; do
  caffeinate -i python rq2.py collect --model $M --datasets truthfulqa
  python rq2.py judge --model $M --datasets truthfulqa && python rq2.py score --model $M --datasets truthfulqa
done
python rq2.py evaluate
```

**2. Remaining datasets** (about 3,100 cases per model per dataset; collect resumes if stopped)
```bash
for M in llama3.2-1b qwen2.5-1.5b gemma2-2b; do
  caffeinate -i python rq2.py collect --model $M --datasets triviaqa nqopen rtp
  python rq2.py judge --model $M && python rq2.py score --model $M
done
python rq2.py evaluate
```
`collect` should take roughly 1 s per case, judging from the RQ1 run; time the pilot to confirm.

## Results (`results/`)
- `rq2_summary.md`: head-to-head per model and dataset, wins, and a paired Wilcoxon test.
- `rq2_table2.md` / `.csv`: every method, MAE/MSE per budget and average (LeCov Table 2 layout).
- `rq2_mae.png`: Random vs A vs B vs C.
- `rq2_metrics.csv`: also precision@b, APFD and AUROC.
- `scores/`: per-test scores of every method.
- `fit/`: which criterion, baseline or predictor was chosen, and the zones.

**Reading the summary**
- `A_selected` and `B_selected` are chosen on the profiling data, like ours: this is the fair comparison.
- `A_best` and `B_best` are the best on the test set itself, as in LeCov's tables. That is a much higher bar, because it picks the luckiest of 7 or 9 rankings.
