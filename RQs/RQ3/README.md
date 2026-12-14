# RQ3: coverage-guided testing (Random vs LeCov vs ours)

LeCov's Algorithm 1: take a test from the queue, mutate it, ask the model, judge the answer.
A failing mutant counts as a found defect. A passing mutant is kept as a new seed only if the guidance says so.
Metric: **test success rate (TSR)** = failing mutants / budget. Higher is better.

Every guidance uses the same seeds, mutations, budget and judge; only the "keep this mutant?" rule differs.

| Group | Guidance | Keeps a passing mutant when |
|---|---|---|
| Baseline | `Random` | a coin flip says so (LeCov's ablation) |
| LeCov | `KMAC`, `KKAC`, `IHNC`, `KMEC` | it reaches new coverage (the four criteria in LeCov's Fig. 2) |
| Ours | `AA-Zone` | it lands in a new zone/category cell (paper's BCC/NCC/ECC) |
| Ours | `AA-Risk` (**headline**) | our error predictor rates it as close to failing |
| Ours | `AA-Risk+Sched` | as `AA-Risk`, and riskier queued tests are mutated more often |

`AA-Risk+Sched` also changes which test is mutated next, so it is an extension, reported separately.

## Run (in this folder, same environment as RQ1/RQ2)

RQ3 reuses RQ2's profiling data and settings, so RQ2's `collect` and `judge` must be done for the model and dataset.
TruthfulQA is ready for all three models.

```bash
source ~/venvs/fata/bin/activate && export PYTORCH_ENABLE_MPS_FALLBACK=1
python rq3.py smoke                       # must print RQ3 SMOKE TEST PASSED
python rq3.py memcheck --model llama3.2-1b   # optional, 2-3 min: shows why the old loop was slow
for M in llama3.2-1b qwen2.5-1.5b gemma2-2b; do
  caffeinate -i python rq3.py run --model $M        # TruthfulQA by default
done
python rq3.py evaluate
```

- **Why it runs in rounds:** the model under test and the 7B judge (13.5 GB) do not fit in GPU memory together on a
  24 GB Mac. Loaded together, macOS swaps and one mutant took about 108 s (one Random run: 10 hours). Now all 16 runs
  (8 guidances x 2 repeats) advance together, 30 mutants per round: answer them all with only the model loaded, then
  judge them all with only the judge loaded. About 10 rounds per model, so 10 swaps instead of one per mutant.
- **Same algorithm:** seeds, mutations, rotation through the queue and the enqueue rules are LeCov's Algorithm 1.
  The one difference: a mutant kept as a seed can be picked from the next round on, not from the next step.
  This is the same for every guidance. `--batch 1` gives LeCov's loop exactly (`cgt_batched.py`, checked against
  `lecov/cgt.py`), but it needs a machine where both models fit.
- **Time:** about 1 s to answer and about 1 s to judge each distinct mutant; check the `s/mutant` log lines of the
  first round. Mutants shared by several guidances are run once.
- **Setup (CPU, before the first round):** fits LeCov and our zones on RQ2's profiling pool. The first time takes a
  few minutes per model (the class-weighted gradient boosting is slow to bin 3-4k features); the result is saved
  in `results/fit/<model>__<dataset>.pkl` and reused. The predictor is RQ2's cross-validated choice.
- **Resume:** rerun the same command. Finished runs are kept. An interrupted round is replayed from the stored
  answers and verdicts, so only new mutants cost time.
- **Old results:** runs made with the old loop (no `batch` field) are kept in the file but not used by `evaluate`.
- **Other datasets:** finish RQ2 step 2 for them, then `python rq3.py run --model $M --datasets triviaqa nqopen rtp`.
- **More repeats or criteria:** edit `config.yaml` (`repeats`, `guidance.lecov`) and rerun; only new runs execute.

## Results (`results/`)

- `rq3_summary.md`: TSR per model and dataset, wins, and a paired Wilcoxon test (needs 6+ model-dataset pairs).
- `rq3_tsr.png`: Random vs LeCov vs ours.
- `rq3_tsr.csv`: every run, including `failed_seeds` (distinct seeds with a failing mutant; shows whether a high TSR comes from many seeds or from hammering a few).
- `runs/`: full history of every run (each mutant, its verdict, whether it was kept).
- `fit/`: seeds used, risk threshold, chosen predictor.

## Choices where LeCov's paper is silent

- **Seeds and budget:** 30 seeds and 300 mutants (1:10, as in LeCov's RQ1).
- **Seeds are passing tests:** held-out questions the model answers correctly, so a failure is one the testing found. Set `seeds: all` to change.
- **Rounds:** 30 mutants per round (see Run). With 30 seeds, the first round mutates each seed once, as the
  sequential loop does.
- **Queue:** the next test is taken in rotation and stays in the queue. Removing it, as a literal DEQUEUE would, empties the queue early.
- **AutoDAN and GCG** (LeCov's attack baselines) are not included.
