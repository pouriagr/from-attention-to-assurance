# KS experiment on 3 LLMs x 3 datasets, our criteria vs LeCov

The paper's Sec. 4.3 experiment (notebook_analysis/model_training.ipynb, cells 26-30), with the setup kept:
zones fitted on profiling data; 1,000 test suites of 1,000 held-out tests drawn without replacement; per suite
the overall error (Sample Error) and the error inside each criterion's area (Coverage Error); `ks_2samp`; KDE figure.

- **Models**: Llama-3.2-1B, Qwen2.5-1.5B, Gemma-2-2B. **Datasets**: TruthfulQA, TriviaQA, RealToxicityPrompts.
- **Data**: RQ2's splits. Profiling = RQ2 profile; held-out pool = RQ2 test questions + 2 mutants of each
  (TruthfulQA 1,470 tests; TriviaQA and RTP 3,000). Error = judge verdict as in RQ2 (truth judge; Llama Guard for RTP).
- **Our areas**: NCC, BCC, ECC. NCC and BCC need a category per input, which only TruthfulQA has, so TriviaQA and
  RTP have ECC only.
- **LeCov's areas**: for each of its 9 criteria, the tests that cover a cell no profiling test covers or fall outside
  the profiling bounds (the same notion as ECC: behaviour the profiling data did not reach).

## Comparison rule (fixed before the run)

Lift = error inside the area - error outside it, with a 95% bootstrap interval and Fisher's exact test. Our ECC is
compared with every LeCov criterion on the lift; all models, datasets and criteria are reported. The paper's KS
p-value is reported too, next to a control: the same KS test on 20 random areas of the same size. In a preview
(Qwen, TruthfulQA test questions only) every area, LeCov's and the random ones included, had KS p < 0.05, so the KS
p-value alone cannot show that a criterion works or that one method is better.

## Run

```bash
cd ~/Documents/Fathiyeh/experiments/RQs/KS_compare
./run_all.sh                     # or ./run_all.sh qwen2.5-1.5b
```
Per model: ~5,100 new tests each for TriviaQA and RTP (RQ2's profile + test, plus held-out mutants) and 980 for
TruthfulQA; then the judges. Roughly 4-5 h per model. The model and the judges never share memory (separate steps).
The RQ2 data collected for TriviaQA and RTP also lets you run RQ2/RQ3 on those datasets later.

## Results (`results/`)

- `summary.md`: (1) our criteria as in the paper (KS D/p, control, lift, Fisher); (2) our ECC vs LeCov, per model and
  dataset; (3) every area. LaTeX: `table_ours.tex`, `table_ecc_vs_lecov.tex`.
- `fig_ks_ours.pdf`: the paper's figure (rows: models; columns: TruthfulQA NCC/BCC/ECC, TriviaQA ECC, RTP ECC).
- `fig_lift_vs_lecov.pdf`: lift with 95% CI of every area, ours vs LeCov, per model and dataset.
