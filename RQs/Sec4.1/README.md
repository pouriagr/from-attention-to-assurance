# Section 4.1 (Transformer Attentions' Behavior Space) for the LLMs

Redoes every analysis of Section 4.1 (previously ViT and BERT) for Llama-3.2-1B, Qwen2.5-1.5B and Gemma-2-2B on
TruthfulQA, TriviaQA and RealToxicityPrompts, with the same procedure:

| Paper (ViT/BERT) | Here (LLMs) |
|---|---|
| 2,658 features (18 per head x 144 heads + 66 FlowChange pairs) | 18*L*H + L(L-1)/2: 9,336 / 6,426 / 4,069 |
| 10,000 training inputs, model mistakes | RQ2's judged profiling pool: 981 (TruthfulQA), 2,100 (TriviaQA, RTP); judge verdicts |
| information gain, top 80% of importance (158 / 354 features) | same (random forest, entropy criterion, as in the pipeline) |
| Fig. total_importance, number_of_attentions, layers_importance | `fig_total_importance_<dataset>`, `fig_number_of_attentions_<dataset>`, `fig_layers_importance` |
| selection in under one minute | measured |

DistClass uses the last prompt token in place of the class token (as stated in Sec. 4.5). No GPU is needed.

## Run

```bash
cd ~/Documents/Fathiyeh/experiments/RQs/Sec4.1
./run.sh                       # all 9 model x dataset pairs; or ./run.sh --model qwen2.5-1.5b --dataset truthfulqa
```

## Results (`results/`)

- `sec41_summary.md`, `table_sec41.tex`: features, selected (80%), count above the notebook threshold 0.00065, k,
  defect rates, time; top feature types, group order, most important layers, FlowChange share.
- Figures (PDF and PNG) in the original style.
- `sec41_<model>__<dataset>.json`: all numbers.

## Checks (`python check.py`, also run by `run.sh`) -> `results/check_report.md`

- **A. Data**: all 9 pairs present; profiling pool of the expected size and fully judged; judge scores not constant;
  defect rate not degenerate; feature count = 18*L*H + L(L-1)/2.
- **B. Reproducibility**: the pipeline's own fit selects exactly the same features; TruthfulQA agrees with RQ1's fit.
- **C. Current paper**: the TruthfulQA row of `tbl:llm_setup` in `llm_experiments.tex` (features, selected, k,
  defect rates) matches. Exit code 1 if any A-C check fails.
- **D. Previous paper**: each claim of the old Section 4.1 (impact most important; DistClass and Confidence next;
  token-weight q3/q4 notable; all types selected; counts follow importance; early layers less important; last two
  layers most important (BERT) or uniform (ViT); strong reduction; under one minute), tested on every pair. These
  show which sentences of Section 4.1 can stay and which must be rewritten for the LLMs.

## Rerun (8 Dec 2026)
Rerun of all 9 pairs (`sec41.py run`, `report`, `check.py`) on CPU in the desktop VM (Python 3.10, scikit-learn 1.7.2),
through a wrapper that stubs `torch` (only needed for feature extraction, not used here). Results in `results/` replace
the 6 Dec run; the previous files are kept outside this folder. Changes are small (selected features differ by at most
26 per pair, e.g. Qwen/TruthfulQA 2,857 -> 2,883) because the random-forest importances depend on the scikit-learn
version; Qwen's k is now 20 (was 40), consistent with Sec4.2. Selection times are 1.5-5.9 s on this machine.
check.py: 3 data checks fail only because the TruthfulQA selections now differ from tbl:llm_setup (RQ6.2-6.3) by 1-26 features.

## Charts in the form of the original figures (8 Dec 2026)
`python sec41_charts.py` (reads results/sec41_*.json) writes to the paper folder:
- `fig_sec41_types_main.pdf`: importance per feature type (summed over heads) and number of selected features per type,
  Llama-3.2-1B and Gemma-2-2B on TruthfulQA (old Figs. total_importance + number_of_attentions);
- `fig_sec41_layers_main.pdf`: importance per layer relative to an equal share vs relative depth (old layers_importance);
- appendix: `fig_sec41_types_{truthfulqa,triviaqa,rtp}.pdf` (all three models) and `fig_sec41_layers_all.pdf`.
PNG copies in results/. Colours as experiments/RQs/paper_figures/make_figures.py.
