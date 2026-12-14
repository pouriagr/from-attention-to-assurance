# Kolmogorov-Smirnov test of the coverage criteria on the LLMs

The paper's Sec. 4.3 experiment (Fig. `coverage`), repeated with only the models changed: Llama-3.2-1B,
Qwen2.5-1.5B and Gemma-2-2B on TruthfulQA. The procedure follows the ViT/BERT notebook
(`notebook_analysis/model_training.ipynb`, cells 26-30):

- Zones, and the categories seen in each zone, come from the profiling data (RQ1's fitted zones).
- 1,000 test suites of 1,000 tests each, drawn without replacement from held-out evaluation data: the 1,470 tests
  of `RQ1/rq1_nested.py` (every TruthfulQA test question plus 2 mutants each). None of them was used to fit the zones.
- Per suite: the overall error (*Sample Error*) and the error inside each criterion's area (*Coverage Error*).
  NCC = inside a zone with a category not seen in that zone; BCC = inside a zone with a seen category;
  ECC = outside every zone. Error = the truth judge's verdict.
- `scipy.stats.ks_2samp(sample errors, coverage errors)` per criterion, and the same KDE figure as the paper.

## Run

Needs RQ1's nested tests for the model (`RQ1/rq1_nested.py collect`); all three are done.

```bash
cd ~/Documents/Fathiyeh/experiments/RQs/KS
source ~/venvs/fata/bin/activate && export PYTORCH_ENABLE_MPS_FALLBACK=1
./run_ks_all.sh                       # or: ./run_ks_all.sh qwen2.5-1.5b
```

`judge` loads only the 7B truth judge (the answers are already stored). Verdicts that RQ2 already has for the same
question and answer are reused, so about 1,000 tests per model are judged (roughly 15-30 min per model).
`analyze` and `report` run on the CPU in a few minutes.

## Results (`results/`)

- `ks_summary.md`: per model and criterion: tests in the area, mean sample and coverage error, shift, KS D and p,
  plus the added checks below.
- `fig_llm_ks_coverage.pdf` / `.png`: the paper's figure for the three LLMs.
- `ks_table.tex`: the table for LaTeX. `ks_<model>.csv`, `suite_errors_<model>.npz`: raw results.

## Added checks (not in the paper)

The suites overlap heavily (1,000 tests out of the same 1,470), so the per-suite errors are almost fixed numbers and
the KS test flags any difference between an area and the whole pool, even one due to chance. Tested on Qwen's zones
with **random error labels** (no relation to the zones): KS p was below 1e-50 for all three criteria. This matches
the note in `llm/README.md`. Two checks are therefore reported next to the paper's test:

- *Control*: the same KS test on 20 random areas of the same size (median p; how many are below 0.05). If the
  control is as significant as the criterion, the KS p-value alone says nothing about the criterion.
- *Fisher p*: error inside vs outside the area on the whole pool (random labels: p = 0.11-0.28, as it should be).
