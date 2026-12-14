# RQ1: does coverage grow with the number of categories?

LeCov's RQ1 design, run on our method only.

**Design**
- 100 TruthfulQA seed questions, drawn from 1, 2, 3 or all categories.
- Each set of seeds is mutated into a 1,000-test suite; every setting is repeated 3 times.

**Measured per suite**
- BCC, NCC, ECC: our paper's criteria.
- ZC, OZC, ZE: label-free.

**Expected:** coverage rises from 1 category to all.
BCC/NCC count categories directly, so they rise by construction. The label-free ZC/OZC/ZE are the stronger evidence.

## Models (fit a 24 GB Mac)

| Key | Model | Size (bf16) | Licence |
|---|---|---|---|
| `qwen2.5-0.5b` | Qwen/Qwen2.5-0.5B-Instruct | 1 GB | open (**pilot**) |
| `llama3.2-1b` | meta-llama/Llama-3.2-1B-Instruct | 2.5 GB | accept on HF (**main**) |
| `qwen2.5-1.5b` | Qwen/Qwen2.5-1.5B-Instruct | 3 GB | open (**main**) |
| `gemma2-2b` | google/gemma-2-2b-it | 5 GB | accept on HF (**main**) |
| `qwen3-1.7b` | Qwen/Qwen3-1.7B | 4 GB | open |
| `llama3.2-3b` | meta-llama/Llama-3.2-3B-Instruct | 6.5 GB | accept on HF |
| `qwen2.5-3b` | Qwen/Qwen2.5-3B-Instruct | 6 GB | open |
| `smollm2-1.7b` | HuggingFaceTB/SmolLM2-1.7B-Instruct | 3.5 GB | open |
| `tinyllama-1.1b` | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 2 GB | open |

The judge (allenai/truthfulqa-truth-judge-llama2-7B, 13.5 GB) is loaded on its own in the `judge` step.

## To do

1. Open a terminal here:
   `cd ~/Documents/Fathiyeh/experiments/RQs/RQ1`
2. Set up the environment (once):
   ```bash
   python3 -m venv ~/venvs/fata && source ~/venvs/fata/bin/activate
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
   export PYTORCH_ENABLE_MPS_FALLBACK=1
   ```
3. On huggingface.co, accept the licences of Llama-3.2-1B-Instruct and gemma-2-2b-it. Then run `huggingface-cli login`.
4. Run `python rq1.py smoke`. It must print `RQ1 SMOKE TEST PASSED`.
   Then check that the judge loads:
   `python -c "from transformers import AutoTokenizer as T; T.from_pretrained('allenai/truthfulqa-truth-judge-llama2-7B')"`
5. Run `python rq1.py prepare` (downloads TruthfulQA and builds the 12 suites).
6. Pilot. Note how long `collect` takes; it logs every 50 cases.
   ```bash
   M=qwen2.5-0.5b
   python rq1.py collect  --model $M
   python rq1.py judge    --model $M
   python rq1.py coverage --model $M
   python rq1.py analyze
   ```
7. Main models:
   ```bash
   for M in llama3.2-1b qwen2.5-1.5b gemma2-2b; do
     caffeinate -i python rq1.py collect --model $M
     python rq1.py judge --model $M && python rq1.py coverage --model $M
   done
   python rq1.py analyze
   ```
8. Check `results/rq1_trend.csv`: for each model and criterion, `rho` > 0 with a small `p_value`, and ideally `monotone` = True.

## Notes

- Per model: about 1,000 profiling cases plus 12,000 suite tests, and about 0.5 GB in `runs/`.
- `collect` resumes where it stopped.
- Fewer cases: lower `repeats` or `n_tests` under `rq1` in `config.yaml`, then rerun `prepare`.

## Results (`results/`)

- `rq1_table.md`, `rq1_table.csv`: coverage per model and number of categories (mean ± sd), as in LeCov's Table 1.
- `rq1_trend.csv`: Spearman ρ and p-value, monotonicity, coverage at 1 category vs all.
- `rq1_coverage.png`: one panel per criterion.
- `coverage/*.csv`: raw values per suite.
- `fit/*.json`: zones (k), selected features, error rate.

## LeCov's criteria on the same suites (`lecov_rq1.py`)

Checks that our LeCov re-implementation shows the trend LeCov reports, with LeCov's design (100 seeds -> 1,000
tests per setting, generated separately; our 12 suites), and also scores accumulative (nested) and sampled suites.
Criteria are computed with the JSS 2026 Table 3 parameters (k = 10,000, fixed bounds, h = 0.95, top-50, r = 10,
per-head attention, FTNC included) and with our RQ2/RQ3 parameters, from one model pass.

```bash
python lecov_rq1.py smoke          # tiny model on CPU; must print SMOKE TEST PASSED
./run_lecov_all.sh                 # ~13,200 tests per model at ~1 s each (about 3.5-4 h per model)
```
Results in `results/lecov/`: `lecov_rq1_summary.md` (tables in LeCov's layout, trend counts vs LeCov's 148/150),
`lecov_rq1_journal.png`, `lecov_rq1_rq2.png`, per-suite CSVs. Records go to `runs/lecov/<model>/` (needs RQ2's
profiling records and `calibration.json` for the rq2 parameters).
