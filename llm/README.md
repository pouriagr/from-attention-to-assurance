# From Attention to Assurance: LLM experiments

Our method on small LLMs and LeCov's datasets (TruthfulQA, TriviaQA, NQ-Open, RealToxicityPrompts).
The original BERT/ViT code is in the parent folder.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
huggingface-cli login          # accept the Llama-3.2-1B and Llama-Guard-3-1B licences first
export PYTORCH_ENABLE_MPS_FALLBACK=1   # Mac only
python tests/smoke_test.py     # must print SMOKE TEST PASSED
```

## Run
`M` = a model key from `config.yaml`, e.g. `qwen2.5-0.5b`. Add `--datasets truthfulqa` for a quick pilot.
```bash
python run.py prepare
python run.py collect  --model M --no-judge
python run.py judge    --model M
python run.py evaluate --model M   # paper Sec. 4: feature importance, zones, error by area, error prediction
python run.py coverage --model M   # LeCov RQ1 setup: BCC/NCC/ECC vs number of categories
python run.py rank     --model M   # LeCov RQ2 setup: test prioritisation (MAE/MSE)
python run.py cgt      --model M   # LeCov RQ3 setup: coverage-guided testing (TSR)
python run.py tables               # -> runs/results/*.csv
```

## Notes
- Keep the shared part of `config.yaml` identical to `../../LeCov/config.yaml`; both projects then use the same splits, prompts and judges.
- Sec. 4.3: use `fisher_p` and `ci95` in `coverage_areas.csv`. The paper's KS test (`ks_p`) is significant even on random labels.
- BCC/NCC count (zone, category) pairs, so they grow with categories by construction; ZC/OZC are label-free.
- `python tests/test_tabs_equivalence.py ../attention_assurance_package/attention_assurance/utils/feature_extractor.py` checks the LLM feature extractor against the original.
