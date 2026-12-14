# LeCov

Re-implementation of LeCov (Xie et al., JSS 2026) for small LLMs on TruthfulQA, TriviaQA, NQ-Open and RealToxicityPrompts.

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
python run.py collect --model M --no-judge
python run.py judge   --model M
python run.py rq1     --model M    # coverage vs number of categories
python run.py rq2     --model M    # test prioritisation (MAE/MSE)
python run.py rq3     --model M    # coverage-guided testing (TSR)
python run.py tables               # -> runs/results/*.csv
```

## Notes
- Keep the shared part of `config.yaml` identical to `../llm/config.yaml`; both projects then use the same splits, prompts and judges.
- IHNC/FHNC threshold h is set per model from activation quantiles (LeCov does not publish h).
- Judges: `allenai/truthfulqa-truth-judge-llama2-7B` (LeCov's GPT-judge is retired) and `Llama-Guard-3-1B`.
- Not included: AutoDAN and GCG (LeCov's RQ3 attack baselines).
