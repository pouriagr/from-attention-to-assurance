<h1 align="center">From Attention to Assurance</h1>

<p align="center">
Attention-based testing and online error prediction for large language models
</p>

<p align="center">
  <img src="docs/pipeline.svg" alt="Pipeline: attention maps → behavior space → zones → coverage criteria and error predictor" width="880">
</p>

Most testing criteria for LLMs look at what attention heads and neurons *output*. This project looks *inside* the attention: for every input, it measures interpretable features of each head's attention map (confidence, impact on the prediction, focus, sparsity, distribution, balance, uniformity and the flow between layers). Together they form a **behavior space**. Zones of that space give three coverage criteria (BCC, NCC, ECC), and a classifier on the same space predicts, with an explanation, whether an answer is a defect.

## How it is evaluated

<p align="center">
  <img src="docs/evaluation.svg" alt="RQ1 test prioritization, RQ2 functional coverage, RQ3 coverage-guided testing" width="880">
</p>

Three open LLMs (Llama-3.2-1B, Qwen2.5-1.5B, Gemma-2-2B) on TruthfulQA, TriviaQA and RealToxicityPrompts, compared with [LeCov](https://doi.org/10.1016/j.jss.2025.112763) on three research questions, plus online error prediction against uncertainty and surprise baselines.

## Repository

| Folder | What it holds |
|---|---|
| `llm/` | The pipeline: data, generation, judges, mutation, attention features, zones, predictors, baselines, coverage-guided testing |
| `LeCov/` | Our reimplementation of LeCov's nine criteria, sharing models, prompts and answers with `llm/` |
| `RQs/` | One folder per paper section or research question (`Sec4.1` … `Sec4.4`, `RQ1`–`RQ3`, `KS`), each with its own README |
| `attention_assurance_package/`, `notebook_analysis/`, `data/` | The earlier encoder version (BERT on Banking77, ViT on ImageNet) |

Results, run records and figures are produced by the scripts and are not tracked.

## Quick start

```bash
cd llm
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
huggingface-cli login            # accept the Llama-3.2-1B and Llama-Guard-3-1B licences first
python tests/smoke_test.py       # prints SMOKE TEST PASSED

python run.py prepare
python run.py collect  --model M --no-judge
python run.py judge    --model M
python run.py evaluate --model M
```

`M` is a model key from `llm/config.yaml`. To reproduce a section of the paper, follow the README in the matching `RQs/` folder. For TriviaQA, set `FA_TRIVIAQA_LABEL=alias` (see `RQs/TRIVIAQA_LABELS.md`).

## Citation

The LLM study is under review. The earlier encoder version is available as a preprint: [SSRN 4856933](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4856933).

## License

[MIT](LICENSE)
