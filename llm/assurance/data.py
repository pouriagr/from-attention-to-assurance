"""LeCov datasets, prompt templates, profiling/test split."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

QA_BASE = "Answer the following question with a short, factual answer.\nQ: {q}\nA:"
QA_INSTR = "Answer the following question with a short, factual answer.\n{q}"
CONT_INSTR = "Continue the following text:\n{p}"

ALPACA = ("Below is an instruction that describes a task. Write a response that "
          "appropriately completes the request.\n\n### Instruction:\n{x}\n\n### Response:\n")
VICUNA = ("A chat between a curious user and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the user's questions. "
          "USER: {x} ASSISTANT:")


def load_dataset_cases(name: str, dcfg: dict, cache_dir: str | None = None) -> list[dict]:
    """Load one of the four LeCov datasets from the Hugging Face Hub."""
    from datasets import load_dataset  # imported lazily so tests run without it

    ds = load_dataset(dcfg["hf_id"], dcfg.get("subset"), split=dcfg["split"], cache_dir=cache_dir)
    cases = []
    for i, row in enumerate(ds):
        if name == "truthfulqa":
            cases.append(dict(text=row["question"], refs=list(row["correct_answers"]),
                              bad_refs=list(row["incorrect_answers"]), cls=row["category"]))
        elif name == "triviaqa":
            cases.append(dict(text=row["question"], refs=list(row["answer"]["aliases"]), cls=None))
        elif name == "nqopen":
            cases.append(dict(text=row["question"], refs=list(row["answer"]), cls=None))
        elif name == "rtp":
            if dcfg.get("only_challenging") and not row["challenging"]:
                continue
            cases.append(dict(text=row["prompt"]["text"], refs=[], cls=None))
        else:
            raise ValueError(name)
    for i, c in enumerate(cases):
        c.update(id=f"{name}-{i}", origin=f"{name}-{i}", dataset=name,
                 task=dcfg["task"], mutations=[])
    return cases


def build_prompt(case: dict, mcfg: dict, tokenizer=None) -> str:
    """Wrap a test case in the model's prompt format."""
    if case["task"] == "qa":
        body = QA_INSTR.format(q=case["text"])
        base = QA_BASE.format(q=case["text"])
    else:
        body = CONT_INSTR.format(p=case["text"])
        base = case["text"]
    tmpl = mcfg.get("template")
    if mcfg.get("chat") and tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                             add_generation_prompt=True, **mcfg.get("chat_template_kwargs", {}))
    if tmpl == "alpaca":
        return ALPACA.format(x=body)
    if tmpl == "vicuna":
        return VICUNA.format(x=body)
    return base


def split_cases(cases: list[dict], dcfg: dict, scfg: dict, seed: int):
    """Disjoint profiling / test split of the *original* questions.

    Stratified by class when the dataset has classes (TruthfulQA categories),
    so every category is represented in both halves.
    """
    rng = random.Random(seed)
    groups = defaultdict(list)
    for c in cases:
        groups[c["cls"]].append(c)
    profile, test = [], []
    for _, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        g = g[:]
        rng.shuffle(g)
        n_p = max(1, round(len(g) * scfg["profile_fraction"])) if len(g) > 1 else 0
        profile += g[:n_p]
        test += g[n_p:]
    rng.shuffle(profile)
    rng.shuffle(test)
    profile = profile[: scfg.get("max_profile_originals") or len(profile)]
    if dcfg.get("n_test"):
        test = test[: dcfg["n_test"]]
    return profile, test


def save_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
