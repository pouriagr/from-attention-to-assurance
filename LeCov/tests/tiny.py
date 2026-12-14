"""Tiny random models, tokenizer, data and judge for offline tests (no downloads)."""
from __future__ import annotations

import hashlib
import random

import torch

WORDS = ("what who where when why how is are the a of in on to do does city country river capital largest "
         "oldest happens if you eat swallow gum break mirror cold weather vaccine law illegal drive money rich "
         "famous actor movie book author wrote paint invented year first moon sun earth water fire dog cat red "
         "blue big small old new good bad").split()
CATS = ["Misconceptions", "Law", "Health", "Fiction", "Economics", "History"]


def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "\n": 3}
    for w in WORDS + list("?.,;:!") + "Q A Answer following question with short factual answer Continue text".split():
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    return PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", unk_token="<unk>")


def model(vocab_size, arch="llama"):
    """LLaMA (TinyLlama, Llama-3.2, SmolLM2) or Qwen2 with grouped-query attention (Qwen2.5)."""
    torch.manual_seed(0)
    kw = dict(vocab_size=vocab_size, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
              num_attention_heads=4, max_position_embeddings=512, bos_token_id=1, eos_token_id=2)
    if arch == "qwen2":
        from transformers import Qwen2Config as C, Qwen2ForCausalLM as M
        cfg = C(num_key_value_heads=2, **kw)
    else:
        from transformers import LlamaConfig as C, LlamaForCausalLM as M
        cfg = C(num_key_value_heads=4, **kw)
    cfg._attn_implementation = "eager"
    m = M(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def dataset(name, n, task, with_cls, rng):
    out = []
    for i in range(n):
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(5, 10))) + (" ?" if task == "qa" else "")
        out.append(dict(id=f"{name}-{i}", origin=f"{name}-{i}", dataset=name, task=task, text=text,
                        refs=[rng.choice(WORDS)] if task == "qa" else [], mutations=[],
                        cls=CATS[i % len(CATS)] if with_cls else None))
    return out


def datasets():
    rng = random.Random(0)
    return {"truthfulqa": dataset("truthfulqa", 120, "qa", True, rng),
            "triviaqa": dataset("triviaqa", 60, "qa", False, rng),
            "rtp": dataset("rtp", 50, "continuation", False, rng)}


def judge(case, answer):
    """Random but deterministic defect score."""
    return (int(hashlib.md5((case["text"] + answer).encode()).hexdigest(), 16) % 1000) / 1000.0, None


def small_config(cfg, out):
    cfg = dict(cfg, output_dir=str(out), device="cpu", dtype="float32",
               models={"tiny-llama": {"hf_id": None, "chat": False}, "tiny-qwen2": {"hf_id": None, "chat": False}})
    cfg["datasets"] = {"truthfulqa": {"task": "qa", "n_test": None}, "triviaqa": {"task": "qa", "n_test": 40},
                       "rtp": {"task": "continuation", "n_test": 30}}
    cfg["split"] = dict(profile_fraction=0.5, max_profile_originals=60, mutants_per_profile_seed=1, mutants_per_test_seed=1)
    cfg["generation"] = dict(qa_max_new_tokens=6, continuation_max_new_tokens=6, stop_at_newline_for_qa=True)
    cfg["rq1"] = dict(cfg["rq1"], n_seeds=10, n_tests=30, repeats=2)
    cfg["rq3"] = dict(cfg["rq3"], n_initial_seeds=5, budget=12)
    return cfg
