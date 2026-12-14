"""Loading of LLaMA-style decoders (blocks with self_attn.o_proj and mlp.down_proj)."""
from __future__ import annotations

import torch

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _from_pretrained(cls, hf_id, dtype, **kw):
    try:
        return cls.from_pretrained(hf_id, dtype=dtype, **kw)
    except TypeError:          # transformers < 4.56 uses torch_dtype
        return cls.from_pretrained(hf_id, torch_dtype=dtype, **kw)


def load_causal_lm(hf_id: str, dtype: str = "bfloat16", device: str = "auto", eager: bool = True):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(device)
    tok = AutoTokenizer.from_pretrained(hf_id)
    # Eager attention is required: SDPA/flash kernels do not return attention probabilities.
    kw = {"attn_implementation": "eager"} if eager else {}
    if device == "cuda":
        kw["device_map"] = "cuda"
    model = _from_pretrained(AutoModelForCausalLM, hf_id, DTYPES[dtype], **kw)
    if device != "cuda":
        model = model.to(device)
    return prepare(model), tok


def prepare(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def decoder_layers(model):
    """Return the list of decoder blocks of a LLaMA-style model."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None or not hasattr(layers[0], "self_attn") or not hasattr(layers[0].self_attn, "o_proj") \
            or not hasattr(layers[0], "mlp") or not hasattr(layers[0].mlp, "down_proj"):
        raise ValueError("Unsupported architecture: need model.model.layers[i].self_attn.o_proj and .mlp.down_proj")
    return layers


def encode_prompt(tok, prompt: str, device) -> torch.Tensor:
    add_special = not (tok.bos_token and prompt.startswith(tok.bos_token))
    return tok(prompt, return_tensors="pt", add_special_tokens=add_special).input_ids.to(device)
