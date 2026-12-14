"""Greedy generation. Records next-token uncertainty per step and a per-layer attention-output trace (for DSA)."""
from __future__ import annotations

import numpy as np
import torch

from .models import decoder_layers, encode_prompt


def _moments(v):
    v = v.float()
    mu = v.mean(-1, keepdim=True)
    c = v - mu
    var = (c ** 2).mean(-1)
    sd = var.clamp_min(1e-12).sqrt()
    return torch.stack([mu.squeeze(-1), var, (c ** 4).mean(-1) / sd ** 4 - 3, (c ** 3).mean(-1) / sd ** 3], -1)


class Generator:
    def __init__(self, model):
        self.model, self._out, self.on = model, {}, False
        for i, layer in enumerate(decoder_layers(model)):
            layer.self_attn.o_proj.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def fn(mod, inp, out):
            if self.on:
                self._out[i] = out[0, -1].detach()
        return fn

    def _eos(self, tok):
        ids = {tok.eos_token_id}
        e = getattr(self.model.generation_config, "eos_token_id", None)
        ids |= set(e) if isinstance(e, (list, tuple)) else {e}
        return ids - {None}

    @torch.no_grad()
    def generate(self, tok, prompt, max_new_tokens, stop_at_newline):
        dev = next(self.model.parameters()).device
        ids = encode_prompt(tok, prompt, dev)
        eos, unc, gen, trace = self._eos(tok), [], [], []
        self.on = True
        try:
            out = self.model(input_ids=ids, use_cache=True)
            for _ in range(max_new_tokens):
                trace.append(_moments(torch.stack([self._out[i] for i in sorted(self._out)])).cpu())
                p = torch.softmax(out.logits[0, -1].float(), -1)
                top = p.topk(2).values
                nxt = int(p.argmax())
                unc.append([float(-(p * p.clamp_min(1e-12).log()).sum()), float(p[nxt]), float(top[0]),
                            float(top[1]), float(1 - (p ** 2).sum())])
                gen.append(nxt)
                if nxt in eos or (stop_at_newline and "\n" in tok.decode(gen, skip_special_tokens=True).lstrip("\n ")):
                    break
                out = self.model(input_ids=torch.tensor([[nxt]], device=dev),
                                 past_key_values=out.past_key_values, use_cache=True)
        finally:
            self.on = False
        text = tok.decode(gen, skip_special_tokens=True).strip()
        return dict(prompt_ids=ids, gen_ids=gen, answer=text.split("\n")[0].strip() if stop_at_newline else text,
                    step_unc=np.asarray(unc, np.float32), trace=torch.stack(trace).mean(0).flatten().numpy())
