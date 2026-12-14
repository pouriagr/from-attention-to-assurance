"""Greedy generation with hooks recording LeCov's signals per generated step:
attention-unit output moments, MLP neuron masks (IHNC/ITNC/FHNC), next-token uncertainty."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .models import decoder_layers, encode_prompt


@dataclass
class GenResult:
    prompt_ids: torch.Tensor          # [1, P]
    gen_ids: list                     # generated token ids (>=1)
    answer: str
    attn_stats: np.ndarray            # [T, U, 4] mean, var, kurtosis, skew
    step_unc: np.ndarray              # [T, 5] entropy, chosen_prob, p_top1, p_top2, gini
    neuron_masks: dict = field(default_factory=dict)   # name -> packed bool mask over all neurons
    first_dist: np.ndarray | None = None               # first-step next-token distribution (muCS)


def _moments(v: torch.Tensor) -> torch.Tensor:
    """v: [U, d] -> [U, 4] (mean, population variance, excess kurtosis, skewness)."""
    v = v.float()
    mu = v.mean(-1, keepdim=True)
    c = v - mu
    var = (c ** 2).mean(-1)
    sd = var.clamp_min(1e-12).sqrt()
    skew = (c ** 3).mean(-1) / sd ** 3
    kurt = (c ** 4).mean(-1) / sd ** 4 - 3.0
    return torch.stack([mu.squeeze(-1), var, kurt, skew], -1)


class GenerationProbe:
    def __init__(self, model, lcfg: dict):
        self.model = model
        self.cfg = lcfg
        self.layers = decoder_layers(model)
        self.n_heads = model.config.num_attention_heads
        self._attn_in, self._attn_out, self._mlp = {}, {}, {}
        self.handles = []
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.self_attn.o_proj.register_forward_hook(self._hook_attn(i)))
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(self._hook_mlp(i)))
        self.enabled = False
        self.calib = None

    def _hook_attn(self, i):
        def fn(mod, inp, out):
            if self.enabled:
                self._attn_in[i] = inp[0][0, -1].detach()
                self._attn_out[i] = out[0, -1].detach()
        return fn

    def _hook_mlp(self, i):
        def fn(mod, inp):
            if self.enabled:
                self._mlp[i] = inp[0][0, -1].detach()
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()

    # ------------------------------------------------------------------
    def _reset(self):
        self.attn_steps = []
        self.masks = {}
        self.fh_counts = {}

    def _collect(self):
        L = len(self.layers)
        if self.cfg.get("attention_unit", "layer") == "head":
            vec = torch.stack([self._attn_in[i] for i in range(L)]).view(L * self.n_heads, -1)
        else:
            vec = torch.stack([self._attn_out[i] for i in range(L)])
        self.attn_steps.append(_moments(vec).cpu())
        act = torch.stack([self._mlp[i] for i in range(L)]).float()   # [L, I]
        flat = act.flatten()
        if self.calib is not None:                 # threshold calibration: keep a random sample
            idx = torch.randint(0, flat.numel(), (min(4096, flat.numel()),), device=flat.device)
            self.calib.append(flat[idx].cpu())
            return
        for j, h in enumerate(self.cfg.get("ihnc_h", [])):
            key = f"IHNC_{j}"
            m = flat > h
            self.masks[key] = m if key not in self.masks else self.masks[key] | m
        for j, (h, r) in enumerate(self.cfg.get("fhnc_hr", [])):
            key = f"FHNC_{j}"
            c = (flat > h).to(torch.int16)
            self.fh_counts[key] = (c, r) if key not in self.fh_counts else (self.fh_counts[key][0] + c, r)
        for j, k in enumerate(self.cfg.get("itnc_k", [])):
            key = f"ITNC_{j}"
            idx = act.topk(min(int(k), act.shape[1]), dim=1).indices
            m = torch.zeros_like(act, dtype=torch.bool).scatter_(1, idx, True).flatten()
            self.masks[key] = m if key not in self.masks else self.masks[key] | m

    def _finish_masks(self):
        out = {k: np.packbits(v.cpu().numpy()) for k, v in self.masks.items()}
        for key, (cnt, r) in self.fh_counts.items():
            out[key] = np.packbits((cnt > r).cpu().numpy())
        return out

    # ------------------------------------------------------------------
    def calibrate(self, tok, prompts: list[str], max_new_tokens: int, quantiles: list[float]) -> list[float]:
        """Quantiles of MLP activations on a few prompts (sets h per model; LeCov does not publish h)."""
        self.calib = []
        try:
            for p in prompts:
                self.generate(tok, p, max_new_tokens, stop_at_newline=False)
        finally:
            sample = torch.cat(self.calib)
            self.calib = None
        return [float(torch.quantile(sample.float(), q)) for q in quantiles]

    def _eos_ids(self, tok):
        ids = set()
        for src in (tok.eos_token_id, getattr(self.model.generation_config, "eos_token_id", None)):
            if isinstance(src, int):
                ids.add(src)
            elif src:
                ids.update(int(x) for x in src)
        return ids

    @torch.no_grad()
    def generate(self, tok, prompt: str, max_new_tokens: int, stop_at_newline: bool,
                 keep_first_dist: bool = False, first_line_only: bool | None = None) -> GenResult:
        device = next(self.model.parameters()).device
        ids = encode_prompt(tok, prompt, device)
        eos = self._eos_ids(tok)
        self._reset()
        self.enabled = True
        unc, gen, first_dist = [], [], None
        try:
            out = self.model(input_ids=ids, use_cache=True)
            for t in range(max_new_tokens):
                self._collect()
                logits = out.logits[0, -1].float()
                p = torch.softmax(logits, -1)
                top = p.topk(2).values
                ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
                nxt = int(logits.argmax())
                unc.append([ent.item(), p[nxt].item(), top[0].item(), top[1].item(),
                            (1 - (p ** 2).sum()).item()])
                if t == 0 and keep_first_dist:
                    first_dist = p.cpu().numpy().astype(np.float32)
                gen.append(nxt)
                if nxt in eos:
                    break
                if stop_at_newline and "\n" in tok.decode(gen, skip_special_tokens=True).lstrip("\n "):
                    break
                out = self.model(input_ids=torch.tensor([[nxt]], device=device),
                                 past_key_values=out.past_key_values, use_cache=True)
        finally:
            self.enabled = False
        text = tok.decode(gen, skip_special_tokens=True).strip()
        if stop_at_newline if first_line_only is None else first_line_only:
            text = text.split("\n")[0].strip()
        return GenResult(prompt_ids=ids, gen_ids=gen, answer=text,
                         attn_stats=torch.stack(self.attn_steps).numpy().astype(np.float32),
                         step_unc=np.asarray(unc, dtype=np.float32),
                         neuron_masks=self._finish_masks(), first_dist=first_dist)


@torch.no_grad()
def first_token_distribution(model, tok, prompt: str) -> np.ndarray:
    device = next(model.parameters()).device
    ids = encode_prompt(tok, prompt, device)
    return torch.softmax(model(input_ids=ids).logits[0, -1].float(), -1).cpu().numpy()
