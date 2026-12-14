"""TAB features (paper Sec. 3.1) for decoders: 19 families per head over causal attention entries.
The [CLS] row is replaced by the last prompt token's row; impact = grad x attention w.r.t. the
mean top-1 logit of the answer. Non-causal + anchor 0 reproduces the original encoder extractor.
18 * L * H + L(L-1)/2 features."""
from __future__ import annotations

import numpy as np
import torch

FAMILIES = ["entropy", "impact_pos", "impact_neg", "max_weight", "avg_row_max", "flow_jsd",
            "sparsity", "anchor_q0", "anchor_q1", "anchor_q2", "anchor_q3", "anchor_q4",
            "tokens_q0", "tokens_q1", "tokens_q2", "tokens_q3", "tokens_q4", "balance", "uniformity"]
QS = [0.0, 0.25, 0.5, 0.75, 1.0]


def feature_names(L: int, H: int) -> list[str]:
    names = []
    iu = np.triu_indices(L, 1)
    for fam in FAMILIES:
        if fam == "flow_jsd":
            names += [f"flow_jsd_L{a + 1}_L{b + 1}" for a, b in zip(*iu)]
        else:
            names += [f"{fam}_L{l + 1}H{h + 1}" for l in range(L) for h in range(H)]
    return names


def _quantiles(x: torch.Tensor, qs=QS, chunk: int = 64) -> torch.Tensor:
    """Row-wise linear-interpolation quantiles; avoids torch.quantile's input-size limit."""
    outs = []
    n = x.shape[1]
    pos = torch.tensor(qs, device=x.device) * (n - 1)
    lo, hi = pos.floor().long(), pos.ceil().long()
    w = (pos - lo.float())
    for i in range(0, x.shape[0], chunk):
        s = x[i:i + chunk].sort(dim=1).values
        outs.append(s[:, lo] * (1 - w) + s[:, hi] * w)
    return torch.cat(outs)          # [rows, len(qs)]


def _relative(q: torch.Tensor):
    """Original code keeps q2 as is and stores q0,q1,q3,q4 relative to q2."""
    q2 = q[:, 2:3]
    rel = q - q2
    rel[:, 2] = q[:, 2]
    return [rel[:, i] for i in range(5)]


def tab_features(A: torch.Tensor, G: torch.Tensor, anchor: int, causal: bool = True) -> np.ndarray:
    """A: attention [L, H, T, T]; G: gradient * attention; anchor: [CLS]-like query row."""
    L, H, T, _ = A.shape
    dev = A.device
    A = A.float()
    G = G.float()
    valid = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev)) if causal \
        else torch.ones(T, T, dtype=torch.bool, device=dev)
    LH = L * H
    Af = A.reshape(LH, T * T)[:, valid.flatten()]               # [LH, V]
    Gf = G.reshape(LH, T * T)[:, valid.flatten()]

    p = Af / Af.sum(1, keepdim=True)
    entropy = -(p * torch.log(p.clamp_min(1e-30))).sum(1)
    impact_pos = Gf.clamp_min(0).sum(1)
    impact_neg = Gf.clamp_max(0).sum(1)
    max_w = Af.max(1).values
    avg_row_max = A.reshape(LH, T, T).max(2).values.mean(1)

    # flow change: JSD between head-averaged attention maps of every pair of layers
    lay = A.mean(1).reshape(L, T * T)[:, valid.flatten()]
    lay = lay / lay.sum(1, keepdim=True)
    iu = torch.triu_indices(L, L, 1, device=dev)
    P, Q = lay[iu[0]], lay[iu[1]]
    M = 0.5 * (P + Q)
    kl = lambda a, b: (a * (torch.log(a.clamp_min(1e-30)) - torch.log(b.clamp_min(1e-30)))).sum(1)
    flow = 0.5 * kl(P, M) + 0.5 * kl(Q, M)

    # sparsity: share of entries <= global threshold (max over heads of each head's minimum)
    thr = Af.min(1).values.max()
    sparsity = (Af <= thr).float().mean(1)

    # anchor ([CLS] analogue): its row over the other valid keys, and the remaining block
    a = min(max(anchor, 0), T - 1)
    not_a = torch.ones(T, dtype=torch.bool, device=dev)
    not_a[a] = False
    keys = valid[a] & not_a
    if keys.sum() == 0:                       # degenerate one-token prompt
        keys = not_a.clone()
    anchor_row = A[:, :, a][:, :, keys].reshape(LH, -1)
    anchor_q = _relative(_quantiles(anchor_row))
    block_mask = (valid & not_a[:, None] & not_a[None, :])
    tokens = A.reshape(LH, T * T)[:, block_mask.flatten()]
    tokens_q = _relative(_quantiles(tokens))
    other_cols = A[:, :, not_a][:, :, :, keys].sum(2).reshape(LH, -1)   # column sums of other rows
    balance = ((anchor_row - other_cols) ** 2).sum(1).sqrt()
    uniformity = Af.std(1, unbiased=False)

    feats = [entropy, impact_pos, impact_neg, max_w, avg_row_max, flow, sparsity,
             *anchor_q, *tokens_q, balance, uniformity]
    return torch.cat([f.flatten() for f in feats]).cpu().numpy().astype(np.float32)


def extract_tabs(model, prompt_ids: torch.Tensor, gen_ids: list, anchor: str = "last_prompt",
                 target: str = "answer_logit_mean") -> np.ndarray:
    """Teacher-forced pass over prompt + generated answer, with gradients to attention maps."""
    device = prompt_ids.device
    full = torch.cat([prompt_ids, torch.tensor([gen_ids], device=device)], 1)
    P, T = prompt_ids.shape[1], full.shape[1]
    emb = model.get_input_embeddings()(full).detach().requires_grad_(True)
    with torch.enable_grad():
        out = model(inputs_embeds=emb, output_attentions=True, use_cache=False)
        atts = out.attentions
        for x in atts:
            x.retain_grad()
        pos = torch.arange(P - 1, T - 1, device=device)
        if target == "first_token_logit":
            pos = pos[:1]
        y = out.logits[0, pos, full[0, pos + 1]].float().mean()
        y.backward()
    A = torch.stack([x[0] for x in atts]).detach()
    G = torch.stack([(x.grad[0] * x[0]) for x in atts]).detach()
    a_idx = P - 1 if anchor == "last_prompt" else T - 1
    feats = tab_features(A, G, a_idx)
    del out, atts, A, G, emb
    return feats
