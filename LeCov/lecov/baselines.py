"""LeCov's prioritisation baselines. Higher score = more suspicious."""
from __future__ import annotations

import numpy as np

# step_unc columns: entropy, chosen-token prob, p_top1, p_top2, gini


def uncertainty_scores(step_unc: np.ndarray) -> dict:
    return {"DeepGini": float(step_unc[:, 4].mean()),
            "MaxP": float(1 - step_unc[:, 2].mean()),
            "Margin": float(-(step_unc[:, 2] - step_unc[:, 3]).mean())}


def mucs_scores(dists: list) -> dict:
    """muCS (Hu et al. 2024): average the next-token distribution over input mutants, then score."""
    p = np.mean(np.stack(dists), 0)
    top = np.sort(p)[-2:]
    return {"muCS-Gini": float(1 - (p ** 2).sum()), "muCS-MaxP": float(1 - top[1]),
            "muCS-Margin": float(-(top[1] - top[0]))}
