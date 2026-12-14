"""Prioritisation metrics. MAE/MSE = mean of (1 - defect score) / its square over the top-b% (lower is better)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def rank(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices by descending score, ties broken at random."""
    jitter = rng.random(len(scores))
    return np.lexsort((jitter, -np.asarray(scores, float)))


def lecov_mae_mse(order: np.ndarray, defect_score: np.ndarray, budget: float) -> tuple[float, float]:
    n = max(1, int(np.ceil(budget * len(order))))
    d = np.asarray(defect_score, float)[order[:n]]
    return float(np.mean(np.abs(1 - d))), float(np.mean((1 - d) ** 2))


def precision_at(order, defect, budget):
    n = max(1, int(np.ceil(budget * len(order))))
    return float(np.mean(np.asarray(defect)[order[:n]]))


def apfd(order, defect) -> float:
    defect = np.asarray(defect)[order].astype(bool)
    n, m = len(defect), defect.sum()
    if m == 0:
        return float("nan")
    pos = np.nonzero(defect)[0] + 1
    return float(1 - pos.sum() / (n * m) + 1 / (2 * n))


def auroc(scores, defect) -> float:
    defect = np.asarray(defect).astype(int)
    if len(np.unique(defect)) < 2:
        return float("nan")
    return float(roc_auc_score(defect, scores))
