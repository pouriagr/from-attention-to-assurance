"""The decoder TAB extractor must reproduce the original encoder FeatureExtractor
(attention_assurance/utils/feature_extractor.py) when given a non-causal map and anchor=0.

    python tests/test_tabs_equivalence.py /path/to/attention_assurance/utils/feature_extractor.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assurance.tabs import tab_features  # noqa: E402


def load_original(path):
    spec = importlib.util.spec_from_file_location("orig_fe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FeatureExtractor


def original_vector(FE, A, G):
    fe = FE(attentions=A.copy(), attributions=G.copy())
    pos, neg = fe.get_attentions_impacts()
    mx, mmx = fe.get_attentions_confidences()
    cq = list(fe.get_attentions_distribution_on_classes())
    pq = list(fe.get_attentions_distribution_on_patches())
    return np.concatenate([fe.get_attentions_entropy(), pos, neg, mx, mmx,
                           fe.get_attentions_flow_change(return_matrix=False), fe.get_attentions_sparsity(),
                           *cq, *pq, fe.get_attentions_balance(), fe.get_attentions_uniformity()])


def main(path):
    FE = load_original(path)
    rng = np.random.default_rng(0)
    L = H = 12                                     # original code hard-codes 12 x 12 heads
    T = 23
    logits = rng.normal(size=(L, H, T, T)) * 2
    A = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    G = rng.normal(size=(L, H, T, T)) * A
    ref = original_vector(FE, A, G)
    ours = tab_features(torch.tensor(A), torch.tensor(G), anchor=0, causal=False)
    assert ref.shape == ours.shape, (ref.shape, ours.shape)
    err = np.abs(ref - ours) / (np.abs(ref) + 1e-6)
    print(f"{ref.size} features, max relative difference {err.max():.2e}")
    assert err.max() < 1e-3
    print("EQUIVALENT to the original FeatureExtractor")


if __name__ == "__main__":
    main(sys.argv[1])
