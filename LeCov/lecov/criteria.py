"""LeCov's nine criteria, from the paper's equations (no official code).
k-multisection bounds [LB, UB] come from the profiling pool."""
from __future__ import annotations

import numpy as np

ATTN = {"KMAC": 0, "KVAC": 1, "KKAC": 2, "KSAC": 3}
UNC = {"KMEC": 0, "KMLC": 1}          # columns of step_unc: entropy, chosen-token likelihood
CRITERIA = ["KMAC", "KVAC", "KKAC", "KSAC", "IHNC", "ITNC", "FHNC", "KMEC", "KMLC"]


class LeCov:
    def __init__(self, lcfg: dict):
        self.k = int(lcfg["k_sections"])
        # the first configured (h), (k) and (h, r) setting is the headline criterion
        self.neuron_keys = {"IHNC": "IHNC_0", "ITNC": "ITNC_0", "FHNC": "FHNC_0"}

    # -------------------------------------------------------------- fitting
    def fit(self, arrays_list: list[dict], n_neurons: int):
        attn = np.concatenate([a["attn_stats"] for a in arrays_list], 0)       # [sumT, U, 4]
        attn = np.where(np.isfinite(attn), attn, np.nan)
        self.a_lb, self.a_ub = np.nanmin(attn, 0), np.nanmax(attn, 0)           # [U, 4]
        unc = np.concatenate([a["step_unc"][:, [0, 1]] for a in arrays_list], 0)
        self.u_lb, self.u_ub = unc.min(0), unc.max(0)
        self.n_neurons = n_neurons
        self.U = attn.shape[1]
        return self

    def _sections(self, x, lb, ub):
        """Section index in [0, k) for values inside [lb, ub]; -1 outside."""
        width = np.where(ub > lb, ub - lb, 1.0)
        idx = np.floor((x - lb) / width * self.k).astype(int)
        idx = np.where(x == ub, self.k - 1, idx)
        ok = np.isfinite(x) & (x >= lb) & (x <= ub)
        return np.where(ok, idx, -1)

    # -------------------------------------------------------------- per-test signature
    def signature(self, arrays: dict) -> dict:
        """Boolean coverage vector of one test case for each criterion."""
        sig = {}
        st = arrays["attn_stats"]                                               # [T, U, 4]
        for name, j in ATTN.items():
            sec = self._sections(st[:, :, j], self.a_lb[:, j], self.a_ub[:, j])  # [T, U]
            cells = np.zeros((self.U, self.k), dtype=bool)
            t_idx, u_idx = np.nonzero(sec >= 0)
            cells[u_idx, sec[t_idx, u_idx]] = True
            sig[name] = cells.ravel()
        for name, key in self.neuron_keys.items():
            sig[name] = np.unpackbits(arrays[key])[: self.n_neurons].astype(bool)
        for name, j in UNC.items():
            col = 0 if name == "KMEC" else 1
            sec = self._sections(arrays["step_unc"][:, col], self.u_lb[col], self.u_ub[col])
            cells = np.zeros(self.k, dtype=bool)
            cells[sec[sec >= 0]] = True
            sig[name] = cells
        return sig

    @staticmethod
    def coverage(signatures: list[dict]) -> dict:
        out = {}
        for name in CRITERIA:
            acc = np.zeros_like(signatures[0][name])
            for s in signatures:
                acc |= s[name]
            out[name] = float(acc.mean())
        return out

    @staticmethod
    def per_test(sig: dict) -> dict:
        """Coverage achieved by a single test: LeCov's prioritisation score."""
        return {name: float(sig[name].mean()) for name in CRITERIA}


class LeCovTracker:
    """Incremental coverage for coverage-guided testing (Algorithm 1, NewCov)."""

    def __init__(self, criterion: str):
        self.criterion = criterion
        self.acc = None

    def new_coverage(self, sig: dict) -> bool:
        v = sig[self.criterion]
        return self.acc is None or bool((v & ~self.acc).any())

    def add(self, sig: dict):
        v = sig[self.criterion]
        self.acc = v.copy() if self.acc is None else (self.acc | v)
