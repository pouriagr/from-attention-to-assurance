"""Resumable store: one .npz per case + a JSONL index."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


# TriviaQA labels (13 Dec 2026): with FA_TRIVIAQA_LABEL=alias, a TriviaQA record's defect is its alias-match verdict
# (the usual oracle for TriviaQA) instead of the TruthfulQA truth judge's verdict. Only in memory: the judge's label
# is kept as judge_defect / judge_defect_score and restored whenever the index is rewritten.
def _relabel(r):
    if (os.environ.get("FA_TRIVIAQA_LABEL") == "alias" and r.get("dataset") == "triviaqa"
            and r.get("alias_defect") is not None and "judge_defect" not in r):
        r["judge_defect"], r["judge_defect_score"] = r.get("defect"), r.get("defect_score")
        r["defect"], r["defect_score"] = int(r["alias_defect"]), float(r["alias_defect"])
    return r


def _original(r):
    if "judge_defect" not in r:
        return r
    o = dict(r)
    o["defect"], o["defect_score"] = o.pop("judge_defect"), o.pop("judge_defect_score")
    return o


class RecordStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "arrays").mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.jsonl"
        self.meta = {}
        if self.index_path.exists():
            for line in open(self.index_path):
                if line.strip():
                    r = json.loads(line)
                    self.meta[r["id"]] = _relabel(r)

    def __contains__(self, rid):
        return rid in self.meta

    def __len__(self):
        return len(self.meta)

    def put(self, meta: dict, arrays: dict):
        np.savez_compressed(self.root / "arrays" / f"{meta['id']}.npz", **arrays)
        with open(self.index_path, "a") as f:
            f.write(json.dumps(meta) + "\n")
        self.meta[meta["id"]] = meta

    def update_meta(self, rid: str, **fields):
        self.meta[rid].update(fields)
        self._rewrite()

    def update_many(self, updates: dict[str, dict]):
        for rid, fields in updates.items():
            self.meta[rid].update(fields)
        self._rewrite()

    def _rewrite(self):
        tmp = self.index_path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for r in self.meta.values():
                f.write(json.dumps(_original(r)) + "\n")
        tmp.replace(self.index_path)

    def arrays(self, rid: str) -> dict:
        with np.load(self.root / "arrays" / f"{rid}.npz") as z:
            return {k: z[k] for k in z.files}

    def select(self, **filters) -> list[dict]:
        out = []
        for r in self.meta.values():
            if all(r.get(k) == v if not isinstance(v, (list, tuple, set)) else r.get(k) in v
                   for k, v in filters.items()):
                out.append(r)
        return out
