"""Sec. 4.4: 95% bootstrap intervals of the AUROC resampled over questions (each held-out question or prompt with
its two mutants), instead of over inputs. Uses the per-input scores cached by sec44.py (cache/scores_*.npz) and the
same input order (RQ2 test originals, then KS_compare mutants).   python3 ~/wrap/run41.py sec44_qboot.py
"""
import importlib.util, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sec44", HERE / "sec44.py"); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
K = S.K; rq2 = K._rq2(); cfg = rq2.load_cfg()
rows = []
for m in K.MODELS:
    for d in K.DATASETS:
        p_store, k_store = rq2.store_of(cfg, m, d), K.ks_store(m, d)
        ids = [r["id"] for r in p_store.select(role="test")] + [r["id"] for r in k_store.meta.values()]
        z = np.load(HERE / "cache" / f"scores_{m}__{d}.npz"); y = z["y"]; assert len(ids) == len(y)
        q = np.array([i.rsplit("-ks", 1)[0] for i in ids]); uq, inv = np.unique(q, return_inverse=True)
        groups = [np.where(inv == g)[0] for g in range(len(uq))]
        rng = np.random.default_rng(0)
        draws = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(1000)]
        for meth in S.METHODS:
            s = z[meth.replace(" ", "_")]; a = roc_auc_score(y, s)
            b = [roc_auc_score(y[i], s[i]) for i in draws if y[i].min() != y[i].max()]
            lo, hi = np.percentile(b, [2.5, 97.5])
            rows.append(dict(model=m, dataset=d, method=meth, auroc=a, lo_q=lo, hi_q=hi, n_questions=len(uq), n_inputs=len(y)))
        print(m, d, len(uq), "questions", flush=True)
df = pd.DataFrame(rows); df["half_width"] = (df.hi_q - df.lo_q) / 2
df.to_csv(HERE / "results" / "auroc_question_bootstrap.csv", index=False)
print(df.groupby("method").half_width.agg(["min", "max"]).round(3))
o = df[df.method.str.startswith("Ours")]; print("ours max half-width %.3f" % o.half_width.max())
