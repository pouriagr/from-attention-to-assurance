"""RQ1 (test prioritization) on all 3 LLMs x 3 datasets.

Reuses RQ2/rq2.py `score` unchanged (same methods as the paper's RQ1 on TruthfulQA): Random; uncertainty baselines
DeepGini, MaxP, Margin, muCS-*; LeCov's nine criteria (per-test coverage); ours AA-CV (headline, fixed before
testing). Profiling = RQ2 profile pool, test = held-out originals (490 / 1,000). Clipping on.
Only change: k = 20 zones (the elbow result for every pair, Sec. 4.2) instead of re-running the elbow search;
the zones only affect AA-Zone, not the headline AA-CV.
Results: results/rq1_all/ (scores/, fit/, rq1_auroc.csv, rq1_summary.md).

    python rq1_all.py score --model M --dataset D
    python rq1_all.py report
"""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq2", HERE.parent / "RQ2" / "rq2.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
OUT = HERE / "results" / "rq1_all"
MODELS = ["llama3.2-1b", "qwen2.5-1.5b", "gemma2-2b"]; DATASETS = ["truthfulqa", "triviaqa", "rtp"]
UNCB = ["DeepGini", "MaxP", "Margin", "muCS-Gini", "muCS-MaxP", "muCS-Margin"]


def report():
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score
    rows = []
    for f in sorted((OUT / "scores").glob("*.csv")):
        m, d = f.stem.split("__"); df = pd.read_csv(f); y = df.defect.values
        auc = {c: roc_auc_score(y, df[c].values) for c in df.columns if c not in ("id", "defect", "defect_score")}
        bu = max(UNCB, key=auc.get); bl = max(R.CRITERIA, key=auc.get)
        rows.append(dict(model=m, dataset=d, n_test=len(y), defect_rate=y.mean(), Random=auc["Random"],
                         unc_best=auc[bu], unc_best_method=bu, unc_selected=auc["A-selected"],
                         lecov_best=auc[bl], lecov_best_method=bl, lecov_selected=auc["LeCov-selected"],
                         ours=auc["AA-CV"], ours_rf=auc["AA-RF"], ours_svm=auc["AA-SVM"]))
    h = pd.DataFrame(rows); h.to_csv(OUT / "rq1_auroc.csv", index=False)
    L = ["# RQ1 test prioritization, AUROC on held-out originals (best baseline / LeCov criterion chosen on the test set)\n",
         h.round(3).to_markdown(index=False), "\n## Ours (AA-CV) vs others, one-sided Wilcoxon over pairs\n"]
    for ref in ["Random", "unc_best", "lecov_best", "unc_selected", "lecov_selected"]:
        x, z = h.ours.values, h[ref].values
        L.append(f"- vs {ref}: better in {(x > z).sum()}/{len(x)}, mean {x.mean():.3f} vs {z.mean():.3f}, "
                 f"p = {wilcoxon(x, z, alternative='greater').pvalue:.3g}")
    (OUT / "rq1_summary.md").write_text("\n".join(L)); print("\n".join(L))


def score_split(cfg, mname, d, part):
    """Same computation as RQ2/rq2.py score(), split in two cached parts for pairs that exceed one call's time:
    part 'b' = baselines and LeCov (cached), part 'c' = our method, then the scores file."""
    import json, pickle
    from assurance.zones import AttentionAssurance
    from lecov.criteria import CRITERIA, LeCov
    store = R.store_of(cfg, mname, d)
    prof, test = store.select(role="profile"), store.select(role="test")
    yp = np.array([r["defect"] for r in prof]); seed = cfg["seed"]
    cache = OUT / "cache" / f"{mname}__{d}_b.pkl"; cache.parent.mkdir(parents=True, exist_ok=True)
    if part == "b":
        n_neurons = json.load(open(store.root / "model_info.json"))["n_neurons"]
        parr, tarr = [store.arrays(r["id"]) for r in prof], [store.arrays(r["id"]) for r in test]
        s = {"Random": np.random.default_rng(seed).random(len(test))}
        s.update({b: np.array([r[b] for r in test], float) for b in R.A[1:-1]})
        a_auc = {b: R.M.auroc(np.array([r[b] for r in prof], float), yp) for b in R.UNC}
        best_a = max(a_auc, key=lambda b: -np.inf if np.isnan(a_auc[b]) else a_auc[b]); s["A-selected"] = s[best_a]
        lecov = LeCov(cfg["lecov"]).fit(parr, n_neurons)
        per = [LeCov.per_test(lecov.signature(x)) for x in tarr]
        s.update({c: np.array([p_[c] for p_ in per]) for c in CRITERIA})
        pper = [LeCov.per_test(lecov.signature(x)) for x in parr]
        auc = {c: R.M.auroc(np.array([p_[c] for p_ in pper]), yp) for c in CRITERIA}
        best_c = max(auc, key=lambda c: -np.inf if np.isnan(auc[c]) else auc[c]); s["LeCov-selected"] = s[best_c]
        pickle.dump(dict(s=s, best_a=best_a, best_c=best_c, auc=auc), open(cache, "wb")); print("[split] part b done")
        return
    B = pickle.load(open(cache, "rb")); s = B["s"]
    Xp = np.stack([store.arrays(r["id"])["tabs"] for r in prof]); Xt = np.stack([store.arrays(r["id"])["tabs"] for r in test])
    aa_cache = OUT / "cache" / f"{mname}__{d}_aa.pkl"
    if part == "c" and not aa_cache.exists():          # step c1: selection + zones (no predictors), cached
        aa = AttentionAssurance(dict(cfg["assurance"], predictors=[]), seed).fit(Xp, yp, [r["cls"] for r in prof])
        pickle.dump(aa, open(aa_cache, "wb")); print("[split] part c1 done; run score_c again"); return
    aa = pickle.load(open(aa_cache, "rb"))                # later steps: the same predictors as AttentionAssurance.fit,
    from assurance.zones import CANDIDATES, make_predictor  # one piece per call (cached), identical to cv_select
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    Zp = aa.transform(Xp); st_path = OUT / "cache" / f"{mname}__{d}_pred.pkl"
    st = pickle.load(open(st_path, "rb")) if st_path.exists() else {"fitted": {}, "cv": {}}
    todo = [n for n in ("rf", "svm") if n not in st["fitted"]]
    if todo:
        st["fitted"][todo[0]] = make_predictor(todo[0], seed).fit(Zp, yp)
        pickle.dump(st, open(st_path, "wb")); print(f"[split] fitted {todo[0]}; run score_c again"); return
    todo = [n for n in CANDIDATES if n not in st["cv"]]
    if todo:
        k = int(min(5, np.bincount(yp.astype(int)).min()))
        cv = StratifiedKFold(k, shuffle=True, random_state=seed)
        st["cv"][todo[0]] = float(roc_auc_score(yp, cross_val_predict(make_predictor(todo[0], seed), Zp, yp, cv=cv,
                                                                       method="predict_proba")[:, 1]))
        pickle.dump(st, open(st_path, "wb")); print(f"[split] cv {todo[0]} = {st['cv'][todo[0]]:.3f}; run score_c again"); return
    best = max(st["cv"], key=st["cv"].get)
    aa.predictors = dict(st["fitted"]); aa.cv_choice, aa.cv_scores = best, st["cv"]
    aa.predictors["cv"] = st["fitted"][best] if best in st["fitted"] else make_predictor(best, seed).fit(Zp, yp)
    s["AA-Zone"] = aa.surprise(Xt)
    for n, col in (("rf", "AA-RF"), ("svm", "AA-SVM"), ("cv", "AA-CV")):
        s[col] = aa.risk(Xt, n)
    s["AA+Unc-CV"] = np.zeros(len(test))
    out = pd.DataFrame({"id": [r["id"] for r in test], "defect": [r["defect"] for r in test],
                        "defect_score": [r["defect_score"] for r in test], **s})
    out.to_csv(OUT / "scores" / f"{mname}__{d}.csv", index=False)
    print(f"[split] {mname}/{d}: {len(test)} tests, defect rate {out.defect.mean():.2f}, cv {getattr(aa, 'cv_choice', None)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["score", "score_b", "score_c", "report"])
    ap.add_argument("--model", nargs="*", default=MODELS); ap.add_argument("--dataset", nargs="*", default=DATASETS)
    a = ap.parse_args(); cfg = R.load_cfg()
    # AA+Unc-CV (ours + uncertainty) is not used in RQ1: skip its second cross-validated fit to save time
    class _Zero:
        def predict_proba(self, X): return np.zeros((len(X), 2))
    R.cv_select = lambda Z, y, seed: ("skipped", {}, _Zero())
    assert cfg["assurance"].get("clip") == 10
    cfg["assurance"] = dict(cfg["assurance"], n_zones=20)
    (OUT / "fit").mkdir(parents=True, exist_ok=True)
    if a.stage == "score":
        for m in a.model:
            for d in a.dataset:
                R.score(cfg, m, d, OUT)
    elif a.stage in ("score_b", "score_c"):
        for m in a.model:
            for d in a.dataset:
                score_split(cfg, m, d, a.stage[-1])
    else:
        report()
