"""Sec. 4.4 Online error prediction on 3 LLMs x 3 datasets (replaces the BERT/ViT experiment).

Same design as the paper's Sec. 4.4: an error predictor (RF and SVM) is trained on the behaviour space of
augmented data (originals + mutants) and predicts, for an unseen input, whether the model's answer is wrong.
Training = RQ2 profiling pool (TruthfulQA 327 questions + 2 mutants each = 981; TriviaQA, RTP 700 + 2 = 2,100).
Test     = held-out questions + 2 mutants each (KS_compare pool: TruthfulQA 1,470; TriviaQA, RTP 3,000);
           no held-out question or its mutants is in training.  Label = judge verdict (as RQ2).
Ours     = Sec. 3 pipeline: information-gain selection (80% importance mass), median/IQR scaling clipped to
           [-10, 10] (RQ2/config.yaml assurance), RF (300 trees) and RBF-SVM (assurance.zones.make_predictor).
Baselines (single scores, threshold-free AUROC):
  DeepGini, MaxP, Margin: next-token uncertainty averaged over the answer (lecov.baselines.uncertainty_scores).
  DSA (Kim et al. 2019): activation traces = per-layer attention-output statistics (mean, var, skew, kurt)
      at the prompt's last token and averaged over the answer, standardised on the profiling pool; reference
      "class" = profiling inputs answered correctly: DSA = dist(x, nearest correct x_a) / dist(x_a, nearest
      failing profiling input).  (LLMs have no predicted class; this adaptation is ours.)
Trained controls (same RF, same labels): RF on LeCov's 9 per-test coverage scores + the 3 uncertainty scores;
  RF on the 3 uncertainty scores.
Metric: AUROC with 95% bootstrap interval (1,000 resamples); one-sided Wilcoxon over the 9 pairs.

    python sec44.py run --model M --dataset D     # one pair (CPU)
    python sec44.py report                         # tables, figure, Wilcoxon
    python sec44.py explain                        # decision path, Llama-3.2-1B / TruthfulQA
"""
import argparse, importlib.util, json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ks_compare", HERE.parent / "KS_compare" / "ks_compare.py")
K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K)
OUT = HERE / "results"; CACHE = HERE / "cache"
LH = {"llama3.2-1b": (16, 32), "qwen2.5-1.5b": (28, 12), "gemma2-2b": (26, 8)}
METHODS = ["Ours-RF", "Ours-SVM", "DeepGini", "MaxP", "Margin", "DSA", "RF on LeCov+unc.", "RF on unc."]
N_BOOT = 1000


def auroc_ci(y, s, seed=0):
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(y, s); rng = np.random.default_rng(seed); b = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            b.append(roc_auc_score(y[i], s[i]))
    return a, *np.percentile(b, [2.5, 97.5])


def trace(a):
    st = np.nan_to_num(a["attn_stats"].astype(float))
    return np.concatenate([st[0].ravel(), st.mean(0).ravel()])


def dsa(Rp, yp, Rt):
    mu, sd = Rp.mean(0), Rp.std(0) + 1e-9
    P, T = (Rp - mu) / sd, (Rt - mu) / sd
    ok, bad = P[yp == 0], P[yp == 1]
    from scipy.spatial.distance import cdist
    d_ok = cdist(T, ok)                                                   # [n_test, n_ok]
    j = d_ok.argmin(1); da = d_ok[np.arange(len(T)), j]
    db_all = cdist(ok, bad).min(1)  # each correct ref -> nearest failing
    return da / np.maximum(db_all[j], 1e-9)


def run(cfg, rq2, m, d):
    from assurance.zones import AttentionAssurance
    from sklearn.ensemble import RandomForestClassifier
    from lecov.criteria import LeCov
    from lecov.baselines import uncertainty_scores
    t0 = time.time()
    p_store, k_store = rq2.store_of(cfg, m, d), K.ks_store(m, d)
    prof, test, muts = p_store.select(role="profile"), p_store.select(role="test"), list(k_store.meta.values())
    parr = [p_store.arrays(r["id"]) for r in prof]
    pool = [(p_store, r) for r in test] + [(k_store, r) for r in muts]
    arr = [s.arrays(r["id"]) for s, r in pool]
    yp = np.array([r["defect"] for r in prof], int); y = np.array([r["defect"] for _, r in pool], int)
    Xp, Xt = np.stack([a["tabs"] for a in parr]), np.stack([a["tabs"] for a in arr])
    aa = AttentionAssurance(dict(cfg["assurance"], n_zones=2, predictors=["rf", "svm"]), cfg["seed"]).fit(Xp, yp)
    S = {"Ours-RF": aa.risk(Xt, "rf"), "Ours-SVM": aa.risk(Xt, "svm")}
    Up = np.array([list(uncertainty_scores(a["step_unc"]).values()) for a in parr])
    Ut = np.array([list(uncertainty_scores(a["step_unc"]).values()) for a in arr])
    for i, n in enumerate(["DeepGini", "MaxP", "Margin"]):
        S[n] = Ut[:, i]
    S["DSA"] = dsa(np.stack([trace(a) for a in parr]), yp, np.stack([trace(a) for a in arr]))
    n_neurons = json.load(open(p_store.root / "model_info.json"))["n_neurons"]
    lc = LeCov(cfg["lecov"]).fit(parr, n_neurons)
    Lp = np.array([list(LeCov.per_test(lc.signature(a)).values()) for a in parr])
    Lt = np.array([list(LeCov.per_test(lc.signature(a)).values()) for a in arr])
    rf = lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=cfg["seed"])
    S["RF on LeCov+unc."] = rf().fit(np.hstack([Lp, Up]), yp).predict_proba(np.hstack([Lt, Ut]))[:, 1]
    S["RF on unc."] = rf().fit(Up, yp).predict_proba(Ut)[:, 1]
    rows = []
    for n in METHODS:
        a, lo, hi = auroc_ci(y, S[n], cfg["seed"])
        rows.append(dict(model=m, dataset=d, method=n, auroc=a, lo=lo, hi=hi, n_train=len(yp),
                         train_error=yp.mean(), n_test=len(y), test_error=y.mean(),
                         n_features=Xp.shape[1], n_selected=int(aa.keep2.sum())))
    OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"auroc_{m}__{d}.csv", index=False)
    np.savez(CACHE / f"scores_{m}__{d}.npz", y=y, **{k.replace(" ", "_"): v for k, v in S.items()})
    if (m, d) == ("llama3.2-1b", "truthfulqa"):
        ids = [r["id"] for _, r in pool]
        pickle.dump(dict(aa=aa, Xt=Xt, y=y, ids=ids, texts=[r["text"] for _, r in pool],
                         answers=[r.get("answer") for _, r in pool], refs=[r.get("refs") for _, r in pool],
                         Xp=Xp, yp=yp), open(CACHE / "explain_llama_tqa.pkl", "wb"))
    print(f"[run] {m}/{d}: train {len(yp)} (err {yp.mean():.2f}) test {len(y)} (err {y.mean():.2f}) "
          + " ".join(f"{r['method']}={r['auroc']:.3f}" for r in rows) + f"  {time.time() - t0:.0f}s")


def report():
    from scipy.stats import wilcoxon
    df = pd.concat(pd.read_csv(f) for f in sorted(OUT.glob("auroc_*__*.csv")))
    df["pair"] = df.model + "/" + df.dataset
    W = df.pivot(index="pair", columns="method", values="auroc")[METHODS]
    L = ["# Sec. 4.4 Online error prediction: AUROC on held-out inputs (3 LLMs x 3 datasets)\n",
         W.round(3).to_markdown(), "", "## Mean AUROC\n", W.mean().round(3).to_frame("mean").T.to_markdown(), "",
         "## One-sided Wilcoxon over the pairs (ours > baseline)\n"]
    wl = []
    for o in ["Ours-RF", "Ours-SVM"]:
        for b in METHODS[2:]:
            diff = W[o] - W[b]
            wl.append(dict(ours=o, baseline=b, wins=f"{int((diff > 0).sum())}/{len(diff)}",
                           mean_diff=round(diff.mean(), 3), p=wilcoxon(W[o], W[b], alternative="greater").pvalue))
    L += [pd.DataFrame(wl).to_markdown(index=False), ""]
    info = df.drop_duplicates("pair").set_index("pair")[["n_train", "train_error", "n_test", "test_error",
                                                         "n_features", "n_selected"]]
    L += ["## Data\n", info.round(3).to_markdown()]
    (OUT / "sec44_summary.md").write_text("\n".join(L))
    df.to_csv(OUT / "sec44_all.csv", index=False)
    print("\n".join(L))


def explain():
    from assurance.tabs import feature_names
    from sklearn.metrics import roc_auc_score
    E = pickle.load(open(CACHE / "explain_llama_tqa.pkl", "rb"))
    aa, Xt, y = E["aa"], E["Xt"], E["y"]
    names = np.array(feature_names(*LH["llama3.2-1b"]))[aa.selected][aa.keep2]
    Zt, Zp = aa.transform(Xt), aa.transform(E["Xp"])
    forest = aa.predictors["rf"]
    # best tree chosen on the training pool's out-of-bag inputs (no test data used)
    n = len(Zp); oob_auc = []
    from sklearn.ensemble._forest import _generate_unsampled_indices
    for t in forest.estimators_:
        oob = _generate_unsampled_indices(t.random_state, n, n)
        yo = E["yp"][oob]
        oob_auc.append(roc_auc_score(yo, t.predict_proba(Zp[oob])[:, 1]) if yo.min() != yo.max() else 0)
    best = int(np.argmax(oob_auc)); tree = forest.estimators_[best]
    # family importance across the forest
    fam = pd.Series(forest.feature_importances_, index=[s.rsplit("_L", 1)[0] if not s.startswith("flow_jsd")
                                                         else "flow_jsd" for s in names]).groupby(level=0).sum()
    # one held-out mutant that the model got wrong and the forest flags (highest risk among mutants)
    risk = forest.predict_proba(Zt)[:, 1]
    # like the paper's BERT example: a mutant the model gets wrong while it answers the original correctly
    pos = {k: j for j, k in enumerate(E["ids"])}
    orig = np.array([pos.get(k.rsplit("-ks", 1)[0], -1) if "-ks" in k else -1 for k in E["ids"]])
    cand = np.where((y == 1) & (orig >= 0) & (y[np.maximum(orig, 0)] == 0))[0]
    i = cand[np.argmax(risk[cand])]; io = orig[i]
    node_ind = tree.decision_path(Zt[i:i + 1]).indices
    tr = tree.tree_; rows = []
    for depth, nd in enumerate(node_ind, 1):
        if tr.children_left[nd] == -1:
            p = tr.value[nd][0]; rows.append(dict(depth=depth, node=int(nd), feature="-", value="-", threshold="-",
                                                  decision=f"leaf: P(error)={p[1] / p.sum():.2f}"))
        else:
            f = tr.feature[nd]; v = Zt[i, f]
            rows.append(dict(depth=depth, node=int(nd), feature=names[f], value=round(float(v), 3),
                             threshold=round(float(tr.threshold[nd]), 3),
                             decision="Lower" if v <= tr.threshold[nd] else "Greater"))
    out = dict(best_tree=best, best_tree_oob_auroc=oob_auc[best], tree_depth=int(tree.get_depth()),
               tree_test_auroc=roc_auc_score(y, tree.predict_proba(Zt)[:, 1]),
               forest_test_auroc=roc_auc_score(y, risk), example_id=E["ids"][i], example_text=E["texts"][i],
               example_answer=E["answers"][i], example_refs=E["refs"][i], example_risk=float(risk[i]),
               original_text=E["texts"][io], original_answer=E["answers"][io], original_risk=float(risk[io]),
               n_candidates=len(cand),
               family_importance=fam.sort_values(ascending=False).round(4).to_dict(),
               n_selected_features=len(names))
    json.dump(out, open(OUT / "explain_llama_tqa.json", "w"), indent=1, default=str)
    pd.DataFrame(rows).to_csv(OUT / "decision_path_llama_tqa.csv", index=False)
    print(json.dumps(out, indent=1, default=str)); print(pd.DataFrame(rows).to_markdown(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["run", "report", "explain"])
    ap.add_argument("--model", nargs="*", default=K.MODELS); ap.add_argument("--dataset", nargs="*", default=K.DATASETS)
    a = ap.parse_args()
    rq2 = K._rq2(); cfg = rq2.load_cfg()
    assert cfg["assurance"].get("clip") == 10, "clipping must be on"
    if a.stage == "run":
        for m in a.model:
            for d in a.dataset:
                run(cfg, rq2, m, d)
    elif a.stage == "report":
        report()
    else:
        explain()
