"""Checks for Section 4.1 on the LLMs, to run after 'python sec41.py run'.

A. Data:          every model x dataset is present; profiling pool of the expected size, fully judged, judge scores
                  not constant (the Llama Guard bug of 3 Dec), defect rate not degenerate; feature count = 18*L*H + L(L-1)/2.
B. Reproducible:  the pipeline's own fit (assurance.zones) selects exactly the same features; TruthfulQA agrees
                  with the earlier RQ1 fit (results/fit/<model>.json): same feature count, similar selection.
C. Current paper: TruthfulQA numbers in Table tbl:llm_setup of llm_experiments.tex (features, selected for
                  RQ6.2-6.3, k, profiling and test defect rates) match the new results.
D. Previous paper: each claim Section 4.1 made for ViT/BERT, tested on every model x dataset. These are not
                  pass/fail requirements: they tell which sentences of Section 4.1 still hold for the LLMs.

    python check.py            # writes results/check_report.md; exit code 1 if an A, B or C check fails
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sec41 import ARCH, DATASETS, DNAME, GROUP, HERE, LABEL, MNAME, MODELS, RESULTS, load_results

PAPER_TEX = HERE.parents[2] / "From-Attention-to-Assurance---Second-Try" / "llm_experiments.tex"
RQ1_FIT = HERE.parent / "RQ1" / "results" / "fit"
RQ2_RECORDS = HERE.parent / "RQ2" / "runs" / "records"
EXPECTED_PROFILE = {"truthfulqa": 981, "triviaqa": 2100, "rtp": 2100}
ICON = {True: "PASS", False: "FAIL", None: "n/a"}


def paper_table():
    """Rows of tbl:llm_setup: model -> features, selected (RQ6.1, RQ6.2-6.3), k, profiling and test defect rate."""
    if not PAPER_TEX.exists():
        return {}
    out = {}
    for name, m in ((MNAME[k], k) for k in MODELS):
        hit = re.search(re.escape(name) + r"\s*&[^&]*&\s*([\d,]+)\s*&\s*([\d,]+)\s*/\s*([\d,]+)\s*&\s*(\d+)\s*&\s*"
                        r"([\d.]+)\\%\s*&\s*([\d.]+)\\%", PAPER_TEX.read_text())
        if hit:
            g = hit.groups()
            out[m] = dict(features=int(g[0].replace(",", "")), selected_rq61=int(g[1].replace(",", "")),
                          selected_rq62=int(g[2].replace(",", "")), k=int(g[3]), profile_rate=float(g[4]),
                          test_rate=float(g[5]))
    return out


def judge_scores_vary(m, d):
    f = RQ2_RECORDS / m / d / "rep0" / "index.jsonl"
    s = [json.loads(l).get("defect_score") for l in open(f)] if f.exists() else []
    s = [x for x in s if x is not None]
    return (np.ptp(s) > 1e-6) if s else None


def claims(r):
    """The previous version's Sec. 4.1 claims (ViT/BERT), evaluated on one LLM x dataset."""
    fi = pd.Series(r["family_importance"]).sort_values(ascending=False)
    fs = pd.Series(r["family_selected"])
    gi = pd.Series(r["family_importance"]).groupby(GROUP).sum().sort_values(ascending=False)
    li = np.array(r["layer_importance"])
    L = len(li)
    from scipy.stats import spearmanr
    rho = spearmanr(fi.reindex(fs.index), fs).statistic
    early, rest = li[: max(1, L // 4)].mean(), li[max(1, L // 4):].mean()
    cv = li.std() / li.mean()
    last2 = set(np.argsort(-li)[:2]) == {L - 1, L - 2}
    return [
        ("D1 positive and negative impact are the two most important feature types",
         set(fi.index[:2]) == {"impact_pos", "impact_neg"}, f"top 2: {', '.join(LABEL[f] for f in fi.index[:2])}"),
        ("D2 after Impact, DistClass and Confidence are the next most important groups",
         set(gi.drop("Impact", errors="ignore").index[:2]) == {"DistClass", "Confidence"},
         f"groups: {' > '.join(gi.index[:4])}"),
        ("D3 the high quantiles of the token-weight distribution are among the 8 most important types",
         bool({"tokens_q3", "tokens_q4"} & set(fi.index[:8])),
         f"ranks: q3 {list(fi.index).index('tokens_q3') + 1}, q4 {list(fi.index).index('tokens_q4') + 1} of {len(fi)}"),
        ("D4 every feature type has at least one feature in the top 80%", bool((fs > 0).all()),
         f"types with none: {', '.join(LABEL[f] for f in fs[fs == 0].index) or 'none'}"),
        ("D5 the number of selected features per type follows the importance order (Spearman >= 0.7)",
         bool(rho >= 0.7), f"rho = {rho:.2f}"),
        ("D6 the initial layers are less important than the rest", bool(early < rest),
         f"first quarter {early:.4f} vs rest {rest:.4f} per layer"),
        ("D7a the last two layers are the most important (as for BERT)", bool(last2),
         f"top 2 layers: {', '.join(str(i + 1) for i in np.argsort(-li)[:2])} of {L}"),
        ("D7b layer importance is roughly uniform (as for ViT; coefficient of variation < 0.2)", bool(cv < 0.2),
         f"CV = {cv:.2f}"),
        ("D8 feature selection reduces the space substantially (ViT 6%, BERT 13% kept; here < 20%)",
         bool(r["pct_selected"] < 0.2), f"{100 * r['pct_selected']:.1f}% kept"),
        ("D9 dimension reduction takes under one minute", bool(r["time_selection_s"] < 60),
         f"{r['time_selection_s']:.0f} s"),
    ]


def main():
    rows = load_results()
    have = {(r["model"], r["dataset"]): r for r in rows}
    paper = paper_table()
    A, B, C, D = [], [], [], []

    for m in MODELS:
        L, H = ARCH[m]
        for d in DATASETS:
            tag = f"{MNAME[m]} / {DNAME[d]}"
            r = have.get((m, d))
            A.append((tag, "results present", r is not None, "" if r else "run sec41.py run"))
            if r is None:
                continue
            A.append((tag, f"profiling pool = {EXPECTED_PROFILE[d]}", r["n_profile"] == EXPECTED_PROFILE[d], str(r["n_profile"])))
            A.append((tag, "judge scores vary", judge_scores_vary(m, d), f"profiling range {r['judge_score_range']}"))
            A.append((tag, "defect rate between 2% and 98%", 0.02 < r["error_rate"] < 0.98, f"{100 * r['error_rate']:.1f}%"))
            A.append((tag, "features = 18*L*H + L(L-1)/2", r["n_features"] == 18 * L * H + L * (L - 1) // 2,
                      f"{r['n_features']} vs {18 * L * H + L * (L - 1) // 2}"))
            B.append((tag, "pipeline selects the same features", r.get("same_selection_as_pipeline"), ""))
            if d == "truthfulqa" and (RQ1_FIT / f"{m}.json").exists():
                f = json.load(open(RQ1_FIT / f"{m}.json"))
                B.append((tag, "same feature count as RQ1's fit", f["n_features"] == r["n_features"],
                          f"{f['n_features']} vs {r['n_features']}"))
                B.append((tag, "selection within 5% of RQ1's fit (other recordings of the same inputs)",
                          abs(f["n_selected"] - r["n_selected"]) <= 0.05 * f["n_selected"], f"{f['n_selected']} vs {r['n_selected']}"))
            if d == "truthfulqa" and m in paper:
                p = paper[m]
                C.append((tag, "Features (tbl:llm_setup)", p["features"] == r["n_features"], f"paper {p['features']:,}, new {r['n_features']:,}"))
                C.append((tag, "Selected for RQ6.2-6.3 (tbl:llm_setup)", p["selected_rq62"] == r["n_selected"],
                          f"paper {p['selected_rq62']:,}, new {r['n_selected']:,}"))
                C.append((tag, "k (tbl:llm_setup)", p["k"] == r.get("k"), f"paper {p['k']}, new {r.get('k')}"))
                C.append((tag, "profiling defect rate (tbl:llm_setup)", abs(p["profile_rate"] - 100 * r["error_rate"]) < 0.06,
                          f"paper {p['profile_rate']}%, new {100 * r['error_rate']:.1f}%"))
                if r.get("test_error_rate") is not None:
                    C.append((tag, "test defect rate (tbl:llm_setup)", abs(p["test_rate"] - 100 * r["test_error_rate"]) < 0.06,
                              f"paper {p['test_rate']}%, new {100 * r['test_error_rate']:.1f}%"))
            for name, ok, ev in claims(r):
                D.append((tag, name, ok, ev))
    if not paper:
        C.append(("-", f"Table tbl:llm_setup found in {PAPER_TEX.name}", False, str(PAPER_TEX)))

    def table(items):
        return pd.DataFrame([dict(Where=t, Check=c, Result=ICON[ok], Detail=e) for t, c, ok, e in items]).to_markdown(index=False)

    fails = [x for x in A + B + C if x[2] is False]
    lines = ["# Section 4.1 checks\n",
             f"**A-C: {len(fails)} failed** of {len(A + B + C)} checks. D: which claims of the previous Section 4.1 hold.\n",
             "## A. Data\n", table(A), "", "## B. Reproducibility\n", table(B), "",
             "## C. Numbers in the current paper (llm_experiments.tex, tbl:llm_setup)\n", table(C) if C else "none", "",
             "## D. Claims of the previous Section 4.1 (ViT/BERT), per LLM and dataset\n"]
    if D:
        dd = pd.DataFrame(D, columns=["where", "claim", "ok", "detail"])
        summ = dd.groupby("claim", sort=False).ok.agg(lambda s: f"{int(s.sum())}/{len(s)}").rename("holds in")
        lines += ["Summary (model x dataset pairs where the claim holds):\n", summ.reset_index().to_markdown(index=False), "",
                  "Details:\n", table(D), ""]
    (RESULTS / "check_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
