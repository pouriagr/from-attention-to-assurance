# TriviaQA labels by alias match (14 Dec 2026)

Why: the TruthfulQA truth judge (allenai/truthfulqa-truth-judge-llama2-7B), used for TriviaQA so far, agrees with the
alias match (a reference answer or one of its aliases appears in the answer; `judges.alias_match_defect`) on only
60-70% of TriviaQA answers (Cohen's kappa 0.21-0.36, 5,100 answers per model). In a sample of 16 disagreements the alias
match was right about 13 times (judge rejects "Carrie", "The Flintstones", "Harriet Tubman", "Alaska"; accepts "Solidus",
"Jaipur", "Jean" Manet). The alias match is the usual oracle for TriviaQA.

How: `export FA_TRIVIAQA_LABEL=alias` before any script. Both RecordStore classes (assurance/store.py, lecov/store.py)
then use `alias_defect` as `defect` for TriviaQA records, in memory only (the judge's label is kept as `judge_defect` and
restored when an index is rewritten). Sec4.2/sec42.py reads indexes directly and applies the same function.
RQ3 v3 also judges new TriviaQA mutants by alias match (`judges.qa_judge_mode = alias`).

Rerun (CPU, TriviaQA pairs only; old files kept in `_judge_labels/` beside the new ones):
Sec4.1 (sec41.py run/report, sec41_charts.py), Sec4.2 (sec42_replicate.py clip 10/5/20, report, make_fig_elbow.py),
Sec4.3 KS (ks43.py analyze, --radius-q 0.95, report), RQ1 (rq1_all.py; Llama/TriviaQA via score_b/score_c steps),
Sec4.4 (sec44.py run/report, sec44_qboot.py). TruthfulQA and RealToxicityPrompts results unchanged.
