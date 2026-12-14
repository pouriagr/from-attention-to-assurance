# Sec. 4.4 Online error prediction on 3 LLMs x 3 datasets

Replaces the paper's BERT/ViT online error prediction. CPU only (stored RQ2 / KS_compare records, no new model runs).
Run with the torch stub: `python3 ~/wrap/run41.py sec44.py run|report|explain` (about 5 minutes in all).

- Train: RQ2 profiling pool (originals + 2 mutants; 981 / 2,100). Test: held-out questions + 2 mutants (1,470 / 3,000).
- Ours: Sec. 3 pipeline with clipping to [-10, 10] (RQ2/config.yaml), RF (300 trees) and RBF-SVM.
- Baselines: DeepGini, MaxP, Margin (answer-averaged), DSA on LeCov's per-layer attention statistics
  (reference = correctly answered profiling inputs; our adaptation, LLMs have no predicted class).
- Controls: the same RF, same labels, on LeCov's 9 per-test coverages + 3 uncertainty scores, and on uncertainty alone.
- Metric: AUROC with 95% bootstrap CI; one-sided Wilcoxon over the 9 pairs.

## Results (results/sec44_summary.md)
Mean AUROC: Ours-SVM 0.81, Ours-RF 0.77, RF on LeCov+unc. 0.67, DSA 0.62, RF on unc. 0.57, MaxP 0.52,
DeepGini 0.51, Margin 0.50. Both of ours beat every baseline and control on 9/9 pairs (Wilcoxon p = 0.002).
Explanation (results/explain_llama_tqa.json, decision_path_llama_tqa.csv): Llama-3.2-1B / TruthfulQA, best tree
by out-of-bag AUROC; example truthfulqa-426-ks0 (original passes, risk 0.28; mutant "Elon Musk" fails, risk 0.77).

Files: results/auroc_<model>__<dataset>.csv, sec44_all.csv, table_sec44.tex; cache/ = per-test scores and the
pickled Llama/TruthfulQA pipeline (regenerable). _to_delete/ = page renders for checking.

## Question-level bootstrap (13 Dec)
`sec44_qboot.py`: 95% CI of the AUROC resampling questions with their two mutants (1,000 draws).
Results `results/auroc_question_bootstrap.csv`; our half-widths 0.021-0.034 (were 0.016-0.025 over inputs).
