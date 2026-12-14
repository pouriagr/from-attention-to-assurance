# Section 4.2 (Zone identification) for the LLMs

Redoes Section 4.2 of the paper (previously ViT/BERT) for Llama-3.2-1B, Qwen2.5-1.5B and Gemma-2-2B on
TruthfulQA, TriviaQA and RealToxicityPrompts. CPU only: uses the judged records of RQ2 (`../RQ2/runs/records`)
and the pipeline's zone code (`llm/assurance/zones.py`).

| Paper (ViT/BERT) | Here (LLMs) |
|---|---|
| zones on 10,000 training TABs, elbow -> k = 215 | zones on the profiling set (981 / 2,100), elbow over k in 5..215 |
| augmentation lowers accuracy (88 -> 54%, 70 -> 50%) | LeCov's mutations: defect rate of originals vs mutants (Fisher) |
| augmented TABs assigned to zones / out of zone | held-out test TABs assigned to zones / outside |
| correlation charts (zone mean feature vs zone error) | same, for the 20 most important features, weighted Pearson r, permutation p (2,000), BH q |

## Run
```bash
pip install scikit-learn scipy pyyaml matplotlib
python sec42.py run                 # 9 model x dataset pairs, about 40 s each
python sec42.py run --clip 10       # sensitivity check: clip normalized features to [-10, 10] (not the paper's pipeline)
python sec42.py report              # results/sec42_summary.md, table_sec42_rows.tex, fig_sec42_correlations.pdf (+ copy in the paper folder)
```

## Main findings
- Llama and Gemma: 40 zones; 89-99.5% of test inputs inside zones; defect rate differs between zones (chi2 p < 0.001,
  Cramer's V 0.30-0.50); 13-18 of the 20 top features correlate with the zone defect rate (q < 0.05).
- Mutations do not change the defect rate (<= 4.2 points, Fisher p >= 0.14), unlike the ViT/BERT augmentations.
- **Qwen2.5-1.5B: zones collapse** (2-7 zones with >= 5 test inputs). Cause: near-constant features with tiny IQR get
  normalized values up to ~59,000 and dominate k-means. With `--clip 10`, Qwen gets 20-34 usable zones and
  significant zone differences; Llama/Gemma barely change. This affects every zone-based result for Qwen
  (RQ6.1 ZC/OZC, RQ6.3 AA-Zone, KS test).

## Replication of the original design (8 Dec 2026) -- this is what the paper now reports
`sec42_replicate.py run|report` -> `results_replicate/` (JSON per pair, `summary.md`, `table_sec42_rows.tex`,
`fig_sec42_correlations.pdf`, which is also written to the paper folder and replaces the earlier test-set version;
that one is still in `results/`).
Design, as in the original ViT/BERT study: zones (IG selection top 80%, median/IQR, k-means, elbow) are built from the
ORIGINAL profiling inputs only (327 / 700); the two LeCov mutants of each input (654 / 1,400) play the role of the
augmented data, are assigned to the zones (outside if beyond the zone radius), and per zone (>= 5 mutants) the mean raw
value of each of the 20 most important features is correlated with the zone's defect rate (weighted Pearson,
2,000-shuffle permutation test, BH).
Main numbers: k = 20 (Qwen 10 on TruthfulQA/RTP); 83-98% of mutants inside zones; zone defect rates differ in 7/9
pairs (chi2 p < 0.01, V 0.15-0.45); 4-17 of 20 features correlated for Llama/Gemma, 8 for Qwen/TriviaQA.
Caveats: 45-63% of mutants fall in their parent's zone and 77-90% share its defect flag; Qwen's zones collapse on
TruthfulQA and RTP (largest zone 57% / 99%; near-constant features with tiny IQR). Quantiles other than the median
are stored relative to the median (tabs.py `_relative`, as in the original code), not as in the 3.1 formula.
CPU, about 1 min per model (3 datasets) in the desktop VM.

## Fix (9 Dec 2026): clipping + held-out check -- this is what the paper now reports
`python sec42_replicate.py run --clip 10` (also run without clipping and with --clip 5 / --clip 20 as sensitivity checks;
files `results_replicate/{rep,rep_clip5,rep_clip10,rep_clip20}_<model>__<dataset>.json`); `python sec42_replicate.py report`
uses rep_clip10 (summary_rep_clip10.md, table_sec42_rows_rep_clip10.tex, figure).
- Clipping the median/IQR-scaled features to [-10, 10] removes Qwen's zone collapse: k = 20 for every pair, zone
  defect rates differ in 9/9 pairs (p < 0.001, V 0.24-0.45). Clip 5 and 20 give the same conclusions (9/9 significant).
- Held-out test inputs (other questions/prompts) assigned to the same zones: 86-97% inside, defect rates differ in 9/9
  (p < 0.001), zone defect rate on test vs on mutants r = 0.63-0.92 (permutation p <= 0.004); all 107 significant
  feature correlations keep their sign on the test inputs.
- Methodology 3.2 now states the clipping (green). Sec. 4.3-4.5 results were computed without clipping (yellow note).
