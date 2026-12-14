#!/usr/bin/env bash
# KS experiment of the paper + the same test for LeCov: 3 LLMs x TruthfulQA, TriviaQA, RealToxicityPrompts.
#   ./run_all.sh                    # llama3.2-1b qwen2.5-1.5b gemma2-2b
#   ./run_all.sh qwen2.5-1.5b       # or name the models
# Safe to re-run: every step skips what is done. Logs: results/logs/.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/venvs/fata/bin/activate" ]; then source "$HOME/venvs/fata/bin/activate"; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(llama3.2-1b qwen2.5-1.5b gemma2-2b)
mkdir -p results/logs
python ks_compare.py prepare
for M in "${MODELS[@]}"; do
  echo "=================== $M ==================="
  caffeinate -i python ks_compare.py collect --model "$M" 2>&1 | tee -a "results/logs/$M.log"      # model only
  for D in truthfulqa triviaqa rtp; do                                                              # judges only
    caffeinate -i python ks_compare.py judge --model "$M" --dataset "$D" 2>&1 | tee -a "results/logs/$M.log"
  done
  python ks_compare.py analyze --model "$M" 2>&1 | tee -a "results/logs/$M.log"
done
python ks_compare.py report
echo "Summary: results/summary.md   Figures: results/fig_ks_ours.pdf, results/fig_lift_vs_lecov.pdf"
