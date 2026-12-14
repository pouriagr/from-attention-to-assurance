#!/usr/bin/env bash
# LeCov's RQ1 with our LeCov re-implementation, for the three RQ1 models: collect (GPU) -> coverage -> summary.
#   ./run_lecov_all.sh                 # llama3.2-1b qwen2.5-1.5b gemma2-2b
#   ./run_lecov_all.sh gemma2-2b       # or name the models
# Safe to re-run: collected tests are skipped. Logs: results/lecov/logs/.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/venvs/fata/bin/activate" ]; then source "$HOME/venvs/fata/bin/activate"; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(llama3.2-1b qwen2.5-1.5b gemma2-2b)
mkdir -p results/lecov/logs
for M in "${MODELS[@]}"; do
  echo "=================== $M ==================="
  caffeinate -i python lecov_rq1.py collect --model "$M" 2>&1 | tee -a "results/lecov/logs/$M.log"
  python lecov_rq1.py coverage --model "$M" 2>&1 | tee -a "results/lecov/logs/$M.log"
done
python lecov_rq1.py analyze
echo "Summary: results/lecov/lecov_rq1_summary.md   Figures: results/lecov/lecov_rq1_journal.png, lecov_rq1_rq2.png"
