#!/usr/bin/env bash
# Paper's KS test on the LLMs: judge (7B truth judge only) -> analyze -> report.
#   ./run_ks_all.sh                    # llama3.2-1b qwen2.5-1.5b gemma2-2b
#   ./run_ks_all.sh qwen2.5-1.5b       # or name the models
# Safe to re-run: verdicts are saved every 50 tests and reused. Logs: results/logs/.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/venvs/fata/bin/activate" ]; then source "$HOME/venvs/fata/bin/activate"; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(llama3.2-1b qwen2.5-1.5b gemma2-2b)
mkdir -p results/logs
for M in "${MODELS[@]}"; do
  echo "=================== $M ==================="
  caffeinate -i python ks_test.py judge --model "$M" 2>&1 | tee -a "results/logs/$M.log"
  python ks_test.py analyze --model "$M" 2>&1 | tee -a "results/logs/$M.log"
done
python ks_test.py report
