#!/usr/bin/env bash
# Nested RQ1 for every main model, one after another: collect (GPU) -> coverage -> one combined table.
#   ./run_nested_all.sh                        # llama3.2-1b qwen2.5-1.5b gemma2-2b
#   ./run_nested_all.sh gemma2-2b              # or name the models you want
# Safe to re-run: finished models are skipped, interrupted ones resume. Each model runs in its own
# process, so its memory is freed before the next one loads. Logs go to results/nested/logs/.
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/venvs/fata/bin/activate" ]; then
  source "$HOME/venvs/fata/bin/activate"
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1

MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(llama3.2-1b qwen2.5-1.5b gemma2-2b)

# Same manifest for every model: build it only if it is not there (never rebuild it mid-study).
[ -f runs/manifests/truthfulqa/rep0/rq1_nested.jsonl ] || python rq1_nested.py prepare

mkdir -p results/nested/logs
failed=()
for M in "${MODELS[@]}"; do
  echo "=================== $M ==================="
  : > "results/nested/logs/$M.log"            # fresh log for this run
  caffeinate -i python rq1_nested.py collect --model "$M" 2>&1 | tee -a "results/nested/logs/$M.log"
  python rq1_nested.py coverage --model "$M" 2>&1 | tee -a "results/nested/logs/$M.log"
  grep -q "MONOTONICITY FAILED" "results/nested/logs/$M.log" && failed+=("$M")
done

python rq1_nested.py analyze
if [ ${#failed[@]} -gt 0 ]; then
  echo "WARNING: monotonicity check failed for: ${failed[*]} (see results/nested/logs/)"; exit 1
fi
echo "Done: all models monotone. Table: results/nested/rq1_nested_table.md  Figure: results/nested/rq1_nested_coverage.png"
