#!/usr/bin/env bash
# RQ3 v3 (see rq3_v3.py): passing seeds only, 3 guidances (Random, LeCov IHNC, zone coverage), 3 repeats,
# 60 mutants each, 3 LLMs x 3 datasets (~4,900 mutants). TriviaQA is judged by alias match (no 7B judge).
# Run on the Mac (GPU/MPS). Safe to stop and restart: finished runs are kept, stored answers are reused.
# Rough time: ~15-20 min per TruthfulQA/RTP pair, ~10 min per TriviaQA pair; about 2-2.5 h in total.
set -uo pipefail
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/venvs/fata/bin/activate" ]; then source "$HOME/venvs/fata/bin/activate"; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
export FA_TRIVIAQA_LABEL=alias
mkdir -p results/rq3_v3/logs
MODELS="${MODELS:-llama3.2-1b qwen2.5-1.5b gemma2-2b}"
for D in truthfulqa triviaqa rtp; do
  for M in $MODELS; do
    echo "=== $(date '+%F %T')  $M / $D"
    caffeinate -i python rq3_v3.py run --model "$M" --datasets "$D" 2>&1 | tee -a "results/rq3_v3/logs/${M}__${D}.log"
  done
done
python rq3_v3.py evaluate | tee results/rq3_v3/logs/evaluate.log
echo "Done. Summary: results/rq3_v3/rq3v3_summary.md"
