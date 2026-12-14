#!/usr/bin/env bash
# RQ3 (coverage-guided testing) with the clipped normalization: 3 LLMs x 3 datasets x 8 guidances x 5 repeats.
# Run on the Mac (GPU/MPS). Safe to stop and restart: finished runs are kept and stored answers are reused.
# Order: TruthfulQA for all models first (then TriviaQA, then RTP), so partial results are usable early.
# Rough time: ~6-7 h per model-dataset pair (about 2 s per new mutant), ~2-3 days in total.
set -uo pipefail
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/venvs/fata/bin/activate" ]; then source "$HOME/venvs/fata/bin/activate"; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p results/rq3/logs
MODELS="${MODELS:-llama3.2-1b qwen2.5-1.5b gemma2-2b}"
for D in truthfulqa triviaqa rtp; do
  for M in $MODELS; do
    echo "=== $(date '+%F %T')  $M / $D"
    caffeinate -i python rq3_clip.py run --model "$M" --datasets "$D" 2>&1 | tee -a "results/rq3/logs/${M}__${D}.log"
  done
done
python rq3_clip.py evaluate | tee results/rq3/logs/evaluate.log
echo "Done. Summary: results/rq3/rq3_summary.md"
