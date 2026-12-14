#!/usr/bin/env bash
# RQ3 v2 in LeCov's design (see rq3_v2.py): 3 LLMs x 3 datasets x 5 guidances x 3 repeats, 60 mutants each.
# Run on the Mac (GPU/MPS). Safe to stop and restart: finished runs are kept, stored answers are reused.
# Order: TruthfulQA for all models first, then TriviaQA, then RTP, so partial results are usable early.
# Rough time: ~30-40 min per model-dataset pair (about 2 s per new mutant, 3 rounds), ~5 h in total.
set -uo pipefail
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/venvs/fata/bin/activate" ]; then source "$HOME/venvs/fata/bin/activate"; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p results/rq3_v2/logs
MODELS="${MODELS:-llama3.2-1b qwen2.5-1.5b gemma2-2b}"
for D in truthfulqa triviaqa rtp; do
  for M in $MODELS; do
    echo "=== $(date '+%F %T')  $M / $D"
    caffeinate -i python rq3_v2.py run --model "$M" --datasets "$D" 2>&1 | tee -a "results/rq3_v2/logs/${M}__${D}.log"
  done
done
python rq3_v2.py evaluate | tee results/rq3_v2/logs/evaluate.log
echo "Done. Summary: results/rq3_v2/rq3v2_summary.md"
