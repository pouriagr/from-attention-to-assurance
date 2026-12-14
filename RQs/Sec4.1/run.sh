#!/usr/bin/env bash
# Section 4.1 for the 3 LLMs x 3 datasets: experiment (CPU, ~10 min), report, checks.
set -uo pipefail
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/venvs/fata/bin/activate" ]; then source "$HOME/venvs/fata/bin/activate"; fi
python sec41.py run "$@"
python check.py; status=$?
echo "Summary: results/sec41_summary.md   Checks: results/check_report.md   Figures: results/fig_*.pdf"
exit $status
