#!/usr/bin/env bash
# Runs every experiment reported in the article. JOBS = number of runs at the same time.
set -euo pipefail
JOBS="${JOBS:-4}"
PYTHON="${PYTHON:-python}"
mkdir -p logs
"$PYTHON" -c "from src.data import load; load('mnist'); load('fashion')"
{
  for seed in 0 1 2 3 4; do echo "run_shortcuts.py --seed $seed"; done
  for seed in 0 1 2; do for d in mnist fashion; do echo "run_attacks.py --dataset $d --seed $seed"; done; done
} | xargs -P "$JOBS" -I{} sh -c '"$0" {} > "logs/$(echo {} | tr " " "_").log" 2>&1' "$PYTHON"
"$PYTHON" summarize.py
