#!/bin/sh
# Whole pipeline, in CRISP-DM order. Each step's printout is kept in results/ for the memo.
# tune.py takes ~10 minutes (random forest grid); the rest about 2.
set -e
cd "$(dirname "$0")"
mkdir -p results
for step in fetch features sources check_features tune models evaluate explain when claims weekly_model score; do
  echo "== $step"
  python -W ignore "src/$step.py" | tee "results/$step.txt"
done
