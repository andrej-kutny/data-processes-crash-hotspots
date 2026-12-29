#!/usr/bin/env bash
# Whole pipeline, in CRISP-DM order. Each step's printout is kept in results/ for the memo.
# tune.py takes ~10 minutes (random forest grid); the rest about 2.
#   ./run_all.sh              pull missing data and newer versions (e.g. this year's crash file), then run everything
#   ./run_all.sh --no-update  pull missing data only: reproduces the run with the file versions in data/raw/MANIFEST.csv
set -eo pipefail  # a failing step (or a bad flag) stops the run, even through tee
cd "$(dirname "$0")"
mkdir -p results
echo "== fetch"
python -W ignore src/fetch.py "$@" | tee results/fetch.txt
for step in check_data features sources check_features tune models evaluate explain when claims weekly_model score plots; do
  echo "== $step"
  python -W ignore "src/$step.py" | tee "results/$step.txt"
done
python -W ignore src/plots.py --deck > /dev/null  # same figures in the deck palette -> results/plots/deck/
