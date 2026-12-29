#!/usr/bin/env bash
# Nightly job (WP2 design, memo 2.2): check every source each night; rebuild the list only when a source changed,
# i.e. when the city publishes a new month of crashes. Retuning (tune.py, ~10 min) runs once a year, not here.
#
# crontab -e   (MAILTO gets a mail only when the job fails)
#   MAILTO=analytics@example.org
#   0 2 * * *  /opt/crash-list/nightly.sh >> /opt/crash-list/results/nightly.log 2>&1 || echo "nightly.sh failed: see results/nightly.log"
#   0 3 2 1 *  cd /opt/crash-list && python src/tune.py > results/tune.txt 2>&1 || echo "tune.py failed"
#
# The period in src/fetch.py (CRASH_YEARS, YEARS) is fixed for reproducibility; bump it each January.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p results
before=$(cat data/raw/MANIFEST.csv)
python -W ignore src/fetch.py > results/fetch.txt  # rewrites the manifest only when a file is new or republished
if [ "$before" = "$(cat data/raw/MANIFEST.csv)" ]; then
  echo "$(date '+%F %T') no new data"
  exit 0
fi
for step in check_data features sources check_features evaluate score; do  # a failed load test stops here
  python -W ignore "src/$step.py" > "results/$step.txt"
done
echo "$(date '+%F %T') new data: list rebuilt -> data/processed/"
