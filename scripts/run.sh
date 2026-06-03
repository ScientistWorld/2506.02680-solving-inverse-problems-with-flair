#!/bin/bash
# Re-run the compact core-claim reproduction and refresh split scores.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
