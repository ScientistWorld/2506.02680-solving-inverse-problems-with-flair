#!/bin/bash
# Train/test split scoring over existing method output artifacts.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
