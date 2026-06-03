#!/bin/bash
# Visible train-slice evaluator for compatible method output artifacts.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

python -m eval.train.evaluate "$@"
