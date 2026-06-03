#!/bin/bash
# Held-out test-slice evaluator for compatible method output artifacts.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

python -m eval.test.evaluate "$@"
