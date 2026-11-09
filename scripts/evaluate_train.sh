#!/bin/bash
# Visible train-slice evaluator: runs every outputs/<name>/solve.sh on the
# public development instances and writes scoring/scores_train.json.
#   bash scripts/evaluate_train.sh                       # every method on disk
#   bash scripts/evaluate_train.sh --runs outputs/<name> # a subset

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

mkdir -p scoring

python -m eval.train.evaluate "$@"
