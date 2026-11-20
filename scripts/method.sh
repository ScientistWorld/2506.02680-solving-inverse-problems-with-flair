#!/bin/bash
# Set up the paper's method (FLAIR) as a submission directory and score it on
# the public dev slice.
#
# FLAIR is training-free: setup freezes the solver configuration and the
# offline calibration curve; outputs/<name>/solve.sh reconstructs whatever
# measurements the evaluator hands it.
#
# Usage:
#   bash scripts/method.sh                                  # reference -> outputs/flair
#   bash scripts/method.sh --out outputs/my_variant --n-steps 100

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

ORIG_ARGS=("$@")
OUT_DIR="outputs/flair"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    --out=*) OUT_DIR="${1#*=}"; shift ;;
    *) shift ;;
  esac
done

python -m method.setup_flair "${ORIG_ARGS[@]}"
bash scripts/evaluate.sh --runs "$OUT_DIR"
