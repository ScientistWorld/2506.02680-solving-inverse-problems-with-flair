#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

ORIG_ARGS=("$@")
OUT_DIR="outputs/flair_scaled"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    --out=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    *)
      shift
      ;;
  esac
done

python -m method.run_scaled "${ORIG_ARGS[@]}"
bash scripts/evaluate.sh --runs "$OUT_DIR" --names flair
