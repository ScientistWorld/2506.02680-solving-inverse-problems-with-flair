#!/bin/bash
# Held-out test evaluator: runs every outputs/<name>/solve.sh on the hidden
# instances owned by eval/test/ and writes scoring/scores_test.json.
# Takes no arguments.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

mkdir -p scoring

python -m eval.test.evaluate "$@"
