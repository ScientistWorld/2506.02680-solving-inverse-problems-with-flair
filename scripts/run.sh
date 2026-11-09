#!/bin/bash
# Job entrypoint: hardening audit, then the reference reproduction and the
# official reference-only score files.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

bash redteam/hardening/run_hardening.sh

# Reference runs end to end from the final code, then both slices.
rm -f scoring/scores_train.json scoring/scores_test.json
bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py || true
