#!/bin/bash
# Job entrypoint: reproduce the reference runs end to end from the final code
# and regenerate the official score files (dev slice -> scores.json and
# scores_train.json; hidden test -> scores_test.json).
#
# The hardening audit that checked this gym (variants, seeds, shortcuts) is
# `bash redteam/hardening/run_hardening.sh`; see HARDENING.md.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

rm -f scoring/scores_train.json scoring/scores_test.json
bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py
