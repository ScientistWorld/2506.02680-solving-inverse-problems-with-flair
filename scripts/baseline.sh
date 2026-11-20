#!/bin/bash
# Set up a baseline submission directory and score it on the public dev slice.
#
# Usage:
#   bash scripts/baseline.sh                 # harmonic (Laplace) fill
#   bash scripts/baseline.sh ddnm|dps|pigdm|pseudoinverse|harmonic

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

NAME="${1:-harmonic}"
python -m baseline.setup_baseline --method "$NAME" --out "outputs/$NAME"
bash scripts/evaluate.sh --runs "outputs/$NAME"
