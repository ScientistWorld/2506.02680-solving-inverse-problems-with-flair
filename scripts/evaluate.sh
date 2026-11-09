#!/bin/bash
# Standard evaluation entrypoint (visible development instances).
#
# Self-contained: uses only eval/ and the public data archive; never imports
# method/. Every method is a directory outputs/<name>/ with an executable
# solve.sh (see briefing/evaluation.md for the contract). The evaluator builds
# the noisy measurements itself, runs each solver on them, and recomputes all
# metrics from the returned reconstructions.
#
# Writes scoring/scores.json. Example:
#   bash scripts/evaluate.sh                                  # every method on disk
#   bash scripts/evaluate.sh --runs outputs/flair outputs/pseudoinverse

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

mkdir -p scoring

python -m eval.train.evaluate --out scoring/scores.json "$@"
