#!/bin/bash
# Set up a baseline submission directory and score it on the visible
# development instances.
#
# Usage:
#   bash scripts/baseline.sh            # pseudoinverse (zero-fill)
#   bash scripts/baseline.sh ddnm       # flow-matching DDNM with the same prior

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

NAME="${1:-pseudoinverse}"
case "$NAME" in
  pseudoinverse) python -m baseline.pseudoinverse setup --out outputs/pseudoinverse ;;
  ddnm) python -m baseline.flow_ddnm setup --out outputs/ddnm ;;
  *) echo "unknown baseline: $NAME" >&2; exit 2 ;;
esac
bash scripts/evaluate.sh --runs "outputs/$NAME"
