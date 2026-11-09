#!/bin/bash
# Download / generate all data needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after generation: < 10 MB
#
# The benchmark uses a deterministic procedural dataset, so there are no
# external files to fetch. The public archive (512 prior/training images and
# 64 visible development instances) is regenerated if it is missing or stale.
# The held-out test instances are not produced here; they ship in eval/test/.
# Idempotent: safe to run repeatedly.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads data/scaled_synthetic

ARCHIVE=data/scaled_synthetic/synthetic_faces.npz
if [ ! -f "$ARCHIVE" ] || ! python -c "import numpy as np, sys; f = np.load('$ARCHIVE'); sys.exit(0 if {'train', 'dev'} <= set(f.files) else 1)"; then
  python data/scaled_synthetic/generate.py --out-dir data/scaled_synthetic --train 512 --dev 64 --size 32
fi
