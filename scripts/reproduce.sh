#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and regenerates the
# compact benchmark score file, including the local component ablations
# used to validate measurement-consistency behavior.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

rm -rf \
  outputs/pseudoinverse_scaled \
  outputs/flair_scaled \
  outputs/flair_no_dta \
  outputs/flair_no_hdc \
  outputs/flair_no_calibration \
  scoring/scores.json

bash scripts/download.sh
python -m baseline.run_pseudoinverse --tasks inpainting --num-test 4 --device cpu

COMMON_ARGS=(
  --tasks inpainting
  --num-test 4
  --bank-size 64
  --calibration-size 32
  --n-steps 20
  --regularizer-weight 0.08
  --reg-lr 0.35
  --likelihood-steps 4
  --ensemble-size 8
  --device cpu
)

python -m method.run_scaled "${COMMON_ARGS[@]}" --out outputs/flair_scaled
python -m method.run_scaled "${COMMON_ARGS[@]}" --out outputs/flair_no_dta --no-dta
python -m method.run_scaled "${COMMON_ARGS[@]}" --out outputs/flair_no_hdc --no-hdc
python -m method.run_scaled "${COMMON_ARGS[@]}" --out outputs/flair_no_calibration --no-calibration

bash scripts/evaluate.sh \
  --runs \
  outputs/pseudoinverse_scaled \
  outputs/flair_scaled \
  outputs/flair_no_dta \
  outputs/flair_no_hdc \
  outputs/flair_no_calibration \
  --names \
  pseudoinverse \
  flair \
  flair_no_dta \
  flair_no_hdc \
  flair_no_calibration

python validate.py --compare
