#!/bin/bash
# Inpainting ablation job for the compact FLAIR reproduction.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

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
