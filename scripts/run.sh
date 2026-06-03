#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

rm -rf outputs/pseudoinverse_scaled outputs/flair_scaled scoring/scores.json

bash scripts/download.sh
python -m baseline.run_pseudoinverse --tasks inpainting sr4 --num-test 4
python -m method.run_scaled \
  --tasks inpainting sr4 \
  --num-test 4 \
  --bank-size 64 \
  --calibration-size 32 \
  --n-steps 20 \
  --regularizer-weight 0.08 \
  --reg-lr 0.35 \
  --likelihood-steps 4 \
  --ensemble-size 8
bash scripts/evaluate.sh
python validate.py --compare
