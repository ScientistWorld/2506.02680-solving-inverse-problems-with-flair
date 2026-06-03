#!/bin/bash
# Audit validation job for the compact FLAIR reproduction.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

rm -rf outputs/pseudoinverse_scaled outputs/flair_scaled scoring/scores.json

bash scripts/reproduce.sh
python validate.py --compare
