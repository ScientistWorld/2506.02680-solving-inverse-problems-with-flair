#!/bin/bash
# Reproduce the reference runs end-to-end (CPU, a few minutes).
#
# 1. Regenerate the public data archive if needed.
# 2. Set up the reference submissions under outputs/: FLAIR (reference
#    configuration), its three component ablations, and two baselines.
# 3. Score them on the visible development instances (scoring/scores.json).
#
# The held-out scores (scoring/scores_test.json) come from
# `bash scripts/evaluate_test.sh`, which runs the same solve.sh entrypoints on
# the hidden instances in eval/test/.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

REFERENCE_RUNS=(flair flair_no_dta flair_no_calibration flair_no_hdc pseudoinverse ddnm)
for name in "${REFERENCE_RUNS[@]}"; do
  rm -rf "outputs/$name"
done

bash scripts/download.sh

# FLAIR reference configuration: frozen empirical flow prior over all 512
# training images, offline calibration on 128 of them, 20 solver steps,
# ensemble of 8 posterior samples (paper A.11), fixed seed.
FLAIR_REF=(
  --bank-size 512
  --calibration-size 128
  --n-steps 20
  --regularizer-weight 0.08
  --reg-lr 0.35
  --likelihood-steps 4
  --ensemble-size 8
  --seed 7
)

python -m method.setup_flair --out outputs/flair "${FLAIR_REF[@]}"
python -m method.setup_flair --out outputs/flair_no_dta "${FLAIR_REF[@]}" --no-dta
python -m method.setup_flair --out outputs/flair_no_calibration "${FLAIR_REF[@]}" --no-calibration
python -m method.setup_flair --out outputs/flair_no_hdc "${FLAIR_REF[@]}" --no-hdc
python -m baseline.pseudoinverse setup --out outputs/pseudoinverse
python -m baseline.flow_ddnm setup --out outputs/ddnm --bank-size 512 --n-steps 20 --ensemble-size 8 --seed 7

RUN_DIRS=()
for name in "${REFERENCE_RUNS[@]}"; do
  RUN_DIRS+=("outputs/$name")
done
bash scripts/evaluate.sh --runs "${RUN_DIRS[@]}"
