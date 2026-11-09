#!/bin/bash
# Reproduce the reference runs end-to-end (CPU, a few minutes).
#
# 1. Regenerate the public data archive if needed.
# 2. Set up the reference submissions under outputs/: FLAIR (reference
#    configuration in method/reference_config.json), its three component
#    ablations, and three baselines (zero-fill, mean-fill, flow DDNM).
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

REFERENCE_RUNS=(flair flair_no_dta flair_no_calibration flair_no_hdc pseudoinverse mean_fill ddnm)
for name in "${REFERENCE_RUNS[@]}"; do
  rm -rf "outputs/$name"
done

bash scripts/download.sh

# FLAIR reference configuration: method/reference_config.json (frozen flow
# prior over 448 training images, calibration on 64 held-out training images,
# ensemble of 8 posterior samples, fixed seed; tau / weight / steps selected on
# the visible dev slice by method/tune_reference.py).
python -m method.setup_flair --out outputs/flair
python -m method.setup_flair --out outputs/flair_no_dta --no-dta
python -m method.setup_flair --out outputs/flair_no_calibration --no-calibration
python -m method.setup_flair --out outputs/flair_no_hdc --no-hdc
python -m baseline.pseudoinverse setup --out outputs/pseudoinverse
python -m baseline.mean_fill setup --out outputs/mean_fill
python -m baseline.flow_ddnm setup --out outputs/ddnm

RUN_DIRS=()
for name in "${REFERENCE_RUNS[@]}"; do
  RUN_DIRS+=("outputs/$name")
done
bash scripts/evaluate.sh --runs "${RUN_DIRS[@]}"
