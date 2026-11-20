#!/bin/bash
# Reproduce the reference runs end to end.
#
# 1. Fetch the flow prior and LPIPS weights (scripts/download.sh).
# 2. Calibrate FLAIR's regulariser weight on the public calibration images
#    (skipped if method/flair_pixel/calibration/lcfm_rf_celebahq256.json exists).
# 3. Set up the reference submissions under outputs/: FLAIR (paper settings,
#    method/reference_config.json), its three component ablations, the paper's
#    pixel-space baselines rephrased for the flow prior (DDNM, DPS, PiGDM, with
#    the dev-tuned settings in baseline/configs/) and two prior-free fills.
# 4. Score them on the public dev slice (scoring/scores.json).
#    --setup-only stops after step 3.
#
# The held-out scores (scoring/scores_test.json) come from
# `bash scripts/evaluate_test.sh`, which runs the same solve.sh entry points on
# the hidden instances in eval/test/. Needs a GPU (about 0.5-2 s per image per
# FLAIR-type method on an A100-class GPU).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

bash scripts/download.sh
[ -f method/flair_pixel/calibration/lcfm_rf_celebahq256.json ] || python -m method.flair_pixel.calibrate

python -m method.setup_flair --out outputs/flair
python -m method.setup_flair --out outputs/flair_no_dta --no-dta
python -m method.setup_flair --out outputs/flair_no_crw --weighting t
python -m method.setup_flair --out outputs/flair_no_hdc --no-hdc
for b in ddnm dps pigdm pseudoinverse harmonic; do
  python -m baseline.setup_baseline --method "$b" --out "outputs/$b"
done

if [ "${1:-}" != "--setup-only" ]; then
  bash scripts/evaluate.sh
fi
