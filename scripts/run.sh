#!/bin/bash
# Job entry point. Rebuilds the real-face benchmark end to end on a GPU node:
#   0. public calibration/dev images and (first run only) the hidden test set
#   1. offline calibration of FLAIR's regulariser weight
#   2. timing / sanity probe of the frozen flow prior
#   3. dev-slice tuning of the flow baselines' guidance strength
#   4. reference set (FLAIR, ablations, baselines) through the train and the
#      hidden-test evaluator, alone on the node -> scoring/scores_{train,test}.json
#   4b. dev-slice search for a better FLAIR within the 50-NFE budget (two rounds)
#   5. hardening audit (variants and shortcuts), sharded over the GPUs
# Every phase is resumable.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
mkdir -p logs/phase

echo "=== environment $(date)"
nvidia-smi || true
python -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"

set -e

echo "=== phase 0: data $(date)"
bash scripts/download.sh
if [ ! -f eval/test/hidden_celebahq256.npz ]; then
  python -m eval.test.build_hidden --parquet tmp/celebahq_val/validation.parquet
fi

echo "=== phase 1: calibration $(date)"
[ -f method/flair_pixel/calibration/lcfm_rf_celebahq256.json ] || python -m method.flair_pixel.calibrate

echo "=== phase 2: timing $(date)"
python redteam/realface/timing.py 2>&1 | tee logs/phase/timing.log

echo "=== phase 2b: smoke test on 8 dev instances $(date)"
if [ ! -f logs/phase/smoke.json ]; then
  rm -rf outputs/_smoke
  python -m method.setup_flair --out outputs/_smoke/flair
  python -m method.setup_flair --out outputs/_smoke/flair_no_dta --no-dta
  for b in ddnm dps pigdm harmonic; do python -m baseline.setup_baseline --method $b --out outputs/_smoke/$b; done
  python -m eval.train.evaluate --limit 8 --out logs/phase/smoke.json --log-dir logs/phase/smoke \
    --runs outputs/_smoke/flair outputs/_smoke/flair_no_dta outputs/_smoke/ddnm outputs/_smoke/dps \
           outputs/_smoke/pigdm outputs/_smoke/harmonic
  rm -rf outputs/_smoke
fi

echo "=== phase 3: baseline tuning $(date)"
TODO=$(python - <<'EOF'
import json
from pathlib import Path
print(" ".join(m for m in ("ddnm", "dps", "pigdm")
               if "sweep" not in json.loads(Path(f"baseline/configs/{m}.json").read_text())))
EOF
)
if [ -n "$TODO" ]; then
  python -m baseline.tune_baselines --methods $TODO
fi

echo "=== phase 4: reference set $(date)"
if [ ! -f logs/phase/reference.done ]; then
  rm -rf outputs
  bash scripts/reproduce.sh --setup-only
  bash scripts/evaluate_train.sh
  cp scoring/scores_train.json scoring/scores.json
  bash scripts/evaluate_test.sh
  touch logs/phase/reference.done
fi

echo "=== phase 4b: dev sweep $(date)"
[ -f redteam/realface/results/dev_sweep_selection.json ] || python redteam/realface/dev_sweep.py
[ -f redteam/realface/results/dev_sweep2_selection.json ] || python redteam/realface/dev_sweep.py --round2

echo "=== phase 5: audit $(date)"
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
set +e
if [ "$NGPU" -ge 2 ]; then
  python redteam/realface/run_audit.py --shard 0 --num-shards 2 --device cuda:0 > logs/phase/audit0.log 2>&1 &
  P0=$!
  python redteam/realface/run_audit.py --shard 1 --num-shards 2 --device cuda:1 > logs/phase/audit1.log 2>&1 &
  P1=$!
  wait $P0 $P1
else
  python redteam/realface/run_audit.py --shard 0 --num-shards 1 --device cuda:0 > logs/phase/audit0.log 2>&1
fi
tail -n 30 logs/phase/audit*.log
python redteam/realface/summarize.py
echo "=== done $(date)"
