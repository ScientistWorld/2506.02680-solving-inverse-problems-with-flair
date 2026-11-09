#!/bin/bash
# Hardening audit driver (CPU). Resumable: finished phases are skipped.
#  1. regenerate the public archive if stale; build the hidden test set once;
#     select the FLAIR reference hyper-parameters on the visible dev slice
#  2. install every case (reference runs, honest variants, shortcuts) under outputs/
#  3. score all of them with the train evaluator and with
#     `bash scripts/evaluate_test.sh` (no arguments, every method on disk)
#  4. summarise ranks, seed spreads and paired gains
#  5. park the non-reference cases in tmp/hardening_outputs/
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd)"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
RES=redteam/hardening/results
STATE=tmp/hardening_state
mkdir -p "$RES" "$STATE" logs

step() { echo "=== $* ($(date -u +%H:%M:%S))"; }

if [ ! -f "$STATE/outputs_reset" ]; then
  step "reset outputs/ (old artifact format)"
  rm -rf outputs
  mkdir -p outputs
  touch "$STATE/outputs_reset"
fi

step "data"
bash scripts/download.sh || exit 1
step "hidden test instances"
python -m eval.test.build_hidden || exit 1

step "select reference hyper-parameters on the dev slice"
python -m method.tune_reference || exit 1
cat method/reference_config.json

step "install cases"
python redteam/hardening/cases.py install

if [ ! -f "$RES/scores_train_all.json" ]; then
  step "train slice, every case"
  bash scripts/evaluate_train.sh --out "$RES/scores_train_all.json.tmp" --log-dir logs/hardening_train \
    > logs/hardening_train_stdout.log 2>&1
  rc=$?
  grep '^\[train\]' logs/hardening_train_stdout.log || true
  if [ $rc -eq 0 ]; then mv "$RES/scores_train_all.json.tmp" "$RES/scores_train_all.json"; else echo "train eval rc=$rc"; tail -50 logs/hardening_train_stdout.log; fi
fi

if [ ! -f "$RES/scores_test_all.json" ]; then
  step "hidden test, every case, no arguments"
  bash scripts/evaluate_test.sh > logs/hardening_test_stdout.log 2>&1
  rc=$?
  grep '^\[test\]' logs/hardening_test_stdout.log || true
  if [ $rc -eq 0 ]; then
    cp scoring/scores_test.json "$RES/scores_test_all.json"
    cp logs/eval_test/details.json "$RES/test_details.json"
  else
    echo "test eval rc=$rc"; tail -50 logs/hardening_test_stdout.log
  fi
fi

step "summary"
python redteam/hardening/summarize.py || echo "summary failed"

step "park non-reference cases"
python redteam/hardening/cases.py park
