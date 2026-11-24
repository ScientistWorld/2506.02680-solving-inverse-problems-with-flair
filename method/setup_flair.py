"""Create a FLAIR submission directory ``outputs/<name>/`` (config.json + solve.sh).

FLAIR is training-free: the directory only freezes the solver configuration and
the offline calibration curve. ``solve.sh`` reconstructs whatever measurements
the evaluator hands it.

  python -m method.setup_flair --out outputs/flair                    # reference
  python -m method.setup_flair --out outputs/flair_no_dta --no-dta    # ablation
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from method.flair_pixel.calibrate import DEFAULT_OUT as CALIBRATION_FILE
from method.flair_pixel.solver import FlairConfig

HERE = Path(__file__).resolve().parent
REFERENCE_CONFIG = HERE / "reference_config.json"

SOLVE_SH = """#!/bin/bash
# FLAIR solver entry point: solve.sh <inputs.npz> <predictions.npy>
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -m method.solve_flair --method-dir "$DIR" --input "$1" --output "$2"
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/flair"))
    parser.add_argument("--n-steps", type=int)
    parser.add_argument("--ts-min", type=float)
    parser.add_argument("--regularizer-weight", type=float)
    parser.add_argument("--likelihood-weight", type=float)
    parser.add_argument("--likelihood-steps", type=int)
    parser.add_argument("--data-lr", type=float)
    parser.add_argument("--weighting", choices=["calibrated", "calibrated_shift", "t"])
    parser.add_argument("--alpha-schedule", choices=["1-t", "sqrt(1-t)", "(1-t)^2"])
    parser.add_argument("--no-dta", action="store_true")
    parser.add_argument("--no-hdc", action="store_true")
    parser.add_argument("--ensemble-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    ref = json.loads(REFERENCE_CONFIG.read_text())
    solver = {f.name: ref["solver"].get(f.name, f.default) for f in dataclasses.fields(FlairConfig)}
    overrides = {
        "n_steps": args.n_steps, "ts_min": args.ts_min, "regularizer_weight": args.regularizer_weight,
        "likelihood_weight": args.likelihood_weight, "likelihood_steps": args.likelihood_steps,
        "data_lr": args.data_lr, "weighting": args.weighting, "alpha_schedule": args.alpha_schedule, "ensemble_size": args.ensemble_size,
        "seed": args.seed, "batch_size": args.batch_size,
    }
    solver.update({k: v for k, v in overrides.items() if v is not None})
    if args.no_dta:
        solver["use_dta"] = False
    if args.no_hdc:
        solver["use_hdc"] = False
    lcfm = None
    if solver["weighting"] in ("calibrated", "calibrated_shift"):
        lcfm = json.loads(CALIBRATION_FILE.read_text())["lcfm"]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({"method": "flair", "solver": solver, "lcfm": lcfm}, indent=1) + "\n")
    (args.out / "solve.sh").write_text(SOLVE_SH)
    (args.out / "solve.sh").chmod(0o755)
    print(f"[setup-flair] {args.out}: {solver}")


if __name__ == "__main__":
    main()
