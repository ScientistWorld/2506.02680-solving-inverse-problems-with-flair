"""Prepare a FLAIR submission directory ``outputs/<name>/``.

The setup step does everything that happens offline in the paper: it freezes
the flow prior (empirical OT flow over the training images with fixed noise
endpoints) and calibrates the time-dependent regulariser weight. It writes

* ``prior.pt``     frozen prior bank, noise endpoints, timesteps and weights
* ``config.json``  solver hyper-parameters and seed
* ``solve.sh``     the entrypoint the evaluator calls on unseen measurements

No test instance is touched here; reconstruction happens in ``solve.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path

import numpy as np
import torch

from method.flair_lite.empirical_flow import build_prior

SOLVE_SH = """#!/bin/bash
# FLAIR solver entrypoint: bash solve.sh <inputs.npz> <predictions.npy>
set -euo pipefail
METHOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$METHOD_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
exec python -m method.solve_flair --method-dir "$METHOD_DIR" --input "$1" --output "$2"
"""


def _available_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def write_solve_script(out_dir: Path, body: str = SOLVE_SH) -> None:
    path = out_dir / "solve.sh"
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/flair"))
    parser.add_argument("--data", type=Path, default=Path("data/scaled_synthetic/synthetic_faces.npz"))
    parser.add_argument("--bank-size", type=int, default=512)
    parser.add_argument("--calibration-size", type=int, default=128)
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--ts-min", type=float, default=0.2)
    parser.add_argument("--regularizer-weight", type=float, default=0.08)
    parser.add_argument("--reg-lr", type=float, default=0.35)
    parser.add_argument("--likelihood-weight", type=float, default=0.5)
    parser.add_argument("--likelihood-steps", type=int, default=4)
    parser.add_argument("--data-lr", type=float, default=0.8)
    parser.add_argument("--temperature", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ensemble-size", type=int, default=8)
    parser.add_argument("--no-dta", action="store_true")
    parser.add_argument("--no-hdc", action="store_true")
    parser.add_argument("--no-calibration", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(_available_cpus())
    with np.load(args.data, allow_pickle=False) as npz:
        train = torch.from_numpy(np.asarray(npz["train"], dtype=np.float32))
    if args.bank_size > train.shape[0] or args.calibration_size > train.shape[0]:
        raise ValueError("bank/calibration size exceeds the number of training images")

    prior = build_prior(
        train,
        bank_size=args.bank_size,
        calibration_size=args.calibration_size,
        n_steps=args.n_steps,
        ts_min=args.ts_min,
        temperature=args.temperature,
        seed=args.seed,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(prior, args.out / "prior.pt")
    config = {
        "method": "flair",
        "seed": args.seed,
        "ensemble_size": args.ensemble_size,
        "bank_size": args.bank_size,
        "calibration_size": args.calibration_size,
        "solver": {
            "n_steps": args.n_steps,
            "ts_min": args.ts_min,
            "regularizer_weight": args.regularizer_weight,
            "reg_lr": args.reg_lr,
            "likelihood_weight": args.likelihood_weight,
            "likelihood_steps": args.likelihood_steps,
            "data_lr": args.data_lr,
            "use_dta": not args.no_dta,
            "use_hdc": not args.no_hdc,
            "use_calibration": not args.no_calibration,
        },
        "temperature": args.temperature,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    write_solve_script(args.out)
    print(f"[flair-setup] wrote {args.out} (bank={args.bank_size}, calibration={args.calibration_size}, "
          f"steps={args.n_steps}, ensemble={args.ensemble_size}, seed={args.seed})", flush=True)


if __name__ == "__main__":
    main()
