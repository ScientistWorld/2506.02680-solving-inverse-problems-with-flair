"""Prepare a FLAIR submission directory ``outputs/<name>/``.

The setup step does everything that happens offline in the paper: it freezes
the flow prior (flow-matching velocity of the empirical training-image
distribution) and calibrates the time-dependent regulariser weight on held-out
training images. It writes

* ``prior.pt``     frozen prior bank, prior temperature, timesteps and weights
* ``config.json``  solver hyper-parameters and seed
* ``solve.sh``     the entrypoint the evaluator calls on unseen measurements

No test instance is touched here; reconstruction happens in ``solve.sh``.
Defaults come from ``method/reference_config.json`` (the reference run); any
flag overrides them.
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


REFERENCE_CONFIG = Path(__file__).resolve().parent / "reference_config.json"


def reference_defaults() -> dict:
    cfg = json.loads(REFERENCE_CONFIG.read_text())
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def main() -> None:
    ref = reference_defaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/flair"))
    parser.add_argument("--data", type=Path, default=Path("data/scaled_synthetic/synthetic_faces.npz"))
    parser.add_argument("--bank-size", type=int, default=ref["bank_size"])
    parser.add_argument("--calibration-size", type=int, default=ref["calibration_size"])
    parser.add_argument("--tau", type=float, default=ref["tau"])
    parser.add_argument("--n-steps", type=int, default=ref["n_steps"])
    parser.add_argument("--ts-min", type=float, default=ref["ts_min"])
    parser.add_argument("--regularizer-weight", type=float, default=ref["regularizer_weight"])
    parser.add_argument("--reg-lr", type=float, default=ref["reg_lr"])
    parser.add_argument("--likelihood-weight", type=float, default=ref["likelihood_weight"])
    parser.add_argument("--likelihood-steps", type=int, default=ref["likelihood_steps"])
    parser.add_argument("--data-lr", type=float, default=ref["data_lr"])
    parser.add_argument("--seed", type=int, default=ref["seed"])
    parser.add_argument("--ensemble-size", type=int, default=ref["ensemble_size"])
    parser.add_argument("--no-dta", action="store_true")
    parser.add_argument("--no-hdc", action="store_true")
    parser.add_argument("--no-calibration", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(_available_cpus())
    with np.load(args.data, allow_pickle=False) as npz:
        train = torch.from_numpy(np.asarray(npz["train"], dtype=np.float32))
    prior = build_prior(
        train,
        bank_size=args.bank_size,
        calibration_size=args.calibration_size,
        n_steps=args.n_steps,
        ts_min=args.ts_min,
        tau=args.tau,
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
        "tau": args.tau,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    write_solve_script(args.out)
    print(f"[flair-setup] wrote {args.out} (bank={args.bank_size}, calibration={args.calibration_size}, "
          f"tau={args.tau}, steps={args.n_steps}, weight={args.regularizer_weight}, ensemble={args.ensemble_size}, "
          f"seed={args.seed})", flush=True)


if __name__ == "__main__":
    main()
