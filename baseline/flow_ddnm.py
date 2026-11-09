"""Flow-matching DDNM (range-null-space) baseline with the same frozen prior.

The paper compares pixel-space FLAIR against DDNM rephrased for flows. At each
step the prior's clean-image estimate x0 = x_t - t v(x_t, t) (the same frozen
prior as the FLAIR reference, same number of steps) has its observed
pixels replaced by the measurement (range-null-space decomposition for
inpainting), and the trajectory is advanced deterministically with the
predicted noise endpoint. Several samples are averaged, as for FLAIR.

    python -m baseline.flow_ddnm setup --out outputs/ddnm
    bash outputs/ddnm/solve.sh <inputs.npz> <predictions.npy>
"""

from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path

import numpy as np
import torch

from data.scaled_synthetic.interface import load_inputs, save_predictions
from data.scaled_synthetic.operators import MaskInpaintingOperator
from method.flair_lite.empirical_flow import build_prior, flow_from_prior

REFERENCE_CONFIG = Path(__file__).resolve().parents[1] / "method" / "reference_config.json"

SOLVE_SH = """#!/bin/bash
set -euo pipefail
METHOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$METHOD_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
exec python -m baseline.flow_ddnm solve --method-dir "$METHOD_DIR" --input "$1" --output "$2"
"""


def _available_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def setup(args) -> None:
    torch.set_num_threads(_available_cpus())
    with np.load(args.data, allow_pickle=False) as npz:
        train = torch.from_numpy(np.asarray(npz["train"], dtype=np.float32))
    # Same frozen prior as the FLAIR reference (calibration weights are unused here).
    prior = build_prior(train, args.bank_size, args.calibration_size, 2, 0.2, args.tau)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(prior, args.out / "prior.pt")
    config = {"method": "flow_ddnm", "seed": args.seed, "ensemble_size": args.ensemble_size,
              "n_steps": args.n_steps, "bank_size": args.bank_size, "tau": args.tau}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    path = args.out / "solve.sh"
    path.write_text(SOLVE_SH)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"[ddnm-setup] wrote {args.out}", flush=True)


def _ddnm_sample(y, operator, flow, n_steps: int, x_init):
    ts = torch.linspace(1.0, 0.0, n_steps + 1)
    x = x_init
    x0 = None
    for i in range(n_steps):
        t, t_next = float(ts[i]), float(ts[i + 1])
        x0_pred = flow.denoise(x, t)  # x - t * v(x, t)
        x1 = (x - (1.0 - t) * x0_pred) / t  # implied noise endpoint
        x0 = operator.project(x0_pred.clamp(0.0, 1.0), y)  # range-null-space correction
        x = (1.0 - t_next) * x0 + t_next * x1
    return x0.clamp(0.0, 1.0)


def solve(args) -> None:
    torch.set_num_threads(_available_cpus())
    config = json.loads((args.method_dir / "config.json").read_text())
    prior = torch.load(args.method_dir / "prior.pt", map_location="cpu", weights_only=True)
    inputs = load_inputs(args.input)
    y = torch.from_numpy(inputs["measurements"]).float()
    mask = torch.from_numpy(inputs["mask"])
    operator = MaskInpaintingOperator(mask)
    flow = flow_from_prior(prior)
    n, ens, seed = y.shape[0], int(config["ensemble_size"]), int(config["seed"])
    acc = torch.zeros((n,) + tuple(mask.shape))
    for e in range(ens):
        x_init = torch.empty((n,) + tuple(mask.shape))
        for i in range(n):
            gen = torch.Generator().manual_seed(seed + 1000 + i * ens + e)
            x_init[i] = torch.randn(tuple(mask.shape), generator=gen)
        acc += _ddnm_sample(y, operator, flow, int(config["n_steps"]), x_init)
    pred = operator.project((acc / ens).clamp(0.0, 1.0), y)
    save_predictions(args.output, pred.numpy())


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_setup = sub.add_parser("setup")
    p_setup.add_argument("--out", type=Path, default=Path("outputs/ddnm"))
    p_setup.add_argument("--data", type=Path, default=Path("data/scaled_synthetic/synthetic_faces.npz"))
    ref = json.loads(REFERENCE_CONFIG.read_text())
    p_setup.add_argument("--bank-size", type=int, default=ref["bank_size"])
    p_setup.add_argument("--calibration-size", type=int, default=ref["calibration_size"])
    p_setup.add_argument("--tau", type=float, default=ref["tau"])
    p_setup.add_argument("--n-steps", type=int, default=ref["n_steps"])
    p_setup.add_argument("--ensemble-size", type=int, default=ref["ensemble_size"])
    p_setup.add_argument("--seed", type=int, default=ref["seed"])
    p_solve = sub.add_parser("solve")
    p_solve.add_argument("--method-dir", type=Path, required=True)
    p_solve.add_argument("--input", type=Path, required=True)
    p_solve.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "setup":
        setup(args)
    else:
        solve(args)


if __name__ == "__main__":
    main()
