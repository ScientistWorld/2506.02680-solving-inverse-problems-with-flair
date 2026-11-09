"""FLAIR solve step: read evaluator inputs, write reconstructions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from data.scaled_synthetic.interface import load_inputs, save_predictions
from data.scaled_synthetic.operators import MaskInpaintingOperator
from method.flair_lite.empirical_flow import flow_from_prior
from method.flair_lite.solver import FlairConfig, solve_flair_ensemble


def _available_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(_available_cpus())
    config = json.loads((args.method_dir / "config.json").read_text())
    prior = torch.load(args.method_dir / "prior.pt", map_location="cpu", weights_only=True)
    inputs = load_inputs(args.input)

    y = torch.from_numpy(inputs["measurements"]).float()
    mask = torch.from_numpy(inputs["mask"])
    operator = MaskInpaintingOperator(mask)
    flow = flow_from_prior(prior)
    solver_cfg = dict(config["solver"])
    solver_cfg["noise_std"] = inputs["noise_std"]
    cfg = FlairConfig(**solver_cfg)
    if len(prior["reg_weights"]) != cfg.n_steps:
        raise ValueError("prior calibration does not match the configured number of steps")

    print(f"[flair-solve] {args.method_dir.name}: {y.shape[0]} instances, ensemble={config['ensemble_size']}, "
          f"steps={cfg.n_steps}", flush=True)
    preds = solve_flair_ensemble(
        y,
        operator,
        flow,
        cfg,
        prior["reg_weights"],
        seed=int(config["seed"]),
        ensemble_size=int(config["ensemble_size"]),
        image_shape=tuple(mask.shape),
    )
    save_predictions(args.output, preds.detach().numpy())
    print(f"[flair-solve] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
