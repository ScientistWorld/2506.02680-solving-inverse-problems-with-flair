"""FLAIR solve step: read the evaluator's inputs, write reconstructions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.celebahq256.interface import load_inputs, save_predictions
from data.flow_prior import load_flow_prior
from method.flair_pixel.solver import FlairConfig, regularizer_weights, solve_flair


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads((args.method_dir / "config.json").read_text())
    cfg = FlairConfig(**config["solver"])
    lcfm = np.asarray(config["lcfm"], dtype=np.float64) if config.get("lcfm") else None
    weights = regularizer_weights(cfg, lcfm)
    inputs = load_inputs(args.input)
    prior = load_flow_prior()
    start = time.time()
    print(f"[flair-solve] {args.method_dir.name}: {inputs['measurements'].shape[0]} instances, "
          f"config {config['solver']}, device {next(prior.parameters()).device}", flush=True)
    preds = solve_flair(prior, inputs["measurements"], inputs["mask"], cfg, weights,
                        log=lambda s: print(s, flush=True))
    save_predictions(args.output, preds)
    print(f"[flair-solve] wrote {args.output} in {time.time() - start:.1f}s, NFE {prior.nfe}", flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
