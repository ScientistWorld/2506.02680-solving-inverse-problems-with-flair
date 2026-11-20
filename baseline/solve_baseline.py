"""Baseline solve step: read the evaluator's inputs, write reconstructions."""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

from baseline.flow_samplers import SamplerConfig, solve_flow_baseline
from baseline.simple_fill import harmonic_fill, zero_fill
from data.celebahq256.interface import load_inputs, save_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads((args.method_dir / "config.json").read_text())
    inputs = load_inputs(args.input)
    y, m = inputs["measurements"], inputs["mask"]
    start = time.time()
    method = config["method"]
    if method == "pseudoinverse":
        preds = zero_fill(y, m)
    elif method == "harmonic":
        preds = harmonic_fill(y, m)
    else:
        from data.flow_prior import load_flow_prior

        fields = {f.name for f in dataclasses.fields(SamplerConfig)}
        cfg = SamplerConfig(**{k: v for k, v in config.items() if k in fields})
        prior = load_flow_prior()
        print(f"[baseline-solve] {args.method_dir.name}: {y.shape[0]} instances, {cfg}", flush=True)
        preds = solve_flow_baseline(prior, y, m, inputs["noise_std"], cfg, log=lambda s: print(s, flush=True))
    save_predictions(args.output, preds)
    print(f"[baseline-solve] {method}: wrote {args.output} in {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
