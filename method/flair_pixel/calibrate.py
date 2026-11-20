"""Offline accuracy calibration of the flow prior (paper Sec. 4 "Accuracy Calibration", A.6).

For each of ``n_t`` linearly spaced times between 1 and 0 the conditional
flow-matching error ``|| v(x_t, t) - (eps - x_0) ||^2`` (mean over pixels) is
averaged over the public calibration images; FLAIR's regulariser weight is the
reciprocal of this curve. Writes ``calibration/lcfm_rf_celebahq256.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.celebahq256.images import load_public
from data.flow_prior import load_flow_prior

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "calibration" / "lcfm_rf_celebahq256.json"


@torch.no_grad()
def calibrate(prior, images01: np.ndarray, n_t: int = 100, seed: int = 0, batch: int = 8) -> np.ndarray:
    device = next(prior.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    ts = np.linspace(1.0, 0.0, n_t)
    losses = np.zeros(n_t)
    for k, t in enumerate(ts):
        total = 0.0
        for s in range(0, images01.shape[0], batch):
            x0 = torch.from_numpy(images01[s:s + batch]).to(device) * 2.0 - 1.0
            eps = torch.randn(x0.shape, generator=gen).to(device)
            x_t = (1.0 - t) * x0 + t * eps
            v = prior.velocity(x_t, float(t))
            total += float(((v - (eps - x0)) ** 2).mean(dim=(1, 2, 3)).sum())
        losses[k] = total / images01.shape[0]
        if k % 10 == 0:
            print(f"[calibrate] t={t:.3f} L_CFM={losses[k]:.5f}", flush=True)
    return losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-t", type=int, default=100)
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    images = load_public("calib")[: args.num_images]
    prior = load_flow_prior()
    losses = calibrate(prior, images, n_t=args.n_t, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "description": "Mean conditional flow-matching error of the RF CelebA-HQ 256 prior on "
                       f"{images.shape[0]} public calibration images; index 0 is t = 1, last is t = 0.",
        "t": [float(t) for t in np.linspace(1.0, 0.0, args.n_t)],
        "lcfm": [float(x) for x in losses],
    }, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
