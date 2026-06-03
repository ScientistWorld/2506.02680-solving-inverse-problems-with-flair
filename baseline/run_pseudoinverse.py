from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.scaled_synthetic.operators import make_operator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/scaled_synthetic/synthetic_faces.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/pseudoinverse_scaled"))
    parser.add_argument("--tasks", nargs="+", default=["inpainting", "sr4"])
    parser.add_argument("--num-test", type=int, default=32)
    parser.add_argument("--noise-std", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    npz = np.load(args.data)
    images = torch.from_numpy(npz["test"][: args.num_test]).float().to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        print(f"[baseline] task={task} num_test={len(images)} device={args.device}", flush=True)
        operator = make_operator(task, images.shape[-1]).to(args.device)
        preds, ys = [], []
        for idx, x in enumerate(images):
            x = x[None]
            gen = torch.Generator(device=args.device).manual_seed(args.seed + idx)
            y = operator.forward(x)
            y = y + args.noise_std * torch.randn(y.shape, generator=gen, device=args.device, dtype=y.dtype)
            preds.append(operator.pseudo_inverse(y).cpu().clamp(0.0, 1.0))
            ys.append(y.cpu())
        task_dir = args.out / task
        task_dir.mkdir(parents=True, exist_ok=True)
        torch.save(torch.cat(preds), task_dir / "predictions.pt")
        torch.save(images.cpu(), task_dir / "targets.pt")
        torch.save(torch.cat(preds), task_dir / "pseudoinverse.pt")
        torch.save(ys, task_dir / "measurements.pt")
        with open(task_dir / "config.json", "w") as f:
            json.dump({**vars(args), "task": task}, f, indent=2, default=str)
        print(f"[baseline] wrote {task_dir}", flush=True)


if __name__ == "__main__":
    main()
