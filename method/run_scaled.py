from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from method.flair_lite.empirical_flow import EmpiricalOTFlow, calibrate_regularizer
from method.flair_lite.solver import FlairConfig, solve_flair
from data.scaled_synthetic.operators import make_operator


def _task_seed_offset(task: str) -> int:
    if task == "inpainting":
        return 0
    if task == "sr4":
        return 100_000
    return 200_000


def run_task(task: str, images: torch.Tensor, train: torch.Tensor, args, out_dir: Path) -> None:
    size = images.shape[-1]
    print(
        f"[flair] task={task} num_test={len(images)} bank={args.bank_size} "
        f"calibration={args.calibration_size} steps={args.n_steps} device={args.device}",
        flush=True,
    )
    operator = make_operator(task, size).to(args.device)
    seed_offset = _task_seed_offset(task)
    bank_gen = torch.Generator(device=args.device).manual_seed(args.seed + seed_offset + 17)
    bank_noise = torch.randn(
        train[: args.bank_size].shape,
        generator=bank_gen,
        device=args.device,
        dtype=train.dtype,
    )
    flow = EmpiricalOTFlow(train[: args.bank_size], bank_noise, args.temperature).to(args.device)
    timesteps = torch.linspace(1.0, args.ts_min, args.n_steps, device=args.device)
    print("[flair] calibrating regularizer", flush=True)
    reg_weights = calibrate_regularizer(flow, train[: args.calibration_size], timesteps)

    cfg = FlairConfig(
        n_steps=args.n_steps,
        ts_min=args.ts_min,
        regularizer_weight=args.regularizer_weight,
        likelihood_weight=args.likelihood_weight_sr4 if task == "sr4" else args.likelihood_weight_inpainting,
        likelihood_steps=args.likelihood_steps,
        data_lr=args.data_lr_sr4 if task == "sr4" else args.data_lr_inpainting,
        reg_lr=args.reg_lr,
        use_dta=not args.no_dta,
        use_hdc=not args.no_hdc,
        use_calibration=not args.no_calibration,
    )

    preds = []
    inputs = []
    ys = []
    for idx, x in enumerate(images):
        print(f"[flair] reconstructing {task} sample {idx + 1}/{len(images)}", flush=True)
        x = x[None].to(args.device)
        gen = torch.Generator(device=args.device).manual_seed(args.seed + idx)
        y = operator.forward(x)
        y = y + args.noise_std * torch.randn(y.shape, generator=gen, device=args.device, dtype=y.dtype)
        sample_preds = []
        for ensemble_idx in range(args.ensemble_size):
            pred_i = solve_flair(
                y,
                operator,
                flow,
                cfg,
                reg_weights,
                seed=args.seed + seed_offset + 1000 + idx * args.ensemble_size + ensemble_idx,
            )
            sample_preds.append(pred_i)
        pred = torch.stack(sample_preds, dim=0).mean(dim=0).clamp(0.0, 1.0)
        if cfg.use_hdc and hasattr(operator, "project") and args.ensemble_size > 1:
            try:
                pred = operator.project(pred, y, steps=cfg.likelihood_steps, lr=cfg.data_lr).detach()
            except TypeError:
                pred = operator.project(pred, y).detach()
        preds.append(pred.cpu())
        inputs.append(operator.pseudo_inverse(y).cpu())
        ys.append(y.cpu())

    task_dir = out_dir / task
    task_dir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.cat(preds), task_dir / "predictions.pt")
    torch.save(images.cpu(), task_dir / "targets.pt")
    torch.save(torch.cat(inputs), task_dir / "pseudoinverse.pt")
    torch.save(ys, task_dir / "measurements.pt")
    with open(task_dir / "config.json", "w") as f:
        json.dump({**vars(args), "task": task}, f, indent=2, default=str)
    print(f"[flair] wrote {task_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/scaled_synthetic/synthetic_faces.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/flair_scaled"))
    parser.add_argument("--tasks", nargs="+", default=["inpainting", "sr4"])
    parser.add_argument("--num-test", type=int, default=32)
    parser.add_argument("--bank-size", type=int, default=256)
    parser.add_argument("--calibration-size", type=int, default=96)
    parser.add_argument("--n-steps", type=int, default=50)
    parser.add_argument("--ts-min", type=float, default=0.2)
    parser.add_argument("--regularizer-weight", type=float, default=0.4)
    parser.add_argument("--likelihood-weight-inpainting", type=float, default=0.5)
    parser.add_argument("--likelihood-weight-sr4", type=float, default=32.0)
    parser.add_argument("--likelihood-steps", type=int, default=8)
    parser.add_argument("--data-lr-inpainting", type=float, default=0.8)
    parser.add_argument("--data-lr-sr4", type=float, default=0.04)
    parser.add_argument("--reg-lr", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.18)
    parser.add_argument("--noise-std", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ensemble-size", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-dta", action="store_true")
    parser.add_argument("--no-hdc", action="store_true")
    parser.add_argument("--no-calibration", action="store_true")
    args = parser.parse_args()

    npz = np.load(args.data)
    train = torch.from_numpy(npz["train"]).float().to(args.device)
    test = torch.from_numpy(npz["test"][: args.num_test]).float()
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        run_task(task, test, train, args, args.out)


if __name__ == "__main__":
    main()
