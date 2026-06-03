from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.scaled_synthetic.operators import make_operator
from eval.metrics import high_frequency_cosine, psnr, ssim_simple


def _inpainting_hole_crop(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    missing = ~mask[0]
    rows = torch.nonzero(missing.any(dim=1), as_tuple=False).flatten()
    cols = torch.nonzero(missing.any(dim=0), as_tuple=False).flatten()
    if rows.numel() == 0 or cols.numel() == 0:
        raise ValueError("Inpainting mask has no hidden region to score.")
    return x[:, :, int(rows.min()): int(rows.max()) + 1, int(cols.min()): int(cols.max()) + 1]


def _region_metrics(task: str, pred: torch.Tensor, target: torch.Tensor, operator) -> dict[str, float]:
    if task != "inpainting" or not hasattr(operator, "mask"):
        return {}
    pred_hole = _inpainting_hole_crop(pred, operator.mask)
    target_hole = _inpainting_hole_crop(target, operator.mask)
    return {
        "hole_psnr": psnr(pred_hole, target_hole),
        "hole_ssim": ssim_simple(pred_hole, target_hole),
        "hole_hf_cosine": high_frequency_cosine(pred_hole, target_hole),
    }


def evaluate_run(run_dir: Path, method_name: str, tasks: list[str]):
    results = {}
    for task in tasks:
        task_dir = run_dir / task
        if not task_dir.exists():
            continue
        pred = torch.load(task_dir / "predictions.pt", map_location="cpu")
        target = torch.load(task_dir / "targets.pt", map_location="cpu")
        measurements = torch.load(task_dir / "measurements.pt", map_location="cpu")
        operator = make_operator(task, target.shape[-1]).to("cpu")
        y_hat = operator.forward(pred)
        y = torch.cat(measurements) if isinstance(measurements, list) else measurements
        exp_name = f"scaled_pixel_{task}"
        results.setdefault(exp_name, {"results": {}})
        metrics = {
            "psnr": psnr(pred, target),
            "ssim": ssim_simple(pred, target),
            "data_mse": torch.mean((y_hat - y) ** 2).item(),
        }
        metrics.update(_region_metrics(task, pred, target, operator))
        results[exp_name]["results"][method_name] = metrics
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="Run artifact directories to score.")
    parser.add_argument("--names", nargs="+", required=True, help="Method names matching --runs.")
    parser.add_argument("--tasks", nargs="+", default=["inpainting"], help="Declared task artifacts to evaluate.")
    parser.add_argument("--out", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()
    if len(args.runs) != len(args.names):
        raise ValueError("--runs and --names must have the same length")

    merged = {"experiments": {}}
    for run, name in zip(args.runs, args.names):
        partial = evaluate_run(Path(run), name, args.tasks)
        for exp, payload in partial.items():
            merged["experiments"].setdefault(exp, {"results": {}})
            merged["experiments"][exp]["results"].update(payload["results"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(merged, f, indent=2)
    print(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()
