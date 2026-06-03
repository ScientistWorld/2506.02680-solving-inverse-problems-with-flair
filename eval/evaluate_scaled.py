from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.scaled_synthetic.operators import make_operator
from eval.metrics import psnr, ssim_simple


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
        results[exp_name]["results"][method_name] = {
            "psnr": psnr(pred, target),
            "ssim": ssim_simple(pred, target),
            "data_mse": torch.mean((y_hat - y) ** 2).item(),
        }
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
