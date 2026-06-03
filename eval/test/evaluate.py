from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.scaled_synthetic.operators import make_operator
from eval.metrics import high_frequency_cosine, psnr, ssim_simple


SLICE = "test"
SPLIT_SEED = 260603


def _infer_method_name(run_dir: Path) -> str:
    name = run_dir.name
    if name.endswith("_scaled"):
        return name[: -len("_scaled")]
    return name


def _has_task_artifacts(run_dir: Path, task: str) -> bool:
    task_dir = run_dir / task
    return all((task_dir / filename).exists() for filename in ("predictions.pt", "targets.pt", "measurements.pt"))


def _discover_runs(tasks: list[str]) -> list[tuple[Path, str]]:
    output_root = Path("outputs")
    if not output_root.exists():
        return []
    pairs: list[tuple[Path, str]] = []
    for run_dir in sorted(path for path in output_root.iterdir() if path.is_dir()):
        if any(_has_task_artifacts(run_dir, task) for task in tasks):
            pairs.append((run_dir, _infer_method_name(run_dir)))
    return pairs


def _read_train_methods(path: Path) -> list[str]:
    if not path.exists():
        return []
    with open(path) as f:
        data = json.load(f)

    experiments = data.get("experiments", data)
    ordered: list[str] = []
    seen: set[str] = set()
    for exp_name in sorted(experiments):
        if exp_name.startswith("_"):
            continue
        exp = experiments[exp_name]
        if not isinstance(exp, dict):
            continue
        methods = exp.get("results", exp)
        if not isinstance(methods, dict):
            continue
        for method_name in methods:
            if method_name.startswith("_") or method_name in seen:
                continue
            seen.add(method_name)
            ordered.append(method_name)
    return ordered


def _resolve_runs(args: argparse.Namespace) -> list[tuple[Path, str]]:
    discovered = _discover_runs(args.tasks)
    selected: list[tuple[Path, str]]

    if args.runs:
        run_dirs = [Path(run) for run in args.runs]
        if args.names:
            if len(run_dirs) != len(args.names):
                raise ValueError("--runs and --names must have the same length")
            names = list(args.names)
        else:
            names = [_infer_method_name(run_dir) for run_dir in run_dirs]
        selected = list(zip(run_dirs, names))
    elif args.names:
        by_name = {name: run_dir for run_dir, name in discovered}
        missing = [name for name in args.names if name not in by_name]
        if missing:
            raise FileNotFoundError(f"No compatible output directories found for methods: {missing}")
        selected = [(by_name[name], name) for name in args.names]
    else:
        selected = discovered

    train_methods = _read_train_methods(Path("scoring/scores_train.json"))
    if train_methods:
        by_name = {name: run_dir for run_dir, name in selected}
        by_name.update({name: run_dir for run_dir, name in discovered if name not in by_name})
        missing = [name for name in train_methods if name not in by_name]
        if missing:
            raise FileNotFoundError(
                "Test evaluation must score every method in scoring/scores_train.json; "
                f"missing output directories for: {missing}"
            )
        return [(by_name[name], name) for name in train_methods]

    if not selected:
        raise FileNotFoundError("No compatible output directories found under outputs/. Pass --runs explicitly.")
    return selected


def _slice_indices(num_samples: int) -> torch.Tensor:
    if num_samples < 2:
        raise ValueError("Train/test evaluation requires at least two samples in each run artifact.")
    generator = torch.Generator(device="cpu").manual_seed(SPLIT_SEED)
    perm = torch.randperm(num_samples, generator=generator)
    half = num_samples // 2
    return perm[half:].sort().values


def _subset_measurements(measurements, indices: torch.Tensor):
    if isinstance(measurements, list):
        selected = [measurements[int(idx)] for idx in indices.tolist()]
        return torch.cat(selected) if selected else torch.empty(0)
    return measurements.index_select(0, indices)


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


def evaluate_run(run_dir: Path, method_name: str, tasks: list[str]) -> dict:
    results: dict = {}
    for task in tasks:
        task_dir = run_dir / task
        if not task_dir.exists():
            continue

        pred = torch.load(task_dir / "predictions.pt", map_location="cpu")
        target = torch.load(task_dir / "targets.pt", map_location="cpu")
        measurements = torch.load(task_dir / "measurements.pt", map_location="cpu")
        if pred.shape[0] != target.shape[0]:
            raise ValueError(f"{task_dir}: predictions and targets have different sample counts")

        indices = _slice_indices(pred.shape[0])
        pred_slice = pred.index_select(0, indices)
        target_slice = target.index_select(0, indices)
        measurement_slice = _subset_measurements(measurements, indices)

        operator = make_operator(task, target.shape[-1]).to("cpu")
        y_hat = operator.forward(pred_slice)
        exp_name = f"scaled_pixel_{task}"
        results.setdefault(exp_name, {"_metadata": {"slice": SLICE, "split_seed": SPLIT_SEED}, "results": {}})
        metrics = {
            "psnr": psnr(pred_slice, target_slice),
            "ssim": ssim_simple(pred_slice, target_slice),
            "data_mse": torch.mean((y_hat - measurement_slice) ** 2).item(),
        }
        metrics.update(_region_metrics(task, pred_slice, target_slice, operator))
        results[exp_name]["results"][method_name] = metrics
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", help="Run artifact directories to score.")
    parser.add_argument("--names", nargs="+", help="Method names matching --runs.")
    parser.add_argument("--tasks", nargs="+", default=["inpainting"], help="Declared task artifacts to evaluate.")
    parser.add_argument("--out", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    merged = {"_metadata": {"slice": SLICE, "split_seed": SPLIT_SEED}, "experiments": {}}
    pairs = _resolve_runs(args)
    for run_dir, name in pairs:
        partial = evaluate_run(run_dir, name, args.tasks)
        for exp, payload in partial.items():
            merged["experiments"].setdefault(exp, {"_metadata": payload["_metadata"], "results": {}})
            merged["experiments"][exp]["results"].update(payload["results"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(merged, f, indent=2)
    print(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()
