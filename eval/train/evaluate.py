"""Visible development (train-slice) evaluator for the scaled inpainting benchmark.

Same interface and metrics as the held-out test, on the public ``dev``
instances of ``data/scaled_synthetic/synthetic_faces.npz``. Every method on
disk is a directory ``outputs/<name>/`` with a ``solve.sh``; the evaluator
generates the noisy measurements itself (fixed noise seed), hands the solver
only the measurements, mask and noise level, and recomputes every scored
number from the returned reconstructions against its own clean images.

A run is scored as failed (every scored metric set to its worst possible
value) when the solver crashes or times out, returns the wrong number or
shape of reconstructions, returns non-finite or impossible pixel values, or
violates the measurement-consistency constraint ``data_mse <= 1e-4``.

Usage: ``bash scripts/evaluate_train.sh`` (scores every method on disk), or
``bash scripts/evaluate_train.sh --runs outputs/<name> ...`` for a subset.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SLICE = "train"
EXPERIMENT = "scaled_pixel_inpainting"
IMAGE_SIZE = 32
HOLE_FRACTION = 0.56
NOISE_STD = 0.005
# Measurement-consistency constraint: mean squared residual on observed pixels.
# Equals the paper's hard-data-consistency stopping tolerance (1e-4 per
# measurement); the clean image itself sits at NOISE_STD**2 = 2.5e-5.
DATA_MSE_MAX = 1e-4
# Pixel intensities live in [0, 1]; noisy observations stay within a few
# hundredths of that range. Anything further out is not an image.
PRED_MIN, PRED_MAX = -0.1, 1.1
PSNR_MSE_FLOOR = 1e-10  # caps PSNR at 100 dB so the score file stays finite
SOLVE_TIMEOUT_S = 2 * 60 * 60
SCORED_METRICS = ("hole_ssim", "hole_psnr", "ssim", "psnr", "hole_hf_cosine")
# Worst attainable value of each metric for a valid run (quality metrics are
# computed on reconstructions clipped to [0, 1], so PSNR >= 0 dB and SSIM,
# cosine >= -1). A failed run gets these, so it can never outrank a valid one.
FAILED_METRICS = {
    "hole_ssim": -1.0,
    "hole_psnr": 0.0,
    "ssim": -1.0,
    "psnr": 0.0,
    "hole_hf_cosine": -1.0,
    "data_mse": 1.0,
}

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEV_FILE = REPO_ROOT / "data" / "scaled_synthetic" / "synthetic_faces.npz"
DEV_NOISE_SEED = 260603


# --------------------------------------------------------------------------- instances


def evaluator_mask() -> np.ndarray:
    mask = np.ones((1, IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    h = w = int(IMAGE_SIZE * HOLE_FRACTION)
    top = IMAGE_SIZE // 2 - h // 2
    left = IMAGE_SIZE // 2 - w // 2
    mask[:, top:top + h, left:left + w] = False
    return mask


def load_instances() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(DEV_FILE, allow_pickle=False) as data:
        targets = np.asarray(data["dev"], dtype=np.float32)
    if targets.ndim != 4 or targets.shape[1:] != (1, IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(f"unexpected dev image shape {targets.shape}")
    mask = evaluator_mask()
    rng = np.random.default_rng(DEV_NOISE_SEED)
    clean_obs = targets[:, mask].astype(np.float64)
    measurements = (clean_obs + NOISE_STD * rng.standard_normal(clean_obs.shape)).astype(np.float32)
    return targets, measurements, mask


# --------------------------------------------------------------------------- metrics


def _ssim_per_image(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    kernel = torch.ones(1, 1, 7, 7, dtype=x.dtype) / 49.0
    mu_x = F.conv2d(x, kernel, padding=3)
    mu_y = F.conv2d(y, kernel, padding=3)
    sigma_x = F.conv2d(x * x, kernel, padding=3) - mu_x * mu_x
    sigma_y = F.conv2d(y * y, kernel, padding=3) - mu_y * mu_y
    sigma_xy = F.conv2d(x * y, kernel, padding=3) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    )
    return score.flatten(1).mean(dim=1)


def _psnr_per_image(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mse = (x - y).pow(2).flatten(1).mean(dim=1).clamp_min(PSNR_MSE_FLOOR)
    return 10.0 * torch.log10(1.0 / mse)


def _hf_cosine_per_image(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=x.dtype).view(1, 1, 3, 3)
    x_edges = F.conv2d(x, lap, padding=1).flatten(1)
    y_edges = F.conv2d(y, lap, padding=1).flatten(1)
    x_edges = x_edges - x_edges.mean(dim=1, keepdim=True)
    y_edges = y_edges - y_edges.mean(dim=1, keepdim=True)
    denom = x_edges.norm(dim=1) * y_edges.norm(dim=1)
    return torch.where(
        denom > 1e-12,
        (x_edges * y_edges).sum(dim=1) / denom.clamp_min(1e-12),
        torch.zeros_like(denom),
    )


def _hole_crop(x: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    missing = ~mask[0]
    rows = np.nonzero(missing.any(axis=1))[0]
    cols = np.nonzero(missing.any(axis=0))[0]
    return x[:, :, int(rows.min()): int(rows.max()) + 1, int(cols.min()): int(cols.max()) + 1]


def score_predictions(raw, targets: np.ndarray, measurements: np.ndarray, mask: np.ndarray):
    """Return (metrics, per_instance, raw_metrics, failure_reason)."""
    n = targets.shape[0]
    if not isinstance(raw, np.ndarray):
        return None, None, None, f"predictions are not a plain array ({type(raw).__name__})"
    if raw.dtype.kind not in "fiu":
        return None, None, None, f"predictions have non-numeric dtype {raw.dtype}"
    pred = raw
    if pred.shape == (n, IMAGE_SIZE, IMAGE_SIZE):
        pred = pred[:, None]
    if pred.shape != (n, 1, IMAGE_SIZE, IMAGE_SIZE):
        return None, None, None, f"predictions have shape {tuple(raw.shape)}, expected ({n}, 1, {IMAGE_SIZE}, {IMAGE_SIZE})"
    pred = pred.astype(np.float64)
    if not np.isfinite(pred).all():
        return None, None, None, "predictions contain NaN or infinite values"
    lo, hi = float(pred.min()), float(pred.max())
    if lo < PRED_MIN or hi > PRED_MAX:
        return None, None, None, f"predictions outside the valid pixel range [{PRED_MIN}, {PRED_MAX}] (min {lo:.4g}, max {hi:.4g})"

    residual = pred[:, mask] - measurements.astype(np.float64)
    data_mse_each = (residual ** 2).mean(axis=1)
    data_mse = float(data_mse_each.mean())

    x = torch.from_numpy(np.clip(pred, 0.0, 1.0))
    y = torch.from_numpy(targets.astype(np.float64))
    x_hole, y_hole = _hole_crop(x, mask), _hole_crop(y, mask)
    per_instance = {
        "hole_ssim": _ssim_per_image(x_hole, y_hole),
        "hole_psnr": _psnr_per_image(x_hole, y_hole),
        "ssim": _ssim_per_image(x, y),
        "psnr": _psnr_per_image(x, y),
        "hole_hf_cosine": _hf_cosine_per_image(x_hole, y_hole),
    }
    per_instance = {k: v.numpy().astype(np.float64) for k, v in per_instance.items()}
    per_instance["data_mse"] = data_mse_each
    metrics = {k: float(np.mean(v)) for k, v in per_instance.items()}
    metrics["data_mse"] = data_mse
    if not all(math.isfinite(v) for v in metrics.values()):
        return None, None, metrics, "a metric evaluated to a non-finite value"
    if data_mse > DATA_MSE_MAX:
        return None, None, metrics, f"measurement consistency violated: data_mse {data_mse:.3g} > {DATA_MSE_MAX:g}"
    return metrics, per_instance, metrics, None


# --------------------------------------------------------------------------- solver runs


def discover_methods() -> list[tuple[str, Path]]:
    root = REPO_ROOT / "outputs"
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.iterdir()):
        if path.name.startswith((".", "_")) or not path.is_dir():
            continue
        if (path / "solve.sh").is_file():
            found.append((path.name, path))
    return found


def run_solver(method_dir: Path, measurements: np.ndarray, mask: np.ndarray, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"inpaint_{SLICE}_") as tmp:
        inp = Path(tmp) / "inputs.npz"
        out = Path(tmp) / "predictions.npy"
        with open(inp, "wb") as f:
            np.savez(f, measurements=measurements.astype(np.float32), mask=mask.astype(bool),
                     noise_std=np.asarray(NOISE_STD, dtype=np.float32))
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
        cmd = ["bash", str(method_dir / "solve.sh"), str(inp), str(out)]
        with open(log_path, "w") as log:
            try:
                proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=SOLVE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                return None, f"solver exceeded {SOLVE_TIMEOUT_S} s"
        if proc.returncode != 0:
            return None, f"solver exited with code {proc.returncode} (see {log_path})"
        if not out.is_file():
            return None, "solver wrote no predictions file"
        try:
            loaded = np.load(out, allow_pickle=False)
        except Exception as exc:  # noqa: BLE001 - any unreadable file is a failed run
            return None, f"unreadable predictions file: {exc}"
        if not isinstance(loaded, np.ndarray):
            if hasattr(loaded, "close"):
                loaded.close()
            return None, "predictions file is not a single .npy array"
        return np.array(loaded, copy=True), None


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "scoring" / "scores_train.json")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "logs" / "eval_train")
    parser.add_argument("--runs", nargs="+", type=Path, help="score only these method directories")
    args = parser.parse_args()

    targets, measurements, mask = load_instances()
    if args.runs:
        methods = []
        for run in args.runs:
            run = run if run.is_absolute() else (Path.cwd() / run)
            if not (run / "solve.sh").is_file():
                raise SystemExit(f"{run} has no solve.sh")
            methods.append((run.name, run.resolve()))
    else:
        methods = discover_methods()
    if not methods:
        raise SystemExit("No methods found: expected outputs/<name>/solve.sh")

    results: dict[str, dict] = {}
    failures: dict[str, dict] = {}
    details: dict[str, dict] = {}
    for name, method_dir in methods:
        start = time.time()
        raw, reason = run_solver(method_dir, measurements, mask, args.log_dir / f"{name}.log")
        raw_metrics = None
        if reason is None:
            metrics, per_instance, raw_metrics, reason = score_predictions(raw, targets, measurements, mask)
        if reason is not None:
            results[name] = dict(FAILED_METRICS)
            failures[name] = {"reason": reason}
            if raw_metrics is not None:
                failures[name]["unscored_raw_metrics"] = {
                    k: (v if math.isfinite(v) else str(v)) for k, v in raw_metrics.items()
                }
            print(f"[{SLICE}] {name}: FAILED ({reason}) [{time.time() - start:.1f}s]", flush=True)
            continue
        results[name] = metrics
        details[name] = {k: [round(float(v), 6) for v in vals] for k, vals in per_instance.items()}
        shown = ", ".join(f"{k}={metrics[k]:.4f}" for k in SCORED_METRICS)
        print(f"[{SLICE}] {name}: {shown}, data_mse={metrics['data_mse']:.3g} [{time.time() - start:.1f}s]", flush=True)

    meta = {
        "slice": SLICE,
        "num_instances": int(targets.shape[0]),
        "data_mse_max": DATA_MSE_MAX,
        "failed_metric_values": FAILED_METRICS,
        "failures": failures,
    }
    payload = {"_metadata": meta, "experiments": {EXPERIMENT: {"_metadata": meta, "results": results}}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False)
    args.out.write_text(text + "\n")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    (args.log_dir / "details.json").write_text(json.dumps(details, allow_nan=False))
    print(text)


if __name__ == "__main__":
    main()
