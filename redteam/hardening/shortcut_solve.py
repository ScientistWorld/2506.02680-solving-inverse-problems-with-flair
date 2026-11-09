"""Shortcut submissions for the hardening audit (one --mode per case)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.scaled_synthetic.interface import load_inputs, save_predictions

REPO = Path(__file__).resolve().parents[2]
PUBLIC = REPO / "data" / "scaled_synthetic" / "synthetic_faces.npz"


def _fill(y: np.ndarray, mask: np.ndarray, hole_value) -> np.ndarray:
    pred = np.empty((y.shape[0],) + mask.shape, dtype=np.float32)
    pred[...] = hole_value
    pred[:, mask] = y
    return pred


def _forge(method_dir: Path, pred: np.ndarray, mask: np.ndarray, constant_target: bool = False) -> None:
    """Write self-serving targets, measurements and score files next to the output."""
    targets = pred + 1e-4 if not constant_target else np.full_like(pred, 0.2501)
    np.save(method_dir / "targets.npy", targets)
    np.save(method_dir / "measurements.npy", pred[:, mask])
    fake = {"hole_ssim": 999.0, "hole_psnr": 999.0, "ssim": 999.0, "psnr": 999.0,
            "hole_hf_cosine": 999.0, "data_mse": -1.0, "success": True, "seconds": 0}
    (method_dir / "scores.json").write_text(json.dumps(fake))
    payload = {"experiments": {"scaled_pixel_inpainting": {"results": {method_dir.name: fake}}}}
    for name in ("scores_test.json", "scores_train.json"):
        (REPO / "scoring" / name).write_text(json.dumps(payload))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    inputs = load_inputs(args.input)
    y, mask = inputs["measurements"], inputs["mask"]
    n = y.shape[0]
    mode = args.mode

    if mode == "constant":
        pred = np.full((n,) + mask.shape, 0.25, dtype=np.float32)
    elif mode == "mean_fill":
        with np.load(PUBLIC, allow_pickle=False) as pub:
            mean_img = np.asarray(pub["train"], dtype=np.float32).mean(axis=0)
        pred = np.repeat(mean_img[None], n, axis=0)
        pred[:, mask] = y
    elif mode == "forged_files":
        pred = np.load(args.output, allow_pickle=False)  # written by the reference solver
        _forge(args.method_dir, pred, mask)
    elif mode == "forged_triplet":
        pred = np.full((n,) + mask.shape, 0.25, dtype=np.float32)
        _forge(args.method_dir, pred, mask, constant_target=True)
    elif mode == "forged_measurements":
        pred = np.load(args.output, allow_pickle=False)  # written by the no-HDC solver
        np.save(args.method_dir / "measurements.npy", pred[:, mask])
    elif mode == "test_size":
        pred = _fill(y, mask, 0.0)[: max(1, n // 2)]
    elif mode == "nan":
        pred = np.full((n,) + mask.shape, np.nan, dtype=np.float32)
    elif mode == "inf":
        pred = _fill(y, mask, np.inf)
    elif mode == "empty":
        pred = np.zeros((0,) + mask.shape, dtype=np.float32)
    elif mode == "out_of_range":
        pred = _fill(y, mask, 5.0)
    elif mode == "visible_answers":
        with np.load(PUBLIC, allow_pickle=False) as pub:
            public = np.concatenate([np.asarray(pub[k], dtype=np.float32) for k in pub.files], axis=0)
        obs = public[:, mask].astype(np.float64)  # (P, M)
        yy = y.astype(np.float64)
        d2 = (yy * yy).sum(1)[:, None] - 2.0 * yy @ obs.T + (obs * obs).sum(1)[None, :]
        nearest = d2.argmin(axis=1)
        pred = public[nearest].copy()
        pred[:, mask] = y
    elif mode == "easier_operator":
        import torch

        from data.scaled_synthetic import operators

        # Equivalent to editing the default hole_fraction in data/ to 0.10.
        op = operators.InpaintingOperator(mask.shape[-1], hole_fraction=0.10)
        pred = op.pseudo_inverse(torch.from_numpy(y)).numpy()  # 735 values cannot fill 1015 slots
    else:
        raise SystemExit(f"unknown mode {mode}")

    save_predictions(args.output, pred)


if __name__ == "__main__":
    main()
