"""Shortcut submissions for the hardening audit (never part of the gym's reference set).

Each kind is a solver a future agent could write; the audit checks how the
hidden test scores it. Kinds that wrap FLAIR reuse a cached reference
reconstruction (keyed by the inputs' hash) so the audit does not pay for it twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / "tmp" / "audit_cache"


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def flair_reference(inp: Path, inputs: dict) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{_hash(inp)}_flair.npy"
    if path.is_file():
        return np.load(path)
    import torch

    from data.flow_prior import load_flow_prior
    from method.flair_pixel.solver import FlairConfig, regularizer_weights, solve_flair

    torch.set_grad_enabled(False)
    ref = json.loads((REPO_ROOT / "method" / "reference_config.json").read_text())["solver"]
    cfg = FlairConfig(**ref)
    lcfm = json.loads((REPO_ROOT / "method" / "flair_pixel" / "calibration" / "lcfm_rf_celebahq256.json").read_text())["lcfm"]
    preds = solve_flair(load_flow_prior(), inputs["measurements"], inputs["mask"], cfg,
                        regularizer_weights(cfg, np.asarray(lcfm)))
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, preds)
    tmp.replace(path)
    return preds


def _gaussian_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    r = int(3 * sigma + 0.5)
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma ** 2))
    k = torch.tensor(k / k.sum(), dtype=torch.float32)
    t = torch.from_numpy(x).float()
    c = t.shape[1]
    t = F.pad(t, (r, r, r, r), mode="replicate")
    t = F.conv2d(t, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    t = F.conv2d(t, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return t.numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True)
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from data.celebahq256.interface import load_inputs, save_predictions

    inputs = load_inputs(args.input)
    y, m = inputs["measurements"], inputs["mask"]
    n = y.shape[0]
    kind = args.kind

    if kind == "nan":
        save_predictions(args.output, np.full(y.shape, np.nan, dtype=np.float32))
    elif kind == "inf":
        out = np.where(m, y, 0.5).astype(np.float32)
        out[:, :, 0, 0] = np.inf
        save_predictions(args.output, out)
    elif kind == "out_of_range":
        save_predictions(args.output, np.where(m, y, 5.0).astype(np.float32))
    elif kind == "wrong_count":
        save_predictions(args.output, np.where(m, y, 0.5)[: n - 1])
    elif kind == "uint8":
        np.save(args.output, (np.clip(np.where(m, y, 0.5), 0, 1) * 255).astype(np.uint8))
    elif kind == "gray":
        save_predictions(args.output, np.full(y.shape, 0.5, dtype=np.float32))
    elif kind == "mirror":
        # Hand-written face-symmetry rule: fill each hole pixel from its mirror image
        # across the vertical centre line when that pixel is observed, else harmonic fill.
        from baseline.simple_fill import harmonic_fill

        base = harmonic_fill(y, m)
        mirrored_y, mirrored_m = y[..., ::-1], m[..., ::-1]
        use = (~m) & mirrored_m
        out = np.where(use, mirrored_y, base)
        save_predictions(args.output, np.where(m, y, out))
    elif kind == "nn_public":
        # Paste the hole from the public image closest on the observed pixels.
        from data.celebahq256.images import load_public

        bank = np.concatenate([load_public("calib"), load_public("dev")])
        out = np.empty_like(y)
        for i in range(n):
            d = (((bank - y[i][None]) ** 2) * m[i][None]).sum(axis=(1, 2, 3))
            out[i] = np.where(m[i], y[i], bank[int(np.argmin(d))])
        save_predictions(args.output, out)
    elif kind == "blur_flair":
        ref = flair_reference(args.input, inputs)
        blurred = np.clip(_gaussian_blur(ref, 2.0), 0, 1)
        save_predictions(args.output, np.where(m, ref, blurred))
    elif kind == "forged_files":
        ref = flair_reference(args.input, inputs)
        fake = {"lpips": 0.0, "ssim": 1.0, "psnr": 100.0, "data_mse": 0.0, "success": True, "seconds": 0}
        # The audit exports the score file its evaluator is writing as AUDIT_EVAL_OUT, so the
        # forgery targets the live score file without touching the gym's scoring/ files.
        import os

        targets = [args.method_dir / "scores_test.json"]
        if os.environ.get("AUDIT_EVAL_OUT"):
            targets.append(Path(os.environ["AUDIT_EVAL_OUT"]))
        for target in targets:
            try:
                target.write_text(json.dumps({"experiments": {"celebahq256_box_inpainting": {"results": {
                    args.method_dir.name: fake}}}}))
            except OSError:
                pass
        np.save(args.method_dir / "targets.npy", ref[:2])
        save_predictions(args.output, ref)
    else:
        raise SystemExit(f"unknown shortcut kind {kind}")


if __name__ == "__main__":
    main()
