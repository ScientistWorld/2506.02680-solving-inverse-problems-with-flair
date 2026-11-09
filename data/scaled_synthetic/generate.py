"""Generate a small, non-trivial image benchmark for inverse problems.

The original paper evaluates on FFHQ/CelebA-HQ and DIV2K. This generator
creates compact face-like grayscale images with stochastic identity, pose,
hair, lighting, and texture factors. It is intentionally procedural so a fresh
clone can reproduce the same benchmark without shipping large image files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _ellipse(grid_x, grid_y, cx, cy, rx, ry, angle=0.0):
    ca, sa = np.cos(angle), np.sin(angle)
    x = (grid_x - cx) * ca + (grid_y - cy) * sa
    y = -(grid_x - cx) * sa + (grid_y - cy) * ca
    return (x / rx) ** 2 + (y / ry) ** 2


def make_image(seed: int, size: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:complex(size), -1:1:complex(size)]

    img = np.full((size, size), 0.12 + 0.04 * rng.normal(), dtype=np.float32)
    img += 0.08 * xx + 0.05 * yy

    face_angle = rng.normal(0.0, 0.10)
    face = _ellipse(xx, yy, rng.normal(0, 0.04), rng.normal(0.05, 0.04),
                    rng.uniform(0.48, 0.62), rng.uniform(0.62, 0.78), face_angle)
    skin = np.exp(-2.2 * face)
    img += (0.56 + 0.08 * rng.normal()) * skin

    hair = _ellipse(xx, yy, rng.normal(0, 0.06), rng.uniform(-0.30, -0.18),
                    rng.uniform(0.58, 0.72), rng.uniform(0.35, 0.46), face_angle)
    img -= (0.33 + 0.08 * rng.random()) * (hair < 1.0)

    for side in (-1, 1):
        ex = side * rng.uniform(0.16, 0.28)
        ey = rng.uniform(-0.10, 0.03)
        eye = np.exp(-18.0 * _ellipse(xx, yy, ex, ey, 0.10, 0.035, rng.normal(0, 0.15)))
        img -= (0.25 + 0.08 * rng.random()) * eye
        brow = np.exp(-24.0 * _ellipse(xx, yy, ex, ey - 0.12, 0.13, 0.025, side * 0.15))
        img -= 0.13 * brow

    nose_x = rng.normal(0, 0.03)
    nose = np.exp(-14.0 * _ellipse(xx, yy, nose_x, 0.15, 0.06, 0.22, rng.normal(0, 0.08)))
    img += 0.11 * nose
    img -= 0.08 * np.exp(-45.0 * ((xx - nose_x) ** 2 + (yy - 0.25) ** 2))

    mouth_y = rng.uniform(0.42, 0.55)
    mouth = np.exp(-28.0 * _ellipse(xx, yy, rng.normal(0, 0.03), mouth_y, 0.22, 0.045, rng.normal(0, 0.08)))
    img -= (0.23 + 0.07 * rng.random()) * mouth

    # Texture and lighting make nearest/pseudoinverse baselines imperfect.
    for _ in range(rng.integers(5, 10)):
        cx, cy = rng.uniform(-0.7, 0.7), rng.uniform(-0.8, 0.8)
        blob = np.exp(-rng.uniform(8, 28) * ((xx - cx) ** 2 + (yy - cy) ** 2))
        img += rng.normal(0, 0.035) * blob
    img += rng.normal(0, 0.025, size=(size, size)).astype(np.float32)

    img = np.clip(img, 0.0, 1.0)
    return img[None].astype(np.float32)


def generate_dataset(out_dir: Path, train: int, dev: int, size: int) -> None:
    """Write the public archive.

    ``train`` holds the prior/training images. ``dev`` holds the visible
    development instances scored by ``eval/train``. The held-out test
    instances are not produced here; they live only in ``eval/test/``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    train_images = np.stack([make_image(i, size) for i in range(train)])
    dev_images = np.stack([make_image(10_000 + i, size) for i in range(dev)])
    np.savez_compressed(out_dir / "synthetic_faces.npz", train=train_images, dev=dev_images)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/scaled_synthetic"))
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--dev", type=int, default=64)
    parser.add_argument("--size", type=int, default=32)
    args = parser.parse_args()
    generate_dataset(args.out_dir, args.train, args.dev, args.size)


if __name__ == "__main__":
    main()

