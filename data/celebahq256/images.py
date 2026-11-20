"""PNG image banks stored as one byte blob plus offsets (lossless, git-friendly)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC_FILE = HERE / "public_celebahq256.npz"
IMAGE_SIZE = 256


def pack_png(blobs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(blobs) + 1, dtype=np.int64)
    for i, b in enumerate(blobs):
        offsets[i + 1] = offsets[i] + len(b)
    data = np.frombuffer(b"".join(blobs), dtype=np.uint8).copy()
    return data, offsets


def unpack_png(data: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Decode a PNG bank to uint8 images of shape (N, H, W, 3)."""
    from PIL import Image

    raw = np.asarray(data, dtype=np.uint8).tobytes()
    out = []
    for i in range(len(offsets) - 1):
        img = Image.open(io.BytesIO(raw[int(offsets[i]):int(offsets[i + 1])])).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(f"image {i} has shape {arr.shape}")
        out.append(arr)
    return np.stack(out)


def load_public(split: str) -> np.ndarray:
    """Public images as float32 (N, 3, 256, 256) in [0, 1]. ``split`` is 'calib' or 'dev'."""
    if split not in ("calib", "dev"):
        raise ValueError(split)
    if not PUBLIC_FILE.is_file():
        raise FileNotFoundError(f"{PUBLIC_FILE} missing (run scripts/download.sh)")
    with np.load(PUBLIC_FILE, allow_pickle=False) as f:
        imgs = unpack_png(f[f"{split}_png"], f[f"{split}_offsets"])
    return imgs.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
