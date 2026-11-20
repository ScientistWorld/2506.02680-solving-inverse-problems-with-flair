"""Build the hidden test instances once (``eval/test/hidden_celebahq256.npz``).

The 300 clean images are drawn with OS entropy from the 2,000-image validation
split of CelebA-HQ 256 (``korexyz/celeba-hq-256x256``,
``data/validation-00000-of-00001.parquet``). That split is never fetched by
``scripts/download.sh``; the public calibration and dev images come from a
training shard. The chosen row indices are not stored. The per-instance box
masks and the observation-noise seed are drawn here from OS entropy as well and
frozen in the file, so every method sees exactly the same measurements.
Run only when the file is missing; rebuilding changes the test.
"""

from __future__ import annotations

import argparse
import secrets

import numpy as np

from eval.test.evaluate import HIDDEN_FILE, IMAGE_SIZE

NUM_INSTANCES = 300
BOX_MIN, BOX_MAX, MARGIN = 112, 160, 16


def draw_boxes(rng: np.random.Generator, n: int) -> np.ndarray:
    boxes = np.zeros((n, 4), dtype=np.int64)
    for i in range(n):
        h = int(rng.integers(BOX_MIN, BOX_MAX + 1))
        w = int(rng.integers(BOX_MIN, BOX_MAX + 1))
        top = int(rng.integers(MARGIN, IMAGE_SIZE - MARGIN - h + 1))
        left = int(rng.integers(MARGIN, IMAGE_SIZE - MARGIN - w + 1))
        boxes[i] = (top, left, h, w)
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True, help="CelebA-HQ 256 validation parquet")
    parser.add_argument("--public", default="data/celebahq256/public_celebahq256.npz")
    parser.add_argument("--force", action="store_true", help="overwrite an existing hidden set")
    args = parser.parse_args()
    if HIDDEN_FILE.exists() and not args.force:
        print(f"{HIDDEN_FILE} exists; not rebuilding")
        return

    import pyarrow.parquet as pq

    from eval.test.evaluate import _decode_png_bank

    col = pq.read_table(args.parquet, columns=["image"]).column("image")
    rng = np.random.default_rng(secrets.randbits(128))
    rows = rng.choice(len(col), size=NUM_INSTANCES, replace=False)
    blobs = [col[int(i)].as_py()["bytes"] for i in rows]
    del rows
    offsets = np.zeros(len(blobs) + 1, dtype=np.int64)
    for i, b in enumerate(blobs):
        offsets[i + 1] = offsets[i] + len(b)
    png = np.frombuffer(b"".join(blobs), dtype=np.uint8).copy()
    hidden = _decode_png_bank(png, offsets).reshape(NUM_INSTANCES, -1)

    # The hidden images must not coincide with any public image.
    with np.load(args.public, allow_pickle=False) as pub:
        public = np.concatenate([
            _decode_png_bank(pub["calib_png"], pub["calib_offsets"]),
            _decode_png_bank(pub["dev_png"], pub["dev_offsets"]),
        ]).reshape(-1, hidden.shape[1]).astype(np.int16)
    for i, img in enumerate(hidden.astype(np.int16)):
        if np.abs(public - img[None]).max(axis=1).min() <= 2:
            raise RuntimeError(f"hidden instance {i} duplicates a public image")

    boxes = draw_boxes(rng, NUM_INSTANCES)
    noise_seed = np.asarray(secrets.randbits(63), dtype=np.int64)
    np.savez(HIDDEN_FILE, png=png, offsets=offsets, boxes=boxes, noise_seed=noise_seed)
    frac = float(np.mean(boxes[:, 2] * boxes[:, 3]) / IMAGE_SIZE ** 2)
    print(f"wrote {HIDDEN_FILE}: {NUM_INSTANCES} instances, mean hole fraction {frac:.3f}, "
          f"{png.nbytes / 1e6:.1f} MB of PNG data")


if __name__ == "__main__":
    main()
