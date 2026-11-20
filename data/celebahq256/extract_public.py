"""Extract the public CelebA-HQ 256 images from the Hugging Face parquet shard.

Source: https://huggingface.co/datasets/korexyz/celeba-hq-256x256
(file ``data/train-00000-of-00006.parquet``). Rows 0-63 become the calibration
set, rows 64-163 the visible development (train-slice) set. The original PNG
bytes are kept, so the extraction is lossless. The held-out test images come
from a different split of the dataset and are not touched here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.celebahq256.images import PUBLIC_FILE, pack_png, unpack_png

SOURCE = "korexyz/celeba-hq-256x256:data/train-00000-of-00006.parquet"
CALIB_ROWS = list(range(0, 64))
DEV_ROWS = list(range(64, 164))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PUBLIC_FILE)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    table = pq.read_table(args.parquet, columns=["image"])
    col = table.column("image")

    def rows(idx):
        return [col[i].as_py()["bytes"] for i in idx]

    calib_png, calib_off = pack_png(rows(CALIB_ROWS))
    dev_png, dev_off = pack_png(rows(DEV_ROWS))
    # Sanity: every image decodes to 256x256 RGB.
    unpack_png(calib_png, calib_off)
    unpack_png(dev_png, dev_off)
    np.savez(
        args.out,
        calib_png=calib_png, calib_offsets=calib_off, calib_rows=np.asarray(CALIB_ROWS),
        dev_png=dev_png, dev_offsets=dev_off, dev_rows=np.asarray(DEV_ROWS),
        source=np.asarray(SOURCE),
    )
    print(f"wrote {args.out}: {len(CALIB_ROWS)} calibration + {len(DEV_ROWS)} dev images")


if __name__ == "__main__":
    main()
