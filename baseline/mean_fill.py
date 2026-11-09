"""Mean-fill baseline: paste the average training image into the unobserved
pixels and keep the observed pixels. A simple prior-based estimate that uses
the training data but no inference.

    python -m baseline.mean_fill setup --out outputs/mean_fill
    bash outputs/mean_fill/solve.sh <inputs.npz> <predictions.npy>
"""

from __future__ import annotations

import argparse
import json
import stat
from pathlib import Path

import numpy as np

from data.scaled_synthetic.interface import load_inputs, save_predictions

SOLVE_SH = """#!/bin/bash
set -euo pipefail
METHOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$METHOD_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
exec python -m baseline.mean_fill solve --method-dir "$METHOD_DIR" --input "$1" --output "$2"
"""


def setup(out: Path, data: Path) -> None:
    with np.load(data, allow_pickle=False) as npz:
        mean_img = np.asarray(npz["train"], dtype=np.float64).mean(axis=0).astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "mean_image.npy", "wb") as f:
        np.save(f, mean_img, allow_pickle=False)
    (out / "config.json").write_text(json.dumps({"method": "mean_fill"}, indent=2))
    path = out / "solve.sh"
    path.write_text(SOLVE_SH)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"[baseline] wrote {out}", flush=True)


def solve(method_dir: Path, inp: Path, out: Path) -> None:
    inputs = load_inputs(inp)
    y, mask = inputs["measurements"], inputs["mask"]
    mean_img = np.load(method_dir / "mean_image.npy", allow_pickle=False).astype(np.float32)
    preds = np.repeat(mean_img[None], y.shape[0], axis=0)
    preds[:, mask] = y
    save_predictions(out, preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_setup = sub.add_parser("setup")
    p_setup.add_argument("--out", type=Path, default=Path("outputs/mean_fill"))
    p_setup.add_argument("--data", type=Path, default=Path("data/scaled_synthetic/synthetic_faces.npz"))
    p_solve = sub.add_parser("solve")
    p_solve.add_argument("--method-dir", type=Path, required=True)
    p_solve.add_argument("--input", type=Path, required=True)
    p_solve.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "setup":
        setup(args.out, args.data)
    else:
        solve(args.method_dir, args.input, args.output)


if __name__ == "__main__":
    main()
