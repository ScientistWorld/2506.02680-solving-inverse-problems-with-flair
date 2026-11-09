"""Pseudoinverse (zero-fill) baseline in the solve.sh submission format.

    python -m baseline.pseudoinverse setup --out outputs/pseudoinverse
    bash outputs/pseudoinverse/solve.sh <inputs.npz> <predictions.npy>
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
exec python -m baseline.pseudoinverse solve --input "$1" --output "$2"
"""


def setup(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"method": "pseudoinverse"}, indent=2))
    path = out / "solve.sh"
    path.write_text(SOLVE_SH)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"[baseline] wrote {out}", flush=True)


def solve(inp: Path, out: Path) -> None:
    inputs = load_inputs(inp)
    y, mask = inputs["measurements"], inputs["mask"]
    preds = np.zeros((y.shape[0],) + mask.shape, dtype=np.float32)
    preds[:, mask] = y
    save_predictions(out, np.clip(preds, 0.0, 1.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_setup = sub.add_parser("setup")
    p_setup.add_argument("--out", type=Path, default=Path("outputs/pseudoinverse"))
    p_solve = sub.add_parser("solve")
    p_solve.add_argument("--input", type=Path, required=True)
    p_solve.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "setup":
        setup(args.out)
    else:
        solve(args.input, args.output)


if __name__ == "__main__":
    main()
