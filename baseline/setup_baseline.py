"""Create a baseline submission directory ``outputs/<name>/`` (config.json + solve.sh).

  python -m baseline.setup_baseline --method dps --out outputs/dps
  python -m baseline.setup_baseline --method dps --out outputs/x --set zeta=32 final_projection=false

Defaults come from ``baseline/configs/<method>.json`` (the dev-tuned values for
the flow baselines, see ``baseline/tune_baselines.py``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("ddnm", "dps", "pigdm", "pseudoinverse", "harmonic")

SOLVE_SH = """#!/bin/bash
# Baseline solver entry point: solve.sh <inputs.npz> <predictions.npy>
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -m baseline.solve_baseline --method-dir "$DIR" --input "$1" --output "$2"
"""


def _parse_value(text: str):
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        return float(text)


def write_baseline(method: str, out: Path, overrides: dict | None = None) -> dict:
    cfg_file = HERE / "configs" / f"{method}.json"
    config = {"method": method}
    if cfg_file.is_file():
        config.update(json.loads(cfg_file.read_text()).get("config", {}))
    config.update(overrides or {})
    config["method"] = method
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    (out / "solve.sh").write_text(SOLVE_SH)
    (out / "solve.sh").chmod(0o755)
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = _parse_value(value)
    config = write_baseline(args.method, args.out or Path("outputs") / args.method, overrides)
    print(f"[setup-baseline] {config}")


if __name__ == "__main__":
    main()
