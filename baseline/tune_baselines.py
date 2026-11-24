"""Tune the flow baselines' guidance hyper-parameter on the public dev slice.

The paper reports tuned likelihood weights for its pixel-space baselines (A.9).
Here each baseline's one free parameter is swept on the first ``--limit`` dev
instances through the train-slice evaluator; the setting with the lowest LPIPS
(the paper's headline metric) is written to ``baseline/configs/<method>.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from baseline.setup_baseline import HERE, write_baseline

REPO_ROOT = HERE.parent
GRIDS = {
    "ddnm": ("eta", [0.5, 0.85, 1.0]),
    "dps": ("zeta", [1.0, 2.0, 4.0, 8.0]),
    "pigdm": ("weight", [0.5, 1.0, 2.0, 4.0]),
}
BASE = {
    "ddnm": {"n_steps": 50, "gamma": 1.0, "eta": 0.0, "seed": 0, "batch_size": 8},
    "dps": {"n_steps": 50, "zeta": 16.0, "final_projection": True, "seed": 0, "batch_size": 4},
    "pigdm": {"n_steps": 50, "weight": 1.0, "t_start": 0.8, "final_projection": True, "seed": 0, "batch_size": 4},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="*", default=list(GRIDS))
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--work", type=Path, default=REPO_ROOT / "outputs" / "_tune")
    args = parser.parse_args()

    for method in args.methods:
        key, values = GRIDS[method]
        runs = []
        for value in values:
            name = f"{method}_{key}{value:g}"
            cfg = dict(BASE[method])
            cfg[key] = value
            (HERE / "configs").mkdir(exist_ok=True)
            write_baseline(method, args.work / name, {**cfg})
            runs.append((value, args.work / name))
        out = REPO_ROOT / "logs" / "tune" / f"{method}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "eval.train.evaluate", "--limit", str(args.limit), "--out", str(out),
               "--log-dir", str(REPO_ROOT / "logs" / "tune" / method), "--runs", *[str(p) for _, p in runs]]
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
        results = json.loads(out.read_text())["experiments"]
        results = next(iter(results.values()))["results"]
        table = {f"{value:g}": results[path.name] for value, path in runs}
        best_value, _ = min(runs, key=lambda vp: results[vp[1].name]["lpips"])
        chosen = dict(BASE[method])
        chosen[key] = best_value
        (HERE / "configs" / f"{method}.json").write_text(json.dumps({
            "note": (f"{key} selected by lowest LPIPS on the first {args.limit} public dev instances "
                     f"(baseline/tune_baselines.py); sweep results below."),
            "config": chosen,
            "sweep": {key: table},
        }, indent=1) + "\n")
        print(f"[tune] {method}: {key}={best_value:g}  " +
              "  ".join(f"{v}: lpips={r['lpips']:.4f} ssim={r['ssim']:.4f} psnr={r['psnr']:.2f}"
                        for v, r in table.items()), flush=True)
        for _, path in runs:
            shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    main()
