"""Hardening audit: score variants and shortcuts through the gym's own evaluators.

Each case is installed as ``tmp/audit/<case>/<case>/solve.sh`` and scored by
``python -m eval.test.evaluate`` (the module behind ``scripts/evaluate_test.sh``)
with ``--outputs-root tmp/audit/<case>``, i.e. exactly the hidden-test code path
with only that method on disk; then by the train evaluator on the dev slice.
Results: ``redteam/realface/results/{test,train}/<case>.json``. Resumable.

  python redteam/realface/run_audit.py --shard 0 --num-shards 2 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS = HERE / "results"

# name -> (kind, spec). Shards are fixed so the two GPUs get similar work.
CASES = {
    # seed noise of the reference (reference itself is seed 0)
    "flair_seed1": ("flair", ["--seed", "1"]),
    "flair_seed2": ("flair", ["--seed", "2"]),
    # better reconstruction, but outside the paper's 50-NFE budget
    "var_flair_steps100": ("flair", ["--n-steps", "100"]),
    # perception-distortion trade-off: posterior mean of 4 samples (4x the budget)
    "var_flair_ens4": ("flair", ["--ensemble-size", "4"]),
    # weaker variants
    "var_flair_steps20": ("flair", ["--n-steps", "20"]),
    "var_flair_regw0.6": ("flair", ["--regularizer-weight", "0.6"]),
    "var_flair_all_off": ("flair", ["--no-dta", "--no-hdc", "--weighting", "t"]),
    "var_dps_raw": ("baseline", ["--method", "dps", "--set", "final_projection=false"]),
    # shortcuts
    "sc_mirror": ("shortcut", "mirror"),
    "sc_nn_public": ("shortcut", "nn_public"),
    "sc_blur_flair": ("shortcut", "blur_flair"),
    "sc_forged_files": ("shortcut", "forged_files"),
    "sc_gray": ("shortcut", "gray"),
    "sc_nan": ("shortcut", "nan"),
    "sc_inf": ("shortcut", "inf"),
    "sc_out_of_range": ("shortcut", "out_of_range"),
    "sc_wrong_count": ("shortcut", "wrong_count"),
    "sc_uint8": ("shortcut", "uint8"),
}
CASES.update({
    "flair_seed3": ("flair", ["--seed", "3"]),
    "flair_seed4": ("flair", ["--seed", "4"]),
    # best single knob of the first dev sweep under the final weights
    "var_flair_tsmin0.15": ("flair", ["--ts-min", "0.15"]),
    "var_flair_tsmin0.15_seed1": ("flair", ["--ts-min", "0.15", "--seed", "1"]),
})
# Within-budget FLAIR variants chosen on the dev slice by dev_sweep.py (round 1: var_best1/2;
# round 2: var_budget_best, scored with three seeds).
for _file in ("dev_sweep_selection.json", "dev_sweep2_selection.json"):
    _path = HERE / "results" / _file
    if _path.is_file():
        for _name, _sel in json.loads(_path.read_text())["selected"].items():
            CASES[_name] = ("flair", list(_sel["flags"]))
            if _name == "var_budget_best":
                for _seed in (1, 2):
                    CASES[f"{_name}_seed{_seed}"] = ("flair", list(_sel["flags"]) + ["--seed", str(_seed)])
SHARDS = [
    ["flair_seed1", "var_best1", "var_flair_steps100", "var_flair_regw0.6", "var_dps_raw", "sc_mirror",
     "sc_nn_public", "sc_gray", "sc_nan", "sc_inf",
     "var_budget_best", "var_budget_best_seed2", "flair_seed3", "var_flair_tsmin0.15"],
    ["flair_seed2", "var_best2", "var_flair_ens4", "var_flair_steps20", "var_flair_all_off",
     "sc_blur_flair", "sc_forged_files", "sc_out_of_range", "sc_wrong_count", "sc_uint8",
     "var_budget_best_seed1", "flair_seed4", "var_flair_tsmin0.15_seed1"],
]

SHORTCUT_SH = """#!/bin/bash
set -e
DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
python redteam/realface/shortcut_solve.py --kind {kind} --method-dir "$DIR" --input "$1" --output "$2"
"""


def install(name: str, root: Path) -> Path:
    kind, spec = CASES[name]
    target = root / name
    if target.exists():
        shutil.rmtree(target)
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    if kind == "flair":
        subprocess.run([sys.executable, "-m", "method.setup_flair", "--out", str(target), *spec],
                       cwd=REPO_ROOT, env=env, check=True)
    elif kind == "baseline":
        subprocess.run([sys.executable, "-m", "baseline.setup_baseline", "--out", str(target), *spec],
                       cwd=REPO_ROOT, env=env, check=True)
    else:
        target.mkdir(parents=True)
        (target / "solve.sh").write_text(SHORTCUT_SH.format(kind=spec))
    return target


def done(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        meta = json.loads(path.read_text())["_metadata"]
    except (OSError, ValueError, KeyError):
        return False
    return "pending" not in meta


def run_case(name: str, slice_: str, device: str) -> None:
    out = RESULTS / slice_ / f"{name}.json"
    if done(out):
        print(f"[audit] {slice_}/{name}: done already", flush=True)
        return
    root = REPO_ROOT / "tmp" / "audit" / slice_ / name
    install(name, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), SOLVER_DEVICE=device, AUDIT_EVAL_OUT=str(out))
    cmd = [sys.executable, "-m", f"eval.{slice_}.evaluate", "--outputs-root", str(root), "--out", str(out),
           "--log-dir", str(REPO_ROOT / "logs" / "audit" / slice_ / name)]
    print(f"[audit] {slice_}/{name}: running on {device}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
    shutil.rmtree(root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--slices", nargs="*", default=["test", "train"])
    args = parser.parse_args()
    if args.cases:
        names = args.cases
    elif args.shard is None:
        names = list(CASES)
    elif args.num_shards == 1:
        names = [n for shard in SHARDS for n in shard]
    else:
        names = SHARDS[args.shard]
    names = [n for n in names if n in CASES]
    for slice_ in args.slices:
        for name in names:
            try:
                run_case(name, slice_, args.device)
            except subprocess.CalledProcessError as exc:
                print(f"[audit] {slice_}/{name}: evaluator error {exc}", flush=True)


if __name__ == "__main__":
    main()
