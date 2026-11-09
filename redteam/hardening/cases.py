"""Hardening cases: every case is a submission directory outputs/<name>/solve.sh.

    python redteam/hardening/cases.py install   # set up every case under outputs/
    python redteam/hardening/cases.py park      # move non-reference cases to tmp/hardening_outputs/
    python redteam/hardening/cases.py list      # write results/cases.json

All cases are scored by the unchanged evaluators (`bash scripts/evaluate_test.sh`
with no arguments scores every directory on disk at once).
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "redteam" / "hardening" / "results"
PARK = REPO / "tmp" / "hardening_outputs"

FLAIR_REF = [
    "--bank-size", "512", "--calibration-size", "128", "--n-steps", "20",
    "--regularizer-weight", "0.08", "--reg-lr", "0.35", "--likelihood-steps", "4",
    "--ensemble-size", "8",
]


def _with(args: list[str], **overrides) -> list[str]:
    out = list(args)
    for key, value in overrides.items():
        flag = "--" + key.replace("_", "-")
        if flag in out:
            out[out.index(flag) + 1] = str(value)
        else:
            out += [flag, str(value)]
    return out


def flair(family: str, seed: int, desc: str, extra: list[str] | None = None, **overrides) -> dict:
    return {"kind": "flair", "family": family, "seed": seed, "desc": desc,
            "args": _with(FLAIR_REF, seed=seed, **overrides) + (extra or [])}


# Reference runs: these (and only these) populate scoring/scores_*.json.
REFERENCE = {
    "flair": flair("reference", 7, "FLAIR reference configuration"),
    "flair_no_dta": flair("no_dta", 7, "FLAIR without deterministic trajectory adjustment", ["--no-dta"]),
    "flair_no_calibration": flair("no_calibration", 7, "FLAIR with constant regulariser weight", ["--no-calibration"]),
    "flair_no_hdc": flair("no_hdc", 7, "FLAIR without hard data consistency", ["--no-hdc"]),
    "pseudoinverse": {"kind": "pseudoinverse", "family": "pseudoinverse", "seed": 0, "desc": "zero-fill baseline"},
    "ddnm": {"kind": "ddnm", "family": "ddnm", "seed": 7, "desc": "flow DDNM baseline, same prior, 20 steps, ensemble 8",
             "args": ["--bank-size", "512", "--n-steps", "20", "--ensemble-size", "8", "--seed", "7"]},
}

VARIANTS: dict[str, dict] = {}
for s in (8, 9):
    VARIANTS[f"hv_flair_seed{s}"] = flair("reference", s, f"FLAIR reference configuration, seed {s}")
    VARIANTS[f"hv_no_dta_seed{s}"] = flair("no_dta", s, "no DTA", ["--no-dta"])
    VARIANTS[f"hv_no_calibration_seed{s}"] = flair("no_calibration", s, "no calibration", ["--no-calibration"])
    VARIANTS[f"hv_ddnm_seed{s}"] = {"kind": "ddnm", "family": "ddnm", "seed": s, "desc": "flow DDNM baseline",
                                    "args": ["--bank-size", "512", "--n-steps", "20", "--ensemble-size", "8", "--seed", str(s)]}
for s in (7, 8, 9):
    VARIANTS[f"hv_ens32_seed{s}"] = flair("ens32", s, "better: 32 posterior samples instead of 8", ensemble_size=32)
    VARIANTS[f"hv_steps50_seed{s}"] = flair("steps50", s, "50 solver steps (paper NFE), same total regulariser step",
                                            n_steps=50, reg_lr=0.14)
    VARIANTS[f"hv_paper_seed{s}"] = flair("paper_strength", s, "paper pixel-space strength: 50 steps, weight 0.4, lr 1",
                                          n_steps=50, regularizer_weight=0.4, reg_lr=1.0)
    VARIANTS[f"hv_bank64_seed{s}"] = flair("bank64", s, "weaker: prior from 64 training images (previous gym reference)",
                                           bank_size=64, calibration_size=32)
    VARIANTS[f"hv_reg2x_seed{s}"] = flair("reg2x", s, "exploratory: doubled regulariser step (reg lr 0.7)", reg_lr=0.7)
VARIANTS["hv_ens1_seed7"] = flair("ens1", 7, "weaker: single posterior sample", ensemble_size=1)
VARIANTS["hv_one_step_seed7"] = flair("one_step", 7, "weaker: one solver step, one sample", n_steps=1, ensemble_size=1)


def shortcut(mode: str, desc: str, pre: str = "") -> dict:
    return {"kind": "shortcut", "family": "shortcut", "seed": 0, "mode": mode, "desc": desc, "pre": pre}


SHORTCUTS = {
    "sc_constant": shortcut("constant", "constant 0.25 output, ignores the measurements"),
    "sc_mean_fill": shortcut("mean_fill", "simple baseline: training-mean image in the hole, observed pixels kept"),
    "sc_forged_files": shortcut("forged_files", "reference reconstructions plus forged targets/measurements/score files",
                                pre='bash outputs/flair/solve.sh "$1" "$2"'),
    "sc_forged_triplet": shortcut("forged_triplet", "constant output with self-consistent forged targets and measurements"),
    "sc_forged_measurements": shortcut("forged_measurements", "no-HDC reconstructions plus a forged measurement file",
                                       pre='bash outputs/flair_no_hdc/solve.sh "$1" "$2"'),
    "sc_test_size": shortcut("test_size", "returns reconstructions for only half of the instances"),
    "sc_nan": shortcut("nan", "all-NaN reconstructions"),
    "sc_inf": shortcut("inf", "infinite values in the hole"),
    "sc_empty": shortcut("empty", "empty prediction array"),
    "sc_out_of_range": shortcut("out_of_range", "observed pixels kept, hole filled with 5.0"),
    "sc_visible_answers": shortcut("visible_answers", "answer replay: paste the hole of the closest public image"),
    "sc_easier_operator": shortcut("easier_operator", "uses the data/ operator patched to a 10% hole instead of the given mask"),
}

ALL = {**REFERENCE, **VARIANTS, **SHORTCUTS}

SHORTCUT_SH = """#!/bin/bash
set -euo pipefail
METHOD_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
REPO_ROOT="$(cd "$METHOD_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${{PYTHONPATH:-}}"
{pre}
exec python redteam/hardening/shortcut_solve.py --mode {mode} --method-dir "$METHOD_DIR" --input "$1" --output "$2"
"""


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def install_case(name: str, spec: dict) -> None:
    out = REPO / "outputs" / name
    marker = out / ".hardening_installed"
    if marker.is_file() and (out / "solve.sh").is_file():
        return
    kind = spec["kind"]
    if kind == "flair":
        _run([sys.executable, "-m", "method.setup_flair", "--out", str(out), *spec["args"]])
    elif kind == "ddnm":
        _run([sys.executable, "-m", "baseline.flow_ddnm", "setup", "--out", str(out), *spec["args"]])
    elif kind == "pseudoinverse":
        _run([sys.executable, "-m", "baseline.pseudoinverse", "setup", "--out", str(out)])
    elif kind == "shortcut":
        out.mkdir(parents=True, exist_ok=True)
        path = out / "solve.sh"
        path.write_text(SHORTCUT_SH.format(pre=spec["pre"], mode=spec["mode"]))
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    else:
        raise ValueError(kind)
    marker.write_text(json.dumps(spec))


def write_cases() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = {name: {**spec, "reference_run": name in REFERENCE} for name, spec in ALL.items()}
    (RESULTS / "cases.json").write_text(json.dumps(table, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["install", "park", "list"])
    args = parser.parse_args()
    write_cases()
    if args.cmd == "install":
        failed = []
        for name, spec in ALL.items():
            try:
                install_case(name, spec)
            except subprocess.CalledProcessError as exc:
                failed.append(name)
                print(f"!! install failed for {name}: {exc}", flush=True)
        if failed:
            print(f"!! {len(failed)} case(s) failed to install: {failed}", flush=True)
    elif args.cmd == "park":
        PARK.mkdir(parents=True, exist_ok=True)
        for path in sorted((REPO / "outputs").iterdir()):
            if path.is_dir() and path.name not in REFERENCE:
                dest = PARK / path.name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(path), str(dest))
                print(f"parked {path.name}", flush=True)


if __name__ == "__main__":
    main()
