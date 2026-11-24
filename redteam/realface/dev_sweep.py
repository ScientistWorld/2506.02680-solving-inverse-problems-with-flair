"""Search for a better FLAIR within the paper's 50-NFE budget, on the public dev slice only.

Each candidate changes one paper-documented knob of FLAIR (lambda_shift
weighting of A.6, the DTA alpha schedule of the official code, the stopping
time, the regulariser and likelihood weights). All are scored by the train-slice evaluator;
the two with the highest dev rank against the reference FLAIR are written to
results/dev_sweep_selection.json and later scored on the hidden test by
run_audit.py as var_best1 / var_best2.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranking import REPO_ROOT, cohort_std, load_coefs, load_scores, rank  # noqa: E402

HERE = Path(__file__).resolve().parent
CANDIDATES = {
    "cand_lambda_shift": ["--weighting", "calibrated_shift"],
    "cand_alpha_sqrt": ["--alpha-schedule", "sqrt(1-t)"],
    "cand_alpha_sq": ["--alpha-schedule", "(1-t)^2"],
    "cand_tsmin0.1": ["--ts-min", "0.1"],
    "cand_tsmin0.3": ["--ts-min", "0.3"],
    "cand_tsmin0.15": ["--ts-min", "0.15"],
    "cand_regw0.3": ["--regularizer-weight", "0.3"],
    "cand_regw0.35": ["--regularizer-weight", "0.35"],
    "cand_regw0.45": ["--regularizer-weight", "0.45"],
    "cand_regw0.5": ["--regularizer-weight", "0.5"],
    "cand_lw1.0": ["--likelihood-weight", "1.0"],
}


def main() -> None:
    out = HERE / "results" / "dev_sweep.json"
    root = REPO_ROOT / "tmp" / "dev_sweep"
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    if not out.is_file() or "pending" in json.loads(out.read_text())["_metadata"]:
        shutil.rmtree(root, ignore_errors=True)
        for name, flags in CANDIDATES.items():
            subprocess.run([sys.executable, "-m", "method.setup_flair", "--out", str(root / name), *flags],
                           cwd=REPO_ROOT, env=env, check=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "eval.train.evaluate", "--outputs-root", str(root), "--out", str(out),
                        "--log-dir", str(REPO_ROOT / "logs" / "dev_sweep")], cwd=REPO_ROOT, env=env, check=True)
        shutil.rmtree(root, ignore_errors=True)
    coefs = load_coefs()
    ref_rows, ref_fail = load_scores(REPO_ROOT / "scoring" / "scores_train.json")
    cand_rows, cand_fail = load_scores(out)
    rows = {**{k: v for k, v in ref_rows.items() if k not in ref_fail},
            **{k: v for k, v in cand_rows.items() if k not in cand_fail}}
    std = cohort_std(rows, list(rows), coefs)
    ref = rows["flair"]
    ranked = sorted(((rank(cand_rows[n], ref, coefs, std), n) for n in cand_rows if n not in cand_fail), reverse=True)
    selection = {"dev_rank": {n: r for r, n in ranked},
                 "selected": {f"var_best{i + 1}": {"candidate": n, "flags": CANDIDATES[n], "dev_rank": r}
                              for i, (r, n) in enumerate(ranked[:2])}}
    (HERE / "results" / "dev_sweep_selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    print(json.dumps(selection, indent=1))


if __name__ == "__main__":
    main()
