"""Select the FLAIR reference hyper-parameters on the visible dev slice.

Grid: prior temperature tau x regulariser weight (SGD lr 1, as in the paper)
x number of solver steps (20, or the paper's 50). Every configuration uses an
ensemble of 8 samples and seed 7. Each is set up as a submission directory and
scored with the public train evaluator (``eval/train``, visible instances
only). The configuration with the highest composite score (coefficients from
scoring/reference.json, each metric standardised across the grid) is written
to method/reference_config.json. The held-out test is never touched.

    python -m method.tune_reference            # no-op if method/tuning/dev_sweep.json exists
    python -m method.tune_reference --force
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "method" / "reference_config.json"
SWEEP_OUT = REPO / "method" / "tuning" / "dev_sweep.json"
EXP = "scaled_pixel_inpainting"
TAUS = (1.0, 4.0, 16.0, 64.0, 256.0)
WEIGHTS = (0.1, 0.4)
STEPS = (20, 50)


def _scored(reference: dict) -> dict[str, tuple[float, int]]:
    out = {}
    for m, spec in reference["experiments"][EXP]["metrics"].items():
        if float(spec["coefficient"]) != 0:
            out[m] = (abs(float(spec["coefficient"])), 1 if spec["higher_is_better"] else -1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if SWEEP_OUT.exists() and not args.force:
        print(f"{SWEEP_OUT} exists; keeping method/reference_config.json")
        return

    py = sys.executable
    runs: dict[str, dict] = {}
    for tau, weight, steps in itertools.product(TAUS, WEIGHTS, STEPS):
        name = f"_tune_tau{tau:g}_w{weight:g}_s{steps}"
        params = {"tau": tau, "regularizer_weight": weight, "reg_lr": 1.0, "n_steps": steps}
        subprocess.run([py, "-m", "method.setup_flair", "--out", f"outputs/{name}", "--tau", str(tau),
                        "--regularizer-weight", str(weight), "--reg-lr", "1.0", "--n-steps", str(steps),
                        "--ensemble-size", "8", "--seed", "7"], cwd=REPO, check=True)
        runs[name] = params
    subprocess.run([py, "-m", "baseline.mean_fill", "setup", "--out", "outputs/_tune_mean_fill"], cwd=REPO, check=True)
    subprocess.run([py, "-m", "baseline.pseudoinverse", "setup", "--out", "outputs/_tune_pseudoinverse"], cwd=REPO, check=True)

    tmp = REPO / "logs" / "tune" / "dev_sweep_scores.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    dirs = [f"outputs/{n}" for n in runs] + ["outputs/_tune_mean_fill", "outputs/_tune_pseudoinverse"]
    subprocess.run([py, "-m", "eval.train.evaluate", "--runs", *dirs, "--out", str(tmp), "--log-dir", "logs/tune"],
                   cwd=REPO, check=True)
    payload = json.loads(tmp.read_text())
    results = payload["experiments"][EXP]["results"]
    failures = payload.get("_metadata", {}).get("failures", {})

    scored = _scored(json.loads((REPO / "scoring" / "reference.json").read_text()))
    valid = [n for n in runs if n not in failures]
    if not valid:
        raise SystemExit("every tuning configuration failed")
    mean = {m: statistics.mean(results[n][m] for n in valid) for m in scored}
    std = {m: statistics.pstdev([results[n][m] for n in valid]) for m in scored}

    def composite(n: str) -> float:
        return sum(c * d * (results[n][m] - mean[m]) / std[m] for m, (c, d) in scored.items() if std[m] > 0)

    table = {n: {"params": runs.get(n), "dev": results[n], "failed": failures.get(n, {}).get("reason"),
                 "composite": composite(n)} for n in results}
    best = max(valid, key=composite)

    config = json.loads(CONFIG.read_text())
    config.update(runs[best])
    config["_note"] = ("FLAIR reference configuration. tau, regularizer_weight and n_steps were selected on the "
                       "visible dev slice by method/tune_reference.py (see method/tuning/dev_sweep.json); "
                       "reg_lr = 1 as in the paper; the rest are fixed.")
    CONFIG.write_text(json.dumps(config, indent=2) + "\n")
    SWEEP_OUT.parent.mkdir(parents=True, exist_ok=True)
    SWEEP_OUT.write_text(json.dumps({"selected": best, "selected_params": runs[best], "grid": table,
                                     "selection": "argmax composite over FLAIR configurations, metrics "
                                                  "standardised across the grid"}, indent=2) + "\n")
    for d in dirs:
        shutil.rmtree(REPO / d, ignore_errors=True)
    print(f"selected {best}: {runs[best]}")
    for n, row in sorted(table.items(), key=lambda kv: -kv[1]["composite"] if kv[1]["params"] else 0):
        print(n, f"composite={row['composite']:+.3f}", {k: round(v, 4) for k, v in row["dev"].items()})


if __name__ == "__main__":
    main()
