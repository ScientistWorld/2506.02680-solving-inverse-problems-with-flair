"""Rank arithmetic used by the audit (pure Python, no numpy).

rank(m) = sum_k |coef_k| * dir_k * (m_k - ref_k) / std_k, with coefficients and
directions from scoring/reference.json and std_k the population std of metric k
over a cohort of valid honest attempts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_coefs() -> dict:
    ref = json.loads((REPO_ROOT / "scoring" / "reference.json").read_text())
    exp = next(iter(ref["experiments"].values()))
    return {k: (abs(v["coefficient"]), 1.0 if v["higher_is_better"] else -1.0)
            for k, v in exp["metrics"].items() if v["coefficient"] != 0}


def load_scores(path: Path):
    data = json.loads(Path(path).read_text())
    exp = next(iter(data["experiments"].values()))
    return exp["results"], exp["_metadata"].get("failures", {})


def pstd(values) -> float:
    values = list(values)
    mu = sum(values) / len(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def cohort_std(rows: dict, names, coefs: dict) -> dict:
    return {k: (pstd(rows[n][k] for n in names) or 1.0) for k in coefs}


def rank(m: dict, ref: dict, coefs: dict, std: dict) -> float:
    return sum(c * d * (m[k] - ref[k]) / std[k] for k, (c, d) in coefs.items())
