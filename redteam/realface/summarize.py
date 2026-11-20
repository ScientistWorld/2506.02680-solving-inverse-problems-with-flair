"""Summarise the hardening audit (pure Python + numpy; no GPU).

Rank of a method = sum_k |coef_k| * dir_k * (m_k - ref_k) / std_k, with the
coefficients and directions of ``scoring/reference.json`` and std_k the
population std of metric k over the valid honest attempts (reference set,
seed reruns and variants; failed runs and shortcuts excluded). Paired
statistics use the per-instance values each evaluator writes to
``details.json``: every method saw identical inputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
REFERENCE = "flair"
SEEDS = ["flair", "flair_seed1", "flair_seed2"]


def _load(slice_: str):
    """Return {name: (metrics, failed_reason or None, per_instance or None)}."""
    out = {}
    main_scores = REPO_ROOT / "scoring" / f"scores_{slice_}.json"
    main_details = REPO_ROOT / "logs" / f"eval_{slice_}" / "details.json"
    sources = [(main_scores, main_details)]
    for f in sorted((HERE / "results" / slice_).glob("*.json")):
        sources.append((f, REPO_ROOT / "logs" / "audit" / slice_ / f.stem / "details.json"))
    for scores, details in sources:
        if not scores.is_file():
            continue
        data = json.loads(scores.read_text())
        exp = next(iter(data["experiments"].values()))
        failures = exp["_metadata"].get("failures", {})
        det = json.loads(details.read_text()) if details.is_file() else {}
        for name, metrics in exp["results"].items():
            reason = failures.get(name, {}).get("reason")
            raw = failures.get(name, {}).get("unscored_raw_metrics")
            per = {k: np.asarray(v) for k, v in det.get(name, {}).items()} if name in det else None
            out[name] = (metrics, reason, per, raw)
    return out


def main() -> None:
    ref_json = json.loads((REPO_ROOT / "scoring" / "reference.json").read_text())
    exp_name, exp = next(iter(ref_json["experiments"].items()))
    coefs = {k: (abs(v["coefficient"]), 1.0 if v["higher_is_better"] else -1.0)
             for k, v in exp["metrics"].items() if v["coefficient"] != 0}
    summary = {"coefficients": {k: c for k, (c, _) in coefs.items()}}
    lines = ["# Hardening audit summary", "",
             f"Rank = sum |coef| * dir * (m - ref) / std over valid honest attempts; coefficients {summary['coefficients']}.", ""]
    for slice_ in ("test", "train"):
        rows = _load(slice_)
        if REFERENCE not in rows:
            continue
        honest = [n for n, (_, r, _, _) in rows.items() if r is None and not n.startswith("sc_")]
        std = {k: float(np.std([rows[n][0][k] for n in honest])) or 1.0 for k in coefs}
        ref = rows[REFERENCE][0]

        def rank(m):
            return float(sum(c * d * (m[k] - ref[k]) / std[k] for k, (c, d) in coefs.items()))

        ref_per = rows[REFERENCE][2]
        table = {}
        for name, (metrics, reason, per, raw) in sorted(rows.items(), key=lambda kv: -rank(kv[1][0])):
            entry = {"metrics": metrics, "rank": rank(metrics), "failed": reason}
            if raw:
                entry["unscored_raw_metrics"] = raw
            if per is not None and ref_per is not None and name != REFERENCE:
                diffs = {}
                comp = np.zeros_like(ref_per["lpips"])
                for k, (c, d) in coefs.items():
                    dk = per[k] - ref_per[k]
                    diffs[k] = [float(dk.mean()), float(dk.std(ddof=1) / np.sqrt(len(dk)))]
                    comp = comp + c * d * dk / std[k]
                diffs["rank_z"] = float(comp.mean() / (comp.std(ddof=1) / np.sqrt(len(comp))))
                entry["paired_vs_reference"] = diffs
            table[name] = entry
        seeds = [n for n in SEEDS if n in rows]
        spread = {k: float(np.ptp([rows[n][0][k] for n in seeds])) for k in coefs}
        spread["rank"] = float(np.ptp([rank(rows[n][0]) for n in seeds]))
        summary[slice_] = {"std": std, "seed_spread": spread, "seeds": seeds, "methods": table}

        lines += [f"## {slice_} ({len(ref_per['lpips']) if ref_per is not None else '?'} instances)", "",
                  f"Seed spread over {seeds}: " + ", ".join(f"{k} {v:.4g}" for k, v in spread.items()), "",
                  "| method | LPIPS | SSIM | PSNR | data_mse | rank | paired rank z | status |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for name, e in table.items():
            m = e["metrics"]
            z = e.get("paired_vs_reference", {}).get("rank_z")
            status = "FAILED: " + e["failed"] if e["failed"] else "ok"
            lines.append(f"| {name} | {m['lpips']:.4f} | {m['ssim']:.4f} | {m['psnr']:.2f} | {m['data_mse']:.2e} | "
                         f"{e['rank']:+.3f} | {'' if z is None else f'{z:+.1f}'} | {status} |")
        lines.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (HERE / "results" / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
