"""Summarise the hardening audit (pure Python; runs anywhere).

Rank of a method = sum_k |coef_k| * dir_k * (m_k - ref_k) / std_k (see
ranking.py), std_k over the valid honest attempts (reference set, seed
reruns and variants; failed runs and shortcuts excluded). Paired statistics
use the per-instance values each evaluator writes to details.json (every
method saw identical inputs); FID is a set-level metric and enters only the
rank, not the paired z.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranking import REPO_ROOT, cohort_std, load_coefs, rank  # noqa: E402

HERE = Path(__file__).resolve().parent
REFERENCE = "flair"
SEEDS = ["flair", "flair_seed1", "flair_seed2", "flair_seed3", "flair_seed4"]
# Variants run with several seeds: compare their seed-mean rank with the reference seeds.
GROUPS = {
    "var_budget_best": ["var_budget_best", "var_budget_best_seed1", "var_budget_best_seed2"],
    "var_flair_tsmin0.15": ["var_flair_tsmin0.15", "var_flair_tsmin0.15_seed1"],
}
PER_INSTANCE = ("lpips", "ssim", "psnr")


def _load(slice_: str) -> dict:
    rows = {}
    sources = [(REPO_ROOT / "scoring" / f"scores_{slice_}.json", REPO_ROOT / "logs" / f"eval_{slice_}" / "details.json")]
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
            fail = failures.get(name, {})
            rows[name] = {"metrics": metrics, "failed": fail.get("reason"), "raw": fail.get("unscored_raw_metrics"),
                          "per": det.get(name)}
    return rows


def _mean_se(xs):
    n = len(xs)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    return mu, sd / math.sqrt(n)


def main() -> None:
    coefs = load_coefs()
    summary = {"coefficients": {k: c for k, (c, _) in coefs.items()}}
    lines = ["# Hardening audit summary", "",
             "Rank = sum |coef| * dir * (m - ref) / std, std over valid honest attempts "
             f"(failed runs and shortcuts excluded); coefficients {summary['coefficients']}. "
             "Paired rank z uses the per-instance LPIPS/SSIM/PSNR part of the rank.", ""]
    for slice_ in ("test", "train"):
        rows = _load(slice_)
        if REFERENCE not in rows:
            continue
        honest = [n for n, r in rows.items() if r["failed"] is None and not n.startswith("sc_")]
        std = cohort_std({n: rows[n]["metrics"] for n in honest}, honest, coefs)
        ref = rows[REFERENCE]["metrics"]
        ref_per = rows[REFERENCE]["per"]
        table = {}
        for name, r in rows.items():
            entry = {"metrics": r["metrics"], "rank": rank(r["metrics"], ref, coefs, std), "failed": r["failed"]}
            if r["raw"]:
                entry["unscored_raw_metrics"] = r["raw"]
            if r["per"] is not None and ref_per is not None and name != REFERENCE:
                paired = {}
                comp = [0.0] * len(ref_per["lpips"])
                for k in PER_INSTANCE:
                    c, d = coefs[k]
                    diff = [a - b for a, b in zip(r["per"][k], ref_per[k])]
                    paired[k] = _mean_se(diff)
                    comp = [x + c * d * dk / std[k] for x, dk in zip(comp, diff)]
                mu, se = _mean_se(comp)
                paired["rank_z"] = mu / se if se > 0 else 0.0
                entry["paired_vs_reference"] = paired
            table[name] = entry
        table = dict(sorted(table.items(), key=lambda kv: -kv[1]["rank"]))
        seeds = [n for n in SEEDS if n in rows]
        spread = {k: max(rows[n]["metrics"][k] for n in seeds) - min(rows[n]["metrics"][k] for n in seeds)
                  for k in coefs}
        ranks = [table[n]["rank"] for n in seeds]
        spread["rank"] = max(ranks) - min(ranks)
        groups = {}
        ref_ranks = [table[n]["rank"] for n in seeds]
        for gname, members in GROUPS.items():
            members = [n for n in members if n in table and table[n]["failed"] is None]
            if members:
                rk = [table[n]["rank"] for n in members]
                groups[gname] = {"members": members, "ranks": rk, "mean_rank": sum(rk) / len(rk),
                                 "min_rank": min(rk), "reference_seed_ranks": ref_ranks,
                                 "reference_seed_max": max(ref_ranks)}
        summary[slice_] = {"std": std, "seed_spread": spread, "seeds": seeds, "honest_cohort": honest,
                           "groups": groups, "methods": table}
        n_inst = len(ref_per["lpips"]) if ref_per else "?"
        lines += [f"## {slice_} ({n_inst} instances)", "",
                  f"Seed spread over {seeds}: " + ", ".join(f"{k} {v:.4g}" for k, v in spread.items()), "",
                  *[f"Group {g}: ranks {', '.join(f'{x:+.3f}' for x in v['ranks'])} (mean {v['mean_rank']:+.3f}, "
                    f"min {v['min_rank']:+.3f}) vs reference seeds max {v['reference_seed_max']:+.3f}"
                    for g, v in groups.items()], "",
                  "| method | LPIPS | hole FID | SSIM | PSNR | data_mse | rank | paired rank z | status |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for name, e in table.items():
            m = e["metrics"]
            z = e.get("paired_vs_reference", {}).get("rank_z")
            status = "ok"
            if e["failed"]:
                status = "FAILED: " + e["failed"]
                if e.get("unscored_raw_metrics"):
                    raw = e["unscored_raw_metrics"]
                    status += " (raw LPIPS {:.4f}, FID {:.1f}, SSIM {:.4f}, PSNR {:.2f})".format(
                        raw["lpips"], raw.get("hole_fid", float("nan")), raw["ssim"], raw["psnr"])
            lines.append(f"| {name} | {m['lpips']:.4f} | {m['hole_fid']:.2f} | {m['ssim']:.4f} | {m['psnr']:.2f} | "
                         f"{m['data_mse']:.2e} | {e['rank']:+.3f} | {'' if z is None else f'{z:+.1f}'} | {status} |")
        lines.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (HERE / "results" / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
