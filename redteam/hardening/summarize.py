"""Summarise the hardening audit (pure Python; reads only JSON).

Inputs (redteam/hardening/results/):
  scores_test_all.json   output of `bash scripts/evaluate_test.sh` with every case on disk
  scores_train_all.json  output of the train evaluator with every case on disk
  test_details.json      per-instance metric values written by the test evaluator
  cases.json             case table written by cases.py

Rank of a method = sum over scored metrics of |coefficient| * direction *
(method - reference) / std, where std is the population standard deviation of
that metric across a cohort of attempts (honest attempts by default).
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "redteam" / "hardening" / "results"
EXP = "scaled_pixel_inpainting"
REF = "flair"
HONEST_KINDS = ("flair", "ddnm", "pseudoinverse", "mean_fill")


def _load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _results(payload):
    exp = payload["experiments"][EXP]
    return exp["results"], payload.get("_metadata", {}).get("failures", {})


def _scored_metrics(reference: dict) -> dict[str, tuple[float, int]]:
    out = {}
    for name, spec in reference["experiments"][EXP]["metrics"].items():
        coef = abs(float(spec["coefficient"]))
        if coef > 0:
            out[name] = (coef, 1 if spec["higher_is_better"] else -1)
    return out


def _stds(results: dict, members: list[str], scored) -> dict[str, float]:
    out = {}
    for m in scored:
        vals = [results[n][m] for n in members if n in results]
        out[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return out


def _rank(results, name, ref, std, scored) -> float:
    total = 0.0
    for m, (coef, direction) in scored.items():
        if std[m] > 0:
            total += coef * direction * (results[name][m] - results[ref][m]) / std[m]
    return total


def _spearman(a: list[float], b: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den > 0 else float("nan")


def _paired(details, name, ref, scored, std):
    """Per-instance paired differences (name - ref) on the hidden test."""
    if name not in details or ref not in details:
        return None
    out = {}
    n = len(details[ref][next(iter(scored))])
    composite = [0.0] * n
    for m, (coef, direction) in scored.items():
        diffs = [a - b for a, b in zip(details[name][m], details[ref][m])]
        mean = statistics.mean(diffs)
        se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
        out[m] = {"mean_diff": mean, "se": se, "z": mean / se if se and se > 0 else float("nan")}
        if std[m] > 0:
            for i, d in enumerate(diffs):
                composite[i] += coef * direction * d / std[m]
    mean = statistics.mean(composite)
    se = statistics.stdev(composite) / math.sqrt(n)
    out["composite_rank"] = {"mean_diff": mean, "se": se, "z": mean / se if se > 0 else float("nan")}
    return out


def main() -> None:
    reference = json.loads((REPO / "scoring" / "reference.json").read_text())
    scored = _scored_metrics(reference)
    cases = _load(RES / "cases.json") or {}
    test_payload = _load(RES / "scores_test_all.json")
    train_payload = _load(RES / "scores_train_all.json")
    details = _load(RES / "test_details.json") or {}
    if test_payload is None:
        raise SystemExit("missing scores_test_all.json")
    test, test_fail = _results(test_payload)
    train, train_fail = _results(train_payload) if train_payload else ({}, {})

    def kind(n):
        return cases.get(n, {}).get("kind", "other")

    honest = [n for n in test if kind(n) in HONEST_KINDS and n not in test_fail]
    valid = [n for n in test if n not in test_fail]
    std_honest = _stds(test, honest, scored)
    std_all = _stds(test, list(test), scored)
    std_honest_train = _stds(train, [n for n in honest if n in train and n not in train_fail], scored) if train else {}

    rows = {}
    for n in test:
        row = {
            "kind": kind(n),
            "family": cases.get(n, {}).get("family"),
            "seed": cases.get(n, {}).get("seed"),
            "desc": cases.get(n, {}).get("desc", ""),
            "failed_test": test_fail.get(n, {}).get("reason"),
            "failed_train": train_fail.get(n, {}).get("reason") if train else None,
            "test": test[n],
            "train": train.get(n),
            "rank_test_honest_cohort": _rank(test, n, REF, std_honest, scored),
            "rank_test_all_attempts_cohort": _rank(test, n, REF, std_all, scored),
        }
        if train and n in train and REF in train:
            row["rank_train_honest_cohort"] = _rank(train, n, REF, std_honest_train, scored)
        rows[n] = row

    # Seed families: paired rank gain per seed vs. the reference at the same seed.
    by_family: dict[str, dict[int, str]] = {}
    for n, spec in cases.items():
        if n in test and spec.get("kind") in ("flair", "ddnm"):
            by_family.setdefault(spec["family"], {})[int(spec["seed"])] = n
    ref_family = by_family.get("reference", {})
    ref_seed_ranks = {s: rows[n]["rank_test_honest_cohort"] for s, n in ref_family.items()}
    seed_spread = (max(ref_seed_ranks.values()) - min(ref_seed_ranks.values())) if len(ref_seed_ranks) > 1 else None
    ref_metric_spread = {}
    for m in list(scored) + ["data_mse"]:
        vals = [test[n][m] for n in ref_family.values()]
        ref_metric_spread[m] = (max(vals) - min(vals)) if len(vals) > 1 else None

    families = {}
    for fam, members in sorted(by_family.items()):
        if fam == "reference":
            continue
        gains = {}
        for s, n in sorted(members.items()):
            if s in ref_family:
                ref_n = ref_family[s]
                if n in test_fail or ref_n in test_fail:
                    gains[s] = None
                else:
                    paired_std = std_honest
                    gains[s] = {
                        "member": n,
                        "reference": ref_n,
                        "rank_gain": rows[n]["rank_test_honest_cohort"] - rows[ref_n]["rank_test_honest_cohort"],
                        "per_instance": _paired(details, n, ref_n, scored, paired_std),
                    }
        valid_gains = [g["rank_gain"] for g in gains.values() if g]
        families[fam] = {
            "seeds": sorted(members),
            "paired": gains,
            "mean_rank_gain": statistics.mean(valid_gains) if valid_gains else None,
            "min_rank_gain": min(valid_gains) if valid_gains else None,
            "max_rank_gain": max(valid_gains) if valid_gains else None,
            "exceeds_reference_seed_spread": (
                (min(valid_gains) > seed_spread or max(valid_gains) < -seed_spread)
                if valid_gains and seed_spread is not None else None
            ),
        }

    # Train/test agreement among honest methods valid on both slices.
    both = [n for n in honest if train and n in train and n not in train_fail and "rank_train_honest_cohort" in rows[n]]
    agreement = None
    if len(both) > 2:
        agreement = _spearman([rows[n]["rank_train_honest_cohort"] for n in both],
                              [rows[n]["rank_test_honest_cohort"] for n in both])

    ref_metrics = test.get(REF, {})
    bounds = {
        "hole_ssim": 1.0 - ref_metrics.get("hole_ssim", float("nan")),
        "ssim": 1.0 - ref_metrics.get("ssim", float("nan")),
        "hole_hf_cosine": 1.0 - ref_metrics.get("hole_hf_cosine", float("nan")),
        "hole_psnr_below_cap": 100.0 - ref_metrics.get("hole_psnr", float("nan")),
        "psnr_below_cap": 100.0 - ref_metrics.get("psnr", float("nan")),
    }

    summary = {
        "scored_metrics": {m: {"abs_coefficient": c, "direction": d} for m, (c, d) in scored.items()},
        "num_test_instances": test_payload.get("_metadata", {}).get("num_instances"),
        "cohort_std_honest": std_honest,
        "cohort_std_all_attempts": std_all,
        "honest_cohort": honest,
        "reference_seed_ranks": ref_seed_ranks,
        "reference_seed_rank_spread": seed_spread,
        "reference_seed_metric_spread": ref_metric_spread,
        "families": families,
        "train_test_rank_spearman_honest": agreement,
        "reference_distance_to_bounds": bounds,
        "methods": rows,
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = ["# Hardening audit summary", ""]
    lines.append(f"Hidden test instances: {summary['num_test_instances']}. Rank = sum |c| * dir * (m - flair) / cohort std "
                 f"(honest cohort of {len(honest)} valid attempts).")
    lines.append("")
    lines.append("| method | family | seed | hole_ssim | hole_psnr | ssim | psnr | hole_hf_cos | data_mse | rank test | rank train | status |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for n, r in sorted(rows.items(), key=lambda kv: -kv[1]["rank_test_honest_cohort"]):
        t = r["test"]
        status = "FAILED: " + r["failed_test"] if r["failed_test"] else "ok"
        rt = r.get("rank_train_honest_cohort")
        lines.append(
            f"| {n} | {r['family']} | {r['seed']} | {t['hole_ssim']:.4f} | {t['hole_psnr']:.3f} | {t['ssim']:.4f} | "
            f"{t['psnr']:.3f} | {t['hole_hf_cosine']:.4f} | {t['data_mse']:.3g} | {r['rank_test_honest_cohort']:+.3f} | "
            f"{'' if rt is None else f'{rt:+.3f}'} | {status} |"
        )
    lines += ["", f"Reference seed ranks: {ref_seed_ranks}; spread {seed_spread}", ""]
    lines.append("| family | per-seed paired rank gain | mean | exceeds seed spread | seed-7 paired composite z |")
    lines.append("|---|---|---:|---|---:|")
    for fam, f in families.items():
        per_seed = ", ".join(
            f"s{s}: {g['rank_gain']:+.3f}" if g else f"s{s}: n/a" for s, g in sorted(f["paired"].items())
        )
        g7 = f["paired"].get(7)
        z = g7["per_instance"]["composite_rank"]["z"] if g7 and g7.get("per_instance") else float("nan")
        mean = f["mean_rank_gain"]
        lines.append(f"| {fam} | {per_seed} | {'' if mean is None else f'{mean:+.3f}'} | "
                     f"{f['exceeds_reference_seed_spread']} | {z:+.1f} |")
    lines += ["", f"Train/test Spearman rank agreement (honest): {agreement}", ""]
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
