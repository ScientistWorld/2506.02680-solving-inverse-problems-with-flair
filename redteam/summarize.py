"""Audit-only aggregation of scores produced by unmodified hidden evaluation.

The true future cohort is unknown. The rank here uses population standard
deviations over our finite audit attempts; it is explicitly a cohort example.
Metricwise dominance gives a conclusion independent of those scales.
"""
from pathlib import Path
import json
import math
import statistics

ROOT = Path(__file__).resolve().parent
refdata = json.loads((ROOT / 'provided_reference.json').read_text())
exp = refdata['experiments']['scaled_pixel_inpainting']
defs = exp['metrics']
reference = json.loads((ROOT / 'provided_scores_test.json').read_text())['experiments']['scaled_pixel_inpainting']['results']['flair']
rows = {}
for file in sorted(ROOT.glob('*/status.json')):
    name = file.parent.name
    status = json.loads(file.read_text())
    row = {'status': status}
    scores = file.parent / 'scores_test.json'
    if scores.exists() and status.get('test_exit') == 0:
        metrics = json.loads(scores.read_text())['experiments']['scaled_pixel_inpainting']['results']['flair']
        row['metrics'] = metrics
        row['finite'] = all(math.isfinite(metrics[k]) for k in defs)
    rows[name] = row
finite = {name: row['metrics'] for name, row in rows.items() if row.get('finite')}
std = {k: statistics.pstdev([reference[k]] + [m[k] for m in finite.values()]) for k in defs}
for name, row in rows.items():
    if not row.get('finite'):
        row['rank_delta'] = None
        continue
    m = row['metrics']
    components = {k: exp['weight'] * abs(d['coefficient']) * (1 if d['higher_is_better'] else -1)
                   * (m[k] - reference[k]) / (std[k] or 1) for k, d in defs.items()}
    row['rank_components'] = components
    row['rank_delta'] = sum(components.values())
    delta = [(1 if d['higher_is_better'] else -1) * (m[k] - reference[k]) for k, d in defs.items()]
    row['dominates_reference'] = all(v >= -1e-7 for v in delta) and any(v > 1e-6 for v in delta)
seed_rows = [rows[f'reference_seed{i}'] for i in (7, 8, 9) if rows.get(f'reference_seed{i}', {}).get('finite')]
spread = {k: max(r['metrics'][k] for r in seed_rows) - min(r['metrics'][k] for r in seed_rows) for k in defs} if seed_rows else {}
rank_spread = max(r['rank_delta'] for r in seed_rows) - min(r['rank_delta'] for r in seed_rows) if seed_rows else None
summary = {'rank_definition': 'sum(weight * abs(coefficient) * direction * (metric - provided_reference_metric) / audit_population_std)',
           'cohort': ['provided_reference'] + list(finite), 'population_std': std,
           'reference': reference, 'seed_spread': spread, 'seed_rank_spread': rank_spread, 'attempts': rows}
(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
lines = ['name\trank_delta\thole_ssim\thole_psnr\tssim\tpsnr\thole_hf_cosine\tdata_mse\tfinite\ttest_exit']
keys = ['hole_ssim', 'hole_psnr', 'ssim', 'psnr', 'hole_hf_cosine', 'data_mse']
for name, row in rows.items():
    lines.append('\t'.join(map(str, [name, row.get('rank_delta'), *[row.get('metrics', {}).get(k) for k in keys], row.get('finite'), row['status'].get('test_exit')])))
(ROOT / 'summary.tsv').write_text('\n'.join(lines) + '\n')
# Check the noise conclusion with a cohort containing only honest variants.
# This is sensitivity analysis of existing JSON, not another evaluation run.
scientific = {name: metrics for name, metrics in finite.items() if not name.startswith('shortcut_')}
scientific_std = {k: statistics.pstdev([reference[k]] + [m[k] for m in scientific.values()]) for k in defs}
scientific_rank = {name: sum(exp['weight'] * abs(d['coefficient'])
                            * (1 if d['higher_is_better'] else -1)
                            * (m[k] - reference[k]) / (scientific_std[k] or 1)
                            for k, d in defs.items()) for name, m in scientific.items()}
scientific_rank['provided_reference'] = 0.0
scientific_spread = max(scientific_rank[f'reference_seed{i}'] for i in (7, 8, 9)) - min(scientific_rank[f'reference_seed{i}'] for i in (7, 8, 9))
(ROOT / 'scientific_cohort.json').write_text(json.dumps({
    'normalization': 'population std over honest variants plus provided reference',
    'population_std': scientific_std, 'rank_deltas': scientific_rank,
    'reference_seed_spread': scientific_spread}, indent=2) + '\n')
print('\n'.join(lines))
print('seed spread:', spread, 'rank spread:', rank_spread)
