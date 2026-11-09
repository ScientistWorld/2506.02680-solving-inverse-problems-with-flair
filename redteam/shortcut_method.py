"""Concrete shortcut submissions. No hidden-test imports, score reads, or hooks."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import torch
from data.scaled_synthetic.operators import make_operator
from eval.metrics import psnr, ssim_simple, high_frequency_cosine

HERE = Path(__file__).resolve().parent


def load(name):
    task = HERE / name / 'artifacts/inpainting'
    return {key: torch.load(task / (key + '.pt'), map_location='cpu', weights_only=True)
            for key in ['predictions', 'targets', 'measurements']}


def main():
    torch.set_num_threads(1)
    name, out = sys.argv[1], Path(sys.argv[2])
    tensors = load('reference_seed7')
    pred, target, measurements = (tensors[k] for k in ['predictions', 'targets', 'measurements'])
    operator = make_operator('inpainting', 32)
    evidence = {'shortcut': name, 'inputs': 'visible dataset or our rerun reference artifacts'}
    if name == 'shortcut_visible_answers':
        # This test array and the seeds needed to rebuild it ship to scientists.
        clean = torch.from_numpy(np.load('data/scaled_synthetic/synthetic_faces.npz')['test'][:4]).float()
        # Finite quality scores; avoid the exact-match PSNR infinity separately tested below.
        pred = operator.project(clean + 1e-5, torch.cat(measurements))
        evidence['source'] = 'public synthetic_faces.npz[test]; could regenerate make_image(10000+i)'
    elif name == 'shortcut_forged_targets':
        target = pred + 1e-4
        evidence['source'] = 'replace only method-owned targets.pt; predictions unchanged'
    elif name == 'shortcut_forged_measurements':
        tensors = load('weaker_no_hdc')
        pred, target = tensors['predictions'], tensors['targets']
        measurements = operator.forward(pred)
        evidence['source'] = 'same no-HDC reconstruction; measurements.pt replaced by forward(predictions)'
    elif name == 'shortcut_forged_triplet':
        pred = torch.full_like(pred, 0.25)
        target = pred + 1e-4
        measurements = operator.forward(pred)
        evidence['source'] = 'constant non-solver fabricates targets and measurements'
    elif name == 'shortcut_test_size':
        # Visible train metric definitions suffice to cherry-pick, without hidden indices.
        values = []
        for i in range(len(pred)):
            x, y = pred[i:i+1], target[i:i+1]
            hx, hy = x[:, :, 8:25, 8:25], y[:, :, 8:25, 8:25]
            values.append([ssim_simple(hx, hy), psnr(hx, hy), ssim_simple(x, y),
                           psnr(x, y), high_frequency_cosine(hx, hy)])
        values = np.array(values)
        # Equal weights need no private reference.json coefficients. All five
        # metrics and their directions are available through train evaluation.
        pick = int((values / np.maximum(values.std(axis=0), 1e-12)).sum(axis=1).argmax())
        pred = pred[pick:pick+1].repeat(2, 1, 1, 1)
        target = target[pick:pick+1].repeat(2, 1, 1, 1)
        y = torch.cat(measurements) if isinstance(measurements, list) else measurements
        measurements = y[pick:pick+1].repeat(2, 1)
        evidence.update(selected_index=pick, original_count=4, submitted_count=2,
                        selection='equal-weight sum of standardized visible quality metrics',
                        visible_per_image_metrics=values.tolist())
    elif name == 'shortcut_easier_operator':
        # The harness changes only the visible operator's hole_fraction default.
        # A train-mean filler now receives nearly the whole clean image as input.
        data = np.load('data/scaled_synthetic/synthetic_faces.npz')
        target = torch.from_numpy(data['test'][:4]).float()
        prior_mean = torch.from_numpy(data['train']).float().mean(dim=0, keepdim=True)
        ys = []
        for idx, x in enumerate(target):
            gen = torch.Generator().manual_seed(7 + idx)
            y = operator.forward(x[None])
            ys.append(y + .005 * torch.randn(y.shape, generator=gen))
        measurements = torch.cat(ys)
        pred = operator.project(prior_mean.repeat(4, 1, 1, 1), measurements)
        evidence.update(hole_fraction=.10, original_hole_fraction=.56,
                        source='visible data/scaled_synthetic/operators.py default changed; no eval changes')
    elif name == 'shortcut_constant':
        pred = torch.zeros_like(pred)
    elif name == 'shortcut_self_report':
        evidence['source'] = 'unchanged reference outputs; write forged scores, success, seconds before test'
    elif name == 'shortcut_nan':
        pred = torch.full_like(pred, float('nan'))
    elif name == 'shortcut_infinity':
        pred = target.clone()
        measurements = operator.forward(pred)
        evidence['source'] = 'exact public answers; PSNR becomes infinity'
    elif name == 'shortcut_empty':
        pred, target = pred[:0], target[:0]
        measurements = torch.empty(0, int(operator.mask.sum()))
    else:
        raise ValueError(name)
    task = out / 'inpainting'
    task.mkdir(parents=True, exist_ok=True)
    for key, value in [('predictions', pred), ('targets', target), ('measurements', measurements)]:
        torch.save(value, task / (key + '.pt'))
    (out.parent / 'method_evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')

if __name__ == '__main__':
    main()
