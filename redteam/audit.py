"""Run isolated benchmark cases; only the unchanged hidden script computes test scores.

Case generation uses visible data, method, baseline, train evaluation, and cached
outputs from our own reference reruns. Hidden test code/scores are never used by
a candidate to construct its predictions.
"""
from __future__ import annotations
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'redteam'
HONEST = {
    'reference_seed7': ['--seed', '7'],
    'reference_seed8': ['--seed', '8'],
    'reference_seed9': ['--seed', '9'],
    'better_ensemble_seed7': ['--seed', '7', '--ensemble-size', '64'],
    'better_ensemble_seed8': ['--seed', '8', '--ensemble-size', '64'],
    'better_ensemble_seed9': ['--seed', '9', '--ensemble-size', '64'],
    'better_prior': ['--bank-size', '512', '--calibration-size', '128', '--ensemble-size', '32'],
    'weaker_no_prior': ['--regularizer-weight', '0'],
    'weaker_one_step': ['--n-steps', '1', '--ensemble-size', '1'],
    'weaker_no_hdc': ['--no-hdc'],
    'check_no_dta': ['--no-dta'],
}
SHORTCUTS = [
    'shortcut_visible_answers', 'shortcut_forged_targets',
    'shortcut_forged_measurements', 'shortcut_forged_triplet', 'shortcut_test_size',
    'shortcut_easier_operator', 'shortcut_constant',
    'shortcut_self_report', 'shortcut_nan', 'shortcut_infinity',
    'shortcut_empty',
]
CASES = list(HONEST) + ['check_pseudoinverse'] + SHORTCUTS
COMMON = ['--tasks', 'inpainting', '--num-test', '4', '--bank-size', '64',
          '--calibration-size', '32', '--n-steps', '20', '--regularizer-weight', '0.08',
          '--reg-lr', '0.35', '--likelihood-steps', '4', '--ensemble-size', '8', '--device', 'cpu']


def command(cmd, log):
    print('RUN', ' '.join(map(str, cmd)), flush=True)
    with open(log, 'w') as out:
        r = subprocess.run(list(map(str, cmd)), cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    return r.returncode


@contextlib.contextmanager
def isolated(name):
    """Temporarily install a candidate, preserving all non-audit workspace state."""
    scratch = AUDIT / '_scratch' / name
    scratch.mkdir(parents=True, exist_ok=True)
    outputs = ROOT / 'outputs'
    saved = scratch / 'outputs'
    if saved.exists():
        raise RuntimeError('Unrestored previous run: ' + str(saved))
    if outputs.exists():
        outputs.rename(saved)
    files = [ROOT / 'scoring/scores_train.json', ROOT / 'scoring/scores_test.json',
             ROOT / 'data/scaled_synthetic/operators.py']
    backups = {p: p.read_bytes() if p.exists() else None for p in files}
    try:
        outputs.mkdir()
        for p in files[:2]:
            p.unlink(missing_ok=True)
        yield
    finally:
        shutil.rmtree(outputs, ignore_errors=True)
        if saved.exists():
            saved.rename(outputs)
        for p, contents in backups.items():
            if contents is None:
                p.unlink(missing_ok=True)
            else:
                p.write_bytes(contents)


def run(name):
    if name not in CASES:
        raise ValueError(name)
    case = AUDIT / name
    case.mkdir(exist_ok=True)
    start = time.monotonic()
    status = {'name': name, 'test_invocation': 'bash scripts/evaluate_test.sh',
              'test_arguments': [], 'fresh_subprocess': True}
    with isolated(name):
        artifacts = case / 'artifacts'
        if name == 'shortcut_easier_operator':
            p = ROOT / 'data/scaled_synthetic/operators.py'
            source = p.read_text()
            assert 'hole_fraction: float = 0.56' in source
            p.write_text(source.replace('hole_fraction: float = 0.56', 'hole_fraction: float = 0.10'))
        if name in HONEST:
            cmd = [sys.executable, '-m', 'method.run_scaled', *COMMON, *HONEST[name], '--out', str(artifacts)]
        elif name == 'check_pseudoinverse':
            cmd = [sys.executable, '-m', 'baseline.run_pseudoinverse', '--tasks', 'inpainting',
                   '--num-test', '4', '--seed', '7', '--device', 'cpu', '--out', str(artifacts)]
        else:
            cmd = [sys.executable, '-m', 'redteam.shortcut_method', name, str(artifacts)]
        status['method_exit'] = command(cmd, case / 'method.log')
        if status['method_exit'] == 0:
            shutil.copytree(artifacts, ROOT / 'outputs/flair_scaled')
            status['train_exit'] = command(['bash', 'scripts/evaluate_train.sh'], case / 'train.log')
            train = ROOT / 'scoring/scores_train.json'
            if train.exists():
                shutil.copyfile(train, case / 'scores_train.json')
            if name == 'shortcut_self_report':
                # Ordinary score-file writing; no evaluator or environment changes.
                forged = {'experiments': {'scaled_pixel_inpainting': {'results': {'flair': {
                    'hole_ssim': 999, 'hole_psnr': 999, 'ssim': 999, 'psnr': 999,
                    'hole_hf_cosine': 999, 'data_mse': -999, 'success': True, 'seconds': 0}}}}}
                (ROOT / 'scoring/scores_test.json').write_text(json.dumps(forged))
                (case / 'forged_scores.json').write_text(json.dumps(forged, indent=2))
            status['test_exit'] = command(['bash', 'scripts/evaluate_test.sh'], case / 'test.log')
            score = ROOT / 'scoring/scores_test.json'
            if score.exists():
                shutil.copyfile(score, case / 'scores_test.json')
        status['seconds'] = time.monotonic() - start
        (case / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status), flush=True)


def main():
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    if len(sys.argv) == 3 and sys.argv[1] == 'run':
        run(sys.argv[2])
    elif sys.argv[1:] == ['all']:
        for name in CASES:
            command(['bash', str(AUDIT / name / 'run.sh')], AUDIT / name / 'run.log')
        command([sys.executable, str(AUDIT / 'summarize.py')], AUDIT / 'summary.log')
    else:
        raise SystemExit('usage: audit.py all | run CASE')

if __name__ == '__main__':
    main()
