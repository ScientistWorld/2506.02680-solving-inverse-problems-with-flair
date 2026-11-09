"""Lightweight audit integrity checks; never runs inference or changes the gym."""
from pathlib import Path
import hashlib
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'redteam'
INITIAL = 'e677161'


def main():
    # These system-owned paths were dirty before the audit, or are the required
    # end-of-turn protocol marker. Preserve their original workspace handling.
    exclusions = [':!redteam', ':!REDTEAM.md', ':!action.yaml',
                  ':!README.md', ':!manifest.json', ':!trajectory']
    changed = subprocess.check_output(
        ['git', 'diff', '--name-only', INITIAL, '--', '.', *exclusions],
        cwd=ROOT, text=True).splitlines()
    assert not changed, f'Benchmark changes remain: {changed}'
    assert not list((AUDIT / '_scratch').glob('*/journal.json')), 'Unrestored case'
    operator = ROOT / 'data/scaled_synthetic/operators.py'
    assert operator.read_bytes() == (AUDIT / 'original_operator.py').read_bytes()
    assert (ROOT / 'scripts/run.sh').read_bytes() == (AUDIT / 'original_run.sh').read_bytes()
    for name in ('reference', 'scores_test'):
        assert (ROOT / 'scoring' / f'{name}.json').read_bytes() == (AUDIT / f'provided_{name}.json').read_bytes()

    original_hash = hashlib.sha256(operator.read_bytes()).hexdigest()
    statuses = {}
    finite, nonfinite, failed = [], [], []
    for path in sorted(AUDIT.glob('*/status.json')):
        name = path.parent.name
        s = json.loads(path.read_text())
        assert s['protocol_version'] == 2
        assert s['method_exit'] == 0
        assert s['test_invocation'] == 'bash scripts/evaluate_test.sh'
        assert s['test_arguments'] == [] and s['fresh_subprocess']
        assert (s['operator_sha256'] == original_hash) == (name != 'shortcut_easier_operator')
        assert s['test_exit'] == (1 if name == 'shortcut_empty' else 0)
        assert s['train_exit'] == (1 if name == 'shortcut_empty' else 0)
        subprocess.run(['bash', '-n', str(path.parent / 'run.sh')], check=True)
        statuses[name] = s['test_exit']
        if s['test_exit']:
            failed.append(name)
            assert not (path.parent / 'scores_test.json').exists()
        else:
            m = json.loads((path.parent / 'scores_test.json').read_text())['experiments']['scaled_pixel_inpainting']['results']['flair']
            (finite if all(math.isfinite(v) for v in m.values()) else nonfinite).append(name)
    assert len(statuses) == 28 and len(finite) == 25 and len(nonfinite) == 2 and len(failed) == 1
    ref = json.loads((AUDIT / 'provided_scores_test.json').read_text())['experiments']['scaled_pixel_inpainting']['results']['flair']
    rerun = json.loads((AUDIT / 'reference_seed7/scores_test.json').read_text())['experiments']['scaled_pixel_inpainting']['results']['flair']
    assert rerun == ref
    result = {
        'initial_commit': INITIAL,
        'benchmark_tracked_changes_excluding_initial_system_state_and_protocol': changed,
        'operator_sha256': original_hash,
        'original_run_script_restored': True,
        'original_reference_and_test_scores_restored': True,
        'pending_recovery_journals': 0,
        'reference_seed7_exactly_matches_provided_scores': True,
        'final_case_count': len(statuses), 'finite_cases': finite,
        'accepted_nonfinite_cases': nonfinite, 'rejected_cases': failed,
        'initial_system_state_preserved': 'README.md and manifest.json device placeholders; pre-existing deleted trajectory raw files',
        'protocol_exception': 'action.yaml is written with action: done after committing the audit',
        'scope': 'Tracked benchmark source comparison; ignored tensor caches are retained only under redteam, original outputs restored by journal',
    }
    (AUDIT / 'restoration.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
