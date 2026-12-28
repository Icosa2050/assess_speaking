import json
from pathlib import Path
import pytest
from scripts.check_browser_results import verify, verify_default_partition


def test_default_browser_partition_preserves_all_original_identities(tmp_path):
    manifest = Path(__file__).resolve().parents[1] / 'frontend/tests/browser-identities.json'
    lanes = json.loads(manifest.read_text())
    e2e_dir = tmp_path / 'e2e'
    e2e_dir.mkdir()
    for file in {row[0].removeprefix('e2e/') for cases in lanes.values()
                 for row in cases if row[0].startswith('e2e/')}:
        (e2e_dir / file).touch()
    verify_default_partition(manifest, e2e_dir)

    (e2e_dir / 'new-unassigned.spec.ts').touch()
    with pytest.raises(ValueError, match='Unassigned'):
        verify_default_partition(manifest, e2e_dir)
    (e2e_dir / 'new-unassigned.spec.ts').unlink()

    lanes['default-visual'].append(lanes['default-core'][0])
    changed = tmp_path / 'changed.json'
    changed.write_text(json.dumps(lanes))
    with pytest.raises(ValueError, match='overlap'):
        verify_default_partition(changed, e2e_dir)

    lanes['default-visual'].pop()
    lanes['default-core'][0][-1] += ' changed'
    changed.write_text(json.dumps(lanes))
    with pytest.raises(ValueError, match='baseline'):
        verify_default_partition(changed, e2e_dir)

@pytest.mark.parametrize('outcome', ['pass', 'missing', 'skip', 'fail', 'flaky', 'retry', 'duplicate', 'collection', 'unexpected', 'wrong-project', 'wrong-file', 'suite-error'])
def test_exact_browser_execution(tmp_path, outcome):
    identity = ['e2e/practice.spec.ts', 'chromium', 'en', 'practice B1']
    manifest = tmp_path / 'expected.json'; manifest.write_text(json.dumps({'default': [identity]}))
    test = {'projectName': 'chromium', 'expectedStatus': 'passed', 'status': 'expected', 'results': [{'status': 'passed', 'retry': 0}]}
    spec = {'file': 'practice.spec.ts', 'title': 'practice B1', 'tests': [test]}
    report = {'config': {'rootDir': '/repo/frontend/tests/e2e'}, 'suites': [{'title': 'practice.spec.ts', 'suites': [{'title': 'en', 'specs': [spec]}]}]}
    if outcome == 'missing': report['suites'] = []
    if outcome == 'skip': test.update(status='skipped', results=[{'status': 'skipped'}])
    if outcome == 'fail': test['results'][0]['status'] = 'failed'
    if outcome == 'flaky': test.update(status='flaky', results=[{'status': 'failed'}, {'status': 'passed', 'retry': 1}])
    if outcome == 'retry': test['results'][0]['retry'] = 1
    if outcome == 'duplicate': spec['tests'].append(dict(test))
    if outcome == 'collection': test.update(status='skipped', results=[])
    if outcome == 'unexpected': spec['title'] = 'other'
    if outcome == 'wrong-project': test['projectName'] = 'webkit'
    if outcome == 'wrong-file': spec['file'] = 'other.spec.ts'
    if outcome == 'suite-error': report['errors'] = [{'message': 'teardown failed'}]
    result = tmp_path / 'results.json'; result.write_text(json.dumps(report))
    if outcome == 'pass': verify('default', result, manifest)
    else:
        with pytest.raises(ValueError, match='Browser execution'): verify('default', result, manifest)
