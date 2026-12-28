"""Verify exact file/project/parameterized-title identities and first-pass execution."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


ORIGINAL_DEFAULT_IDENTITIES_SHA256 = '6d0c3a3fa6f476417ae7f8380da7e7efd860cfc19d85114840cc3791c591a125'


def verify_default_partition(manifest=None, e2e_dir=None):
    root = Path(__file__).resolve().parents[1]
    manifest = Path(manifest) if manifest else root / 'frontend/tests/browser-identities.json'
    e2e_dir = Path(e2e_dir) if e2e_dir else root / 'frontend/tests/e2e'
    lanes = json.loads(manifest.read_text())
    core = [tuple(row) for row in lanes['default-core']]
    visual = [tuple(row) for row in lanes['default-visual']]
    if len(core) + len(visual) != 97 or len(set(core + visual)) != 97:
        raise ValueError('Default browser partition has overlap or does not contain 97 unique identities')
    baseline = json.dumps(sorted(core + visual), ensure_ascii=False, separators=(',', ':')).encode()
    if hashlib.sha256(baseline).hexdigest() != ORIGINAL_DEFAULT_IDENTITIES_SHA256:
        raise ValueError('Default browser partition differs from the original 97-identity baseline')
    assigned = {row[0] for cases in lanes.values() for row in cases if row[0].startswith('e2e/')}
    discovered = {f'e2e/{path.name}' for path in e2e_dir.glob('*.spec.ts')}
    if assigned != discovered:
        raise ValueError(f'Unassigned or stale e2e spec files: {sorted(discovered - assigned)} / {sorted(assigned - discovered)}')
    print(f'Default browser partition: {len(core)} core + {len(visual)} visual = 97 exact identities')


def cases(report):
    root = Path(report['config']['rootDir'])
    category = root.name
    def walk(suites, parents=()):
        for suite in suites:
            title = suite.get('title', '')
            next_parents = parents if title.endswith('.spec.ts') else parents + ((title,) if title else ())
            for spec in suite.get('specs', []):
                source = Path(spec['file'])
                file = source.relative_to(root).as_posix() if source.is_absolute() else source.as_posix()
                for test in spec['tests']:
                    identity = (f'{category}/{file}', test.get('projectName', ''), *next_parents, spec['title'])
                    yield identity, test
            yield from walk(suite.get('suites', []), next_parents)
    return list(walk(report.get('suites', [])))


def verify(lane, path, manifest=None):
    manifest = manifest or Path(__file__).resolve().parents[1] / 'frontend/tests/browser-identities.json'
    expected = {tuple(item) for item in json.loads(Path(manifest).read_text())[lane]}
    report = json.loads(Path(path).read_text())
    rows = cases(report)
    counts = Counter(identity for identity, _ in rows)
    failures = []
    if report.get('errors'):
        failures.append('suite errors')
    if set(counts) != expected:
        failures.append(f'missing/unexpected identities: {sorted(expected - set(counts))} / {sorted(set(counts) - expected)}')
    for identity, test in rows:
        results = test.get('results', [])
        if counts[identity] != 1 or test.get('expectedStatus') != 'passed' or test.get('status') != 'expected' or len(results) != 1 or results[0].get('status') != 'passed' or results[0].get('retry', 0) != 0:
            failures.append(f'not executed once and passed: {identity}')
    if not expected or failures:
        raise ValueError('Browser execution gate failed: ' + '; '.join(failures))
    print(f'{lane}: {len(expected)} mandatory identities executed once and passed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--check-default-partition']:
        verify_default_partition()
    else:
        verify(sys.argv[1], sys.argv[2])
