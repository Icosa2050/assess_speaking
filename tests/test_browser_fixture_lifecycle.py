from pathlib import Path
import os
import subprocess
import sys
import tempfile
import pytest
from tests.helpers.browser_fixture import owned_root


def fixture_env(root):
    guard = Path(__file__).parent / 'helpers/cloud_guard'
    return {**os.environ, 'PYTHONPATH': os.pathsep.join((str(guard), str(Path(__file__).parents[1]))),
            'PYTHON_KEYRING_BACKEND': 'scripts.journey_keyring.MemoryKeyring',
            'VOSTAVO_FIXTURE_GUARD_LOG': str(root / 'guards.jsonl'),
            'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'BROWSER': '/usr/bin/false'}


def test_cleanup_refuses_non_owned_paths_and_symlinks(tmp_path):
    for path in [tmp_path, Path('/tmp'), tmp_path / 'vostavo-default-user']:
        with pytest.raises(ValueError): owned_root(path)
    link = tmp_path / 'vostavo-default-link'; link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError): owned_root(link)
    assert tmp_path.exists()


def test_launcher_retains_guard_evidence_and_waits_for_backend_shutdown(tmp_path):
    # Python's generated suffix can contain underscores, unlike shell mktemp.
    root = Path(tempfile.mkdtemp(prefix='vostavo-default-under_score_'))
    child = tmp_path / 'backend_fixture.py'
    child.write_text("from pathlib import Path\nimport sys\nroot=Path(sys.argv[1])\n(root/'guards.jsonl').write_text('fixture evidence')\n(root/'backend_state.json').write_text('running')\n(root/'backend_state.json').unlink()\n")
    output = tmp_path / 'evidence'
    result = subprocess.run([sys.executable, 'tests/helpers/browser_fixture.py', '--root', str(root), '--evidence', str(output), '--', str(child), str(root)], env=fixture_env(root), timeout=10, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not root.exists()
    assert (output / 'guards.jsonl').read_text() == 'fixture evidence'


def test_launcher_aborts_before_backend_when_guard_is_missing(tmp_path):
    root = Path(tempfile.mkdtemp(prefix='vostavo-default-missing_guard_'))
    child = tmp_path / 'backend_fixture.py'
    marker = tmp_path / 'started'
    child.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    try:
        result = subprocess.run([sys.executable, 'tests/helpers/browser_fixture.py', '--root', str(root),
                                 '--evidence', str(tmp_path / 'evidence'), '--', str(child)],
                                env={**os.environ, 'VOSTAVO_FIXTURE_GUARD_LOG': '', 'BROWSER': ''},
                                timeout=10, capture_output=True, text=True)
        assert result.returncode != 0
        assert 'Fixture isolation is missing' in result.stderr
        assert not marker.exists()
    finally:
        root.rmdir()
