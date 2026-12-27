"""Terminal polling must tolerate a worker publishing its final job snapshot."""
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from tests.helpers import cloud_harness


def test_fixture_guard_blocks_browser_and_native_open_without_starting_os_app(tmp_path):
    guard = Path(__file__).parent / 'helpers/cloud_guard'
    log = tmp_path / 'guards.jsonl'
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(guard), str(Path(__file__).parents[1]))),
           'VOSTAVO_FIXTURE_GUARD_LOG': str(log), 'BROWSER': '/usr/bin/false'}
    code = '''import os, subprocess, webbrowser
assert webbrowser.open('https://example.invalid/fixture-check') is False
try: subprocess.Popen(['open', 'https://example.invalid/fixture-check'])
except PermissionError: pass
else: raise AssertionError('native open was not blocked')
try: os.system('open https://example.invalid/fixture-check')
except PermissionError: pass
else: raise AssertionError('shell open was not blocked')
'''
    result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum(entry.get('browser_blocked', False) for entry in entries) == 1
    assert sum(entry.get('native_open_blocked', False) for entry in entries) == 2


@pytest.mark.parametrize('partial', ['', '{"worker_pid":', None])
def test_wait_retries_incomplete_job_publication(tmp_path, monkeypatch, partial):
    app = cloud_harness.Backend.__new__(cloud_harness.Backend)
    app.root = tmp_path
    app.deadline = 1
    app.request = Mock(return_value={'status': 'completed'})
    path = tmp_path / 'app/jobs/asmt_fixture.json'
    path.parent.mkdir(parents=True)
    if partial is not None:
        path.write_text(partial)
    monkeypatch.setattr(cloud_harness.time, 'monotonic', lambda: 0)
    pause = Mock(side_effect=lambda seconds: path.write_text(json.dumps({'worker_pid': 123})))
    monkeypatch.setattr(cloud_harness.time, 'sleep', pause)
    exited = Mock(side_effect=ProcessLookupError)
    monkeypatch.setattr(cloud_harness.os, 'kill', exited)
    assert app.wait('asmt_fixture') == {'status': 'completed'}
    assert app.request.call_count == 2
    pause.assert_called_once_with(.05)
    exited.assert_called_once_with(123, 0)


def test_wait_keeps_deadline_for_permanently_damaged_job(tmp_path, monkeypatch):
    app = cloud_harness.Backend.__new__(cloud_harness.Backend)
    app.root = tmp_path
    app.deadline = 1
    app.request = Mock(return_value={'status': 'completed'})
    app.dispatches = Mock(return_value=[])
    path = tmp_path / 'app/jobs/asmt_fixture.json'
    path.parent.mkdir(parents=True)
    path.write_text('')
    monkeypatch.setattr(cloud_harness.time, 'monotonic', Mock(side_effect=[0, 2]))
    monkeypatch.setattr(cloud_harness.time, 'sleep', Mock())
    with pytest.raises(AssertionError, match='60-second fixture deadline.*JSONDecodeError'):
        app.wait('asmt_fixture')
