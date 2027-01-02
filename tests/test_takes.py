"""Synthetic local recordings only. No account, microphone or network."""
import io
import json
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app_backend.app import create_app
from app_backend.config import build_backend_runtime_config
from app_backend.contracts import SupportBundleCreateRequest
from app_backend.support_bundle import create_support_bundle, support_bundle_path
from app_backend.takes import parse_upload

IDENTITY = 'a' * 32
PATH = '/v1/takes/' + IDENTITY
CONTEXT = dict(recordedAt='2027-01-01T00:15:00+01:00', timeZone='Europe/Berlin',
               inputMethod='record', stopReason='manual', uiLocale='it', number=1,
               setup=dict(sessionId='exercise', speakerId='Test learner', learningLanguage='en',
                          learningLanguageLabel='English', cefrLevel='B2', themeId='trip', themeLabel='Trip',
                          taskFamily='travel_narrative', durationSec=90, promptId='trip1', promptText='A short trip'))


def sample(value=127, frames=8000):
    data = io.BytesIO()
    with wave.open(data, 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', ''))
        audio.writeframes(bytes([value, 12]) * frames)
    return data.getvalue()


@pytest.fixture
def config(tmp_path):
    return build_backend_runtime_config(app_data_dir=tmp_path, port=8870)


def client(config):
    return TestClient(create_app(config), base_url='http://127.0.0.1:8870', headers={'X-Vostavo-Client': 'desktop'})


def save(api, audio=sample(), context=CONTEXT):
    return api.put(PATH, files={'file': ('private-name.wav', audio, 'audio/wav')},
                   data={'context': json.dumps(context)})


def test_discard_while_upload_is_parsing_prevents_late_publication(config):
    api = client(config)
    parsing, resume = Event(), Event()

    async def delayed_upload(*args, **kwargs):
        parsing.set()
        assert resume.wait(5)
        return await parse_upload(*args, **kwargs)

    with patch('app_backend.takes.parse_upload', delayed_upload), ThreadPoolExecutor(1) as pool:
        upload = pool.submit(save, api)
        try:
            assert parsing.wait(5)
            assert api.delete(PATH).is_success
        finally:
            resume.set()
        assert upload.result().status_code == 409
    assert api.get('/v1/takes').json() == []
    assert not list(api.app.state.takes.root.glob('.writing-*'))


def test_same_take_two_windows_restart_and_delete(config):
    api = client(config)
    assert api.get('/v1/takes').json() == []
    assert not api.app.state.takes.root.exists()
    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(save, [api, api]))
    assert a.status_code == b.status_code == 200 and a.json() == b.json()
    record = a.json()
    assert record['id'] == IDENTITY and record['duration'] == .5
    assert record['localDate'] == '2027-01-01' and record['utc'].startswith('2026-12-31T23:15')
    assert record['context']['setup']['speakerId'] == 'Test learner'
    assert 'private-name' not in a.text and str(config.app_data.root) not in a.text
    restarted = client(config)
    assert restarted.get('/v1/takes').json() == [record]
    assert restarted.get(PATH + '/audio').content == sample()
    assert save(api, sample(3)).status_code == 409
    assert save(api, context={**CONTEXT, 'number': 2}).status_code == 409
    store = api.app.state.takes
    assert len(list(store.root.rglob('*.wav'))) == 1
    with store.using(IDENTITY) as path:
        assert path.read_bytes() == sample()
        assert not path.stat().st_mode & 0o077
        assert 'analysis' in api.delete(PATH).text
    assert api.delete(PATH).status_code == 200
    assert not list(store.root.rglob('audio.*')) and not list(store.root.rglob('take.json'))
    assert restarted.get(PATH + '/audio').status_code == 404


def test_listing_never_reads_audio_and_recovery_verifies_only_one_take(config):
    api = client(config)
    record = save(api).json()
    other = "b" * 32
    assert api.put("/v1/takes/" + other, files={"file": ("sample.wav", sample(), "audio/wav")},
                   data={"context": json.dumps(CONTEXT)}).status_code == 200
    with patch("app_backend.takes.digest", return_value=record["sha256"]) as hashed:
        assert len(api.get("/v1/takes").json()) == 2
        hashed.assert_not_called()
        assert api.get(PATH).json() == record
        hashed.assert_called_once_with(api.app.state.takes.root / IDENTITY / "audio.wav")


@pytest.mark.parametrize("damage", ["missing", "corrupt", "manifest"])
def test_short_playable_take_and_damaged_entry_stays_deletable(config, damage):
    api = client(config)
    audio = sample(frames=800)
    assert save(api, audio).json()['duration'] == .05
    assert api.get(PATH + '/audio').content == audio
    path = api.app.state.takes.root / IDENTITY
    if damage == 'manifest':
        (path / 'take.json').write_bytes(b'{')
    elif damage == 'missing':
        (path / 'audio.wav').unlink()
    else:
        (path / 'audio.wav').write_bytes(sample(8, frames=800))
    entry, = client(config).get('/v1/takes').json()
    assert entry['id'] == IDENTITY
    assert bool(entry.get('unavailable')) == (damage != 'corrupt')
    assert api.get(PATH).status_code == 404
    assert api.get(PATH + '/audio').status_code == 404
    with pytest.raises(HTTPException) as unavailable, api.app.state.takes.using(IDENTITY):
        pytest.fail('A damaged recording must not be analysed.')
    assert unavailable.value.status_code == 404
    if damage != 'manifest':
        assert entry['localDate'] == '2027-01-01'
    assert api.delete(PATH).status_code == 200 and not path.exists()


def test_private_local_only_and_invalid_inputs(config, monkeypatch):
    monkeypatch.setenv('VOSTAVO_SESSION_TOKEN', 'test-session')
    api = client(config)
    assert save(api).status_code == 401
    assert api.get(PATH).status_code == 401
    api.headers['X-Vostavo-Session'] = 'test-session'
    assert api.get(PATH + '/audio', headers={'Origin': 'https://other.invalid'}).status_code == 403
    assert api.get(PATH, headers={'Origin': 'https://other.invalid'}).status_code == 403
    assert api.get(PATH, headers={'X-Vostavo-Client': ''}).status_code == 403
    assert api.get('/v1/takes', headers={'X-Vostavo-Client': ''}).status_code == 403
    assert save(api, b'not playable').status_code == 400
    assert not api.app.state.takes.listing()
    assert save(api, context={**CONTEXT, 'secret': 'private'}).status_code == 400
    assert api.get('/v1/takes').json() == []


def test_storage_failure_and_interrupted_publication(config):
    api = client(config)
    root = api.app.state.takes.root
    with patch('app_backend.takes.os.fsync', side_effect=OSError('private-name')):
        failed = save(api)
        assert failed.status_code == 507 and 'private-name' not in failed.text
    assert api.get('/v1/takes').json() == []
    partial = root / ('.writing-' + IDENTITY)
    partial.mkdir()
    (partial / 'audio.wav').write_bytes(sample())
    other = root / '.writing-unrelated'
    other.mkdir()
    assert client(config).get('/v1/takes').json() == []
    assert not partial.exists() and other.exists()
    # Crash just after publication but before the directory sync: the retry reuses it.
    with patch('app_backend.takes.sync', side_effect=[None, OSError()]):
        assert save(api).status_code == 507
    assert len(client(config).get('/v1/takes').json()) == 1
    assert save(client(config)).status_code == 200
    (root / IDENTITY / 'audio.wav').unlink()
    assert api.get(PATH + '/audio').status_code == 404
    assert api.delete(PATH).status_code == 200


@pytest.mark.parametrize("extra", ["finder", "symlink", "directory", "other"])
def test_delete_allows_only_regular_finder_metadata(config, tmp_path, extra):
    api = client(config)
    assert save(api).is_success
    folder = api.app.state.takes.path(IDENTITY)
    metadata = folder / (".DS_Store.bak" if extra == "other" else ".DS_Store")
    target = tmp_path / "outside"
    target.write_bytes(b"keep")
    if extra == "symlink":
        metadata.symlink_to(target)
    elif extra == "directory":
        metadata.mkdir()
    else:
        metadata.write_bytes(b"finder")
    response = api.delete(PATH)
    if extra == "finder":
        assert response.is_success and not folder.exists()
    else:
        assert response.status_code == 409 and metadata.exists()
        assert (folder / "audio.wav").read_bytes() == sample()
    assert target.read_bytes() == b"keep"


def test_unreported_take_excluded_from_backup_cleanup_and_reports(config):
    api = client(config)
    assert save(api).status_code == 200
    journal = api.app.state.journal
    transaction = journal.begin()['id']
    assert api.delete(PATH).status_code == 409
    result = journal.export(transaction, {'sessions': [], 'recordings': []})
    backup = journal.directory / f"backup_{result['id']}.zip"
    with zipfile.ZipFile(backup) as archive:
        assert not any(name.endswith('.wav') for name in archive.namelist())
    journal.abort(transaction)
    restore = journal.begin()['id']
    journal.stage(restore, backup)
    journal.commit(restore)
    journal.complete(restore)
    assert api.get(PATH + '/audio').content == sample()
    journal.recovery_error = 'damaged'
    journal.start_fresh(True)
    assert api.get(PATH + '/audio').content == sample()
    assert api.post('/v1/maintenance/cleanup', json={'target': 'all_safe', 'dry_run': False}).status_code == 200
    assert api.get(PATH + '/audio').content == sample()
    for include in (False, True):
        bundle = create_support_bundle(config, SupportBundleCreateRequest(include_reports=True, include_recordings=include))
        with zipfile.ZipFile(support_bundle_path(config, bundle.bundle_id)) as archive:
            items = [archive.read(name) for name in archive.namelist()]
            assert items.count(sample()) == int(include)
            assert all(b'Test learner' not in item for item in items)
