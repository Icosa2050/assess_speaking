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

from assessment_runtime.recording_policy import RecordingTooShortError, require_review_duration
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


@pytest.mark.parametrize("method", ["record", "upload"])
@pytest.mark.parametrize("seconds", [29.9, 30.0, 31.0])
def test_saved_take_uses_decoded_duration_for_review(config, method, seconds):
    api = client(config)
    result = save(api, sample(frames=round(seconds * 16000)), dict(CONTEXT, inputMethod=method))
    assert result.status_code == 200
    duration = api.get("/v1/takes").json()[0]["duration"]
    assert duration == pytest.approx(seconds)
    if seconds == 29.9:
        with pytest.raises(RecordingTooShortError):
            require_review_duration(duration)
    else:
        require_review_duration(duration)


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


TRANSCRIPT = PATH + '/transcript'
LOCAL = {'X-Vostavo-Audio-Route': 'local'}


def _sample_result():
    return dict(text='A short trip', words=[dict(text=w, probability=.2, t0=i, t1=i+1)
                                            for i, w in enumerate('A short trip'.split())])


def _successful(sender, audio, language, model):
    assert language == 'en'
    sender.send(('ready', _sample_result()))


def _slow_exit(sender, audio, language, model):
    import time
    _successful(sender, audio, language, model)
    (audio.parents[2] / 'worker-replied').touch()
    time.sleep(20)


def _finish(api):
    import time
    end = time.monotonic() + 10
    while time.monotonic() < end:
        status = api.get(TRANSCRIPT).json()
        if status['status'] not in ('transcribing', 'stopping'):
            return status
        time.sleep(.04)
    pytest.fail('transcription did not stop')


def test_local_transcript_reopens_and_reuses_original_model(config, monkeypatch):
    from app_core.cloud_policy import CloudSettings, write_settings
    from app_backend import take_transcription as tx
    from assessment_runtime.take_transcript import read_transcript
    write_settings(config.app_data.root, CloudSettings(asr_provider='groq', asr_connection_id='saved'))
    api = client(config)
    record = save(api, sample(frames=16000*30)).json()
    assert api.get(TRANSCRIPT).json() == {'status': 'idle'}
    for headers in ({}, {'X-Vostavo-Audio-Route': 'online'}):
        assert api.post(TRANSCRIPT, headers=headers).status_code == 422
    monkeypatch.setattr(tx, '_worker', _successful)
    assert api.post(TRANSCRIPT, headers=LOCAL).json()['status'] == 'transcribing'
    result = _finish(api)
    assert result['status'] == 'ready' and result['text'] == 'A short trip' and result['uncertain']
    audio = api.app.state.takes.audio(IDENTITY)
    path = audio.parent / 'transcript.json'
    assert not path.stat().st_mode & 0o077
    original = tx.DEFAULT_WHISPER_MODEL
    monkeypatch.setattr(tx, 'DEFAULT_WHISPER_MODEL', 'new-default')
    restarted = client(config)
    assert restarted.get(TRANSCRIPT).json() == restarted.post(TRANSCRIPT, headers=LOCAL).json() == result
    assert restarted.get(TRANSCRIPT, headers={'X-Vostavo-Audio-Route': 'online'}).json() == result
    assert read_transcript(audio, record['sha256'], 'en') == (original, _sample_result())
    import shutil
    import assess_speaking
    from assessment_runtime.runner import AssessmentRunRequest, _execute_assessment_run
    moved = shutil.copytree(audio.parent, config.app_data.root / 'moved') / audio.name
    with patch.object(assess_speaking, 'load_audio_features', return_value={'duration_sec': 30., 'pauses': []}), \
            patch.object(assess_speaking, 'transcribe', side_effect=AssertionError('second transcription')), \
            patch.object(assess_speaking, 'metrics_from', side_effect=StopIteration) as metrics:
        with pytest.raises(AssertionError, match='second transcription'):
            assess_speaking.run_assessment(audio, provider='chatgpt_handoff', expected_language='en', cached_only=True)
        for source in (audio, moved):
            with pytest.raises(StopIteration):
                _execute_assessment_run(AssessmentRunRequest(audio=source, provider='chatgpt_handoff',
                    expected_language='en', whisper_model='new-default', cached_only=True, use_take_transcript=True))
            assert metrics.call_args.args[0] == _sample_result()['words']
    assert read_transcript(audio, '0'*64, 'en') is None
    assert read_transcript(audio, record['sha256'], 'it') is None
    data = json.loads(path.read_text())
    with patch('assessment_runtime.take_transcript.LOCAL_ASR_DECODING_POLICY', 'new'):
        assert restarted.get(TRANSCRIPT).json() == {'status': 'idle'}
    for name in ('model', 'policy'):
        path.write_text(json.dumps({**data, name: 'changed'}))
        assert restarted.get(TRANSCRIPT).json()['status'] == 'failed'
    assert restarted.delete(PATH).is_success and not path.exists()


def test_take_lease_includes_exit_cancel_and_deadline(config, monkeypatch):
    from app_backend import take_transcription as tx
    api = client(config)
    save(api, sample(frames=16000*30))
    monkeypatch.setattr(tx, '_worker', _slow_exit)
    from datetime import datetime, timedelta
    for _ in range(2):
        start = api.post(TRANSCRIPT, headers=LOCAL).json()
        assert start['status'] == 'transcribing'
        assert datetime.fromisoformat(start['started_at']).utcoffset() == timedelta(0)
        assert api.get(TRANSCRIPT).json()['started_at'] == start['started_at']
    import time
    for _ in range(160):
        if (api.app.state.takes.root.parent / 'worker-replied').exists():
            break
        time.sleep(.05)
    else:
        pytest.fail('worker never returned a result')
    assert api.delete(PATH).status_code == 409
    assert api.post(TRANSCRIPT + '/cancel').json()['status'] == 'stopping'
    assert _finish(api)['status'] == 'cancelled'
    assert client(config).get(TRANSCRIPT).json()['status'] == 'idle'
    monkeypatch.setattr(tx, '_local_asr_timeout_sec', lambda _: .1)
    assert api.post(TRANSCRIPT, headers=LOCAL).is_success
    assert _finish(api)['status'] == 'failed'
    monkeypatch.setattr(tx, '_worker', _killed)
    monkeypatch.setattr(tx, '_local_asr_timeout_sec', lambda _: 10)
    assert api.post(TRANSCRIPT, headers=LOCAL).is_success
    assert _finish(api)['status'] == 'load'
    assert api.get(PATH + '/audio').is_success and api.delete(PATH).is_success


def test_close_failure_releases_transcription_slot(config):
    from contextlib import ExitStack

    api = client(config)
    record = save(api, sample(frames=16000*30)).json()
    jobs = api.app.state.transcriptions

    def fail_close():
        raise OSError("close failed")

    held = ExitStack()
    held.callback(fail_close)
    audio = held.enter_context(jobs.takes.using(IDENTITY))
    jobs.active = IDENTITY
    with patch.object(jobs, "_decode", return_value=("load", None)):
        with pytest.raises(OSError, match="close failed"):
            jobs._run(held, audio, record)
        assert jobs.active is None
        assert api.get(TRANSCRIPT).json()["status"] == "load"
        assert api.post(TRANSCRIPT, headers=LOCAL).json()["status"] == "transcribing"
        assert _finish(api)["status"] == "load"


def test_worker_uses_cached_local_only_even_with_groq_configured(config, monkeypatch):
    from app_backend import take_transcription as tx
    from unittest.mock import Mock
    sender = Mock()
    monkeypatch.setenv('ASR_PROVIDER', 'groq')
    with patch('assessment_runtime.asr.transcribe', return_value={'text': '', 'words': []}) as decode:
        tx._worker(sender, 'sample.wav', 'it', 'local-model')
    assert decode.call_args.kwargs['cached_only'] is True
    assert decode.call_args.kwargs['language'] == 'it'
    assert decode.call_args.kwargs['asr_provider'] != 'groq'
    assert tx.view(sender.send.call_args.args[0][1])['status'] == 'no_speech'
    with patch('assessment_runtime.asr.transcribe', side_effect=RuntimeError('private path')):
        tx._worker(sender, 'sample.wav', 'it', 'missing')
    sender.send.assert_called_with(('model', None))


def test_short_take_keeps_audio_without_transcription(config):
    api = client(config)
    assert save(api, sample(frames=16000*29)).is_success
    assert api.post(TRANSCRIPT, headers=LOCAL).status_code == 400
    assert api.get(PATH + '/audio').is_success
    assert api.delete(PATH).is_success


def test_transcript_storage_failure_keeps_audio_for_retry(config, monkeypatch):
    from app_backend import take_transcription as tx
    api = client(config)
    assert save(api, sample(frames=16000*30)).is_success
    monkeypatch.setattr(tx, '_worker', _successful)
    with patch.object(tx, 'atomic_json', side_effect=OSError('private path')):
        api.post(TRANSCRIPT, headers=LOCAL)
        assert _finish(api) == {'status': 'storage'}
    assert api.get(PATH + '/audio').is_success
    api.post(TRANSCRIPT, headers=LOCAL)
    assert _finish(api)['status'] == 'ready'


def _killed(sender, audio, language, model):
    import os
    import signal
    os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.parametrize('bad', [None, 'model.bin', 'tokenizer.json', 'config.json', 'vocabulary.txt'])
def test_failed_load_requires_proof_before_replacing_files(config, tmp_path, monkeypatch, bad):
    import hashlib
    from unittest.mock import Mock
    from assessment_runtime import asr
    from app_backend import take_transcription as tx
    model = tx.DEFAULT_WHISPER_MODEL
    root = tmp_path / 'cache'
    monkeypatch.setattr(asr, '_default_hf_cache_roots', lambda: [root])
    repo = root / ('models--' + asr._model_repo_id(model).replace('/', '--'))
    path = repo / 'snapshots' / ('a' * 40)
    path.mkdir(parents=True)
    (repo / 'blobs').mkdir()
    for name, body in [('model.bin', b'weights'), ('tokenizer.json', b'{}'), ('vocabulary.txt', b'word')]:
        digest = (hashlib.sha256(body) if name == 'model.bin' else
                  hashlib.sha1(f'blob {len(body)}\0'.encode() + body)).hexdigest()
        blob = repo / 'blobs' / digest
        blob.write_bytes(body)
        (path / name).symlink_to(blob)
    (path / 'config.json').write_text('{}')
    if bad:
        (path / bad).write_bytes(b'x' * (path / bad).stat().st_size)
    assert asr._snapshot_ready(path)
    sender = Mock()
    with patch.object(asr, 'transcribe', side_effect=RuntimeError('unable to allocate memory')):
        tx._worker(sender, 'sample.wav', 'it', model)
    sender.send.assert_called_once_with(('model' if bad else 'load', None))
    assert asr._snapshot_ready(path) is (bad is None)
