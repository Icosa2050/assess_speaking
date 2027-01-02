"""Saved text only, synthetic audio and a loopback fixture. No live Tutor."""
import json
from multiprocessing import Pipe
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from app_core.cloud_policy import CloudSettings, write_settings
from app_core.runtime_connections import serialize_connections
from assessment_runtime.take_transcript import transcript_record
from assessment_runtime.theme_library import load_workspace_prefs, save_workspace_prefs
from test_assessment_sharing import connection
from test_takes import CONTEXT, IDENTITY, LOCAL, PATH, client, config, sample, save

FEEDBACK = PATH + '/feedback'
WORDS = 'I travelled to a new country with my friends and had a wonderful time. ' * 10


def configure(api, **changes):
    settings = api.app.state.runtime_config
    conn = connection(**changes)
    save_workspace_prefs(settings.app_data.reports_dir, dict(provider=conn.provider_kind,
        active_connection_id='primary', connections=serialize_connections([conn])))


def set_text(api, text=WORDS):
    store = api.app.state.takes
    record = store.read(IDENTITY)
    body = dict(detected_language='en', language_probability=.99, text=text.strip(),
                words=[dict(text=w, t0=i*.6, t1=i*.6+.5) for i, w in enumerate(text.split())])
    data = transcript_record(record['sha256'], 'en', 'original-model', body)
    path = store.path(IDENTITY) / 'transcript.json'
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def api(config, monkeypatch):
    monkeypatch.setenv('VOSTAVO_DEV_LOCAL_TUTOR', '1')
    write_settings(config.app_data.root, CloudSettings(asr_provider='groq', asr_connection_id='old'))
    api = client(config)
    api.headers.update(LOCAL)
    configure(api)
    assert save(api, sample(frames=16000*90)).is_success
    set_text(api)
    return api


def request(api):
    preview = api.get(FEEDBACK)
    assert preview.is_success, preview.text
    data = preview.json()
    assert data['status'] == 'ready' and data['route']['audio']['provider'] == 'local'
    return dict(request_id='once', fingerprint=data['fingerprint'])


@pytest.mark.parametrize('damage', ['missing', 'invalid', 'obsolete', 'empty', 'short'])
def test_transcribe_first(api, damage, monkeypatch):
    body = request(api)
    path = set_text(api)
    if damage == 'missing':
        path.unlink()
    elif damage == 'invalid':
        path.write_text(path.read_text().replace('friends', 'parents'))
    elif damage == 'obsolete':
        monkeypatch.setattr('assessment_runtime.take_transcript.LOCAL_ASR_DECODING_POLICY', 'new')
    elif damage == 'empty':
        set_text(api, ' ')
    else:
        path = path.with_name('take.json')
        path.write_text(json.dumps({**json.loads(path.read_text()), 'duration': 29.9}))
    reason = {'short': 'too_short', 'empty': 'no_speech'}.get(damage, 'transcribe_first')
    assert api.get(FEEDBACK).json()['status'] == reason
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        result = api.post(FEEDBACK, json=body)
        assert result.status_code == 409 and reason in result.text
        submit.assert_not_called()


@pytest.mark.parametrize('field', ['transcript', 'promptText', 'cefrLevel', 'learningLanguage', 'route', 'mode'])
def test_changed_snapshot(api, field):
    body = request(api)
    if field == 'transcript':
        set_text(api, WORDS + ' different')
    elif field == 'route':
        configure(api, default_model='different')
    elif field == 'mode':
        write_settings(api.app.state.runtime_config.app_data.root, CloudSettings(openrouter_modes={'primary': 'paid'}))
    else:
        path = api.app.state.takes.path(IDENTITY) / 'take.json'
        data = json.loads(path.read_text())
        data['context']['setup'][field] = {'learningLanguage': 'it', 'cefrLevel': 'C1'}.get(field, 'new')
        path.write_text(json.dumps(data))
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        assert api.post(FEEDBACK, json=body).status_code == 409
        submit.assert_not_called()


def test_no_cloud_or_untrusted_worker_fields(api):
    body = request(api)
    assert api.post(FEEDBACK, json=dict(body, use_take_transcript=False)).status_code == 422
    for route in ['online', 'defer', '']:
        assert api.post(FEEDBACK, json=body, headers={'X-Vostavo-Audio-Route': route}).status_code == 422
    configure(api, provider='openai_compatible', base_url='https://cloud.example.test/v1')
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        data = api.get(FEEDBACK).json()
        assert data['status'] == 'approval_required'
        assert data['route']['audio']['provider'] == 'local'
        assert api.post(FEEDBACK, json=dict(body, fingerprint=data['fingerprint'])).status_code == 409
        submit.assert_not_called()


@pytest.fixture
def ctx(api, monkeypatch):
    manager = api.app.state.job_manager
    ctx = Mock()
    ctx.Pipe.return_value = (Mock(), Mock())
    monkeypatch.setattr(manager, '_ctx', ctx)
    monkeypatch.setattr(manager, '_serve_credentials', Mock())
    reader, writer = Pipe(duplex=False)
    with reader, writer:
        ctx.Process.return_value.sentinel = reader.fileno()
        ctx.finish = writer.close
        yield ctx


def test_worker_lease_replay_and_dispatch_recheck(api, ctx):
    from time import monotonic, sleep
    from app_core.cloud_policy import CloudPolicyError
    manager = api.app.state.job_manager
    body = request(api)
    with patch.object(manager, 'submit', wraps=manager.submit) as submit:
        job = api.post(FEEDBACK, json=body)
        assert job.is_success, job.text
        check = submit.call_args.kwargs['direct_key_reader']
        check()
        assert api.post(FEEDBACK, json=body).json() == job.json()
        assert api.post(FEEDBACK, json=dict(body, request_id='second')).status_code == 409
        assert api.delete(PATH).status_code == 409
        _, worker, audio, _ = ctx.Process.call_args.kwargs['args']
        assert Path(audio) == api.app.state.takes.audio(IDENTITY)
        assert worker['cached_only'] and worker['use_take_transcript']
        assert worker['whisper'] == 'original-model' and worker['expected_language'] == 'en'
        assert worker['feedback_language'] == 'it' and worker['target_cefr'] == 'B2'
        from assessment_runtime.take_transcript import OutdatedTranscript
        set_text(api).unlink()
        with pytest.raises(OutdatedTranscript):
            check()
        set_text(api, WORDS + ' different')
        with pytest.raises(CloudPolicyError):
            check()
        assert api.get(FEEDBACK).json()['status'] == 'running'
        assert api.post(FEEDBACK, json=body).status_code == 409
        ctx.Process.return_value.start.assert_called_once()
    ctx.finish()
    until = monotonic() + 2
    while api.delete(PATH).status_code == 409:
        assert monotonic() < until
        sleep(.01)


@pytest.mark.parametrize('text,language,probability,status', [
    ('one word', 'en', .99, 'too_few_words'), (WORDS, 'it', .99, 'wrong_language'),
    (WORDS, 'it', .1, 'ready')])
def test_shared_preflight(api, text, language, probability, status):
    path = set_text(api, text)
    data = json.loads(path.read_text())
    data['result'].update(detected_language=language, language_probability=probability)
    path.write_text(json.dumps(transcript_record(data['audio_sha256'], 'en', data['model'], data['result'])))
    assert api.get(FEEDBACK).json()['status'] == status


def test_history_and_choice_must_still_match(api):
    body = request(api)
    with patch('assess_speaking.recent_recurring_errors', return_value=['new correction']):
        assert api.post(FEEDBACK, json=body).status_code == 409
    save_workspace_prefs(api.app.state.runtime_config.app_data.reports_dir, {'tutor_intent': 'local'})
    assert api.post(FEEDBACK, json=body).status_code == 409


@pytest.mark.parametrize('damage,code', [('changed', 'sharing_changed'), ('missing', 'transcribe_first'),
                                         ('history', 'sharing_changed'), ('disk', 'storage_error')])
def test_worker_rechecks_before_generation(api, monkeypatch, ctx, damage, code):
    from app_backend.jobs import _job_worker, _read_json
    with patch('assess_speaking.load_audio_features', return_value={'duration_sec': 90., 'pauses': []}), \
            patch('assess_speaking.transcribe') as transcribe, patch('assess_speaking.generate_tutor') as tutor:
        body = request(api)
        assert api.post(FEEDBACK, json=body).is_success
        job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
        if damage == 'history':
            monkeypatch.setattr('assess_speaking.recent_recurring_errors', lambda *a, **k: ['new'])
        elif damage == 'changed':
            set_text(api, 'A change to the expected words')
        elif damage == 'missing':
            set_text(api).unlink()
        else:
            monkeypatch.setattr('app_backend.jobs.execute_assessment_run', Mock(side_effect=OSError(28, 'full')))
        _job_worker(job, worker, audio)
        result = _read_json(Path(job))
        assert result['status'] == 'failed' and result['error']['code'] == code
        transcribe.assert_not_called()
        tutor.assert_not_called()
        assert api.get(FEEDBACK).json()['status'] == ('transcribe_first' if damage == 'missing' else 'failed')


def test_saved_and_uploaded_worker_send_identical_requests(api, monkeypatch, ctx):
    from io import BytesIO
    from app_backend.jobs import _job_worker, _read_json
    from test_assess_speaking import _sample_tutor
    manager = api.app.state.job_manager
    configure(api, provider='openai_compatible')
    sent = []

    def post(req, **kwargs):
        sent.append((req.full_url, req.data, req.headers, kwargs))
        value = _sample_tutor().to_dict()
        return BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(value)}}]}).encode())

    monkeypatch.setattr('assessment_runtime.llm_client.open_local_request', post)
    monkeypatch.setattr('assess_speaking.load_audio_features', lambda *args, **kwargs: {'duration_sec': 90., 'pauses': []})
    words = json.loads(set_text(api).read_text())['result']
    speech = Mock(return_value=words)
    monkeypatch.setattr('assess_speaking.transcribe', speech)
    monkeypatch.setattr('assess_speaking.recent_recurring_errors', lambda *a, **k: ['I buyed -> I bought'])
    upload = manager.register_upload(data=sample(frames=16000*90), filename='take.wav')
    route = api.get('/v1/runtime/sharing').json()
    old = dict(sharing_fingerprint=route['fingerprint'], audio_id=upload.audio_id, input_method='record',
               whisper='original-model', provider='openai_compatible', llm_model='fixture-model',
               expected_language='en', feedback_language='it', speaker_id='Test learner', task_family='travel_narrative',
               theme='Trip', target_duration_sec=90, target_cefr='B2', prompt_id='trip1', prompt_text='A short trip')
    for saved in (False, True):
        if saved:
            body = request(api)
            response = api.post(FEEDBACK, json=body)
        else:
            response = api.post('/v1/assessments', json=old)
        assert response.is_success, response.text
        job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
        channel = Mock()
        channel.recv.return_value = {'token': ''}
        _job_worker(job, worker, audio, channel)
        result = _read_json(Path(job))
        assert result['status'] == 'completed' and result['payload']['report']['rubric'], result.get('error')
        ctx.Process.return_value.is_alive.return_value = False
    assert len(sent) == 2 and sent[0] == sent[1]
    assert b'I buyed' in sent[1][1]
    speech.assert_called_once()
    # The upload writes local time, while the saved take retains its recording offset.
    history = api.get('/v1/history')
    assert history.is_success and len(history.json()['items']) == 2
    assert api.get('/v1/runtime/settings').is_success
    expected = dict(status='completed', request_id=body['request_id'], report_id=result['payload']['report']['session_id'])
    assert api.get(FEEDBACK).json() == expected
    assert api.post(FEEDBACK, json=body).json()['assessment_id'] == result['assessment_id']
    assert api.post(FEEDBACK, json=dict(body, request_id='other')).status_code == 409
    Path(job).unlink()
    assert client(api.app.state.runtime_config).get(FEEDBACK).json() == expected


@pytest.mark.parametrize('action', ['cancel', 'restart'])
def test_stop_reopen_and_retry_without_resending(api, ctx, action):
    from app_backend.jobs import _job_file, _read_json
    body = request(api)
    job = api.post(FEEDBACK, json=body).json()['assessment_id']
    assert api.get(FEEDBACK).json() == dict(status='running', request_id=body['request_id'], assessment_id=job)
    other = PATH.replace(IDENTITY, 'b'*32)
    assert api.put(other, files={'file': ('other.wav', sample(frames=16000*90), 'audio/wav')},
                   data={'context': json.dumps(CONTEXT)}).is_success
    assert api.get(other + '/feedback').json()['status'] == 'transcribe_first'
    if action == 'cancel':
        ctx.Process.return_value.terminate.side_effect = lambda: setattr(ctx.Process.return_value.is_alive, 'return_value', False)
        assert api.post(f'/v1/assessments/{job}/cancel').is_success
    restarted = client(api.app.state.runtime_config)
    restarted.headers.update(LOCAL)
    view = restarted.get(FEEDBACK).json()
    assert view['status'] == ('cancelled' if action == 'cancel' else 'interrupted')
    assert view['fingerprint'] == body['fingerprint']
    assert view['request_id'] == body['request_id']
    assert _read_json(_job_file(api.app.state.runtime_config.jobs_dir, job))['status'] in {'failed', 'cancelled'}
    _job_file(api.app.state.runtime_config.jobs_dir, job).unlink()
    assert restarted.get(FEEDBACK).json() == view
    assert restarted.get(PATH + '/audio').is_success
    ctx.Process.return_value.start.assert_called_once()


def finish(api, ctx, request_id, failure=None, link_failure=False):
    from app_backend.jobs import _job_worker, _read_json
    from test_assess_speaking import _sample_tutor
    from app_backend.takes import link_feedback
    data = api.get(FEEDBACK).json()
    response = api.post(FEEDBACK, json=dict(request_id=request_id, fingerprint=data['fingerprint']))
    assert response.is_success, response.text
    job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    with patch('assess_speaking.generate_tutor', side_effect=failure,
               return_value=(_sample_tutor(), '{}')) as tutor, \
            patch('assess_speaking.load_audio_features', return_value={'duration_sec': 90., 'pauses': []}), \
            patch('app_backend.takes.link_feedback', side_effect=OSError(28, 'full') if link_failure else None,
                  wraps=link_feedback):
        _job_worker(job, worker, audio)
    tutor.assert_called_once()
    ctx.Process.return_value.is_alive.return_value = False
    return Path(job), _read_json(Path(job))


@pytest.mark.parametrize('stop', ['storage', 'cancel'])
def test_committed_history_wins_over_late_failure_or_cancel(api, ctx, stop):
    body = request(api)
    if stop == 'storage':
        with patch('assess_speaking.append_session_jsonl', side_effect=OSError(28, 'full')):
            path, job = finish(api, ctx, body['request_id'])
        assert job['status'] == 'failed' and job['error']['code'] == 'storage_error'
    else:
        # Stop the synthetic worker between committing history and reporting success.
        with patch('assess_speaking.append_session_jsonl', side_effect=SystemExit), pytest.raises(SystemExit):
            finish(api, ctx, body['request_id'])
        path = Path(ctx.Process.call_args.kwargs['args'][0])
        process = ctx.Process.return_value
        process.terminate.side_effect = lambda: setattr(process.is_alive, 'return_value', False)
        assert api.post(f'/v1/assessments/{path.stem}/cancel').json()['status'] == 'cancelled'
    row, = api.get('/v1/history').json()['items']
    if stop == 'storage':
        # A late storage error in the job must not erase a known cost in the receipt.
        receipt = api.app.state.takes.path(IDENTITY) / 'feedback.json'
        link = json.loads(receipt.read_text())
        link['outcome']['cost_usd'] = .031
        receipt.write_text(json.dumps(link))
    for pruned in (False, True):
        if pruned:
            path.unlink()
        data = api.get(FEEDBACK).json()
        assert data['status'] == 'completed' and data['report_id'] == row['session_id']
        assert 'error' not in data
        if stop == 'storage':
            assert data['cost_usd'] == .031
        assert api.post(FEEDBACK, json=body).json()['assessment_id'] == path.stem
        retry = api.post(FEEDBACK, json=dict(body, request_id='another'))
        assert retry.status_code == 409 and 'completed' in retry.text
    ctx.Process.return_value.start.assert_called_once()
    assert api.get('/v1/history').json()['items'] == [row]


def test_link_error_cannot_lose_finished_feedback(api, ctx):
    path, job = finish(api, ctx, 'first', link_failure=True)
    assert job['status'] == 'completed'
    expected = dict(status='completed', request_id='first', report_id=job['payload']['report']['session_id'])
    path.unlink()
    assert api.get(FEEDBACK).json() == expected
    api.app.state.journal.archive_attempt(expected['report_id'])
    assert api.get(FEEDBACK).json() == expected


@pytest.mark.parametrize('pruned', [False, True])
def test_report_must_still_exist(api, ctx, pruned):
    path, job = finish(api, ctx, 'first')
    if pruned:
        path.unlink()
    assert api.get(FEEDBACK).json()['status'] == 'completed'
    Path(job['report_path']).unlink()
    body = request(api)
    assert api.post(FEEDBACK, json=body).is_success


@pytest.mark.parametrize('reason', ['llm_unavailable', 'llm_invalid_schema', 'llm_context_too_long'])
def test_repair_after_error_stays_typed(api, ctx, reason):
    from assessment_runtime.llm_client import LLMClientError, LLMSchemaError, OllamaContextTooLongError
    failure = {'llm_unavailable': LLMClientError('private'), 'llm_invalid_schema': LLMSchemaError('private'),
               'llm_context_too_long': OllamaContextTooLongError()}[reason]
    job, _ = finish(api, ctx, 'one', failure=failure)
    failed = api.get(FEEDBACK).json()
    assert (failed['error'], failed['request_id']) == (reason, 'one')
    assert failed['cost_usd'] is None
    job.unlink()
    assert api.get(FEEDBACK).json() == failed


def test_outcome_keeps_only_the_reported_charge_and_reason():
    from app_backend.takes import feedback_outcome
    code = 'paid_tutor_output_limit'
    report = dict(warnings=[code], input=dict(cloud_routes=[dict(failure=code, cost_usd=.063, model='private')]))
    assert feedback_outcome('completed', dict(report=report, transcript_full='private'), None) == {
        'status': 'failed', 'error': code, 'cost_usd': .063}


def test_one_history_entry_after_retry(api, ctx):
    from assessment_runtime.llm_client import LLMClientError
    path, job = finish(api, ctx, 'one', failure=LLMClientError('offline'))
    assert job['payload']['transcript_full'] == WORDS.strip()
    path.unlink()
    link = (api.app.state.takes.path(IDENTITY) / 'feedback.json').read_text()
    assert all(value not in link for value in ('travelled', 'offline', 'Test learner'))
    failed = api.get(FEEDBACK).json()
    count = len(api.get('/v1/history').json()['items'])
    finish(api, ctx, 'two')
    after = len(api.get('/v1/history').json()['items'])
    assert (count, after, failed['error']) == (0, 1, 'llm_unavailable')


def test_purging_feedback_keeps_the_saved_take(api, ctx):
    _, job = finish(api, ctx, 'first')
    session = job['payload']['report']['session_id']
    journal = api.app.state.journal
    directory = api.app.state.takes.path(IDENTITY)
    original = {name: (directory / name).read_bytes() for name in ('take.json', 'transcript.json', 'feedback.json')}
    journal.archive_attempt(session)
    preview = journal.purge_preview(session)
    assert preview['retained_files'] == 1
    assert not any(Path(path).is_relative_to(directory) for path in preview['files'])
    journal.purge_attempt(session, preview['fingerprint'])
    assert api.get('/v1/history/' + session).status_code == 404
    assert api.get(PATH + '/audio').content == sample(frames=16000*90)
    assert all((directory / name).read_bytes() == data for name, data in original.items())
    entry, = api.get('/v1/takes').json()
    assert entry['id'] == IDENTITY and not entry.get('unavailable')
    data = api.get(FEEDBACK).json()
    assert data['status'] == 'ready' and not data.get('report_id')
    assert not data.get('earlier_unknown') and not data.get('may_have_charged') and not data.get('cost_usd')
    assert api.post(FEEDBACK, json=dict(request_id='second', fingerprint=data['fingerprint'])).is_success


@pytest.mark.parametrize('provider', ['ollama', 'lmstudio', 'openai_compatible'])
@pytest.mark.parametrize('name', ['example-cloud', 'example:cloud', ' GPT-OSS:120B-CLOUD ', ' EXAMPLE:CLOUD '])
def test_loopback_cloud_is_external(api, ctx, provider, name):
    configure(api, provider=provider, default_model=name)
    data = api.get(FEEDBACK).json()
    assert data['status'] == 'approval_required'
    assert api.post(FEEDBACK, json=dict(request_id='once', fingerprint=data['fingerprint'])).status_code == 409
    ctx.Process.return_value.start.assert_not_called()


@pytest.mark.parametrize('missing', [True, False])
def test_unavailable_audio_blocks_preview_and_send(api, ctx, missing):
    body = request(api)
    audio = api.app.state.takes.audio(IDENTITY)
    if missing:
        audio.unlink()
    else:
        audio.write_bytes(b'changed')
    assert api.get(FEEDBACK).status_code == api.post(FEEDBACK, json=body).status_code == 404
    ctx.Process.return_value.start.assert_not_called()


def test_paid_fallback_blocks_local_submission(api, ctx, monkeypatch):
    cfg = api.app.state.runtime_config
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    backup = connection('openrouter', connection_id='backup', base_url='', secret_ref='fixture')
    save_workspace_prefs(cfg.app_data.reports_dir, dict(provider='ollama', active_connection_id='primary',
        connections=serialize_connections([connection(), backup])))
    write_settings(cfg.app_data.root, CloudSettings(openrouter_modes={'backup': 'paid'},
        paid_fallback_enabled=True, fallback_connection_id='backup'))
    data = api.get(FEEDBACK).json()
    assert data['status'] == 'approval_required' and data['route']['fallback']['connection_id'] == 'backup'
    assert api.post(FEEDBACK, json=dict(request_id='once', fingerprint=data['fingerprint'])).status_code == 409
    ctx.Process.return_value.start.assert_not_called()


def test_saved_take_cannot_resume_as_an_external_upload(api, ctx):
    from assessment_runtime.llm_client import LLMClientError
    _, job = finish(api, ctx, 'one', failure=LLMClientError('offline'))
    configure(api, provider='openai_compatible', base_url='https://cloud.example.test/v1')
    path = '/v1/assessments/' + job['assessment_id']
    route = api.get(path + '/resume-route').json()
    assert route['available'] and not route['analysis']['local']
    response = api.post(path + '/resume', json=dict(request_id='two', sharing_fingerprint=route['fingerprint'],
                                                    cloud_feedback_consent=True))
    assert response.status_code == 400 and 'saved recording' in response.text
    ctx.Process.return_value.start.assert_called_once()


def test_other_worker_blocks_take_and_reverse(api, ctx):
    manager = api.app.state.job_manager
    folder = api.app.state.takes.path(IDENTITY)
    body = request(api)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    # A running assessment occupies the same worker slot for Review, Rehearsal and resume.
    manager._processes['other'] = Mock()
    response = api.post(FEEDBACK, json=body)
    assert response.status_code == 409 and 'busy' in response.text
    assert {name: (folder / name).read_bytes() for name in before} == before
    assert not (folder / 'feedback.json').exists()
    assert not list(api.app.state.runtime_config.jobs_dir.rglob('*.json'))
    manager._processes.pop('other')
    assert api.post(FEEDBACK, json=body).is_success
    route = api.get('/v1/runtime/sharing').json()
    ordinary = dict(audio_id='ordinary', whisper='local', provider='ollama', llm_model='fixture-model',
        expected_language='en', feedback_language='it', speaker_id='Other', task_family='travel_narrative',
        theme='Trip', target_duration_sec=90, sharing_fingerprint=route['fingerprint'])
    response = api.post('/v1/assessments', json=ordinary)
    assert response.status_code == 409 and 'still being analysed' in response.text
    ctx.Process.return_value.start.assert_called_once()


def test_old_request_after_newer_outcome_and_cleanup(api, ctx):
    from assessment_runtime.llm_client import LLMClientError
    body = request(api)
    for name in ['once', 'newer']:
        path, _ = finish(api, ctx, name, failure=LLMClientError('offline'))
        path.unlink()
    link = api.app.state.takes.path(IDENTITY) / 'feedback.json'
    before = link.read_bytes()
    for name in ['once', 'newer']:
        assert api.post(FEEDBACK, json=dict(body, request_id=name)).status_code == 409
    assert link.read_bytes() == before and ctx.Process.return_value.start.call_count == 2


def test_link_must_be_durable_before_launch(api, ctx):
    with patch('app_backend.takes.link_feedback', side_effect=OSError(28, 'full')):
        assert api.post(FEEDBACK, json=request(api)).status_code == 507
    ctx.Process.return_value.start.assert_not_called()
    assert not list(api.app.state.runtime_config.jobs_dir.rglob('*.json'))
    assert not (api.app.state.takes.path(IDENTITY) / 'feedback.json').exists()


@pytest.mark.parametrize('bad', ['unreadable', 'wrong_id', 'symlink'])
def test_unknown_link_requires_explicit_request(api, ctx, bad):
    link = api.app.state.takes.path(IDENTITY) / 'feedback.json'
    other = link.parent.parent / 'other.json'
    other.write_text(json.dumps(dict(take_id='b'*32, assessment_id='asmt_'+'c'*32)))
    original = other.read_bytes()
    if bad == 'symlink':
        link.symlink_to(other)
    else:
        link.write_bytes(original if bad == 'wrong_id' else b'{')
    data = api.get(FEEDBACK).json()
    assert data['earlier_unknown'] and data['status'] == 'ready'
    ctx.Process.return_value.start.assert_not_called()
    assert api.post(FEEDBACK, json=request(api)).is_success
    assert api.get(FEEDBACK).json()['earlier_unknown']
    assert not link.is_symlink() and other.read_bytes() == original


def test_recorded_identity_and_date_reach_progress(api, ctx):
    import csv
    reports = api.app.state.runtime_config.app_data.reports_dir
    save_workspace_prefs(reports, {**load_workspace_prefs(reports), 'speaker_id': 'Other', 'feedback_language': 'fr'})
    _, job = finish(api, ctx, 'one')
    meta = job['payload']['meta']
    assert (meta['speaker_id'], meta['feedback_language']) == ('Test learner', 'it')
    assert job['payload']['report']['input']['expected_language'] == 'en'
    assert (meta['practice']['goal'], meta['practice']['prompt_text']) == ('B2', 'A short trip')
    with (reports / 'history.csv').open() as handle:
        row, = csv.DictReader(handle)
    assert row['timestamp'] == meta['timestamp'] == CONTEXT['recordedAt']
    assert meta['analysis_timestamp'] != meta['timestamp']


def test_active_worker_excludes_removal_and_journal_changes(api, ctx):
    assert api.post(FEEDBACK, json=request(api)).is_success
    assert api.delete(PATH).status_code == 409
    for action in ['begin', 'start-fresh', 'attempts/old/purge']:
        response = api.post('/v1/journal/' + action, json={'confirmed': True})
        assert response.status_code == 409 and 'active work' in response.text
    assert api.get(PATH + '/audio').is_success and not api.get('/v1/history').json()['items']


@pytest.mark.parametrize('stopping', [True, False])
def test_active_transcription_excludes_feedback(api, ctx, stopping):
    body = request(api)
    speech = api.app.state.transcriptions
    speech.active = IDENTITY
    if stopping:
        speech.stop.set()
    assert api.get(FEEDBACK).json()['status'] == 'transcribe_first'
    assert api.post(FEEDBACK, json=body).status_code == 409
    ctx.Process.return_value.start.assert_not_called()


@pytest.mark.parametrize('stage', ['idle', 'dead', 'finished', 'paid', 'exhausted'])
def test_preview_is_read_only(api, ctx, stage, monkeypatch):
    root = api.app.state.runtime_config.app_data.root
    if stage in ('paid', 'exhausted'):
        monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
        configure(api, provider='openrouter', base_url='', secret_ref='fixture', default_model='vendor/model')
        write_settings(root, CloudSettings(openrouter_modes={'primary': 'paid'}, monthly_budget_usd=5))
        if stage == 'exhausted':
            pending = dict(month='2026-01', connection_id='primary', status='pending', amount='5')
            (root / 'cloud-spending.json').write_text(json.dumps(dict(version=1, requests={'f'*32: pending})))
    if stage == 'finished':
        finish(api, ctx, 'once', link_failure=True)
    if stage == 'dead':
        assert api.post(FEEDBACK, json=request(api)).is_success
        ctx.Process.return_value.is_alive.return_value = False

    def files():
        return {p.relative_to(root): p.stat().st_mtime_ns for p in root.rglob('*')}

    before = files()
    with patch('assess_speaking.transcribe') as load:
        for _ in range(2):
            assert api.get(FEEDBACK).json()['status'] == {
                'exhausted': 'blocked', 'paid': 'approval_required', 'idle': 'ready', 'dead': 'interrupted', 'finished': 'completed'}[stage]
        load.assert_not_called()
    assert files() == before
    if stage == 'idle':
        assert api.delete(PATH).is_success
