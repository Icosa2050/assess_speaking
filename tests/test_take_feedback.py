"""Saved text only, synthetic audio and a loopback fixture. No live Tutor."""
import json
import threading
from datetime import UTC, datetime, timedelta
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
        assert data['status'] == 'price_unavailable'
        assert data['route']['audio']['provider'] == 'local'
        assert api.post(FEEDBACK, json=dict(body, fingerprint=data['fingerprint'])).status_code == 409
        submit.assert_not_called()


@pytest.fixture
def ctx(api, monkeypatch):
    manager = api.app.state.job_manager
    before = set(threading.enumerate())
    ctx = Mock()
    ctx.Pipe.return_value = (Mock(), Mock())
    idle = threading.Event()
    def no_message(timeout):
        idle.wait(min(timeout, .05))
        return False
    ctx.Pipe.return_value[0].poll.side_effect = no_message
    monkeypatch.setattr(manager, '_ctx', ctx)
    monkeypatch.setattr(manager, '_serve_credentials', Mock())
    reader, writer = Pipe(duplex=False)
    with reader, writer:
        ctx.Process.return_value.sentinel = reader.fileno()
        ctx.finish = writer.close
        try:
            yield ctx
        finally:
            ctx.Process.return_value.is_alive.return_value = False
            idle.set()
            writer.close()
            started = set(threading.enumerate()) - before
            for thread in started:
                thread.join(1)
            assert not [thread.name for thread in started if thread.is_alive()], 'mock worker thread survived'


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
        assert api.post(FEEDBACK, json=body).json() == job.json()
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
    expected = dict(status='completed', may_have_charged=False, request_id=body['request_id'], report_id=result['payload']['report']['session_id'])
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
    running = api.get(FEEDBACK).json()
    assert running['accepted_at'] == api.get(f'/v1/assessments/{job}').json()['created_at']
    assert running['dispatched_at'] is None and not running['may_have_charged']
    assert running['request_id'] == body['request_id'] and running['assessment_id'] == job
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


@pytest.mark.parametrize('block,expected', [
    ('price_changed', 'price_changed'), ('approval_required', 'approval_required'),
    ('price_unavailable', 'price_unavailable'), ('review_limit', 'review_limit'),
    ('storage_error', 'storage_error'), ('cancelled', 'feedback_interrupted'),
])
def test_blocked_send_preserves_the_reason_in_saved_take(api, ctx, block, expected):
    from app_backend.jobs import _job_worker, _read_json
    from assessment_runtime.cloud_transport import DispatchBlocked
    assert api.post(FEEDBACK, json=request(api)).is_success
    job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    with patch('app_backend.jobs.execute_assessment_run', side_effect=DispatchBlocked(block)):
        _job_worker(job, worker, audio)
    ctx.Process.return_value.is_alive.return_value = False
    assert _read_json(Path(job))['error']['code'] == expected
    shown = api.get(FEEDBACK).json()
    if block == 'cancelled':
        assert shown['status'] == 'interrupted'
    else:
        assert shown['error'] == expected
    ctx.finish()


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
    expected = dict(status='completed', may_have_charged=False, request_id='first', report_id=job['payload']['report']['session_id'])
    path.unlink()
    assert api.get(FEEDBACK).json() == expected
    api.app.state.journal.archive_attempt(expected['report_id'])
    assert api.get(FEEDBACK).json() == expected


@pytest.mark.parametrize('pruned', [False, True])
@pytest.mark.parametrize('paid_route', [False, True])
@pytest.mark.parametrize('damage', ['invalid', 'invalid_utf8', 'missing'])
def test_unreadable_report_blocks_a_second_request_until_readable(api, ctx, pruned, paid_route, damage):
    path, job = finish(api, ctx, 'first')
    if pruned:
        path.unlink()
    assert api.get(FEEDBACK).json()['status'] == 'completed'
    report = Path(job['report_path'])
    saved = report.read_bytes()
    receipt = api.app.state.takes.path(IDENTITY) / 'feedback.json'
    link = json.loads(receipt.read_text())
    link['outcome']['cost_usd'] = .031
    link['billable_sent'] = True
    receipt.write_text(json.dumps(link))
    if paid_route:
        configure(api, provider='openai_compatible', default_model='fixture:cloud')
    if damage == 'invalid':
        report.write_text('{not readable')
    elif damage == 'invalid_utf8':
        report.write_bytes(b'\xff')
    else:
        report.unlink()
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        blocked = api.get(FEEDBACK).json()
        if not pruned and not paid_route and damage == 'invalid':
            fixture = Path(__file__).parent / 'fixtures/take_feedback_storage_error.json'
            assert blocked == json.loads(fixture.read_text())
        assert blocked['status'] == 'storage_error' and blocked['cost_usd'] == .031
        assert blocked['may_have_charged'] is True
        next_request = dict(request_id='second', fingerprint=link['fingerprint'])
        assert api.post(FEEDBACK, json=next_request).status_code == 409
        assert api.post(FEEDBACK + '/approve', json=dict(next_request, accepted_max_usd=None)).status_code == 409
        submit.assert_not_called()
    report.write_bytes(saved)
    assert api.get(FEEDBACK).json()['status'] == 'completed'


def test_deleted_report_keeps_known_cost_in_a_new_priced_preview(api, ctx):
    from decimal import Decimal
    from app_core.tutor_billing import TutorPriceBound
    _, job = finish(api, ctx, 'first')
    session = job['payload']['report']['session_id']
    receipt = api.app.state.takes.path(IDENTITY) / 'feedback.json'
    link = json.loads(receipt.read_text())
    link['outcome']['cost_usd'] = .031
    link['billable_sent'] = True
    receipt.write_text(json.dumps(link))
    journal = api.app.state.journal
    journal.archive_attempt(session)
    journal.purge_attempt(session, journal.purge_preview(session)['fingerprint'])
    configure(api, provider='openai_compatible', base_url='https://cloud.example.test/v1')
    reopened = client(api.app.state.runtime_config)
    reopened.headers.update(LOCAL)
    with patch('app_backend.take_request.tutor_price_bound', return_value=TutorPriceBound('verified', Decimal('.014'))):
        view = reopened.get(FEEDBACK).json()
    assert view['status'] == 'approval_required'
    assert view['earlier'] == {'status': 'failed', 'error': 'report_deleted'}
    assert view['cost_usd'] == .031 and view['may_have_charged'] is True
    assert view['quote']['max_usd'] == '0.014'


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
    receipt = directory / 'feedback.json'
    link = json.loads(receipt.read_text())
    link['outcome']['cost_usd'] = .031
    link['billable_sent'] = True
    receipt.write_text(json.dumps(link))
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
    assert data['status'] == 'failed' and data['error'] == 'report_deleted' and not data.get('report_id')
    assert data['cost_usd'] == .031 and data['may_have_charged'] is True
    reopened = client(api.app.state.runtime_config)
    reopened.headers.update(LOCAL)
    assert reopened.get(FEEDBACK).json()['cost_usd'] == .031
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


def test_unusable_paid_fallback_does_not_block_local_submission(api, ctx, monkeypatch):
    cfg = api.app.state.runtime_config
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    backup = connection('openrouter', connection_id='backup', base_url='', secret_ref='fixture')
    save_workspace_prefs(cfg.app_data.reports_dir, dict(provider='ollama', active_connection_id='primary',
        connections=serialize_connections([connection(), backup])))
    write_settings(cfg.app_data.root, CloudSettings(openrouter_modes={'backup': 'paid'},
        paid_fallback_enabled=True, fallback_connection_id='backup'))
    data = api.get(FEEDBACK).json()
    assert data['status'] == 'ready' and data['route']['fallback'] is None
    assert data['route']['fingerprint'] == api.get('/v1/runtime/sharing').json()['fingerprint']
    with patch.object(api.app.state.job_manager, '_serve_cloud'):
        assert api.post(FEEDBACK, json=dict(request_id='once', fingerprint=data['fingerprint'])).is_success
    assert not ctx.Process.call_args.kwargs['args'][1].get('billable_fallback_authorized')
    ctx.Process.return_value.start.assert_called_once()
    ctx.finish()


@pytest.mark.parametrize('provider,model,mode,expected_backup,expected_status', [
    ('openrouter', 'vendor/paid', 'paid', False, 'approval_required'),
    ('openrouter', 'vendor/free:free', 'free', True, 'approval_required'),
    ('ollama', 'example-cloud', '', False, 'approval_required'),
    ('groq', 'openai/gpt-oss-120b', '', True, 'approval_required'),
    ('chatgpt', 'gpt-test', '', True, 'approval_required'),
])
def test_take_preview_prices_only_reachable_backup(api, ctx, monkeypatch, provider, model, mode,
                                                   expected_backup, expected_status):
    from decimal import Decimal
    from app_backend.take_request import possible_charge
    from app_core.openrouter_cloud import OpenRouterError
    from app_core.tutor_billing import TutorPriceBound

    cfg = api.app.state.runtime_config
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    monkeypatch.setattr('app_core.chatgpt_auth.cached_access_token', lambda _: 'fixture')
    primary = connection(provider, default_model=model, secret_ref='fixture',
                         base_url='' if provider in {'openrouter', 'groq', 'chatgpt'} else 'http://localhost:11434/v1')
    backup = connection('openrouter', connection_id='backup', default_model='vendor/backup',
                        base_url='', secret_ref='fixture')
    save_workspace_prefs(cfg.app_data.reports_dir, dict(provider=provider, active_connection_id='primary',
        connections=serialize_connections([primary, backup])))
    write_settings(cfg.app_data.root, CloudSettings(openrouter_modes={
        **({'primary': mode} if mode else {}), 'backup': 'paid'},
        paid_fallback_enabled=True, fallback_connection_id='backup'))
    seen = []

    def price(provider, model, _endpoint, _mode, _quote):
        seen.append(model)
        if model == 'vendor/backup':
            if not expected_backup:
                raise OpenRouterError('Backup price unavailable')
            return TutorPriceBound('verified', Decimal('.040'))
        return TutorPriceBound('no_charge' if model.endswith(':free') or provider in {'ollama', 'chatgpt'}
                               else 'verified', None if model.endswith(':free') or provider in {'ollama', 'chatgpt'}
                               else Decimal('.010'))

    with patch('app_backend.take_request.tutor_price_bound', side_effect=price):
        data = api.get(FEEDBACK).json()
        if provider == 'openrouter' and mode == 'paid':
            approved = api.post(FEEDBACK + '/approve', json=dict(
                request_id='once', fingerprint=data['fingerprint'], accepted_max_usd=data['quote']['max_usd']))
            assert approved.is_success, approved.text
            with patch.object(api.app.state.job_manager, '_serve_cloud'):
                sent = api.post(FEEDBACK, json=dict(request_id='once', fingerprint=data['fingerprint']))
            assert sent.is_success, sent.text
            assert ctx.Process.call_args.kwargs['args'][1]['billable_fallback_authorized'] is False
            ctx.finish()
    assert data['status'] == expected_status, data
    assert bool(data['route']['fallback']) is expected_backup
    assert ('vendor/backup' in seen) is expected_backup
    assert data['quote']['max_usd'] == ('0.040' if expected_backup else
                                        '0.010' if provider == 'openrouter' else None)
    assert possible_charge(data['route']) is (provider == 'openrouter' and mode == 'paid' or
                                              expected_backup or provider == 'groq')
    assert data['route']['fingerprint'] == api.get('/v1/runtime/sharing').json()['fingerprint']


def test_approval_is_void_if_paid_primary_changes_to_free(api, ctx, monkeypatch):
    from decimal import Decimal
    from app_core.tutor_billing import TutorPriceBound

    cfg = api.app.state.runtime_config
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    primary = connection('openrouter', default_model='vendor/paid', base_url='', secret_ref='fixture')
    backup = connection('openrouter', connection_id='backup', default_model='vendor/backup',
                        base_url='', secret_ref='fixture')
    save_workspace_prefs(cfg.app_data.reports_dir, dict(provider='openrouter', active_connection_id='primary',
        connections=serialize_connections([primary, backup])))
    paid = CloudSettings(openrouter_modes={'primary': 'paid', 'backup': 'paid'},
                         paid_fallback_enabled=True, fallback_connection_id='backup')
    write_settings(cfg.app_data.root, paid)
    with patch('app_backend.take_request.tutor_price_bound', return_value=TutorPriceBound('verified', Decimal('.014'))):
        preview = api.get(FEEDBACK).json()
        assert preview['status'] == 'approval_required'
        body = dict(request_id='once', fingerprint=preview['fingerprint'], accepted_max_usd=preview['quote']['max_usd'])
        assert api.post(FEEDBACK + '/approve', json=body).is_success
    write_settings(cfg.app_data.root, paid.model_copy(update={'openrouter_modes': {'primary': 'free', 'backup': 'paid'}}))
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        response = api.post(FEEDBACK, json=dict(request_id='once', fingerprint=preview['fingerprint']))
    assert response.status_code == 409 and 'blocked' in response.text
    submit.assert_not_called()


def test_mode_change_alone_voids_saved_approval(api, monkeypatch):
    from decimal import Decimal
    from app_core.tutor_billing import TutorPriceBound

    cfg = api.app.state.runtime_config
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    primary = connection('openrouter', default_model='vendor/model:free', base_url='', secret_ref='fixture')
    backup = connection('openrouter', connection_id='backup', default_model='vendor/backup',
                        base_url='', secret_ref='fixture')
    save_workspace_prefs(cfg.app_data.reports_dir, dict(provider='openrouter', active_connection_id='primary',
        connections=serialize_connections([primary, backup])))
    paid = CloudSettings(openrouter_modes={'primary': 'paid', 'backup': 'paid'},
                         paid_fallback_enabled=True, fallback_connection_id='backup')
    write_settings(cfg.app_data.root, paid)
    before = api.get(FEEDBACK).json()
    assert before['status'] == 'approval_required' and before['route']['fallback'] is None
    body = dict(request_id='once', fingerprint=before['fingerprint'], accepted_max_usd=None)
    assert api.post(FEEDBACK + '/approve', json=body).is_success
    write_settings(cfg.app_data.root, paid.model_copy(update={'openrouter_modes':
        {'primary': 'free', 'backup': 'paid'}}))
    with patch('app_backend.take_request.tutor_price_bound', return_value=TutorPriceBound('verified', Decimal('.01'))):
        after = api.get(FEEDBACK).json()
        assert after['status'] == 'approval_required' and after['route']['fallback'] is not None
        assert after['fingerprint'] != before['fingerprint']
        with patch.object(api.app.state.job_manager, 'submit') as submit:
            response = api.post(FEEDBACK, json=dict(request_id='once', fingerprint=before['fingerprint']))
    assert response.status_code == 409 and 'sharing_changed' in response.text
    submit.assert_not_called()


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
                'exhausted': 'blocked', 'paid': 'price_unavailable', 'idle': 'ready', 'dead': 'interrupted', 'finished': 'completed'}[stage]
        load.assert_not_called()
    assert files() == before
    if stage == 'idle':
        assert api.delete(PATH).is_success


@pytest.mark.parametrize('order', ['before', 'during_stop', 'between', 'after', 'wake'])
def test_cancel_and_real_post_have_one_winner(api, ctx, order):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from io import BytesIO
    from app_backend.jobs import _job_worker
    from test_assess_speaking import _sample_tutor

    configure(api, provider='openai_compatible')
    job_id = api.post(FEEDBACK, json=request(api)).json()['assessment_id']
    job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    process = ctx.Process.return_value
    before = order in ('before', 'during_stop')
    gate = Barrier(2, timeout=8)
    posts = []

    def pause():
        gate.wait()
        gate.wait()

    def verified():
        if before:
            pause()
        return {'token': ''}

    def post(req, **kwargs):
        posts.append(req)
        if order in ('after', 'wake'):
            pause()
        value = _sample_tutor().to_dict()
        return BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(value)}}]}).encode())

    channel = Mock()
    channel.recv.side_effect = verified
    from app_backend.take_dispatch import TakeDispatch
    mark = TakeDispatch.mark

    def before_post(guard, **kwargs):
        mark(guard, **kwargs)
        if order == 'between':
            pause()

    with patch.object(TakeDispatch, 'mark', before_post), \
            patch('assessment_runtime.llm_client.open_local_request', post), \
            patch('assess_speaking.load_audio_features', return_value={'duration_sec': 90., 'pauses': []}), \
            ThreadPoolExecutor(1) as pool:
        future = pool.submit(_job_worker, job, worker, audio, channel)

        def stop():
            if order == 'during_stop':
                # The worker sees the veto before the manager writes terminal status.
                gate.wait()
                future.result(timeout=10)
            process.is_alive.return_value = False

        process.terminate.side_effect = stop
        gate.wait()
        if order == 'wake':
            with patch('app_backend.take_request.datetime') as clock:
                clock.now.return_value = datetime.now(UTC) + timedelta(minutes=10)
                response = api.get(FEEDBACK)
        else:
            response = api.post(f'/v1/assessments/{job_id}/cancel')
        # A reloaded window reads the receipt while the worker is still behind the barrier.
        if not before:
            live = api.get(FEEDBACK).json()
        if order != 'during_stop':
            gate.wait()
        future.result(timeout=10)
    assert response.is_success
    process.is_alive.return_value = False
    if before:
        assert not posts and response.json()['status'] == 'cancelled'
        cancelled = api.get(FEEDBACK).json()
        assert cancelled['status'] == 'cancelled' and 'cancel_requested' not in cancelled
    else:
        process.terminate.assert_not_called()
        assert live['status'] == 'running' and live['dispatched_at']
        assert live.get('cancel_requested', False) is (order != 'wake')
        if order == 'wake':
            assert response.json()['status'] == 'running'
        else:
            assert response.json()['phase'] == 'already_sent'
        assert len(posts) == 1
        completed = api.get(FEEDBACK).json()
        assert completed['status'] == 'completed' and 'cancel_requested' not in completed
        assert len(api.get('/v1/history').json()['items']) == 1


def start_dispatch(api, ctx, runtime=None):
    from decimal import Decimal
    from app_backend.take_dispatch import TakeDispatch
    from app_core.cloud_policy import SpendingLedger
    job_id = api.post(FEEDBACK, json=request(api)).json()['assessment_id']
    _, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    path = Path(audio).parent / 'feedback.json'
    link = json.loads(path.read_text())
    # These synthetic broker calls represent a job with a reviewed price.
    link['accepted_max_usd'] = '1'
    path.write_text(json.dumps(link))
    guard = TakeDispatch(Path(audio), job_id, worker, runtime)
    root = api.app.state.runtime_config.app_data.root
    if runtime is None:
        guard.price_for_send(SpendingLedger(root), Decimal('.01'), 5, 'test-paid')
    return guard, path


@pytest.mark.parametrize('first,second,billable,expected', [
    ('zero', 'success', True, .04),
    ('zero', 'lost', True, None),
    ('zero', 'zero', True, 0),
    ('zero', 'lost', False, None),
    ('unknown', 'zero', True, None),
    ('charged', 'unknown', True, None),
    ('charged', 'charged', True, .08),
    ('charged', 'zero', True, .04),
    ('zero', 'reject_reply', True, 0),
] + [
    (first, unsent, first is not None, cost)
    for first, cost in [('charged', .04), ('zero', 0), ('unknown', None), (None, None)]
    for unsent in ('pipe_error', 'not_sent', 'blocked')
])
def test_worker_broker_charge_across_completions(api, ctx, first, second, billable, expected):
    from types import SimpleNamespace
    from app_backend.jobs import _job_worker
    from app_backend.take_request import charge
    from assessment_runtime.cloud_transport import completion, provenance
    from assessment_runtime.llm_client import LLMClientError

    guard, path = start_dispatch(api, ctx)
    job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    free = dict(provider='openrouter', model='vendor/free:free')
    worker = dict(worker, cloud_broker=True, direct_account=False, billable_fallback_authorized=billable)
    cases = [first, second] if first else [second]
    replies = iter(cases)
    channel = Mock()
    if second == 'pipe_error':
        channel.send.side_effect = [None] * (len(cases) - 1) + [BrokenPipeError()]

    def receive():
        case = next(replies)
        message = channel.send.call_args.args[0]
        reply = dict(rpc_id=message['rpc_id'])
        if case == 'reject_reply':
            return dict(reply, error='Cache unavailable')
        if case == 'blocked':
            return dict(reply, error='Stopped', blocked_send='cancelled' if first else 'storage_error')
        if case == 'not_sent':
            return dict(reply, error='Offline', not_sent=True, error_type='provider_rejected')
        paid = billable and not (case == 'zero' and second in ('success', 'lost'))
        guard.request.update(provider='openrouter', llm_model='vendor/paid' if paid else free['model'])
        guard.mark()
        if case == 'lost':
            raise EOFError
        if case == 'success':
            return dict(reply, value=dict(cost_usd=.04, tutor_may_bill=True))
        if not paid:
            return dict(reply, error='Refused', confirmed_zero=True, error_type='provider_rejected')
        cost = {'zero': 0, 'unknown': None, 'charged': .04}[case]
        return dict(reply, error='No answer', confirmed_zero=cost == 0, cost_usd=cost, tutor_may_bill=paid,
                    error_type='paid_tutor_request_failed')

    def run(*args, **kwargs):
        send = completion.get()
        message = dict(free, operation='completion', tutor_request=True)
        # Exercise the worker even for paid errors that normally end generation.
        if first:
            with pytest.raises(LLMClientError):
                send(message)
        if second in ('lost', 'success', 'blocked'):
            send(message)
        else:
            with pytest.raises(LLMClientError):
                send(dict(operation='reject_reply') if second == 'reject_reply' else message)
        report = dict(session_id='report', input=dict(cloud_routes=provenance.get()),
                      warnings=['llm_unavailable'], rubric={'ok': True} if second == 'success' else None)
        return SimpleNamespace(output=dict(report=report), saved_payload=None, report_path=None)

    channel.recv.side_effect = receive
    with patch('app_backend.jobs.execute_assessment_run', side_effect=run):
        _job_worker(job, worker, audio, channel)
    link = json.loads(path.read_text())
    outcome = link['outcome']
    assert channel.send.call_count == len(cases)
    assert link['billable_sent'] is billable
    status = 'interrupted' if second == 'blocked' and first else 'failed'
    assert outcome['status'] == ('completed' if second == 'success' else status)
    assert outcome.get('cost_usd') == expected
    charge(api.app.state.runtime_config.app_data.root, link, outcome)
    assert outcome['may_have_charged'] is (billable and expected != 0)
    ctx.Process.return_value.is_alive.return_value = False
    api.get(FEEDBACK).raise_for_status()
    assert json.loads(path.read_text())['outcome'].get('cost_usd') == expected


def test_running_feedback_matches_window_fixtures(api, ctx):
    """Pin only the job identity and clock. Exercise the real receipt and GET route."""
    from uuid import UUID

    fixtures = json.loads((Path(__file__).parent / 'fixtures' / 'take_feedback_running.json').read_text())

    def check(stage):
        response = api.get(FEEDBACK)
        assert response.status_code == 200
        data = response.json()
        assert data == fixtures[stage]
        assert data['may_have_charged'] is False
        for field in ('accepted_at', 'dispatched_at', 'last_dispatched_at'):
            if stage == 'accepted' and field != 'accepted_at':
                assert data[field] is None
            else:
                assert datetime.fromisoformat(data[field]).tzinfo == UTC

    with patch('app_backend.jobs.uuid4', return_value=UUID('1' * 32)), patch(
            'app_backend.jobs.datetime', wraps=datetime) as clock:
        clock.now.return_value = datetime(2027, 1, 1, 9, 59, 50, tzinfo=UTC)
        guard, _ = start_dispatch(api, ctx)
    check('accepted')
    with patch('app_backend.take_dispatch.datetime') as clock:
        clock.now.return_value = datetime(2027, 1, 1, 10, tzinfo=UTC)
        guard.mark()
        check('dispatched')
        clock.now.return_value += timedelta(seconds=200)
        guard.mark()
        check('fallback')


def test_deadline_and_connection_failure_keep_only_possible_sends(api, ctx):
    from assessment_runtime.cloud_transport import (DispatchBlocked, mark_deadline_dispatched,
        mark_request_dispatched, take_dispatch, track_request_dispatched)
    guard, path = start_dispatch(api, ctx)
    token = take_dispatch.set(guard)
    try:
        with pytest.raises(OSError), track_request_dispatched():
            mark_request_dispatched()
            failure = OSError('connect')
            failure.not_sent = True
            raise failure
        assert api.get(FEEDBACK).json()['dispatched_at'] is None
        mark_deadline_dispatched()
        first = api.get(FEEDBACK).json()['dispatched_at']
        assert first
        with pytest.raises(OSError), track_request_dispatched():
            mark_request_dispatched()
            raise failure
        assert api.get(FEEDBACK).json()['last_dispatched_at'] == first
        mark_request_dispatched()
        last = api.get(FEEDBACK).json()['last_dispatched_at']
        assert guard.cancel()
        mark_deadline_dispatched()
        with pytest.raises(DispatchBlocked):
            mark_request_dispatched()
        assert api.get(FEEDBACK).json()['dispatched_at'] == first
        link = json.loads(path.read_text())
        from app_backend.takes import link_feedback
        link_feedback(guard.identity[0], 'another', dict(guard.request, request_id='new'), previous=link)
        mark_deadline_dispatched()
        fresh = json.loads(path.read_text())
        assert link['last_dispatched_at'] == last and fresh['last_dispatched_at'] is None
        assert link['cancel_requested'] and not fresh['cancel_requested']
        assert fresh['dispatched_at'] is None and not fresh['billable_sent']
    finally:
        take_dispatch.reset(token)


def test_paid_committed_history_survives_late_failure(api, ctx, monkeypatch):
    from threading import Event, Thread
    from types import SimpleNamespace
    from app_backend.cloud_runtime import CloudRuntime
    from app_backend.jobs import _job_worker, _read_json
    from test_cloud_plan import connection as account, AppPreferences
    from test_paid_tutor_outcome_table import provider_server
    from test_tutor import TRANSCRIPT

    set_text(api, (TRANSCRIPT + ' ') * 4)
    body = request(api)
    model = 'vendor/paid'
    state = SimpleNamespace(prefs=AppPreferences(connections=[account(model)], active_connection_id='source'))
    runtime = CloudRuntime(api.app.state.runtime_config.app_data.root, state, lambda _: 'fixture-key',
                           settings=CloudSettings(openrouter_modes={'source': 'paid'}))
    guard, receipt = start_dispatch(api, ctx, runtime)
    job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    # Inject a paid route only in the synthetic worker, after local submission.
    worker = dict(worker, cloud_broker=True, direct_account=False, provider='openrouter',
                  llm_model=model, llm_base_url=None)
    process = ctx.Process.return_value
    with provider_server('valid', .031) as (base, posts), \
            patch('assess_speaking.load_audio_features', return_value={'duration_sec': 90., 'pauses': []}), \
            patch('assess_speaking.append_session_jsonl', side_effect=OSError(28, 'full')):
        monkeypatch.setattr('app_core.openrouter_cloud.BASE', base)
        client_pipe, server_pipe = Pipe()
        broker = Thread(target=api.app.state.job_manager._serve_cloud,
                        args=(process, server_pipe, runtime, Event(), guard), daemon=True)
        broker.start()
        try:
            _job_worker(job, worker, audio, client_pipe)
        finally:
            process.is_alive.return_value = False
            client_pipe.close()
            broker.join(2)
            server_pipe.close()
        assert not broker.is_alive()
        assert _read_json(Path(job))['error']['code'] == 'storage_error'
        link = json.loads(receipt.read_text())
        assert link['billable_sent'] and link['outcome']['cost_usd'] == .031
        row, = api.get('/v1/history').json()['items']
        for pruned in (False, True):
            if pruned:
                Path(job).unlink()
            data = api.get(FEEDBACK).json()
            assert data['status'] == 'completed' and data['report_id'] == row['session_id']
            assert data['cost_usd'] == .031 and data['may_have_charged'] is True
            assert api.post(FEEDBACK, json=body).json()['assessment_id'] == Path(job).stem
            retry = api.post(FEEDBACK, json=dict(body, request_id='another'))
            assert retry.status_code == 409 and 'completed' in retry.text
        assert len(posts) == 1
        process.start.assert_called_once()
        assert api.get('/v1/history').json()['items'] == [row]


def test_no_post_if_receipt_write_fails(api, ctx):
    from app_backend.jobs import _job_worker
    configure(api, provider='openai_compatible')
    start_dispatch(api, ctx)
    job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    channel = Mock()
    channel.recv.return_value = {'token': ''}
    with patch('assessment_runtime.llm_client.open_local_request') as post, \
            patch('app_backend.take_dispatch.atomic_json', side_effect=OSError(28, 'full')), \
            patch('assess_speaking.load_audio_features', return_value={'duration_sec': 90., 'pauses': []}):
        _job_worker(job, worker, audio, channel)
    post.assert_not_called()
    ctx.Process.return_value.is_alive.return_value = False
    data = api.get(FEEDBACK).json()
    assert data['error'] == 'storage_error' and not data['may_have_charged']


@pytest.mark.parametrize('case,possible', [
    ('primary_before', False), ('primary_after', True), ('fallback_before', False), ('fallback_after', True),
    ('format', False), ('paid_429', False), ('groq_429', False), ('free_429', False), ('after_rename', False), ('lost', True), ('zero', False), ('full', False),
])
def test_broker_cancel_and_charge(api, ctx, monkeypatch, case, possible):
    from threading import Event
    from types import SimpleNamespace
    import httpx
    from app_backend.cloud_runtime import CloudRuntime
    from app_core.cloud_policy import SpendingLedger
    from test_cloud_plan import connection as account, transport, catalog, AppPreferences
    from assessment_runtime.cloud_transport import DispatchBlocked

    free = case == 'free_429' or case.startswith('fallback_')
    primary = account('vendor/free:free' if free else 'vendor/paid')
    if case == 'groq_429':
        from assessment_runtime.responses_client import ResponsesError
        from assessment_runtime.cloud_transport import mark_request_dispatched
        primary.provider_kind = 'groq'

        def refused(**kwargs):
            mark_request_dispatched()
            sends.append(kwargs['model'])
            assert api.post(f'/v1/assessments/{job_id}/cancel').json()['phase'] == 'already_sent'
            raise ResponsesError('quota', status=429)

        monkeypatch.setattr('assessment_runtime.responses_client.complete', refused)
    paid = account('vendor/backup', 'paid')
    root = api.app.state.runtime_config.app_data.root
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary, paid], active_connection_id='source'))
    runtime = CloudRuntime(root, state, lambda _: 'fixture-key', settings=CloudSettings(
        openrouter_modes={'source': 'free' if free else 'paid', 'paid': 'paid'},
        fallback_connection_id='paid', paid_fallback_enabled=True))
    guard, path = start_dispatch(api, ctx, runtime)
    job_id = guard.identity[1]
    sends = []

    def handler(req):
        if req.url.path.endswith('/models'):
            prices = [] if free else ['.000001', '.000001']
            return httpx.Response(200, json={'data': catalog(primary.default_model, *prices)['data'] +
                catalog(paid.default_model, '.000001', '.000001')['data']})
        if req.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        sends.append(json.loads(req.content)['model'])
        if case.startswith(('primary_', 'fallback_')):
            if sends[-1] == 'vendor/free:free':
                return httpx.Response(429, json={'error': 'quota'})
            raise httpx.ReadTimeout('lost')
        assert api.post(f'/v1/assessments/{job_id}/cancel').json()['phase'] == 'already_sent'
        if case == 'format':
            return httpx.Response(400, json={'error': 'response_format unsupported'})
        if case == 'lost':
            raise httpx.ReadTimeout('lost')
        if case == 'zero':
            return httpx.Response(500, json={'usage': {'cost': 0}, 'error': 'failure'})
        return httpx.Response(429, json={'error': 'quota'})

    transport(monkeypatch, handler)
    channel = Mock()
    channel.recv.side_effect = [dict(operation='completion', provider=primary.provider_kind, model=primary.default_model,
        prompt='Tutor', timeout=120, max_output_tokens=8192, json_object=True, tutor_request=True), EOFError]
    full = case in ('full', 'after_rename')
    if full:
        from app_core.cloud_policy import atomic_json

        def no_space(target, data):
            if case == 'after_rename':
                atomic_json(target, data)
            raise OSError(28, 'full')

        monkeypatch.setattr('app_backend.take_dispatch.atomic_json', no_space)
    serve = api.app.state.job_manager._serve_cloud
    process = ctx.Process.return_value
    if case.startswith(('primary_', 'fallback_')):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        gate = Barrier(2, timeout=8)
        mark = guard.mark
        before = case.endswith('_before')

        def race(**kwargs):
            if runtime.fallback != free:
                return mark(**kwargs)
            if not before:
                mark(**kwargs)
            gate.wait()
            gate.wait()
            if before:
                mark(**kwargs)

        process.terminate.side_effect = lambda: setattr(process.is_alive, 'return_value', False)
        with patch.object(guard, "mark", race), ThreadPoolExecutor(1) as pool:
            worker = pool.submit(serve, process, channel, runtime, Event(), guard)
            gate.wait()
            response = api.post(f'/v1/assessments/{job_id}/cancel')
            gate.wait()
            worker.result(timeout=10)
        assert sends == ([primary.default_model] if free else []) + ([] if before else [paid.default_model if free else primary.default_model])
        if case == 'primary_before':
            assert response.json()['status'] == 'cancelled'
            assert not api.get(FEEDBACK).json()['may_have_charged']
            assert not SpendingLedger(root).summary()['reserved_usd']
            return
        assert response.json()['phase'] == 'already_sent'
        process.terminate.assert_not_called()
    else:
        serve(process, channel, runtime, Event(), guard)
        if case == 'groq_429':
            # An unknown-price Tutor cannot reach this synthetic provider call.
            assert sends == []
            assert channel.send.call_args.args[0]['blocked_send'] == 'price_unavailable'
            assert not SpendingLedger(root).summary()['reserved_usd']
            return
        assert sends == ([] if full else [primary.default_model])
    result = channel.send.call_args.args[0]
    if case == 'format':
        assert result['error_type'] == 'paid_tutor_format_unsupported'
    if case in ('free_429', 'fallback_before', 'groq_429') or full:
        assert result['blocked_send'] == ('storage_error' if full else 'cancelled')
    if not full:
        with pytest.raises(DispatchBlocked):
            guard.mark()
    receipt = json.loads(path.read_text())
    assert receipt['billable_sent'] == ((not free or case == 'fallback_after') and not full)
    assert bool(receipt['dispatched_at']) == (not full)
    assert api.get(FEEDBACK).json()['may_have_charged'] is (possible or case == 'groq_429')
    # As in the worker, finish without a usable answer.
    from app_backend.jobs import _update_job_file
    job = Path(ctx.Process.call_args.kwargs['args'][0])
    _update_job_file(job, status='failed', phase='failed', confirmed_zero=result.get('confirmed_zero', False),
                     error={'code': 'feedback_interrupted', 'detail': 'Interrupted'})
    ctx.Process.return_value.is_alive.return_value = False
    for _ in range(2):
        data = api.get(FEEDBACK).json()
        assert 'billable_sent' not in data and 'cancel_requested' not in data
        assert data['may_have_charged'] is possible, (data, result)
        job.unlink(missing_ok=True)
    assert bool(SpendingLedger(root).summary()['reserved_usd']) is possible


@pytest.mark.parametrize('status,cost', [(404, None), (400, .014)])
def test_direct_format_refusal_survives_job_cleanup(api, ctx, status, cost):
    from app_backend.jobs import _update_job_file
    from assessment_runtime.cloud_transport import take_dispatch
    from assessment_runtime.llm_client import PaidTutorFormatError, PaidTutorRequestError, generate_tutor
    from test_paid_tutor_outcome_table import provider_server

    guard, _ = start_dispatch(api, ctx)
    guard.request.update(provider='openrouter', llm_model='vendor/paid')
    token = take_dispatch.set(guard)
    try:
        with provider_server(f'format_{status}', cost) as (base, posts):
            with pytest.raises(PaidTutorRequestError if cost else PaidTutorFormatError):
                generate_tutor('openrouter', 'vendor/paid', 'Tutor', transcript='A short answer.',
                               base_url=base, api_key='fixture-key', max_validation_retries=1)
        assert len(posts) == 1
    finally:
        take_dispatch.reset(token)
    job = Path(ctx.Process.call_args.kwargs['args'][0])
    _update_job_file(job, status='failed', phase='failed', confirmed_zero=guard.confirmed_zero,
                     error={'code': 'feedback_interrupted', 'detail': 'Interrupted'})
    ctx.Process.return_value.is_alive.return_value = False
    for _ in range(2):
        assert api.get(FEEDBACK).json()['may_have_charged'] is bool(cost)
        job.unlink(missing_ok=True)


def test_second_paid_post_is_not_killed(api, ctx):
    guard, _ = start_dispatch(api, ctx)
    now = datetime.now(UTC)
    with patch('app_backend.take_dispatch.datetime') as clock:
        clock.now.side_effect = [now - timedelta(seconds=250), now - timedelta(seconds=50)]
        guard.mark()  # free primary
        guard.request.update(provider='openrouter', llm_model='vendor/paid')
        guard.mark()  # paid fallback
    process = ctx.Process.return_value
    process.terminate.side_effect = lambda: setattr(process.is_alive, 'return_value', False)
    view = api.get(FEEDBACK).json()
    process.terminate.assert_not_called()
    assert view['status'] == 'running' and view['may_have_charged']
    assert view['dispatched_at'] == (now - timedelta(seconds=250)).isoformat()
    assert view['last_dispatched_at'] == (now - timedelta(seconds=50)).isoformat()


@pytest.mark.parametrize('route,wait', [
    ('never_sent', False), ('legacy', False),
    ('local', False), ('free', False), ('paid', True), ('free_then_paid', True), ('paid_zero', False),
])
def test_restart_only_delays_a_possible_second_charge(api, ctx, route, wait):
    from decimal import Decimal
    from app_core.cloud_policy import SpendingLedger
    guard, path = start_dispatch(api, ctx)
    if route == 'legacy':
        receipt = json.loads(path.read_text())
        del receipt['dispatched_at']
        path.write_text(json.dumps(receipt))
    if route.startswith('free'):
        guard.request.update(provider='openrouter', llm_model='vendor/model:free')
    if route in ('local', 'free', 'free_then_paid'):
        guard.mark()
    if 'paid' in route:
        guard.request.update(provider='openrouter', llm_model='vendor/paid')
        guard.mark()
    if route == 'paid_zero':
        ledger = SpendingLedger(api.app.state.runtime_config.app_data.root)
        reservation = ledger.reserve(Decimal('.12'), 1, 'source')
        ledger.reconcile(reservation, 0)
        path.write_text(json.dumps(dict(json.loads(path.read_text()), reservation_id=reservation)))
    reopened = client(api.app.state.runtime_config)
    reopened.headers.update(LOCAL)
    view = reopened.get(FEEDBACK).json()
    assert view['status'] == 'interrupted'
    assert view.get('earlier_unknown', False) is (route != 'never_sent')
    assert view['may_have_charged'] is wait
    assert view['can_retry'] is (not wait)
    with patch.object(reopened.app.state.job_manager, 'submit', return_value={'status': 'queued'}) as submit:
        response = reopened.post(FEEDBACK, json=dict(request_id='new', fingerprint=view['fingerprint']))
        assert response.status_code == (409 if wait else 200)
        assert submit.call_count == (0 if wait else 1)


@pytest.mark.parametrize('legacy', [True, False])
def test_original_request_has_a_bounded_wait(api, ctx, legacy):
    from decimal import Decimal
    from app_core.cloud_policy import SpendingLedger
    _, path = start_dispatch(api, ctx)
    ledger = SpendingLedger(api.app.state.runtime_config.app_data.root)
    reservation = ledger.reserve(Decimal('.12'), 1, 'source')
    now = datetime.now(UTC)
    last = now - timedelta(seconds=100)
    link = dict(json.loads(path.read_text()), reservation_id=reservation, billable_sent=True,
                dispatched_at=(now - timedelta(seconds=300)).isoformat(), accepted_max_usd='0.12')
    if legacy:
        link.pop('billable_sent')
        link.pop('last_dispatched_at', None)
        link['dispatched_at'] = last.isoformat()
    else:
        link['last_dispatched_at'] = last.isoformat()
    path.write_text(json.dumps(link))
    api = client(api.app.state.runtime_config)
    api.headers.update(LOCAL)
    view = api.get(FEEDBACK).json()
    assert view['status'] == 'interrupted' and not view['can_retry']
    assert view['may_have_charged'] and view.get('cost_usd') is None
    assert api.post(FEEDBACK, json=dict(request_id='new', fingerprint=view['fingerprint'])).status_code == 409
    with patch('app_backend.take_request.datetime') as clock:
        for age, eligible in [(244, False), (245, True), (-60, True)]:
            clock.now.return_value = last + timedelta(seconds=age)
            assert api.get(FEEDBACK).json()['can_retry'] is eligible
    assert ledger.summary()['reserved_usd'] == .12
    ledger.reconcile(reservation, .075)
    assert api.get(FEEDBACK).json()['cost_usd'] == .075
    ctx.Process.return_value.start.assert_called_once()


def test_lost_receipt_on_paid_route_never_means_free_or_resend(api):
    configure(api, provider='openai_compatible', base_url='https://cloud.example.test/v1')
    path = api.app.state.takes.path(IDENTITY) / 'feedback.json'
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        for content in [b'\xff', b'{"outcome":42}', b'{']:
            path.write_bytes(content)
            data = api.get(FEEDBACK).json()
            assert data['status'] == 'price_unavailable' and data['may_have_charged']
        submit.assert_not_called()


def test_legacy_and_free_routes():
    from app_backend.take_request import charge, possible_charge
    free = dict(provider='openrouter', model='vendor/model:free', local=False, host='openrouter.ai')
    assert not possible_charge(dict(analysis=free, fallback=None))
    assert possible_charge(dict(analysis=free, fallback=dict(free, model='vendor/paid')))
    view = {}
    charge(None, {'accepted_max_usd': '0.12'}, view)
    assert view == {'may_have_charged': True}


@pytest.mark.parametrize('outcome', [None, {'status': 'failed', 'error': 'runtime_error'}, {'status': 'cancelled'}])
def test_local_receipt_before_dispatch_fields_is_readable_without_inventing_zero(api, ctx, outcome):
    _, path = start_dispatch(api, ctx)
    link = json.loads(path.read_text())
    old = {k: link[k] for k in ('take_id', 'assessment_id', 'request_id', 'fingerprint', 'prior_ids')}
    path.write_text(json.dumps(dict(old, outcome=outcome)))
    if not outcome:
        running = api.get(FEEDBACK).json()
        assert running['status'] == 'running' and running['accepted_at'] and running['dispatched_at'] is None
    Path(ctx.Process.call_args.kwargs['args'][0]).unlink()
    view = api.get(FEEDBACK).json()
    assert view['status'] == (outcome['status'] if outcome else 'interrupted')
    assert view.get('cost_usd') is None and not view['may_have_charged']
    if not outcome:
        assert view['can_retry'] and view['earlier_unknown']


def test_unknown_billed_component_shows_only_possible_charge_never_partial_total(api, ctx):
    from app_backend.jobs import _update_job_file
    from app_core.cloud_policy import SpendingLedger
    from decimal import Decimal
    guard, path = start_dispatch(api, ctx)
    guard.request.update(provider='openrouter', llm_model='vendor/paid')
    guard.mark()
    ledger = SpendingLedger(api.app.state.runtime_config.app_data.root)
    reservation = ledger.reserve(Decimal('.05'), 1, 'source')
    ledger.reconcile(reservation, .04)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), reservation_id=reservation)))
    job = Path(ctx.Process.call_args.kwargs['args'][0])
    _update_job_file(job, status='failed', phase='failed', broker_costs=[Decimal('.04'), None])
    for _ in range(2):
        view = api.get(FEEDBACK).json()
        assert view['may_have_charged'] and view.get('cost_usd') is None
        assert 'multiple_completions' not in view
        job.unlink(missing_ok=True)
