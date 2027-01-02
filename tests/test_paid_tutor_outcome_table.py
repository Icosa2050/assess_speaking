"""Paid Tutor outcomes through real HTTP parsing, the broker and its worker."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from multiprocessing import Pipe
import httpx
import openai
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest import mock
from urllib import request as urllib_request

import pytest

from app_backend.cloud_runtime import CloudRuntime
from app_backend.config import build_backend_runtime_config
from app_backend.jobs import JobManager, _job_worker, _read_json, _write_json
from app_core.cloud_policy import CloudSettings, SpendingLedger
from app_core.state import AppPreferences, ProviderConnection
from assessment_runtime.runner import AssessmentRunResult


@contextmanager
def provider_server(outcome, cost):
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def answer(self, status, body):
            encoded = json.dumps(body).encode() if not isinstance(body, bytes) else body
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            if self.path.endswith('/models'):
                self.answer(200, {'data': [{'id': 'vendor/paid',
                    'pricing': {'prompt': '.000001', 'completion': '.000002', 'request': '0'},
                    'supported_parameters': ['response_format']},
                    {'id': 'vendor/free:free', 'pricing': {'prompt': '0', 'completion': '0', 'request': '0'},
                     'supported_parameters': ['response_format']}]})
            else:
                self.answer(200, {'data': {'limit': 5, 'limit_remaining': 5}})

        def do_POST(self):
            posts.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            current_outcome = outcome[len(posts) - 1] if isinstance(outcome, (list, tuple)) else outcome
            if current_outcome == 'disconnect':
                self.close_connection = True
                return
            usage = {'usage': {'cost': cost}} if cost is not None else {}
            if current_outcome.startswith('format_'):
                self.answer(int(current_outcome.split('_')[1]), {'error': 'response_format json_object is unsupported', **usage})
            elif current_outcome.startswith('http_'):
                self.answer(int(current_outcome.split('_')[1]), {'error': 'fixture rejection', **usage})
            elif current_outcome == 'not_json':
                self.answer(200, b'<broken provider response>')
            elif current_outcome == 'html_400':
                self.answer(400, b'<html>provider-private-body-should-not-leak</html>')
            elif current_outcome == 'ollama_context_400':
                self.answer(400, {'error': 'the prompt is longer than the context length currently available to the model', **usage})
            elif current_outcome == 'model_missing_404':
                self.answer(404, {'error': "model 'fixture' not found, try pulling it first", **usage})
            elif current_outcome == 'model_code_404':
                self.answer(404, {'error': {'code': 'model_not_found'}, **usage})
            elif current_outcome == 'model_code_400':
                self.answer(400, {'error': {'code': 'model_not_found'}})
            elif current_outcome == 'empty':
                self.answer(200, {'choices': [{'message': {'content': None}, 'finish_reason': 'stop'}], **usage})
            elif current_outcome == 'cutoff':
                self.answer(200, {'choices': [{'message': {'content': None}, 'finish_reason': 'length'}], **usage})
            elif current_outcome == 'refusal':
                self.answer(200, {'choices': [{'message': {'refusal': 'cannot answer', 'content': None}}], **usage})
            elif current_outcome == 'missing':
                self.answer(200, {**usage})
            elif current_outcome == 'invalid':
                self.answer(200, {'choices': [{'message': {'content': '{}'}}], **usage})
            elif current_outcome == 'valid':
                from tests.test_tutor import payload
                self.answer(200, {'choices': [{'message': {'content': json.dumps(payload())}}], **usage})
            else:
                raise AssertionError(current_outcome)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', posts
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def broker_reply(tmp_path, monkeypatch, base, managed, *, provider='openrouter', model='vendor/paid',
                 key_reader=None, verify_route=lambda: None, paid_fallback_enabled=False):
    import app_core.openrouter_cloud as openrouter
    from assessment_runtime import llm_client
    if managed and provider == 'openrouter':
        monkeypatch.setattr(openrouter, 'BASE', base)
    elif provider == 'openrouter' and base is not None:
        real_urlopen = urllib_request.urlopen
        def local_urlopen(req, timeout):
            local = urllib_request.Request(base + '/chat/completions', data=req.data,
                                           headers=dict(req.header_items()), method='POST')
            return real_urlopen(local, timeout=timeout)
        monkeypatch.setattr(llm_client, 'open_remote_request', local_urlopen)
    connection = ProviderConnection(connection_id='paid', provider_kind=provider,
                                    default_model=model, secret_ref='fixture',
                                    base_url=base if provider in {'openai_compatible', 'ollama'} else None)
    connections = [connection]
    if paid_fallback_enabled:
        connections.append(ProviderConnection(connection_id='backup', provider_kind='openrouter',
                                              default_model='vendor/paid', secret_ref='fixture'))
    state = SimpleNamespace(prefs=AppPreferences(connections=connections, active_connection_id='paid'))
    runtime = CloudRuntime(tmp_path / 'app', state, key_reader or (lambda _connection: 'fixture-key'),
                           settings=CloudSettings(openrouter_modes={
                               'paid': 'free' if model.endswith(':free') else 'paid',
                               **({'backup': 'paid'} if paid_fallback_enabled else {})} if managed else {},
                               fallback_connection_id='backup' if paid_fallback_enabled else '',
                               paid_fallback_enabled=paid_fallback_enabled),
                           verify_route=verify_route)
    manager = JobManager(build_backend_runtime_config(app_data_dir=tmp_path / 'app',
                                                      cache_dir=tmp_path / 'cache', port=8767))
    message = {'rpc_id': 'paid-case', 'operation': 'completion', 'provider': provider,
               'model': model, 'prompt': 'fixture Tutor prompt', 'timeout': 240,
               'json_object': True, 'tutor_request': True, 'max_output_tokens': 16384}
    alive = {'value': True}
    process = mock.Mock()
    process.is_alive.side_effect = lambda: alive['value']
    channel = mock.Mock()
    channel.poll.return_value = True
    channel.recv.return_value = message
    channel.send.side_effect = lambda _reply: alive.update(value=False)
    manager._serve_cloud(process, channel, runtime, Event())
    return channel.send.call_args.args[0]


def worker_report(tmp_path, monkeypatch, reply, *, provider='openrouter', model='vendor/paid', language='en',
                  lost_reply=False, billable_fallback_authorized=False, credentials=None):
    import assess_speaking
    from tests.test_tutor import TRANSCRIPT
    asr = {'text': TRANSCRIPT, 'detected_language': 'en', 'language_probability': .99,
           'compute_type_used': 'fixture', 'compute_fallback_used': False,
           'words': [{'text': word, 't0': i, 't1': i + 1} for i, word in enumerate(TRANSCRIPT.split())]}
    job = tmp_path / 'job.json'
    _write_json(job, {'assessment_id': 'paid-case', 'status': 'queued'})
    if credentials is None:
        credentials = mock.Mock()
        credentials.poll.return_value = not lost_reply
        if not lost_reply:
            credentials.recv.side_effect = lambda: {**reply, 'rpc_id': credentials.send.call_args.args[0]['rpc_id']}
    def execute(_request, **_kwargs):
        with mock.patch.object(assess_speaking, 'load_audio_features',
                               return_value={'duration_sec': 90.0, 'pauses': []}):
            output = assess_speaking.run_assessment(Path('synthetic.wav'), provider=provider,
                llm_model=model, asr_provider='groq', cloud_asr=lambda: asr,
                cloud_broker=True, expected_language='en', feedback_language=language, min_word_count=1)
        return AssessmentRunResult(meta={}, output=output, stdout_json='{}', report=output['report'],
                                   report_path=None, saved_payload=output)
    monkeypatch.setattr('app_backend.jobs.validate_audio_duration', lambda _, *, input_method: None)
    monkeypatch.setattr('app_backend.jobs.execute_assessment_run', execute)
    _job_worker(str(job), {'cloud_broker': True, 'asr_provider': 'groq', 'whisper': 'tiny',
        'provider': provider, 'llm_model': model, 'theme': 'travel', 'task_family': 'generic',
        'speaker_id': 'test', 'target_duration_sec': 90, 'log_dir': str(tmp_path),
        'input_method': 'record', 'billable_fallback_authorized': billable_fallback_authorized},
        str(tmp_path / 'take.wav'), credentials)
    saved = _read_json(job)
    assert saved['status'] == 'completed', saved.get('error')
    if lost_reply:
        assert credentials.send.call_count == 1
    return saved['payload']['report']


@pytest.mark.parametrize(('route', 'provider', 'model', 'outcomes', 'posts_expected', 'paid_warning'), [
    ('local-compatible', 'openai_compatible', 'vendor/paid', ('valid',), 1, False),
    ('local-compatible', 'openai_compatible', 'vendor/paid', ('invalid', 'valid'), 2, False),
    ('remote-compatible', 'openai_compatible', 'vendor/paid', ('invalid', 'valid'), 1, True),
    ('free-to-paid-backup', 'openrouter', 'vendor/free:free', ('http_429', 'invalid'), 2, True),
    ('local-compatible', 'openai_compatible', 'vendor/paid', ('not_json',), 1, False),
    ('remote-compatible', 'openai_compatible', 'vendor/paid', ('not_json',), 1, True),
])
def test_brokered_tutor_uses_actual_destination_billability(
        tmp_path, monkeypatch, route, provider, model, outcomes, posts_expected, paid_warning):
    import app_core.openrouter_cloud as openrouter
    from app_core.tutor_billing import is_local_tutor_endpoint

    monkeypatch.setenv('VOSTAVO_DEV_LOCAL_TUTOR', '1')
    with provider_server(outcomes, None) as (base, posts):
        if route == 'remote-compatible':
            # The localhost fixture stands in for a remote compatible server.
            monkeypatch.setattr('app_core.tutor_billing.is_local_tutor_endpoint', lambda _endpoint: False)
        else:
            assert is_local_tutor_endpoint(base)
        if provider == 'openrouter':
            monkeypatch.setattr(openrouter, 'BASE', base)
        primary = ProviderConnection(connection_id='primary', provider_kind=provider, default_model=model,
                                     base_url=base if provider == 'openai_compatible' else None,
                                     secret_ref='fixture')
        connections = [primary]
        if route == 'free-to-paid-backup':
            connections.append(ProviderConnection(connection_id='backup', provider_kind='openrouter',
                                                  default_model='vendor/paid', secret_ref='fixture'))
        settings = CloudSettings(openrouter_modes={
            'primary': 'free', 'backup': 'paid'} if route == 'free-to-paid-backup' else {},
            fallback_connection_id='backup' if route == 'free-to-paid-backup' else '',
            paid_fallback_enabled=route == 'free-to-paid-backup')
        state = SimpleNamespace(prefs=AppPreferences(connections=connections, active_connection_id='primary'))
        runtime = CloudRuntime(tmp_path / 'app', state, lambda _connection: 'fixture-key', settings=settings)
        manager = JobManager(build_backend_runtime_config(app_data_dir=tmp_path / 'app',
                                                          cache_dir=tmp_path / 'cache', port=8767))
        worker_channel, broker_channel = Pipe()
        alive = Event()
        alive.set()
        process = mock.Mock()
        process.is_alive.side_effect = alive.is_set
        broker = Thread(target=manager._serve_cloud, args=(process, broker_channel, runtime, Event()), daemon=True)
        broker.start()
        try:
            report = worker_report(tmp_path, monkeypatch, None, credentials=worker_channel,
                                   provider=provider, model=model,
                                   billable_fallback_authorized=route == 'free-to-paid-backup')
        finally:
            alive.clear()
            worker_channel.close()
            broker.join(2)
            broker_channel.close()
        assert not broker.is_alive()

    assert len(posts) == posts_expected
    if outcomes[0] == 'not_json':
        assert ('charge may be unknown' in ' '.join(report['errors']).lower()) is paid_warning
        if not paid_warning:
            assert report['input']['cloud_routes'] == []  # No extra error route changes the signature.
    else:
        assert ('paid_tutor_invalid_answer' in report['warnings']) is paid_warning
        assert report['input']['cloud_routes'][-1]['tutor_may_bill'] is paid_warning
    if outcomes == ('valid',):
        from copy import deepcopy
        from assessment_runtime.runner import AssessmentRunRequest, _build_meta
        without_transport_fact = deepcopy(report)
        for item in without_transport_fact['input']['cloud_routes']:
            item.pop('tutor_may_bill', None)
        request = AssessmentRunRequest(audio=Path('synthetic.wav'), provider=provider, llm_model=model,
                                       asr_provider='groq', expected_language='en', feedback_language='en',
                                       target_cefr='B1')
        actual = _build_meta(request=request, report=report, timestamp='2027-01-01T00:00:00Z')['practice']
        original = _build_meta(request=request, report=without_transport_fact,
                               timestamp='2027-01-01T00:00:00Z')['practice']
        assert actual['analysis_signature'] == original['analysis_signature']
        assert actual == original  # comparisonKey sees the same practice inputs.


def _brokered_cutoff_report(tmp_path, monkeypatch, outcomes, *, model='vendor/free:free',
                            paid_backup=False, language='en'):
    import app_core.openrouter_cloud as openrouter

    with provider_server(outcomes, None) as (base, posts):
        monkeypatch.setattr(openrouter, 'BASE', base)
        primary = ProviderConnection(connection_id='primary', provider_kind='openrouter',
                                     default_model=model, secret_ref='fixture')
        connections = [primary]
        if paid_backup:
            connections.append(ProviderConnection(connection_id='backup', provider_kind='openrouter',
                                                  default_model='vendor/paid', secret_ref='fixture'))
        settings = CloudSettings(openrouter_modes={
            'primary': 'free' if model.endswith(':free') else 'paid',
            **({'backup': 'paid'} if paid_backup else {})},
            fallback_connection_id='backup' if paid_backup else '', paid_fallback_enabled=paid_backup)
        state = SimpleNamespace(prefs=AppPreferences(connections=connections, active_connection_id='primary'))
        runtime = CloudRuntime(tmp_path / 'app', state, lambda _connection: 'fixture-key', settings=settings)
        manager = JobManager(build_backend_runtime_config(app_data_dir=tmp_path / 'app',
                                                          cache_dir=tmp_path / 'cache', port=8767))
        worker_channel, broker_channel = Pipe()
        alive = Event()
        alive.set()
        process = mock.Mock()
        process.is_alive.side_effect = alive.is_set
        broker = Thread(target=manager._serve_cloud, args=(process, broker_channel, runtime, Event()), daemon=True)
        broker.start()
        try:
            report = worker_report(tmp_path, monkeypatch, None, credentials=worker_channel,
                                   provider='openrouter', model=model, language=language,
                                   billable_fallback_authorized=paid_backup)
        finally:
            alive.clear()
            worker_channel.close()
            broker.join(2)
            broker_channel.close()
        assert not broker.is_alive()
        return report, list(posts)


@pytest.mark.parametrize('language', ['en', 'it'])
@pytest.mark.parametrize(('case', 'model', 'outcomes', 'backup', 'calls', 'paid_calls', 'warning'), [
    ('free-repair', 'vendor/free:free', ('cutoff', 'valid'), False, 2, 0, False),
    ('free-twice', 'vendor/free:free', ('cutoff', 'cutoff'), False, 2, 0, True),
    ('free-then-paid-fallback', 'vendor/free:free', ('cutoff', 'http_429', 'valid'), True, 3, 1, False),
    ('free-no-backup', 'vendor/free:free', ('cutoff', 'http_429'), False, 2, 0, True),
    ('paid-cutoff', 'vendor/paid', ('cutoff',), False, 1, 1, True),
])
def test_real_broker_cutoff_repair_is_bounded(tmp_path, monkeypatch, language, case, model,
                                             outcomes, backup, calls, paid_calls, warning):
    report, posts = _brokered_cutoff_report(tmp_path, monkeypatch, outcomes, model=model,
                                           paid_backup=backup, language=language)
    assert len(posts) == calls, case
    assert sum(post['model'] == 'vendor/paid' for post in posts) == paid_calls
    assert all(post['max_tokens'] == (16384 if post['model'] == 'vendor/paid' else 8192)
               for post in posts)
    assert ('llm_unavailable' in report['warnings'] or 'paid_tutor_output_limit' in report['warnings']) is warning
    if model.endswith(':free') and not paid_calls:
        assert 'charge' not in ' '.join(report['errors']).lower()
    if case == 'free-twice':
        assert report['errors'] == [
            'Tutor feedback was truncated before it was complete. The recording and transcript are saved.']
        assert report['input']['cloud_routes'] == []
    if case == 'paid-cutoff':
        assert 'paid_tutor_output_limit' in report['warnings']


def test_free_broker_cutoff_repair_keeps_one_call_comparison_identity(tmp_path, monkeypatch):
    from assessment_runtime.runner import AssessmentRunRequest, _build_meta

    reports = []
    for name, outcomes in (('direct', ('valid',)), ('repaired', ('cutoff', 'valid'))):
        report, posts = _brokered_cutoff_report(tmp_path / name, monkeypatch, outcomes)
        assert len(posts) == len(outcomes)
        reports.append(report)
    request = AssessmentRunRequest(audio=Path('synthetic.wav'), provider='openrouter',
                                   llm_model='vendor/free:free', asr_provider='groq',
                                   expected_language='en', feedback_language='en', target_cefr='B1')
    contexts = [_build_meta(request=request, report=report, timestamp='2027-01-01T00:00:00Z')['practice']
                for report in reports]
    assert len(reports[0]['input']['cloud_routes']) == len(reports[1]['input']['cloud_routes']) == 1
    assert contexts[0]['analysis_signature'] == contexts[1]['analysis_signature']
    assert contexts[0] == contexts[1]  # The fields used by comparisonKey are identical.


@pytest.mark.parametrize('managed', [True, False], ids=['managed', 'manual-broker'])
@pytest.mark.parametrize(('outcome', 'cost', 'warning', 'charged'), [
    ('empty', .014, 'paid_tutor_invalid_answer', True),
    ('empty', None, 'paid_tutor_invalid_answer', False),
    ('cutoff', .014, 'paid_tutor_output_limit', True),
    ('cutoff', 0, 'paid_tutor_output_limit', False),
    ('cutoff', None, 'paid_tutor_output_limit', False),
    ('refusal', .014, 'llm_unavailable', True),
    ('missing', .014, 'llm_unavailable', True),
    ('invalid', .014, 'paid_tutor_invalid_answer', True),
    ('invalid', None, 'paid_tutor_invalid_answer', False),
    ('not_json', None, 'llm_unavailable', False),
    ('disconnect', None, 'llm_unavailable', False),
    ('format_400', None, 'paid_tutor_format_unsupported', False),
    ('format_404', None, 'paid_tutor_format_unsupported', False),
    ('format_400', .014, 'llm_unavailable', True),
    ('format_404', .014, 'llm_unavailable', True),
    ('http_401', None, 'llm_unavailable', False),
    ('http_400', 0, 'llm_unavailable', False),
    ('http_401', .014, 'llm_unavailable', True),
    ('http_402', None, 'llm_unavailable', False),
    ('http_403', None, 'llm_unavailable', False),
    ('http_403', .014, 'llm_unavailable', True),
    ('http_429', None, 'llm_unavailable', False),
    ('http_500', None, 'llm_unavailable', False),
    ('http_502', None, 'llm_unavailable', False),
])
def test_paid_outcome_reaches_worker_once(tmp_path, monkeypatch, managed, outcome, cost, warning, charged):
    with provider_server(outcome, cost) as (base, posts):
        reply = broker_reply(tmp_path, monkeypatch, base, managed)
        report = worker_report(tmp_path, monkeypatch, reply)
    assert len(posts) == 1
    assert warning in report['warnings']
    expected_type = (None if outcome == 'invalid' else
                     'paid_tutor_request_failed' if charged and outcome.startswith(('format_', 'http_')) else
                     'provider_rejected' if outcome.startswith('http_4') and not charged else
                     warning if warning.startswith('paid_tutor_') else
                     'paid_tutor_request_failed' if outcome in {'refusal', 'missing', 'not_json', 'disconnect', 'http_500', 'http_502'} else None)
    assert reply.get('error_type') == expected_type
    if expected_type == 'provider_rejected':
        assert reply['status'] == int(outcome.removeprefix('http_'))
    routes = report['input']['cloud_routes']
    charged_routes = [route for route in routes if route.get('failure')]
    if outcome.startswith('format_') and not charged:
        assert charged_routes[-1] == {
            'provider': 'openrouter', 'model': 'vendor/paid', 'connection_id': 'paid',
            'cost_usd': 0, 'request_sent': True, 'failure': 'paid_tutor_format_unsupported'}
        charged_routes = []
    if charged or (outcome in {'empty', 'cutoff', 'invalid', 'not_json', 'disconnect', 'http_500', 'http_502'}):
        assert charged_routes[-1]['cost_usd'] == cost
    else:
        assert not charged_routes
    if managed:
        assert SpendingLedger(tmp_path / 'app').summary()['spent_usd'] == (cost or 0)
    if outcome in {'refusal', 'missing', 'not_json', 'disconnect', 'http_500', 'http_502'}:
        errors = ' '.join(report['errors'])
        assert ('reported a charge' in errors) is charged
        assert ('charge may be unknown' in errors) is not charged


@pytest.mark.parametrize('managed', [True, False], ids=['managed', 'manual-broker'])
@pytest.mark.parametrize('language', ['en', 'it'])
@pytest.mark.parametrize(('outcome', 'warning'), [
    ('empty', 'paid_tutor_invalid_answer'),
    ('refusal', 'llm_unavailable'),
    ('missing', 'llm_unavailable'),
    ('http_500', 'llm_unavailable'),
])
def test_reported_zero_cost_reaches_worker_without_another_send(
        tmp_path, monkeypatch, managed, language, outcome, warning):
    with provider_server(outcome, 0) as (base, posts):
        reply = broker_reply(tmp_path, monkeypatch, base, managed)
        report = worker_report(tmp_path, monkeypatch, reply, language=language)
    assert len(posts) == 1
    assert reply['cost_usd'] == 0
    assert reply['error_type'] == (
        'paid_tutor_invalid_answer' if outcome == 'empty' else 'paid_tutor_request_failed')
    assert warning in report['warnings']
    assert 'reported no charge' in ' '.join(report['errors']).lower()
    assert 'charge may be unknown' not in ' '.join(report['errors']).lower()
    assert report['input']['cloud_routes'][-1]['cost_usd'] == 0
    if managed:
        assert SpendingLedger(tmp_path / 'app').summary()['spent_usd'] == 0


@pytest.mark.parametrize(('outcome', 'cost', 'warning'), [
    ('empty', 0, 'paid_tutor_invalid_answer'),
    ('http_500', 0, 'llm_unavailable'),
    ('http_500', .014, 'llm_unavailable'),
])
def test_remote_compatible_cost_reaches_direct_and_broker_report(tmp_path, monkeypatch, outcome, cost, warning):
    from assessment_runtime.llm_client import generate_tutor
    # The local HTTP fixture stands in for a remote compatible endpoint.
    monkeypatch.setattr('app_core.tutor_billing.is_local_tutor_endpoint', lambda _endpoint: False)
    with provider_server(outcome, cost) as (base, posts):
        with pytest.raises(Exception) as direct:
            generate_tutor('openai_compatible', 'vendor/paid', 'Tutor', transcript='A short answer.',
                           base_url=base, api_key='fixture-key', max_validation_retries=1)
        reply = broker_reply(tmp_path, monkeypatch, base, False, provider='openai_compatible')
        report = worker_report(tmp_path, monkeypatch, reply, provider='openai_compatible')
    assert len(posts) == 2
    assert direct.value.cost_usd == cost
    assert reply['cost_usd'] == cost
    assert warning in report['warnings']
    assert report['input']['cloud_routes'][-1]['cost_usd'] == cost
    expected = 'reported no charge' if cost == 0 else 'reported a charge'
    assert expected in str(direct.value).lower() or (outcome == 'empty' and cost > 0)
    assert expected in ' '.join(report['errors']).lower() or (outcome == 'empty' and cost > 0)


@pytest.mark.parametrize('cost', [None, 0, .014], ids=['unknown', 'zero', 'positive'])
@pytest.mark.parametrize(('outcome', 'status'), [
    ('ollama_context_400', 400), ('model_code_404', 404), ('invalid', None),
])
def test_remote_compatible_refusal_and_invalid_cost_survives_direct_and_broker(
        tmp_path, monkeypatch, outcome, status, cost):
    from assessment_runtime.llm_client import LLMClientError, _chat_completion, generate_tutor

    # Loopback is only the HTTP fixture; the selected Tutor endpoint is remote.
    monkeypatch.setattr('app_core.tutor_billing.is_local_tutor_endpoint', lambda _endpoint: False)
    with provider_server(outcome, cost) as (base, posts):
        if status is not None:
            with pytest.raises(LLMClientError) as transport:
                _chat_completion('openai_compatible', 'vendor/paid', 'Tutor', 10, None,
                                 api_key='fixture-key', base_url=base, tutor_request=True)
            assert transport.value.status == status
            assert transport.value.cost_usd == cost
        with pytest.raises(LLMClientError) as direct:
            generate_tutor('openai_compatible', 'vendor/paid', 'Tutor', transcript='A short answer.',
                           base_url=base, api_key='fixture-key')
        reply = broker_reply(tmp_path, monkeypatch, base, False, provider='openai_compatible')
        report = worker_report(tmp_path, monkeypatch, reply, provider='openai_compatible')
    assert len(posts) == (3 if status is not None else 2)
    assert direct.value.cost_usd == cost
    assert (reply.get('value') or reply).get('cost_usd') == cost
    if status is not None:
        expected_type = ('paid_tutor_request_failed' if cost is not None and cost > 0 else
                         'ollama_context_too_long' if status == 400 else 'provider_rejected')
        assert reply['error_type'] == expected_type
    errors = ' '.join(report['errors']).lower()
    if cost is not None and cost > 0:
        assert report['input']['cloud_routes'][-1]['cost_usd'] == cost
        expected_warning = 'llm_unavailable' if status is not None else 'paid_tutor_invalid_answer'
        assert expected_warning in report['warnings']
        if status is not None:
            assert f'reported a charge of ${cost:g}' in errors
    elif status == 400:
        assert 'llm_context_too_long' in report['warnings']
        assert 'charge may be unknown' not in errors
    elif status == 404:
        assert 'model was not found' in errors
        assert 'charge may be unknown' not in errors
        assert 'reported a charge' not in errors
    else:
        assert 'paid_tutor_invalid_answer' in report['warnings']
    if cost == 0 and status is None:
        assert 'reported no charge' in errors


@pytest.mark.parametrize('outcome', ['empty', 'cutoff'])
def test_synthesized_groq_failure_names_destination(tmp_path, monkeypatch, outcome):
    import assessment_runtime.responses_client as responses_client
    choices = [{'message': {'content': None}, 'finish_reason': 'length' if outcome == 'cutoff' else 'stop'}]
    sdk = mock.MagicMock()
    sdk.__enter__.return_value = sdk
    sdk.chat.completions.create.return_value.model_dump.return_value = {'choices': choices}
    with mock.patch.object(responses_client, 'OpenAI', return_value=sdk), \
         mock.patch.object(responses_client, 'DefaultHttpxClient'):
        reply = broker_reply(tmp_path, monkeypatch, None, False, provider='groq', model='fixture-model')
    assert sdk.chat.completions.create.call_count == 1
    assert reply['error_type'] == 'paid_tutor_request_failed'
    assert (reply['provider'], reply['model']) == ('groq', 'fixture-model')


def test_real_ollama_context_refusal_keeps_shorter_recording_help(tmp_path, monkeypatch):
    from assessment_runtime.llm_client import _chat_completion, OllamaContextTooLongError
    with provider_server('ollama_context_400', None) as (base, posts):
        with pytest.raises(OllamaContextTooLongError):
            _chat_completion('ollama', 'fixture', 'Tutor', 10, None, base_url=base,
                             native_context_size=8192, tutor_request=True)
        reply = broker_reply(tmp_path, monkeypatch, base, False, provider='ollama', model='fixture')
        report = worker_report(tmp_path, monkeypatch, reply, provider='ollama', model='fixture')
    assert len(posts) == 2
    assert reply['error_type'] == 'ollama_context_too_long'
    assert 'llm_context_too_long' in report['warnings']
    assert 'shorter recording' in ' '.join(report['errors']).lower()


@pytest.mark.parametrize(('provider', 'outcome', 'model_missing'), [
    ('ollama', 'model_missing_404', True),
    ('openai_compatible', 'model_code_404', True),
    ('openai_compatible', 'model_code_400', True),
    ('ollama', 'http_404', False),
])
def test_real_model_refusal_is_safe_and_specific(provider, outcome, model_missing):
    from assessment_runtime.llm_client import LLMClientError, test_connection
    with provider_server(outcome, None) as (base, posts):
        with pytest.raises(LLMClientError) as failure:
            test_connection(provider=provider, model='fixture', base_url=base)
    assert len(posts) == 1
    assert ('model was not found' in str(failure.value).lower()) is model_missing
    assert 'model_not_found' not in str(failure.value)
    assert 'fixture rejection' not in str(failure.value)


@pytest.mark.parametrize('billable_fallback_authorized', [False, True])
def test_lost_free_broker_reply_only_warns_of_charge_when_paid_fallback_authorized(
        tmp_path, monkeypatch, billable_fallback_authorized):
    report = worker_report(tmp_path, monkeypatch, None, model='vendor/free:free', lost_reply=True,
                           billable_fallback_authorized=billable_fallback_authorized)
    errors = ' '.join(report['errors']).lower()
    assert ('charge may be unknown' in errors) is billable_fallback_authorized
    if billable_fallback_authorized:
        route = report['input']['cloud_routes'][-1]
        assert route['failure'] == 'llm_unavailable'
        assert route['cost_usd'] is None
        assert 'provider' not in route and 'model' not in route


def test_lost_paid_primary_reply_keeps_its_destination(tmp_path, monkeypatch):
    report = worker_report(tmp_path, monkeypatch, None, lost_reply=True)
    assert 'charge may be unknown' in ' '.join(report['errors']).lower()
    route = report['input']['cloud_routes'][-1]
    assert (route['provider'], route['model']) == ('openrouter', 'vendor/paid')


@pytest.mark.parametrize('paid_fallback_enabled', [False, True])
@pytest.mark.parametrize('outcome', ['http_500', 'http_502', 'empty', 'cutoff', 'disconnect', 'refusal'])
def test_answered_free_primary_failure_never_claims_a_charge(
        tmp_path, monkeypatch, paid_fallback_enabled, outcome):
    with provider_server(outcome, None) as (base, posts):
        reply = broker_reply(tmp_path, monkeypatch, base, True, model='vendor/free:free',
                             paid_fallback_enabled=paid_fallback_enabled)
        report = worker_report(tmp_path, monkeypatch, reply, model='vendor/free:free',
                               billable_fallback_authorized=paid_fallback_enabled)
    assert len(posts) == 1, (reply, report['errors'])
    assert 'charge may be unknown' not in ' '.join(report['errors']).lower()
    assert 'reported a charge' not in ' '.join(report['errors']).lower()
    assert not any(route.get('failure') == 'llm_unavailable' and route.get('model') == 'vendor/paid'
                   for route in report['input']['cloud_routes'])


@pytest.mark.parametrize('provider', ['xai', 'groq'])
@pytest.mark.parametrize(('failure', 'warning'), [
    ('PaidTutorInvalidAnswerError', 'paid_tutor_invalid_answer'),
    ('PaidTutorOutputLimitError', 'paid_tutor_output_limit'),
    ('PaidTutorRequestError', 'llm_unavailable'),
])
def test_direct_paid_failure_record_names_selected_provider(tmp_path, monkeypatch, provider, failure, warning):
    import assess_speaking
    from assessment_runtime import llm_client
    from tests.test_tutor import TRANSCRIPT
    asr = {'text': TRANSCRIPT, 'detected_language': 'en', 'language_probability': .99,
           'compute_type_used': 'fixture', 'compute_fallback_used': False,
           'words': [{'text': word, 't0': i, 't1': i + 1} for i, word in enumerate(TRANSCRIPT.split())]}
    audio = tmp_path / 'take.wav'
    audio.write_bytes(b'fixture audio')
    monkeypatch.setattr(assess_speaking, 'load_audio_features',
                        lambda _audio, **_kwargs: {'duration_sec': 90.0, 'pauses': []})
    with mock.patch.object(assess_speaking, 'generate_tutor',
                           side_effect=getattr(llm_client, failure)(.014)):
        output = assess_speaking.run_assessment(audio, provider=provider,
            llm_model='fixture-model', llm_api_key='fixture-key', asr_provider='groq',
            cloud_asr=lambda: asr, expected_language='en', feedback_language='en',
            min_word_count=1, stage_cache_dir=tmp_path / 'stages')
    report = output['report']
    assert warning in report['warnings']
    assert report['input']['cloud_routes'][-1]['provider'] == provider
    assert report['input']['cloud_routes'][-1]['model'] == 'fixture-model'


@pytest.mark.parametrize(('outcome', 'cost', 'error_type'), [
    ('empty', .014, 'PaidTutorInvalidAnswerError'),
    ('empty', 0, 'PaidTutorInvalidAnswerError'),
    ('empty', None, 'PaidTutorInvalidAnswerError'),
    ('cutoff', .014, 'PaidTutorOutputLimitError'),
    ('cutoff', 0, 'PaidTutorOutputLimitError'),
    ('cutoff', None, 'PaidTutorOutputLimitError'),
    ('refusal', .014, 'PaidTutorRequestError'),
    ('refusal', 0, 'PaidTutorRequestError'),
    ('missing', .014, 'PaidTutorRequestError'),
    ('missing', 0, 'PaidTutorRequestError'),
    ('invalid', .014, 'PaidTutorInvalidAnswerError'),
    ('invalid', None, 'PaidTutorInvalidAnswerError'),
    ('not_json', None, 'PaidTutorRequestError'),
    ('disconnect', None, 'PaidTutorRequestError'),
    ('format_400', None, 'PaidTutorFormatError'),
    ('format_404', None, 'PaidTutorFormatError'),
    ('format_400', .014, 'PaidTutorRequestError'),
    ('format_404', .014, 'PaidTutorRequestError'),
    ('http_401', None, 'LLMClientError'),
    ('http_400', 0, 'LLMClientError'),
    ('http_401', .014, 'PaidTutorRequestError'),
    ('http_402', None, 'LLMClientError'),
    ('http_403', None, 'LLMClientError'),
    ('http_403', .014, 'PaidTutorRequestError'),
    ('http_429', None, 'LLMClientError'),
    ('http_500', None, 'PaidTutorRequestError'),
    ('http_500', 0, 'PaidTutorRequestError'),
    ('http_502', None, 'PaidTutorRequestError'),
])
def test_direct_manual_paid_outcome_uses_one_post(outcome, cost, error_type):
    from assessment_runtime.llm_client import generate_tutor
    from assessment_runtime.cloud_transport import provenance
    token = provenance.set([])
    try:
        with provider_server(outcome, cost) as (base, posts):
            with pytest.raises(Exception) as failure:
                generate_tutor('openrouter', 'vendor/paid', 'Tutor', transcript='A short answer.',
                               base_url=base, api_key='fixture-key', max_validation_retries=1)
    finally:
        provenance.reset(token)
    assert type(failure.value).__name__ == error_type
    if error_type.startswith('PaidTutor'):
        assert getattr(failure.value, 'cost_usd', None) == cost
        if cost == 0 and outcome != 'cutoff':
            assert 'reported no charge' in str(failure.value)
    assert len(posts) == 1


@pytest.mark.parametrize(('provider', 'language'), [('groq', 'en'), ('xai', 'it')])
@pytest.mark.parametrize(('outcome', 'charged', 'expected_text'), [
    ('no_key', False, 'Connect your account'),
    ('offline', False, 'could not be reached'),
    ('http_400', False, 'selected model'),
    ('http_404', False, 'selected model'),
    ('http_422', False, 'selected model'),
    ('http_401', False, 'Reconnect your account'),
    ('http_429', False, ''),
    ('http_500', True, 'charge may be unknown'),
])
def test_sdk_dispatch_outcomes_direct_and_broker(tmp_path, monkeypatch, provider, language,
                                                 outcome, charged, expected_text):
    from assessment_runtime.llm_client import generate_tutor, PaidTutorRequestError
    request = httpx.Request('POST', 'https://fixture.invalid')
    errors = {
        400: openai.BadRequestError,
        401: openai.AuthenticationError,
        404: openai.NotFoundError,
        422: openai.UnprocessableEntityError,
        429: openai.RateLimitError,
        500: openai.InternalServerError,
    }
    sdk = mock.MagicMock()
    sdk.__enter__.return_value = sdk
    if outcome == 'offline':
        failure = openai.APIConnectionError(request=request)
        failure.__cause__ = httpx.ConnectError('offline')
    elif outcome.startswith('http_'):
        status = int(outcome.removeprefix('http_'))
        failure = errors[status]('fixture error', response=httpx.Response(status, request=request), body=None)
    else:
        failure = None
    sdk.chat.completions.create.side_effect = failure
    sdk.responses.create.side_effect = failure
    key = '' if outcome == 'no_key' else 'fixture-key'
    with mock.patch('assessment_runtime.responses_client.OpenAI', return_value=sdk), \
         mock.patch('assessment_runtime.responses_client.DefaultHttpxClient'):
        with pytest.raises(Exception) as direct:
            generate_tutor(provider, 'fixture-model', 'Tutor', transcript='A short answer.', api_key=key)
        reply = broker_reply(tmp_path, monkeypatch, None, False, provider=provider,
                             model='fixture-model', key_reader=lambda _connection: key)
        report = worker_report(tmp_path, monkeypatch, reply, provider=provider,
                               model='fixture-model', language=language)
    assert isinstance(direct.value, PaidTutorRequestError) is charged
    if expected_text:
        assert expected_text.lower() in str(direct.value).lower()
    assert reply['error_type'] == ('paid_tutor_request_failed' if charged else 'provider_rejected')
    assert ('charge may be unknown' in ' '.join(report['errors'])) is charged
    assert ('reported a charge' in ' '.join(report['errors'])) is False
    calls = sdk.chat.completions.create.call_count if provider == 'groq' else sdk.responses.create.call_count
    assert calls == (0 if outcome == 'no_key' else 2)


@pytest.mark.parametrize('language', ['en', 'it'])
@pytest.mark.parametrize('outcome', ['key_read_failed', 'account_changed'])
def test_broker_preflight_failure_keeps_its_help_without_claiming_a_charge(tmp_path, monkeypatch,
                                                                           language, outcome):
    from app_core.cloud_policy import CloudPolicyError
    def failed():
        raise CloudPolicyError('The selected account changed. Review the connection.')
    key_reader = (lambda _connection: failed()) if outcome == 'key_read_failed' else None
    verify_route = failed if outcome == 'account_changed' else lambda: None
    reply = broker_reply(tmp_path, monkeypatch, None, False, key_reader=key_reader,
                         verify_route=verify_route)
    report = worker_report(tmp_path, monkeypatch, reply, language=language)
    assert reply['error_type'] == 'provider_rejected'
    assert reply['not_sent'] is True
    assert 'selected account changed' in reply['error']
    assert 'charge may be unknown' not in ' '.join(report['errors'])


def test_direct_openrouter_key_read_failure_does_not_claim_a_charge():
    from assessment_runtime.cloud_transport import before_send
    from assessment_runtime.llm_client import generate_tutor, LLMClientError
    def failed():
        raise LLMClientError('The account session ended. Reconnect your account.')
    token = before_send.set(failed)
    try:
        with pytest.raises(LLMClientError, match='session ended') as caught:
            generate_tutor('openrouter', 'vendor/paid', 'Tutor', transcript='A short answer.',
                           api_key='fixture-key')
    finally:
        before_send.reset(token)
    assert type(caught.value) is LLMClientError


def test_direct_openrouter_missing_key_stops_before_a_paid_send():
    from assessment_runtime.llm_client import generate_tutor, LLMClientError
    with pytest.raises(LLMClientError, match='OPENROUTER_API_KEY is not set') as caught:
        generate_tutor('openrouter', 'vendor/paid', 'Tutor', transcript='A short answer.', api_key='')
    assert type(caught.value) is LLMClientError


def test_worker_broker_hook_refuses_before_submitting_an_rpc():
    from assessment_runtime.cloud_transport import completion
    from assessment_runtime.llm_client import generate_tutor, LLMClientError
    def refused(_message):
        raise LLMClientError('The selected account changed. Review the connection.')
    token = completion.set(refused)
    try:
        with pytest.raises(LLMClientError, match='selected account changed') as caught:
            generate_tutor('openrouter', 'vendor/paid', 'Tutor', transcript='A short answer.')
    finally:
        completion.reset(token)
    assert type(caught.value) is LLMClientError


def test_remote_rejection_does_not_expose_provider_body_direct_or_through_broker(tmp_path, monkeypatch):
    from assessment_runtime.llm_client import generate_tutor, LLMClientError
    with provider_server('html_400', None) as (base, posts):
        with pytest.raises(LLMClientError) as direct:
            generate_tutor('openai_compatible', 'remote-model', 'Tutor', transcript='A short answer.',
                           base_url=base, api_key='fixture-key')
        reply = broker_reply(tmp_path, monkeypatch, base, False, provider='openai_compatible',
                             model='remote-model')
    assert len(posts) == 2
    assert 'HTTP 400' in str(direct.value)
    assert 'provider-private-body' not in str(direct.value)
    assert reply['error_type'] == 'provider_rejected'
    assert 'provider-private-body' not in reply['error']
    assert 'HTTP 400' in reply['error']


@pytest.mark.parametrize(('provider', 'model', 'paid'), [
    ('openai_compatible', 'vendor/paid', True),
    ('openrouter', 'vendor/free:free', False),
])
def test_broker_redirect_stops_once_with_address_guidance(tmp_path, monkeypatch, provider, model, paid):
    from assessment_runtime.cloud_transport import mark_request_dispatched
    from assessment_runtime.llm_client import LLMClientError, REDIRECT_REFUSED_MESSAGE
    posts = []

    def redirected(*_args, **_kwargs):
        posts.append(True)
        mark_request_dispatched()
        raise LLMClientError(f'HTTP 307: {REDIRECT_REFUSED_MESSAGE}', status=307, safe_detail=True)

    monkeypatch.setattr('assessment_runtime.llm_client._post_json', redirected)
    reply = broker_reply(tmp_path, monkeypatch, 'https://api.example.test/v1', False,
                         provider=provider, model=model)
    assert len(posts) == 1
    assert 'Check the server address in Settings' in reply['error']
    assert (reply.get('error_type') == 'paid_tutor_request_failed') is paid
    if paid:
        assert reply['redirect_status'] == 307 and reply['cost_usd'] is None
        report = worker_report(tmp_path, monkeypatch, reply, provider=provider, model=model)
        assert 'Check the server address in Settings' in ' '.join(report['errors'])


def test_broker_converts_only_post_dispatch_policy_failure_to_unknown_charge(tmp_path, monkeypatch):
    from app_core.cloud_policy import CloudPolicyError
    from assessment_runtime.cloud_transport import mark_request_dispatched
    def failed_after_dispatch(_self, _connection, _message):
        mark_request_dispatched()
        raise CloudPolicyError('Provider settlement could not be verified.')
    monkeypatch.setattr(CloudRuntime, '_complete', failed_after_dispatch)
    reply = broker_reply(tmp_path, monkeypatch, None, False)
    assert reply['error_type'] == 'paid_tutor_request_failed'
    assert reply['error'] == 'Paid Tutor request failed; its charge may be unknown.'


@pytest.mark.parametrize('managed', [True, False], ids=['managed', 'manual-broker'])
def test_broker_timeout_after_send_keeps_paid_failure_and_destination(tmp_path, monkeypatch, managed):
    from assessment_runtime.cloud_transport import mark_request_dispatched
    from assessment_runtime.total_deadline import TotalDeadlineExceeded
    def timed_out(_call, _seconds):
        mark_request_dispatched()
        raise TotalDeadlineExceeded('provider deadline')
    with provider_server('empty', None) as (base, posts), \
         mock.patch('assessment_runtime.total_deadline.with_total_deadline', side_effect=timed_out):
        reply = broker_reply(tmp_path, monkeypatch, base, managed)
    assert not posts  # The mocked deadline represents the POST after dispatch.
    assert reply['error_type'] == 'paid_tutor_request_failed'
    assert reply['provider'] == 'openrouter'
    assert reply['model'] == 'vendor/paid'
    assert 'charge may be unknown' in reply['error']


@pytest.mark.parametrize('error_kind', ['policy', 'account', 'client'])
def test_broker_pre_dispatch_refusals_keep_original_guidance(tmp_path, monkeypatch, error_kind):
    from app_core.cloud_policy import CloudPolicyError
    from app_core.chatgpt_auth import ChatGPTAuthError
    from assessment_runtime.llm_client import LLMClientError
    errors = {'policy': CloudPolicyError, 'account': ChatGPTAuthError, 'client': LLMClientError}
    def failed_before_dispatch(_self, _connection, _message):
        raise errors[error_kind]('The selected account changed. Review the connection.')
    monkeypatch.setattr(CloudRuntime, '_complete', failed_before_dispatch)
    reply = broker_reply(tmp_path, monkeypatch, None, False)
    report = worker_report(tmp_path, monkeypatch, reply)
    assert reply['error_type'] == 'provider_rejected'
    assert reply['not_sent'] is True
    assert 'selected account changed' in reply['error']
    assert 'charge may be unknown' not in ' '.join(report['errors'])


@pytest.mark.parametrize(('outcome', 'error_text'), [
    ('empty', 'Chat completion returned no assistant text'),
    ('cutoff', 'Chat completion was truncated before a final answer'),
    ('http_401', 'HTTP 401'), ('http_403', 'HTTP 403'),
    ('http_502', 'HTTP 502'),
])
def test_connection_probe_uses_one_post_and_no_assessment_charge_message(outcome, error_text):
    from assessment_runtime.llm_client import LLMClientError, test_connection
    with provider_server(outcome, None) as (base, posts):
        if outcome == 'cutoff':
            result = test_connection(provider='openrouter', model='vendor/paid', base_url=base,
                                     api_key='fixture-key')
            assert result['ok'] and result['output_cutoff'] and result['content_preview'] == ''
        else:
            with pytest.raises(LLMClientError, match=error_text) as failure:
                test_connection(provider='openrouter', model='vendor/paid', base_url=base,
                                api_key='fixture-key')
            assert 'Tutor request failed' not in str(failure.value)
    assert len(posts) == 1
