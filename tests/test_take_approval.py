"""Saved-take approval uses local text and read-only price evidence."""
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Event
from unittest.mock import Mock
from unittest.mock import patch

import httpx
import pytest

from app_core.cloud_policy import CloudSettings, SpendingLedger, read_settings, write_settings
from app_core.openrouter_cloud import PAID_TUTOR_MODEL
from app_core.openrouter_cloud import quote_paid_tutor
from app_core.runtime_connections import serialize_connections
from app_core.tutor_billing import tutor_price_bound
from app_backend.take_dispatch import TakeDispatch
from app_backend.take_request import charge, route_endpoint, snapshot
from assessment_runtime.cloud_transport import take_dispatch
from assessment_runtime.theme_library import save_workspace_prefs
from test_cloud_plan import catalog, transport
from test_take_feedback import FEEDBACK, WORDS, api, configure, ctx, finish, set_text
from test_assessment_sharing import connection
from test_takes import IDENTITY, LOCAL, client, config, sample, save


def paid_take(api, monkeypatch, *, managed=True):
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture-key')
    monkeypatch.setattr('app_backend.app.get_secret', lambda _: 'fixture-key')
    configure(api, provider='openrouter', default_model=PAID_TUTOR_MODEL,
              base_url='https://openrouter.ai/api/v1', is_local=False, secret_ref='fixture-ref')
    write_settings(api.app.state.runtime_config.app_data.root,
                   CloudSettings(openrouter_modes={'primary': 'paid'} if managed else {}))


def price_server(monkeypatch, *, prompt='.000001', completion='.000002', remaining=5):
    calls = []

    def handler(req):
        calls.append((req.method, req.url.path, req.content))
        assert req.method == 'GET'
        if req.url.path.endswith('/models'):
            assert 'authorization' not in req.headers
            return httpx.Response(200, json=catalog(PAID_TUTOR_MODEL, prompt, completion))
        assert req.url.path.endswith('/key')
        assert req.headers['authorization'] == 'Bearer fixture-key'
        return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': remaining}})

    transport(monkeypatch, handler)
    return calls


@pytest.mark.parametrize('locale', ['en', 'it'])
def test_worker_sends_the_exact_previewed_and_priced_prompt(api, ctx, monkeypatch, locale):
    from multiprocessing import Pipe
    from threading import Event, Thread
    from app_backend.jobs import _job_worker, _read_json
    from app_backend.take_request import snapshot
    from assessment_runtime.take_transcript import transcript_record
    from test_assess_speaking import _sample_tutor

    record_path = api.app.state.takes.path(IDENTITY) / 'take.json'
    record = json.loads(record_path.read_text())
    record['context']['setup']['learningLanguage'] = locale
    record['context']['setup']['themeLabel'] = 'Città d’acqua “Venezia”'
    record['context']['uiLocale'] = locale
    record_path.write_text(json.dumps(record))
    transcript = ("I visited cafés and described the city with my friends. " if locale == 'en'
                  else "Ho visitato caffè e descritto la città con i miei amici. ") * 12
    words = [dict(text=word, t0=i * .5, t1=i * .5 + .4) for i, word in enumerate(transcript.split())]
    result = dict(text=transcript.strip(), detected_language=locale, language_probability=.99, words=words)
    stored = transcript_record(record['sha256'], locale, 'original-model', result)
    (record_path.parent / 'transcript.json').write_text(json.dumps(stored))
    errors = ['Last time: “però” was omitted.', 'Practise the quoted phrase “città”.']
    monkeypatch.setattr('assess_speaking.recent_recurring_errors', lambda *args, **kwargs: errors)
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    route = api.get('/v1/runtime/sharing', headers={'X-Vostavo-Audio-Route': 'local'}).json()
    with api.app.state.takes.using(IDENTITY) as audio:
        expected = snapshot(api.app.state.takes.read(IDENTITY), audio, route,
                            api.app.state.runtime_config.app_data.reports_dir)['_prompt']
    with patch('app_backend.take_request.quote_paid_tutor', wraps=quote_paid_tutor) as priced:
        preview = api.get(FEEDBACK).json()
    assert preview['status'] == 'approval_required' and preview['shared_text']['recent_errors'] == errors
    assert preview['shared_text']['theme'] == 'Città d’acqua “Venezia”'
    assert priced.call_args.kwargs['prompt'] == expected
    body = {'request_id': 'prompt-' + locale, 'fingerprint': preview['fingerprint'],
            'accepted_max_usd': preview['quote']['max_usd']}
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit:
        accepted = api.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')})
    assert accepted.status_code == 200, accepted.text
    job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    runtime = submit.call_args.kwargs['cloud_runtime']
    sent = []
    def recorder(connection, message):
        sent.append(message['prompt'])
        return {'text': json.dumps(_sample_tutor().to_dict()), 'provider': connection.provider_kind,
                'model': connection.default_model, 'cost_usd': .001}
    guard = TakeDispatch(Path(audio), accepted.json()['assessment_id'], worker, runtime)
    client_pipe, server_pipe = Pipe()
    with patch.object(runtime, '_complete', side_effect=recorder), \
            patch('assess_speaking.load_audio_features', return_value={'duration_sec': 90., 'pauses': []}):
        broker = Thread(target=manager._serve_cloud, args=(ctx.Process.return_value, server_pipe, runtime, Event(), guard), daemon=True)
        broker.start()
        try:
            _job_worker(job, worker, audio, client_pipe)
        finally:
            ctx.Process.return_value.is_alive.return_value = False
            client_pipe.close(); broker.join(2); server_pipe.close()
    assert not broker.is_alive()
    ctx.Process.return_value.is_alive.return_value = False
    assert sent == [expected]
    assert _read_json(Path(job))['status'] == 'completed'
    ctx.finish()


def fallback_take(api, monkeypatch):
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture-key')
    monkeypatch.setattr('app_backend.app.get_secret', lambda _: 'fixture-key')
    primary = connection(provider='openrouter', default_model='vendor/free:free',
                         base_url='https://openrouter.ai/api/v1', is_local=False, secret_ref='fixture-ref')
    backup = connection(provider='openrouter', connection_id='backup', default_model=PAID_TUTOR_MODEL,
                        base_url='https://openrouter.ai/api/v1', is_local=False, secret_ref='fixture-ref')
    save_workspace_prefs(api.app.state.runtime_config.app_data.reports_dir,
        {'provider': 'openrouter', 'active_connection_id': 'primary',
         'connections': serialize_connections([primary, backup])})
    write_settings(api.app.state.runtime_config.app_data.root, CloudSettings(
        openrouter_modes={'primary': 'free', 'backup': 'paid'},
        fallback_connection_id='backup', paid_fallback_enabled=True))


@pytest.mark.parametrize('total,ledger_amount,expected,possible', [
    (0, .03, 0, False), (.08, .03, .08, True), (None, .03, None, True),
])
def test_multiple_completions_keep_the_known_total(api, total, ledger_amount, expected, possible):
    root = api.app.state.runtime_config.app_data.root
    ledger = SpendingLedger(root)
    reservation, estimate = ledger.reserve_for_send(Decimal('.03'), 5, 'test')
    ledger.record_reply(reservation, estimate, ledger_amount)
    link = {'reservation_id': reservation, 'billable_sent': True}
    outcome = {'multiple_completions': True, 'cost_usd': total}
    charge(root, link, outcome)
    assert outcome.get('cost_usd') == expected
    assert outcome['may_have_charged'] is possible
    assert 'multiple_completions' not in outcome


@pytest.mark.parametrize('provider,model,url,expected', [
    ('openrouter', 'vendor/free:free', 'https://openrouter.ai/api/v1', 'no_charge'),
    ('chatgpt', 'account-model', 'https://api.openai.com/v1', 'no_charge'),
    ('ollama', 'model:cloud', 'https://ollama.com/api', 'no_charge'),
    ('groq', 'paid-model', 'https://api.groq.com/openai/v1', 'unknown'),
    ('xai', 'paid-model', 'https://api.x.ai/v1', 'unknown'),
    ('openai_compatible', 'paid-model', 'https://remote.example/v1', 'unknown'),
    ('openrouter', 'vendor/paid', 'https://openrouter.ai/api/v1', 'unknown'),
])
def test_unpriced_billable_tutors_never_get_an_invented_ceiling(provider, model, url, expected):
    assert tutor_price_bound(provider, model, url, '').status == expected


@pytest.mark.parametrize('provider,model,host,expected', [
    ('ollama', 'test-cloud', '::1', 'no_charge'),
    ('openai_compatible', 'vendor/paid', '2001:db8::1', 'unknown'),
])
def test_ipv6_destination_keeps_its_billing_locality(provider, model, host, expected):
    endpoint = route_endpoint(dict(provider=provider, model=model, host=host))
    assert endpoint == f'https://[{host}]'
    assert tutor_price_bound(provider, model, endpoint, '').status == expected


def test_existing_v5_post_cannot_send_external_tutor_without_approval(api, monkeypatch):
    paid_take(api, monkeypatch)
    calls = price_server(monkeypatch)
    preview = api.get(FEEDBACK)
    assert preview.status_code == 200
    data = preview.json()
    fixture = Path(__file__).parent / 'fixtures/take_feedback_approval_required.json'
    assert data == json.loads(fixture.read_text())
    assert data['status'] == 'approval_required'
    assert Decimal(data['quote']['max_usd']) > 0
    assert data['quote']['recipient'] == 'OpenRouter'
    assert data['shared_text']['transcript'].startswith('I travelled')
    assert data['shared_text']['theme'] == 'Trip'
    assert data['shared_text']['target_cefr'] == 'B2'
    assert data['shared_text']['target_duration_sec'] == 90
    assert 'exercise' not in data['shared_text']
    assert all(method == 'GET' and not body for method, _, body in calls)
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        denied = api.post(FEEDBACK, json={'request_id': 'old-ui', 'fingerprint': data['fingerprint']})
        assert denied.status_code == 409
        submit.assert_not_called()
    assert not list(SpendingLedger(api.app.state.runtime_config.app_data.root)._read()['requests'].values())


@pytest.mark.parametrize('dispatched_field,earlier_unknown', [(True, False), (False, True)])
def test_priced_preview_distinguishes_unsent_from_legacy_interruption(api, monkeypatch, dispatched_field, earlier_unknown):
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    first = api.get(FEEDBACK).json()
    link = dict(take_id=IDENTITY, assessment_id='asmt_' + 'a' * 32, request_id='old-request',
                fingerprint=first['fingerprint'], outcome={'status': 'interrupted'}, billable_sent=False)
    if dispatched_field:
        link['dispatched_at'] = None
    (api.app.state.takes.path(IDENTITY) / 'feedback.json').write_text(json.dumps(link))
    priced = api.get(FEEDBACK).json()
    assert priced['status'] == 'approval_required'
    assert priced['earlier']['status'] == 'interrupted'
    assert priced.get('earlier_unknown', False) is earlier_unknown
    assert priced['may_have_charged'] is False


@pytest.mark.parametrize('action', ['approve', 'submit'])
def test_slow_price_lookup_does_not_block_runtime_settings(api, monkeypatch, ctx, action):
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='slow-price', fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    if action == 'submit':
        assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    entered, release = Event(), Event()

    def stalled_quote(**_):
        entered.set()
        assert release.wait(5)
        return Decimal(body['accepted_max_usd'])

    with patch('app_backend.take_request.quote_paid_tutor', side_effect=stalled_quote), \
            patch.object(api.app.state.job_manager, '_serve_cloud'), ThreadPoolExecutor(max_workers=3) as pool:
        pending = pool.submit(api.post, FEEDBACK + ('/approve' if action == 'approve' else ''),
                              json=body if action == 'approve' else {k: body[k] for k in ('request_id', 'fingerprint')})
        assert entered.wait(2)
        try:
            assert pool.submit(api.get, '/v1/runtime/settings').result(timeout=1).status_code == 200
            assert pool.submit(api.patch, '/v1/runtime/preferences',
                               json={'ui_locale': 'en'}).result(timeout=1).status_code == 200
        finally:
            release.set()
        assert pending.result(timeout=3).status_code == 200
    ctx.finish()


@pytest.mark.parametrize('action', ['approve', 'submit'])
def test_settings_changed_during_price_lookup_voids_snapshot(api, monkeypatch, action):
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='settings-changed', fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    if action == 'submit':
        assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    entered, release = Event(), Event()

    def stalled_quote(**_):
        entered.set()
        assert release.wait(5)
        return Decimal(body['accepted_max_usd'])

    manager = api.app.state.job_manager
    with patch('app_backend.take_request.quote_paid_tutor', side_effect=stalled_quote), \
            patch.object(manager, 'submit') as submit, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(api.post, FEEDBACK + ('/approve' if action == 'approve' else ''),
                              json=body if action == 'approve' else {k: body[k] for k in ('request_id', 'fingerprint')})
        assert entered.wait(2)
        try:
            root = api.app.state.runtime_config.app_data.root
            settings = read_settings(root)
            changed = settings.model_copy(update={'monthly_budget_usd': settings.monthly_budget_usd + 1})
            assert api.put('/v1/runtime/cloud', json=changed.model_dump(mode='json')).status_code == 200
        finally:
            release.set()
        denied = pending.result(timeout=3)
        assert denied.status_code == 409 and denied.json()['detail']['code'] == 'sharing_changed'
        submit.assert_not_called()


def test_manual_paid_openrouter_is_unpriced_in_v5(api, monkeypatch):
    paid_take(api, monkeypatch, managed=False)
    transport(monkeypatch, lambda _: pytest.fail('Manual paid route must stop before provider access'))
    data = api.get(FEEDBACK).json()
    assert data['status'] == 'price_unavailable'
    assert data['reason'] == 'connect_openrouter'
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        denied = api.post(FEEDBACK, json={'request_id': 'manual', 'fingerprint': data['fingerprint']})
        assert denied.status_code == 409
        submit.assert_not_called()


def test_manual_paid_fallback_cannot_be_enabled():
    with pytest.raises(ValueError, match='explicitly selected paid connection'):
        CloudSettings(openrouter_modes={'primary': 'free'}, fallback_connection_id='backup',
                      paid_fallback_enabled=True)


def test_free_primary_with_paid_fallback_prices_before_send(api, monkeypatch, ctx):
    fallback_take(api, monkeypatch)
    root = api.app.state.runtime_config.app_data.root
    requests = []

    def handler(req):
        requests.append((req.method, req.url.path, req.content))
        if req.url.path.endswith('/models'):
            assert req.method == 'GET' and not req.content and 'authorization' not in req.headers
            return httpx.Response(200, json={'data': [
                *catalog('vendor/free:free', '0', '0')['data'],
                *catalog(PAID_TUTOR_MODEL, '.000001', '.000002')['data']]})
        if req.url.path.endswith('/key'):
            assert req.method == 'GET' and not req.content
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        payload = json.loads(req.content)
        if payload['model'] == 'vendor/free:free':
            return httpx.Response(429, json={'error': 'quota'})
        assert payload['model'] == PAID_TUTOR_MODEL and payload['max_tokens'] == 16384
        return httpx.Response(200, json={'usage': {'cost': .001},
                                         'choices': [{'message': {'content': '{}'}}]})

    transport(monkeypatch, handler)
    preview = api.get(FEEDBACK).json()
    assert preview['route']['fallback']['model'] == PAID_TUTOR_MODEL
    assert preview['status'] == 'approval_required'
    assert Decimal(preview['quote']['max_usd']) > 0 and preview['quote']['recipient'] == 'OpenRouter'
    assert all(method == 'GET' and not content for method, _, content in requests)
    body = {'request_id': 'backup', 'fingerprint': preview['fingerprint'],
            'accepted_max_usd': preview['quote']['max_usd']}
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit, patch.object(manager, '_serve_cloud'):
        accepted = api.post(FEEDBACK, json={'request_id': body['request_id'], 'fingerprint': body['fingerprint']})
    assert accepted.status_code == 200, accepted.text
    broker = submit.call_args.kwargs['cloud_runtime']
    _, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    assert worker['cloud_broker'] and worker['billable_fallback_authorized']
    guard = TakeDispatch(Path(audio), accepted.json()['assessment_id'], worker, broker)
    token = take_dispatch.set(guard)
    try:
        message = dict(operation='completion', provider='openrouter', model='vendor/free:free',
                       prompt='Tutor', schema=None, json_object=True, tutor_request=True,
                       max_output_tokens=8192, timeout=120)
        assert broker.handle(message)['text'] == '{}'
    finally:
        take_dispatch.reset(token)
        ctx.finish()
    posts = [json.loads(content) for method, _, content in requests if method == 'POST']
    assert [row['model'] for row in posts] == ['vendor/free:free', PAID_TUTOR_MODEL]
    row, = SpendingLedger(root)._read()['requests'].values()
    assert Decimal(row['amount']) <= Decimal(preview['quote']['max_usd'])


def test_paid_take_rechecks_ceiling_even_without_tutor_flag(api, monkeypatch, ctx):
    from assessment_runtime.cloud_transport import DispatchBlocked

    paid_take(api, monkeypatch)
    calls = price_server(monkeypatch)
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='untagged', fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit, patch.object(manager, '_serve_cloud'):
        accepted = api.post(FEEDBACK, json={'request_id': body['request_id'], 'fingerprint': body['fingerprint']})
    assert accepted.status_code == 200
    link_path = api.app.state.takes.path(IDENTITY) / 'feedback.json'
    link = json.loads(link_path.read_text())
    link['accepted_max_usd'] = '0'
    link_path.write_text(json.dumps(link))
    _, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    broker = submit.call_args.kwargs['cloud_runtime']
    guard = TakeDispatch(Path(audio), accepted.json()['assessment_id'], worker, broker)
    token = take_dispatch.set(guard)
    try:
        with pytest.raises(DispatchBlocked, match='price_changed'):
            broker.handle(dict(operation='completion', provider='openrouter', model=PAID_TUTOR_MODEL,
                               prompt='Tutor', schema=None, json_object=True, timeout=120))
    finally:
        take_dispatch.reset(token)
        ctx.finish()
    assert all(method == 'GET' for method, _, _ in calls)


def test_paid_primary_failure_never_dispatches_paid_backup(api, monkeypatch, ctx):
    from app_backend.jobs import _read_json

    paid_take(api, monkeypatch)
    primary = connection(provider='openrouter', default_model=PAID_TUTOR_MODEL,
                         base_url='https://openrouter.ai/api/v1', is_local=False, secret_ref='fixture-ref')
    backup = connection(provider='openrouter', connection_id='backup', default_model='vendor/backup-paid',
                        base_url='https://openrouter.ai/api/v1', is_local=False, secret_ref='fixture-ref')
    save_workspace_prefs(api.app.state.runtime_config.app_data.reports_dir,
        {'provider': 'openrouter', 'active_connection_id': 'primary',
         'connections': serialize_connections([primary, backup])})
    write_settings(api.app.state.runtime_config.app_data.root, CloudSettings(
        openrouter_modes={'primary': 'paid', 'backup': 'paid'},
        fallback_connection_id='backup', paid_fallback_enabled=True))
    posts = []

    def handler(req):
        if req.url.path.endswith('/models'):
            return httpx.Response(200, json={'data': [
                *catalog(PAID_TUTOR_MODEL, '.000001', '.000002')['data'],
                *catalog(backup.default_model, '.000001', '.000002')['data']]})
        if req.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        posts.append(json.loads(req.content)['model'])
        return httpx.Response(500, json={'usage': {'cost': .014}, 'error': 'failure'})

    transport(monkeypatch, handler)
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='primary-only', fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit, patch.object(manager, '_serve_cloud'):
        accepted = api.post(FEEDBACK, json={'request_id': body['request_id'], 'fingerprint': body['fingerprint']})
    assert accepted.status_code == 200
    _, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    broker = submit.call_args.kwargs['cloud_runtime']
    guard = TakeDispatch(Path(audio), accepted.json()['assessment_id'], worker, broker)
    channel = Mock()
    channel.recv.side_effect = [dict(operation='completion', provider='openrouter', model=PAID_TUTOR_MODEL,
                                    prompt='Tutor', schema=None, json_object=True, tutor_request=True,
                                    max_output_tokens=8192, timeout=120), EOFError]
    manager._serve_cloud(ctx.Process.return_value, channel, broker, Event(), guard)
    result = channel.send.call_args.args[0]
    assert posts == [PAID_TUTOR_MODEL]
    assert result['error_type'] == 'paid_tutor_request_failed'
    assert result['provider'] == 'openrouter' and result['model'] == PAID_TUTOR_MODEL
    assert result['cost_usd'] == .014
    assert _read_json(api.app.state.takes.path(IDENTITY) / 'feedback.json')['billable_sent']
    ctx.finish()


@pytest.mark.parametrize('remaining', [None, 0])
def test_insufficient_key_limit_blocks_before_approval(api, monkeypatch, remaining):
    paid_take(api, monkeypatch)
    price_server(monkeypatch, remaining=remaining)
    data = api.get(FEEDBACK).json()
    assert data['status'] == 'price_unavailable'
    assert data['reason'] == 'review_limit'
    assert 'quote' not in data


def test_approval_is_short_lived_and_one_accepted_job_uses_it_once(api, monkeypatch, ctx):
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    data = api.get(FEEDBACK).json()
    body = {'request_id': 'approved-once', 'fingerprint': data['fingerprint'],
            'accepted_max_usd': data['quote']['max_usd']}
    approved = api.post(FEEDBACK + '/approve', json=body)
    assert approved.status_code == 200, approved.text
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit, patch.object(manager, '_serve_cloud'):
        first = api.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')})
        assert first.status_code == 200, first.text
        assert api.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')}).json() == first.json()
        submit.assert_called_once()
    link = json.loads((api.app.state.takes.path('a' * 32) / 'feedback.json').read_text())
    assert link['accepted_max_usd'] == body['accepted_max_usd']
    assert link['request_id'] == body['request_id']
    assert IDENTITY not in api.app.state.take_approvals
    ctx.finish()


def test_app_restart_discards_unused_approval(api, monkeypatch):
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    data = api.get(FEEDBACK).json()
    body = {'request_id': 'before-restart', 'fingerprint': data['fingerprint'],
            'accepted_max_usd': data['quote']['max_usd']}
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    restarted = client(api.app.state.runtime_config)
    restarted.headers.update(LOCAL)
    assert not restarted.app.state.take_approvals
    with patch.object(restarted.app.state.job_manager, 'submit') as submit:
        denied = restarted.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')})
        assert denied.status_code == 409 and denied.json()['detail']['code'] == 'approval_required'
        submit.assert_not_called()


def test_deleting_a_take_revokes_approval_even_for_identical_recreation(api, monkeypatch):
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    original = api.get(FEEDBACK).json()
    body = dict(request_id='deleted-take', fingerprint=original['fingerprint'],
                accepted_max_usd=original['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    assert api.delete('/v1/takes/' + IDENTITY).status_code == 200
    assert IDENTITY not in api.app.state.take_approvals
    restarted = client(api.app.state.runtime_config)
    restarted.headers.update(LOCAL)
    assert not restarted.app.state.take_approvals
    assert save(restarted, sample(frames=16000 * 90)).status_code == 200
    set_text(restarted, WORDS)
    recreated = restarted.get(FEEDBACK).json()
    assert recreated['fingerprint'] == original['fingerprint']
    with patch.object(restarted.app.state.job_manager, 'submit') as submit:
        denied = restarted.post(FEEDBACK, json={'request_id': body['request_id'], 'fingerprint': body['fingerprint']})
        assert denied.status_code == 409 and denied.json()['detail']['code'] == 'approval_required'
        submit.assert_not_called()


def test_saved_report_after_late_storage_failure_cannot_be_approved_again(api, ctx, monkeypatch):
    with patch('assess_speaking.append_session_jsonl', side_effect=OSError(28, 'full')):
        _, job = finish(api, ctx, 'finished-before-error')
    assert job['status'] == 'failed' and job['error']['code'] == 'storage_error'
    row, = api.get('/v1/history').json()['items']
    link_path = api.app.state.takes.path(IDENTITY) / 'feedback.json'
    link = json.loads(link_path.read_text())
    link['outcome']['cost_usd'] = .031
    link_path.write_text(json.dumps(link))

    paid_take(api, monkeypatch)
    price_calls = price_server(monkeypatch)
    manager = api.app.state.job_manager
    root = api.app.state.runtime_config.app_data.root
    with patch.object(manager, 'submit') as submit, \
            patch('app_backend.take_request.quote_paid_tutor') as quote:
        preview = api.get(FEEDBACK)
        assert preview.status_code == 200
        assert preview.json()['status'] == 'completed'
        assert preview.json()['report_id'] == row['session_id']
        assert preview.json()['cost_usd'] == .031
        denied = api.post(FEEDBACK + '/approve', json={
            'request_id': 'another-attempt', 'fingerprint': 'a' * 64, 'accepted_max_usd': '0.014'})
        assert denied.status_code == 409 and denied.json()['detail']['code'] == 'completed'
        submit.assert_not_called()
        quote.assert_not_called()
    assert not price_calls
    assert not api.app.state.take_approvals
    assert SpendingLedger(root).summary()['reserved_usd'] == 0


@pytest.mark.parametrize('cost,may_have_charged', [(None, True), (0, False), (.014, True)])
def test_next_preview_uses_previous_jobs_charge_evidence(api, monkeypatch, ctx, cost, may_have_charged):
    from app_backend.jobs import _update_job_file

    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    first = api.get(FEEDBACK).json()
    approval = dict(request_id='first-attempt', fingerprint=first['fingerprint'],
                    accepted_max_usd=first['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=approval).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, '_serve_cloud'):
        accepted = api.post(FEEDBACK, json={'request_id': approval['request_id'],
                                            'fingerprint': approval['fingerprint']})
    assert accepted.status_code == 200
    job = Path(ctx.Process.call_args.kwargs['args'][0])
    route = dict(provider='openrouter', model=PAID_TUTOR_MODEL,
                 failure='paid_tutor_invalid_answer', cost_usd=cost)
    _update_job_file(job, status='completed', phase='done',
                     payload={'report': {'warnings': ['paid_tutor_invalid_answer'],
                                         'input': {'cloud_routes': [route]}}})
    link_path = api.app.state.takes.path(IDENTITY) / 'feedback.json'
    link = json.loads(link_path.read_text())
    link['billable_sent'] = True
    link_path.write_text(json.dumps(link))
    ctx.Process.return_value.is_alive.return_value = False
    next_preview = api.get(FEEDBACK).json()
    assert next_preview['status'] == 'approval_required'
    assert next_preview['may_have_charged'] is may_have_charged
    assert next_preview.get('cost_usd') == cost
    assert next_preview['request_id'] == 'first-attempt'
    ctx.finish()


@pytest.mark.parametrize('locale', ['en', 'it'])
def test_preview_and_send_reserve_the_same_payload(api, monkeypatch, ctx, locale):
    paid_take(api, monkeypatch)
    if locale == 'en':
        path = api.app.state.takes.path(IDENTITY) / 'take.json'
        record = json.loads(path.read_text())
        record['context']['uiLocale'] = 'en'
        path.write_text(json.dumps(record))
    set_text(api, WORDS + ' I said """hello""".')
    root = api.app.state.runtime_config.app_data.root
    requests = []
    reserved = []

    def handler(req):
        requests.append((req.method, req.url.path))
        if req.url.path.endswith('/models'):
            assert req.method == 'GET' and 'authorization' not in req.headers
            return httpx.Response(200, json=catalog(PAID_TUTOR_MODEL, '.000001', '.000002'))
        if req.url.path.endswith('/key'):
            assert req.method == 'GET'
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        assert req.method == 'POST'
        payload = json.loads(req.content)
        assert payload['max_tokens'] == 16384
        assert ('Explain in English' if locale == 'en' else 'Explain in Italian') in payload['messages'][0]['content']
        row, = SpendingLedger(root)._read()['requests'].values()
        reserved.append(Decimal(row['amount']))
        return httpx.Response(200, json={'usage': {'cost': .001}, 'choices': [{'message': {'content': '{}'}}]})

    transport(monkeypatch, handler)
    preview = api.get(FEEDBACK).json()
    assert preview['status'] == 'approval_required'
    shown = preview['shared_text']
    assert set(shown) == {'transcript', 'language', 'feedback_language', 'target_cefr', 'theme',
                          'target_duration_sec', 'recent_errors'}
    assert shown['transcript'] == (WORDS + ' I said """hello""".').strip().replace('"""', "'''")
    assert shown['language'] == 'en' and shown['feedback_language'] == locale
    assert shown['theme'] == 'Trip' and shown['target_cefr'] == 'B2'
    assert shown['target_duration_sec'] == 90 and shown['recent_errors'] == []
    with api.app.state.takes.using(IDENTITY) as audio:
        route = api.get('/v1/runtime/sharing', headers={'X-Vostavo-Audio-Route': 'local'}).json()
        prompt = snapshot(api.app.state.takes.read(IDENTITY), audio, route,
                          api.app.state.runtime_config.app_data.reports_dir)['_prompt']
    assert shown['transcript'] in prompt
    key = 'fixture-key'
    from test_cloud_plan import connection as openrouter_connection
    selected = openrouter_connection(PAID_TUTOR_MODEL, IDENTITY)
    exact = quote_paid_tutor(root=root, connection=selected, api_key=key, read_key=lambda: key,
                             settings=CloudSettings(), prompt=prompt)
    assert Decimal(preview['quote']['max_usd']) >= exact
    body = {'request_id': 'quote-' + locale, 'fingerprint': preview['fingerprint'],
            'accepted_max_usd': preview['quote']['max_usd']}
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit, patch.object(manager, '_serve_cloud'):
        accepted = api.post(FEEDBACK, json={'request_id': body['request_id'], 'fingerprint': body['fingerprint']})
    assert accepted.status_code == 200, accepted.text
    _, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    assert worker['cloud_broker']
    broker = submit.call_args.kwargs['cloud_runtime']
    guard = TakeDispatch(Path(audio), accepted.json()['assessment_id'], worker, broker)
    token = take_dispatch.set(guard)
    try:
        assert broker.handle(dict(operation='completion', provider='openrouter', model=PAID_TUTOR_MODEL,
                                  prompt=prompt, schema=None, json_object=True, tutor_request=True,
                                  max_output_tokens=8192, timeout=120))['text'] == '{}'
    finally:
        take_dispatch.reset(token)
        ctx.finish()
    assert reserved == [exact]
    link = json.loads((api.app.state.takes.path(IDENTITY) / 'feedback.json').read_text())
    assert link['reservation_id'] and link['billable_sent'] and link['dispatched_at']
    assert [method for method, _ in requests].count('POST') == 1


def test_accepted_take_rechecks_recording_hash_before_send(api, monkeypatch, ctx):
    from app_core.cloud_policy import CloudPolicyError

    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='audio-changed', fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit, patch.object(manager, '_serve_cloud'):
        response = api.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')})
    assert response.status_code == 200
    runtime = submit.call_args.kwargs['cloud_runtime']
    _, _, audio, _ = ctx.Process.call_args.kwargs['args']
    path = Path(audio)
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(CloudPolicyError, match='Sharing'):
        runtime.verify_route()
    ctx.finish()


@pytest.mark.parametrize('change', ['expired', 'wall_expired', 'wall_backwards', 'transcript', 'route'])
def test_stale_approval_does_not_create_a_job(api, monkeypatch, change):
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    data = api.get(FEEDBACK).json()
    body = {'request_id': 'stale', 'fingerprint': data['fingerprint'],
            'accepted_max_usd': data['quote']['max_usd']}
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    if change == 'expired':
        api.app.state.take_approvals[IDENTITY]['expires_at'] = 0
    elif change == 'wall_expired':
        api.app.state.take_approvals[IDENTITY]['expires_at_wall'] = 0
    elif change == 'wall_backwards':
        api.app.state.take_approvals[IDENTITY]['issued_at_wall'] = float('inf')
    elif change == 'transcript':
        from test_take_feedback import set_text, WORDS
        set_text(api, WORDS + ' Another sentence.')
    else:
        configure(api, provider='openrouter', default_model='vendor/other',
                  base_url='https://openrouter.ai/api/v1', is_local=False, secret_ref='fixture-ref')
    with patch.object(api.app.state.job_manager, 'submit') as submit:
        denied = api.post(FEEDBACK, json={'request_id': body['request_id'], 'fingerprint': body['fingerprint']})
        assert denied.status_code == 409
        assert denied.json()['detail']['code'] == ('sharing_changed' if change in ('transcript', 'route')
                                                   else 'approval_required')
        submit.assert_not_called()


def test_higher_send_time_quote_needs_new_price_approval(api, monkeypatch):
    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='old-price', fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    higher = Decimal(body['accepted_max_usd']) + Decimal('.001')
    with patch('app_backend.take_request.quote_paid_tutor', return_value=higher), \
            patch.object(api.app.state.job_manager, 'submit') as submit:
        denied = api.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')})
        assert denied.status_code == 409 and denied.json()['detail']['code'] == 'price_changed'
        submit.assert_not_called()
    assert api.app.state.take_approvals[IDENTITY]['request_id'] == body['request_id']


def test_price_change_at_dispatch_keeps_its_reason_and_new_quote(api, ctx, monkeypatch):
    from app_backend.jobs import _job_worker, _read_json
    from assessment_runtime.cloud_transport import DispatchBlocked
    paid_take(api, monkeypatch)
    price_server(monkeypatch, completion='.000001')
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='dispatch-price-change', fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    accepted = api.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')})
    assert accepted.status_code == 200
    job, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    with patch('app_backend.jobs.execute_assessment_run', side_effect=DispatchBlocked('price_changed')):
        _job_worker(job, worker, audio)
    ctx.Process.return_value.is_alive.return_value = False
    assert _read_json(Path(job))['error']['code'] == 'price_changed'
    with patch('app_backend.take_request.quote_paid_tutor',
               return_value=Decimal(preview['quote']['max_usd']) + Decimal('.003')):
        refreshed = api.get(FEEDBACK).json()
    assert refreshed['status'] == 'approval_required'
    assert refreshed['earlier'] == {'status': 'failed', 'error': 'price_changed'}
    assert Decimal(refreshed['quote']['max_usd']) > Decimal(preview['quote']['max_usd'])
    ctx.finish()


@pytest.mark.parametrize('stop', ['cancel', 'write', 'reserve_fsync', 'not_sent', 'rollback_write'])
def test_send_guard_releases_unsent_reservation(api, monkeypatch, ctx, stop):
    from assessment_runtime.cloud_transport import DispatchBlocked
    from app_core.cloud_policy import atomic_json

    paid_take(api, monkeypatch)
    calls = price_server(monkeypatch)
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='guard-' + stop, fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit, patch.object(manager, '_serve_cloud'):
        response = api.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')})
    assert response.status_code == 200
    _, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    runtime = submit.call_args.kwargs['cloud_runtime']
    runtime.last_completion_connection = runtime.primary
    guard = TakeDispatch(Path(audio), response.json()['assessment_id'], worker, runtime)
    root = api.app.state.runtime_config.app_data.root
    guard.price_for_send(SpendingLedger(root), Decimal('.01'), 5, 'primary')
    path = Path(audio).parent / 'feedback.json'
    original = json.loads(path.read_text())
    if stop == 'cancel':
        assert guard.cancel() is False
        with pytest.raises(DispatchBlocked, match='not_sent'):
            guard.mark()
    elif stop == 'write':
        def after_rename(target, value):
            atomic_json(target, value)
            raise OSError(28, 'full')
        with patch('app_backend.take_dispatch.atomic_json', side_effect=after_rename):
            with pytest.raises(DispatchBlocked, match='storage_error'):
                guard.mark()
    elif stop == 'reserve_fsync':
        import os
        import stat
        original_fsync = os.fsync
        failed = False
        def fail_once(fd):
            nonlocal failed
            if not failed and stat.S_ISDIR(os.fstat(fd).st_mode):
                failed = True
                raise OSError(5, 'directory sync failed')
            return original_fsync(fd)
        with patch('app_core.cloud_policy.os.fsync', side_effect=fail_once):
            with pytest.raises(DispatchBlocked, match='storage_error'):
                guard.mark()
        assert failed
    else:
        guard.mark()
        failed = OSError('could not connect')
        failed.not_sent = True
        if stop == 'rollback_write':
            with patch('app_backend.take_dispatch.atomic_json', side_effect=OSError(28, 'full')):
                guard.failed(failed)
        else:
            guard.failed(failed)
    link = json.loads(path.read_text())
    if stop == 'rollback_write':
        assert link['dispatched_at'] and link['billable_sent']
    else:
        assert link['reservation_id'] == original['reservation_id']
        assert link['dispatched_at'] is None and not link['billable_sent']
    assert not SpendingLedger(root).summary()['reserved_usd']
    assert all(method == 'GET' for method, _, _ in calls)
    ctx.finish()


def test_ledger_preserves_original_error_and_removes_unsent_row_after_directory_sync_failure(tmp_path):
    import os
    import stat
    ledger = SpendingLedger(tmp_path)
    original_fsync = os.fsync
    failure = OSError(5, 'directory sync failed')
    failed = False
    def fail_once(fd):
        nonlocal failed
        if not failed and stat.S_ISDIR(os.fstat(fd).st_mode):
            failed = True
            raise failure
        return original_fsync(fd)
    with patch('app_core.cloud_policy.os.fsync', side_effect=fail_once):
        with pytest.raises(OSError) as caught:
            ledger.reserve_for_send(Decimal('.01'), 5, 'primary')
    assert failed and caught.value is failure
    assert ledger.summary()['unresolved_requests'] == []


@pytest.mark.parametrize('failure,code', [('disk', 'storage_error'), ('limit', 'review_limit')])
def test_send_guard_distinguishes_storage_from_spending_limit(api, monkeypatch, ctx, failure, code):
    from assessment_runtime.cloud_transport import DispatchBlocked
    from app_core.cloud_policy import SpendingLimitError

    paid_take(api, monkeypatch)
    price_server(monkeypatch)
    preview = api.get(FEEDBACK).json()
    body = dict(request_id='reserve-' + failure, fingerprint=preview['fingerprint'],
                accepted_max_usd=preview['quote']['max_usd'])
    assert api.post(FEEDBACK + '/approve', json=body).status_code == 200
    manager = api.app.state.job_manager
    with patch.object(manager, 'submit', wraps=manager.submit) as submit, patch.object(manager, '_serve_cloud'):
        response = api.post(FEEDBACK, json={k: body[k] for k in ('request_id', 'fingerprint')})
    assert response.status_code == 200
    _, worker, audio, _ = ctx.Process.call_args.kwargs['args']
    runtime = submit.call_args.kwargs['cloud_runtime']
    runtime.last_completion_connection = runtime.primary
    guard = TakeDispatch(Path(audio), response.json()['assessment_id'], worker, runtime)
    ledger = SpendingLedger(api.app.state.runtime_config.app_data.root)
    guard.price_for_send(ledger, Decimal('.01'), 5, 'primary')
    error = OSError(28, 'disk full') if failure == 'disk' else SpendingLimitError('limit')
    with patch.object(ledger, 'reserve_for_send', side_effect=error):
        with pytest.raises(DispatchBlocked, match=code):
            guard.mark()
    assert not ledger.summary()['unresolved_requests']
    ctx.finish()
