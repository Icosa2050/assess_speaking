"""Cloud routing, recovery, spending and real callback contract regressions."""
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from app_core.cloud_policy import CloudSettings, CloudPolicyError, SpendingLedger, read_settings, write_settings
from app_core.state import ProviderConnection, AppPreferences
from app_core.openrouter_cloud import complete, OpenRouterError, paid_key_limit_status, probe_policy, free_tutor_model, free_tutor_model_available
from assessment_runtime.checkpoints import StageCache
from assessment_runtime.llm_client import PaidTutorRequestError
from assessment_runtime.groq_asr import normalize, GroqASRError


def transport(monkeypatch, handler):
    original = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: original(transport=httpx.MockTransport(handler), **kw))


def connection(model='vendor/model:free', identity='source'):
    return ProviderConnection(connection_id=identity, provider_kind='openrouter', default_model=model, secret_ref='reference')


def catalog(model, prompt='0', completion='0'):
    return {'data': [{'id': model, 'pricing': {'prompt': prompt, 'completion': completion, 'request': '0'}, 'supported_parameters': ['response_format']}]}


def gated_fixture(monkeypatch, tmp_path, *, passed=True):
    model = 'vendor/model:free'
    config = tmp_path / 'free_tutor_models.json'
    config.write_text(json.dumps({'default': model, 'allowed': [model], 'gate_passed': [model] if passed else []}))
    monkeypatch.setattr('app_core.openrouter_cloud.FREE_TUTOR_MODELS_PATH', config)
    return model


def test_first_run_free_model_requires_pinned_zero_price_catalog(monkeypatch, tmp_path):
    gated_fixture(monkeypatch, tmp_path)
    model = free_tutor_model()
    assert model.endswith(':free')
    transport(monkeypatch, lambda _request: httpx.Response(200, json=catalog(model)))
    assert free_tutor_model_available() == model


def test_new_gate_passed_model_becomes_available_without_changing_old_candidate(monkeypatch, tmp_path):
    candidate = 'vendor/old:free'
    approved = 'vendor/new:free'
    config = tmp_path / 'free_tutor_models.json'
    config.write_text(json.dumps({'default': candidate, 'allowed': [candidate, approved], 'gate_passed': [approved]}))
    monkeypatch.setattr('app_core.openrouter_cloud.FREE_TUTOR_MODELS_PATH', config)
    transport(monkeypatch, lambda _request: httpx.Response(200, json=catalog(approved)))
    assert free_tutor_model() == approved
    assert free_tutor_model_available() == approved


@pytest.mark.parametrize('reply', [
    lambda model: catalog(model, prompt='.000001'),
    lambda model: catalog('different/model:free'),
    lambda _model: {'data': 'invalid catalog'},
])
def test_first_run_free_model_fails_closed(monkeypatch, tmp_path, reply):
    gated_fixture(monkeypatch, tmp_path)
    model = free_tutor_model()
    transport(monkeypatch, lambda _request: httpx.Response(200, json=reply(model)))
    with pytest.raises(OpenRouterError):
        free_tutor_model_available()


def test_first_run_free_limit_has_retry_hint(monkeypatch, tmp_path):
    gated_fixture(monkeypatch, tmp_path)
    transport(monkeypatch, lambda _request: httpx.Response(429, headers={'Retry-After': '60'}))
    with pytest.raises(OpenRouterError, match='Try again in 60 seconds') as failure:
        free_tutor_model_available()
    assert failure.value.status == 429


def test_ungated_candidate_blocks_setup_and_managed_inference_before_network(monkeypatch, tmp_path):
    model = gated_fixture(monkeypatch, tmp_path, passed=False)
    transport(monkeypatch, lambda _request: pytest.fail('Ungated model must not reach OpenRouter'))
    with pytest.raises(OpenRouterError, match='quality check'):
        free_tutor_model_available()
    managed = connection(model)
    managed.provider_metadata['auth'] = 'openrouter-pkce'
    with pytest.raises(OpenRouterError, match='quality check'):
        complete(root=tmp_path, connection=managed, api_key='fixture', mode='free',
                 settings=CloudSettings(), prompt='fixture', schema=None, timeout=1)


def test_stage_recovery_hash_invalidation_and_tamper(tmp_path):
    stage = StageCache(tmp_path)
    produce = Mock(return_value={'text': 'original transcript'})
    first = stage.run('transcript', {'audio_hash': 'one'}, produce)
    assert stage.run('transcript', {'audio_hash': 'one'}, produce) == first
    produce.assert_called_once()
    identifier = stage.attempt_id()
    assert StageCache(tmp_path).attempt_id() == identifier
    assert stage.run('transcript', {'audio_hash': 'two'}, produce) == first
    assert produce.call_count == 2
    manifest = json.loads(stage.manifest.read_text())
    (tmp_path / manifest['stages']['transcript']['file']).write_text('{}')
    with pytest.raises(ValueError, match='integrity'):
        stage.run('transcript', {'audio_hash': 'two'}, produce)
    assert produce.call_count == 2


def test_concurrent_reservations_and_restart_never_release_unknown_cost(tmp_path):
    ledger = SpendingLedger(tmp_path)
    ids, errors = [], []
    def reserve():
        try:
            ids.append(ledger.reserve(Decimal(3), 5, 'paid'))
        except CloudPolicyError as exc:
            errors.append(exc)
    threads = [threading.Thread(target=reserve) for _ in range(2)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(timeout=3)
    assert len(ids) == len(errors) == 1
    ledger = SpendingLedger(tmp_path)
    ledger.reconcile(ids[0], None)
    assert ledger.summary()['reserved_usd'] == 3
    with pytest.raises(CloudPolicyError, match='budget'):
        ledger.reserve(Decimal(3), 5, 'paid')
    ledger.reconcile(ids[0], Decimal('0.2'))
    assert ledger.summary()['spent_usd'] == .2
    assert ledger.summary()['reserved_usd'] == 0


@pytest.mark.parametrize('value', [-1, 'NaN', 'Infinity', None])
def test_invalid_provider_cost_is_not_a_free_request(tmp_path, value):
    ledger = SpendingLedger(tmp_path)
    with pytest.raises(CloudPolicyError):
        ledger.reserve(value, 5, 'paid')


def test_unresolved_previous_month_is_still_reserved(tmp_path):
    ledger = SpendingLedger(tmp_path)
    identity = ledger.reserve(Decimal(4), 5, 'paid')
    value = json.loads(ledger.path.read_text())
    value['requests'][identity]['month'] = '2020-01'
    ledger.path.write_text(json.dumps(value))
    with pytest.raises(CloudPolicyError): ledger.reserve(Decimal(2), 5, 'paid')


def test_free_route_has_output_and_price_caps_and_never_reads_paid_key_limit(tmp_path, monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog('vendor/model:free'))
        assert request.url.path.endswith('/chat/completions')
        body = json.loads(request.content)
        assert body['max_tokens'] == 4096
        assert body['provider']['max_price']['prompt'] == 0
        assert body['provider']['require_parameters'] and not body['provider']['allow_fallbacks']
        assert 'zdr' not in body['provider'] and 'data_collection' not in body['provider']
        assert 'tools' not in body and 'plugins' not in body
        assert request.headers['authorization'] == 'Bearer test-key'
        return httpx.Response(200, json={'choices':[{'message':{'content':'{}'}, 'finish_reason':'stop'}]})
    transport(monkeypatch, handler)
    result = complete(root=tmp_path, connection=connection(), api_key='test-key', mode='free', settings=CloudSettings(), prompt='test', schema=None, timeout=2)
    assert result['model'] == 'vendor/model:free' and len(calls) == 2
    assert not (tmp_path / 'cloud-spending.json').exists()


def test_paid_route_enforces_private_provider_policy_with_price_caps(tmp_path, monkeypatch):
    import secrets
    first, replacement = secrets.token_hex(), secrets.token_hex()
    sent = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog('vendor/model', '.000001', '.000002'))
        expected = replacement if sent else first
        sent.append(request.headers['authorization'] == 'Bearer ' + expected)
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        body = json.loads(request.content)
        assert body['provider'] == {
            'allow_fallbacks': False, 'require_parameters': True,
            'zdr': True, 'data_collection': 'deny',
            'max_price': {'prompt': 1.0, 'completion': 2.0, 'request': 0.0},
        }
        return httpx.Response(200, json={'usage': {'cost': .001}, 'choices': [{'message': {'content': '{}'}}]})
    transport(monkeypatch, handler)
    result = complete(root=tmp_path, connection=connection('vendor/model'), api_key=first, mode='paid', read_key=lambda: replacement,
                      settings=CloudSettings(), prompt='Tutor response', schema=None, timeout=2)
    assert result['text'] == '{}' and sent == [True, True, True]


@pytest.mark.parametrize('model,prompt_cap,completion_cap,reservation', [
    ('google/gemini-4-hydrogen', 1.5, 7.5, '0.03600795'),
    ('openai/gpt-6-luna', 0.25, 0.75, '0.00374715'),
])
def test_catalog_text_prices_bound_post_and_reservation(tmp_path, monkeypatch, model, prompt_cap, completion_cap, reservation):
    prices = json.loads((Path(__file__).parent / 'fixtures/openrouter_text_prices.json').read_text())[model]

    def handler(request):
        if request.url.path.endswith('/models'):
            assert 'authorization' not in request.headers
            return httpx.Response(200, json={'data': [{'id': model, 'pricing': prices}]})
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        assert request.method == 'POST' and request.url.path.endswith('/chat/completions')
        provider = json.loads(request.content)['provider']
        assert provider['max_price'] == {'prompt': prompt_cap, 'completion': completion_cap, 'request': 0}
        assert provider['zdr'] and provider['data_collection'] == 'deny'
        row, = json.loads(SpendingLedger(tmp_path).path.read_text())['requests'].values()
        assert row['status'] == 'pending' and Decimal(row['amount']) == Decimal(reservation)
        return httpx.Response(200, json={'usage': {'cost': .001}, 'choices': [{'message': {'content': '{}'}}]})

    transport(monkeypatch, handler)
    result = complete(root=tmp_path, connection=connection(model), api_key='fixture', mode='paid',
                      settings=CloudSettings(), prompt='Tutor response', schema=None, timeout=2)
    assert result['text'] == '{}'


@pytest.mark.parametrize('extra,caps', [
    ({'input_cache_read': '.000003', 'internal_reasoning': '.000004'}, (3, 4, 0)),
    ({'input_cache_write_1h': '.000007', 'request': '.01'}, (7, 2, .01)),
    ({'image': 1, 'image_output': 1, 'image_token': 1, 'audio': 1, 'audio_output': 1,
      'input_audio_cache': 1, 'web_search': 1, 'unknown': 0}, (1, 2, 0)),
    ({'overrides': [{'min_prompt_tokens': 10}, {'min_prompt_tokens': 12, 'unknown': '0'}]}, (1, 2, 0)),
    ({'overrides': [{'utc_start': 1500, 'utc_end': 100, 'prompt': '.000004', 'completion': '0'},
                    {'utc_start': 100, 'utc_end': 1500, 'input_cache_write': '.000003', 'request': '.02'}]}, (4, 2, .02)),
    ({'overrides': [{'min_prompt_tokens': 5, 'internal_reasoning': '.000006', 'input_cache_write_1h': '.000005'}]}, (5, 6, 0)),
])
def test_text_price_maxima(extra, caps):
    from app_core.openrouter_cloud import text_prices
    prices = text_prices({'prompt': '.000001', 'completion': '.000002', **extra})
    assert prices.max_price() == dict(zip(('prompt', 'completion', 'request'), caps))


@pytest.mark.parametrize('extra', [
    {'unknown': '.01'}, {'input_cache_read': -1}, {'audio': 'NaN'}, {'prompt': None}, {'completion': 'inf'},
    {'request': '1_0'}, {'overrides': {}}, {'overrides': [1]}, {'overrides': [{'prompt': '.1'}]},
    {'overrides': [{'min_prompt_tokens': -1}]}, {'overrides': [{'min_prompt_tokens': True}]},
    {'overrides': [{'utc_start': 1200}]}, {'overrides': [{'utc_start': 1260, 'utc_end': 1800}]},
    {'overrides': [{'min_prompt_tokens': 10, 'unknown': 1}]}, {'overrides': [{'min_prompt_tokens': 1, 'overrides': []}]},
    {'overrides': [{'min_prompt_tokens': 100, 'input_cache_write': 'bad'}]},
])
def test_bad_text_price_blocks_choice_and_send_without_reservation(tmp_path, monkeypatch, extra):
    model = 'google/gemini-4-hydrogen'
    def handler(request):
        assert request.method == 'GET'
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        assert 'authorization' not in request.headers
        prices = {'prompt': '.000001', 'completion': '.000002', **extra}
        return httpx.Response(200, json={'data': [{'id': model, 'pricing': prices}]})

    transport(monkeypatch, handler)
    assert paid_key_limit_status('fixture') == 'price_unavailable'
    with pytest.raises(OpenRouterError, match='price'):
        complete(root=tmp_path, connection=connection(model), api_key='fixture', mode='paid',
                 settings=CloudSettings(), prompt='fixture', schema=None, timeout=1)
    assert not SpendingLedger(tmp_path).path.exists()


@pytest.mark.parametrize('extra', [{'overrides': []}, {'overrides': [{'min_prompt_tokens': 1, 'prompt': '0'}]}, {'image': 1}])
def test_free_price_refuses_tiers_and_nonzero_fees(tmp_path, monkeypatch, extra):
    model = gated_fixture(monkeypatch, tmp_path)
    def handler(request):
        assert request.url.path.endswith('/models')
        data = catalog(model)
        data['data'][0]['pricing'].update(extra)
        return httpx.Response(200, json=data)
    transport(monkeypatch, handler)
    with pytest.raises(OpenRouterError, match='free'):
        free_tutor_model_available()
    for mode in ('paid', 'free'):
        with pytest.raises(OpenRouterError, match='free'):
            complete(root=tmp_path, connection=connection(model), api_key='fixture', mode=mode,
                     settings=CloudSettings(), prompt='fixture', schema=None, timeout=1)
    assert not SpendingLedger(tmp_path).path.exists()


def test_paid_access_with_free_model_keeps_private_policy_unset_and_free_cutoff(tmp_path, monkeypatch):
    from assessment_runtime.llm_client import LLMClientError
    model = 'vendor/model:free'
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog(model))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        body = json.loads(request.content)
        assert body['model'] == model
        assert body['provider']['allow_fallbacks'] is False
        assert body['provider']['require_parameters'] is True
        assert 'zdr' not in body['provider'] and 'data_collection' not in body['provider']
        return httpx.Response(200, json={'usage': {'cost': 0}, 'choices': [
            {'message': {'content': '{}'}, 'finish_reason': 'length'}]})
    transport(monkeypatch, handler)
    with pytest.raises(LLMClientError, match='truncated'):
        complete(root=tmp_path, connection=connection(model), api_key='fixture-key', mode='paid',
                 settings=CloudSettings(), prompt='Tutor response', schema=None, timeout=2,
                 tutor_request=True)


@pytest.mark.parametrize(('mode', 'model', 'private'), [
    ('paid', 'vendor/model', True),
    ('paid', 'vendor/model:free', False),
    ('free', 'vendor/model:free', False),
])
def test_connection_probe_uses_selected_openrouter_privacy_mode(tmp_path, monkeypatch, mode, model, private):
    write_settings(tmp_path, CloudSettings(openrouter_modes={'source': mode}))
    seen = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog(model, '.000001' if private else '0', '.000002' if private else '0'))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        seen.append(json.loads(request.content)['provider'])
        return httpx.Response(200, json={'usage': {'cost': .001}, 'choices': [{'message': {'content': '{}'}}]})
    transport(monkeypatch, handler)
    from assessment_runtime.llm_client import _chat_completion
    with probe_policy(tmp_path, 'source', model, 'fixture-key'):
        assert _chat_completion('openrouter', model, 'Connection probe', 2, 'fixture-key', require_json_object=True) == '{}'
    assert len(seen) == 1
    if private:
        assert seen[0]['zdr'] is True and seen[0]['data_collection'] == 'deny'
    else:
        assert 'zdr' not in seen[0] and 'data_collection' not in seen[0]


def test_managed_paid_connection_probe_records_limited_success_without_claiming_format(tmp_path, monkeypatch):
    from assessment_runtime.llm_client import test_connection

    model = 'vendor/model'
    write_settings(tmp_path, CloudSettings(openrouter_modes={'source': 'paid'}))
    sends = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog(model, '.000001', '.000002'))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        sends.append(json.loads(request.content))
        return httpx.Response(200, json={'usage': {'cost': .001}, 'choices': [
            {'message': {'content': ''}, 'finish_reason': 'length'}]})
    transport(monkeypatch, handler)
    with probe_policy(tmp_path, 'source', model, 'fixture-key'):
        result = test_connection(provider='openrouter', model=model, api_key='fixture-key')
    assert result['ok'] and result['output_cutoff']
    assert result['content_preview'] == ''
    assert len(sends) == 1


@pytest.mark.parametrize(('model', 'private'), [('vendor/model:free', False), ('vendor/model', True)])
def test_unmanaged_connection_privacy_follows_model_for_tutor_and_probe(tmp_path, monkeypatch, model, private):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.llm_client import test_connection

    conn = connection(model)
    state = SimpleNamespace(prefs=AppPreferences(connections=[conn], active_connection_id=conn.connection_id))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', settings=CloudSettings())
    seen = []

    def fake_post(_url, payload, _headers, _timeout):
        seen.append(payload)
        prompt = payload['messages'][0]['content']
        content = prompt.split('exactly: ', 1)[1] if 'exactly: ' in prompt else '{}'
        return {'choices': [{'message': {'content': content}}]}

    monkeypatch.setattr('assessment_runtime.llm_client._post_json', fake_post)
    assert runtime._complete(runtime.primary, {'prompt': 'Tutor response', 'timeout': 2})['text'] == '{}'
    with probe_policy(tmp_path, conn.connection_id, conn.default_model, 'fixture-key'):
        assert test_connection(provider='openrouter', model=conn.default_model, api_key='fixture-key')['ok']
    assert len(seen) == 2
    for payload in seen:
        assert payload['model'] == model
        if private:
            assert payload['provider'] == {'zdr': True, 'data_collection': 'deny'}
        else:
            assert 'provider' not in payload


@pytest.mark.parametrize(('reasons', 'expected'), [
    ([{'reason': 'model-ignored-by-guardrail'}], 'workspace guardrail blocks'),
    ([{'reason': 'zdr-violation-by-account'}], 'No private (zero-retention) endpoint'),
    (None, 'No private (zero-retention) endpoint is available, or'),
])
def test_paid_route_maps_no_eligible_endpoint_404(tmp_path, monkeypatch, reasons, expected):
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog('vendor/model', '.000001', '.000002'))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        error = {'message': '0 endpoints out of 2 requested are available matching your guardrail restrictions and data policy.'}
        if reasons is not None:
            error['metadata'] = {'ineligibility_reasons': reasons}
        return httpx.Response(404, json={'error': error})
    transport(monkeypatch, handler)
    with pytest.raises(OpenRouterError) as caught:
        complete(root=tmp_path, connection=connection('vendor/model'), api_key='fixture-key', mode='paid',
                 settings=CloudSettings(), prompt='Tutor response', schema=None, timeout=2)
    assert caught.value.status == 404
    assert expected in str(caught.value)
    assert 'vendor/model' in str(caught.value)
    assert 'Choose another model in Vostavo' in str(caught.value)
    assert 'https://openrouter.ai/workspaces/default/guardrails' in str(caught.value)
    assert SpendingLedger(tmp_path).summary()['reserved_usd'] == 0


@pytest.mark.parametrize('model', ['', 'paid/model', 'openrouter/free', 'openrouter/auto:free'])
def test_free_mode_rejects_missing_paid_or_automatic_models(tmp_path, model, monkeypatch):
    transport(monkeypatch, lambda _: pytest.fail('Must not dispatch'))
    with pytest.raises(OpenRouterError):
        complete(root=tmp_path, connection=connection(model), api_key='test-key', mode='free', settings=CloudSettings(), prompt='test', schema=None, timeout=2)


def test_price_change_disables_free_dispatch(tmp_path, monkeypatch):
    def handler(request):
        assert request.method == 'GET'
        return httpx.Response(200, json=catalog('vendor/model:free', '0.01'))
    transport(monkeypatch, handler)
    with pytest.raises(OpenRouterError, match='no longer free') as caught:
        complete(root=tmp_path, connection=connection(), api_key='test-key', mode='free', settings=CloudSettings(), prompt='test', schema=None, timeout=2)
    assert getattr(caught.value, 'action', None) != 'review_limit'
    assert not SpendingLedger(tmp_path).summary()['unresolved_requests']


@pytest.mark.parametrize('remaining', [None, 0])
def test_paid_mode_requires_verified_remaining_key_limit(tmp_path, monkeypatch, remaining):
    def handler(request):
        assert request.method == 'GET'
        if request.url.path.endswith('/models'): return httpx.Response(200, json=catalog('vendor/model', '.000001', '.000002'))
        return httpx.Response(200, json={'data':{'limit':None if remaining is None else 5,'limit_remaining':remaining}})
    transport(monkeypatch, handler)
    with pytest.raises(OpenRouterError):
        complete(root=tmp_path, connection=connection('vendor/model'), api_key='test-key', mode='paid', settings=CloudSettings(), prompt='test', schema=None, timeout=2)


def test_paid_timeout_reservation_survives_and_success_reconciles(tmp_path, monkeypatch):
    failed = True
    def handler(request):
        if request.url.path.endswith('/models'): return httpx.Response(200, json=catalog('vendor/model', '.000001', '.000002'))
        if request.url.path.endswith('/key'): return httpx.Response(200, json={'data':{'limit':5,'limit_remaining':5}})
        assert SpendingLedger(tmp_path).summary()['reserved_usd'] > 0
        if failed: raise httpx.ReadTimeout('private provider error')
        return httpx.Response(200, json={'usage':{'cost':.001},'choices':[{'message':{'content':'{}'},'finish_reason':'stop'}]})
    transport(monkeypatch, handler)
    args = dict(root=tmp_path, connection=connection('vendor/model'), api_key='test-key', mode='paid', settings=CloudSettings(), prompt='test', schema=None, timeout=2)
    with pytest.raises(OpenRouterError): complete(**args)
    retained = SpendingLedger(tmp_path).summary()['reserved_usd']
    failed = False
    complete(**args)
    summary = SpendingLedger(tmp_path).summary()
    assert summary['reserved_usd'] == retained and summary['spent_usd'] == .001


def test_asr_partition_preserves_real_repetition_and_unknown_confidence():
    value = normalize({'text':'I I think', 'words':[{'start':0,'end':.2,'word':'I'}, {'start':.3,'end':.5,'word':'I'}, {'start':.6,'end':1,'word':'think'}]}, offset=10, keep_start=10.25, keep_end=11)
    assert [word['text'] for word in value['words']] == ['I', 'think']
    assert value['words'][0]['t0'] == 10.3
    assert value['compute_type_used'] is None and value['segment_diagnostics'] == []
    assert 'probability' not in value['words'][0]
    with pytest.raises(GroqASRError, match='timestamps'): normalize({'text':'speech', 'words':[]})


def test_fallback_only_after_known_free_quota_and_keeps_destination(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection()
    paid = connection('vendor/stronger', 'paid')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary, paid], active_connection_id=primary.connection_id))
    write_settings(tmp_path, CloudSettings(openrouter_modes={'source':'free','paid':'paid'}, fallback_connection_id='paid', paid_fallback_enabled=True))
    runtime = CloudRuntime(tmp_path, state, lambda c: 'key-' + c.connection_id)
    calls = []
    def dispatch(conn, message):
        calls.append(conn.connection_id)
        if conn.connection_id == 'source': raise OpenRouterError('quota', status=429)
        return {'text':'accepted','provider':'openrouter','model':conn.default_model}
    monkeypatch.setattr(runtime, '_complete', dispatch)
    message = {'operation':'completion','provider':'openrouter','model':primary.default_model}
    assert runtime.handle(message)['fallback_reason']
    assert runtime.handle(message)['model'] == paid.default_model
    assert calls == ['source','paid','paid']
    runtime.fallback = False
    monkeypatch.setattr(runtime, '_complete', lambda *_: (_ for _ in ()).throw(OpenRouterError('unknown remote outcome')))
    with pytest.raises(OpenRouterError): runtime.handle(message)
    assert not runtime.fallback


def test_paid_primary_quota_never_uses_configured_backup(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection('vendor/paid')
    backup = connection('vendor/backup', 'paid')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary, backup], active_connection_id='source'))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture', settings=CloudSettings(
        openrouter_modes={'source': 'paid', 'paid': 'paid'},
        fallback_connection_id='paid', paid_fallback_enabled=True))
    calls = []

    def dispatch(connection, _message):
        calls.append(connection.connection_id)
        raise OpenRouterError('quota', status=429)

    monkeypatch.setattr(runtime, '_complete', dispatch)
    with pytest.raises(OpenRouterError):
        runtime.handle({'operation': 'completion', 'provider': 'openrouter',
                        'model': primary.default_model, 'tutor_request': True})
    assert calls == ['source']


def test_late_free_attempt_and_late_paid_fallback_finish_with_separate_deadlines(tmp_path, monkeypatch):
    import time
    import app_core.openrouter_cloud as openrouter
    from app_backend.cloud_runtime import CloudRuntime
    free = connection('vendor/free:free')
    paid = connection('vendor/paid', 'paid')
    state = SimpleNamespace(prefs=AppPreferences(connections=[free, paid], active_connection_id='source'))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', settings=CloudSettings(
        openrouter_modes={'source': 'free', 'paid': 'paid'}, fallback_connection_id='paid',
        paid_fallback_enabled=True))
    monkeypatch.setattr(openrouter, 'FREE_TUTOR_TOTAL_DEADLINE_SEC', .07)
    monkeypatch.setattr(openrouter, 'PAID_TUTOR_TOTAL_DEADLINE_SEC', .07)
    sends = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json={'data': catalog(free.default_model)['data'] +
                                               catalog(paid.default_model, '.000001', '.000001')['data']})
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        body = json.loads(request.content)
        sends.append(body['model'])
        time.sleep(.04)
        if body['model'] == free.default_model:
            return httpx.Response(429, json={'error': 'free quota'})
        return httpx.Response(200, json={'usage': {'cost': .01}, 'choices': [
            {'message': {'content': 'accepted'}}]})
    transport(monkeypatch, handler)
    result = runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': free.default_model,
                             'prompt': 'Tutor response', 'timeout': 120, 'max_output_tokens': 8192,
                             'json_object': True, 'tutor_request': True})
    assert result['text'] == 'accepted'
    assert sends == [free.default_model, paid.default_model]


def test_paid_tutor_fallback_sends_destination_limit_and_settles_one_cutoff(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.llm_client import PaidTutorOutputLimitError
    free = connection('vendor/free:free')
    paid = connection('vendor/paid', 'paid')
    state = SimpleNamespace(prefs=AppPreferences(connections=[free, paid], active_connection_id='source'))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', cache_root=tmp_path / 'stages',
                           settings=CloudSettings(openrouter_modes={'source': 'free', 'paid': 'paid'},
                                                  fallback_connection_id='paid', paid_fallback_enabled=True))
    sends = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json={'data': catalog(free.default_model)['data'] +
                                               catalog(paid.default_model, '.000001', '.000001')['data']})
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        body = json.loads(request.content)
        sends.append(body)
        if body['model'] == free.default_model:
            return httpx.Response(429, json={'error': 'free quota'})
        return httpx.Response(200, json={'usage': {'cost': .063}, 'choices': [
            {'message': {'content': None}, 'finish_reason': 'length'}]})
    transport(monkeypatch, handler)
    with pytest.raises(PaidTutorOutputLimitError) as failure:
        runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': free.default_model,
                        'prompt': 'Tutor response', 'timeout': 120, 'max_output_tokens': 8192,
                        'json_object': True, 'tutor_request': True})
    assert failure.value.cost_usd == .063
    assert [(body['model'], body['max_tokens']) for body in sends] == [
        (free.default_model, 8192), (paid.default_model, 16384)]
    assert SpendingLedger(tmp_path).summary()['spent_usd'] == .063


def test_settings_refuse_implicit_paid_fallback_and_unknown_schema(tmp_path):
    from pydantic import ValidationError
    with pytest.raises(ValidationError): CloudSettings(paid_fallback_enabled=True)
    with pytest.raises(ValidationError): CloudSettings(version=2)
    settings = CloudSettings(asr_provider='groq', asr_connection_id='groq')
    write_settings(tmp_path, settings)
    assert read_settings(tmp_path) == settings


def test_loopback_openrouter_wrong_state_replay_and_backend_only_key(monkeypatch):
    from app_core.openrouter_auth import OpenRouterAuth
    published = Mock(return_value=('new-connection', False))
    original_client = httpx.Client
    def client(**kwargs):
        def handler(request):
            assert request.url == 'https://openrouter.ai/api/v1/auth/keys'
            body = json.loads(request.content)
            assert body['code_challenge_method'] == 'S256' and body['code_verifier']
            return httpx.Response(200, json={'key':'fixture-key'})
        return original_client(transport=httpx.MockTransport(handler), **kwargs)
    monkeypatch.setattr('app_core.openrouter_auth.httpx.Client', client)
    owner = OpenRouterAuth(published)
    try:
        attempt = owner.start()
        query = parse_qs(urlsplit(attempt['authorization_url']).query)
        assert query['limit'] == ['5'] and query['key_label'] == ['Vostavo']
        callback = query['callback_url'][0]
        with original_client(timeout=2) as real:
            assert real.get(callback, params={'state':'wrong','code':'fixture-code'}).status_code == 400
            assert owner.status(attempt['attempt_id'])['status'] == 'waiting'
            assert real.get(callback.replace('/callback', '/wrong'), params={'state':query['state'][0], 'code':'fixture-code'}).status_code == 400
            assert real.get(callback, params={'state':query['state'][0], 'code':'fixture-code'}, headers={'Host':'wrong.invalid'}).status_code == 400
            assert owner.status(attempt['attempt_id'])['status'] == 'waiting'
            params = {'state':query['state'][0],'code':'fixture-code'}
            assert real.get(callback, params=params).status_code == 200
            # Successful callbacks close their listener; a racing replay may
            # receive 400 or encounter the already-closed socket.
            try:
                assert real.get(callback, params=params).status_code == 400
            except httpx.TransportError:
                assert owner.server is None
        published.assert_called_once_with('fixture-key')
        assert owner.status(attempt['attempt_id']) == {
            'status': 'connected', 'connection_id': 'new-connection', 'became_active': False}
        assert 'fixture-key' not in repr(owner.pending)
    finally:
        owner.close()


@pytest.mark.parametrize(('limit', 'remaining', 'expected'), [
    (None, None, 'limit_required'), ('5', '4', 'ready'), ('5', '0', 'limit_exhausted'),
])
def test_paid_key_limit_check_matches_managed_route(monkeypatch, limit, remaining, expected):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'data': {'limit': limit, 'limit_remaining': remaining}})
    transport(monkeypatch, handler)
    assert paid_key_limit_status('fixture-key') == expected
    assert str(requests[0].url) == 'https://openrouter.ai/api/v1/key'
    assert requests[0].headers['Authorization'] == 'Bearer fixture-key'


@pytest.mark.parametrize('outcome', ['timeout', 'unavailable', 'valid'])
def test_paid_choice_catalog_is_public_and_outage_does_not_block(monkeypatch, outcome):
    calls = []
    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        assert 'authorization' not in request.headers
        if outcome == 'timeout':
            raise httpx.ReadTimeout('timeout')
        if outcome == 'unavailable':
            return httpx.Response(503)
        return httpx.Response(200, json=catalog('google/gemini-4-hydrogen', '.000001', '.000002'))
    transport(monkeypatch, handler)
    assert paid_key_limit_status('fixture') == 'ready'
    assert calls == ['/api/v1/key', '/api/v1/models']


def test_key_settings_opener_requires_local_session_and_origin(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    from app_backend.desktop_session import TOKEN_ENV, TOKEN_HEADER
    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8860)
    monkeypatch.setenv(TOKEN_ENV, 'test-session')
    opener = Mock(return_value=True)
    monkeypatch.setattr('app_core.openrouter_auth.webbrowser.open', opener)
    with TestClient(create_app(config), base_url='http://127.0.0.1:8860') as client:
        path = '/v1/runtime/cloud/openrouter/key-settings/open-browser'
        headers = {'X-Vostavo-Client': 'desktop', TOKEN_HEADER: 'test-session'}
        assert client.post(path, headers={'X-Vostavo-Client': 'desktop'}).status_code == 401
        assert client.post(path, headers={TOKEN_HEADER: 'test-session'}).status_code == 403
        assert client.post(path, headers={**headers, 'Origin': 'https://other.invalid'}).status_code == 403
        opener.assert_not_called()
        assert client.post(path, headers=headers, json={'url': 'https://other.invalid'}).json() == {'opened': True}
        opener.assert_called_once_with('https://openrouter.ai/settings/keys')
        opener.return_value = False
        assert client.post(path, headers=headers).status_code == 400


def test_paid_key_limit_route_uses_saved_connection_without_exposing_key(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    from test_app_backend_api import persist_runtime_settings_seed
    from app_core.state import AppState
    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8860)
    persist_runtime_settings_seed(config, AppState(prefs=AppPreferences(connections=[connection()], active_connection_id='source')))
    monkeypatch.setattr('app_backend.cloud_routes.resolve_connection_runtime', lambda _: SimpleNamespace(api_key='fixture-key'))
    checked = []
    def check(key):
        checked.append(key)
        return 'limit_required' if len(checked) == 1 else 'ready'
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', check)
    with TestClient(create_app(config), base_url='http://127.0.0.1:8860') as client:
        path = '/v1/runtime/cloud/openrouter/connections/source/paid-readiness'
        assert client.get(path).status_code == 403
        assert client.get(path, headers={'X-Vostavo-Client': 'desktop'}).json() == {'status': 'limit_required'}
        assert client.get(path, headers={'X-Vostavo-Client': 'desktop'}).json() == {'status': 'ready'}
        assert client.get(path.replace('source', 'missing'), headers={'X-Vostavo-Client': 'desktop'}).json() == {'status': 'reconnect'}
    assert checked == ['fixture-key', 'fixture-key']


def test_submission_id_is_idempotent_even_while_first_job_runs(tmp_path, monkeypatch):
    from app_backend.config import build_backend_runtime_config
    from app_backend.contracts import AssessmentCreateRequest
    from app_backend.jobs import JobManager
    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8860)
    manager = JobManager(config)
    upload = manager.register_upload(data=b'fixture audio', filename='sample.wav')
    process = Mock()
    process.is_alive.return_value = True
    factory = Mock(return_value=process)
    monkeypatch.setattr(manager._ctx, 'Process', factory)
    request = AssessmentCreateRequest(request_id='stable-uuid', audio_id=upload.audio_id, whisper='small', provider='openrouter', llm_model='model', expected_language='it', feedback_language='en', speaker_id='fixture', task_family='free_monologue', theme='test', target_duration_sec=90)
    created = manager.submit(request)
    assert manager.submit(request).assessment_id == created.assessment_id
    assert factory.call_count == 1
    with pytest.raises(ValueError, match='different request'):
        manager.submit(request.model_copy(update={'theme':'different'}))
    manager._processes.clear()


def test_report_revisions_keep_one_take_and_original_files(tmp_path, monkeypatch):
    import csv
    import assess_speaking
    from test_assessment_runner import _assessment_payload
    from assessment_runtime.runner import AssessmentRunRequest, execute_assessment_run
    monkeypatch.setattr(assess_speaking, 'run_assessment', lambda *_a, **_kw: deepcopy(_assessment_payload()))
    monkeypatch.setattr(assess_speaking, 'build_progress_delta', lambda *_a, **_kw: None)
    request = AssessmentRunRequest(audio=tmp_path/'sample.wav', stage_cache_dir=tmp_path/'stages', log_dir=tmp_path/'reports')
    first = execute_assessment_run(request)
    second = execute_assessment_run(request)
    assert first.report['session_id'] == second.report['session_id']
    assert first.report_path != second.report_path
    assert first.report_path.exists() and second.report_path.exists()
    with (request.log_dir/'history.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and rows[0]['report_path'] == str(second.report_path)


def test_score_delta_compares_raw_to_raw_and_never_claims_paraphrase_resolution(tmp_path, monkeypatch):
    import assess_speaking
    from test_assess_speaking import _sample_report
    current = _sample_report(overall=4)
    current['scores']['llm'] = 4.2
    current['coaching']['top_3_priorities'] = ['Explain the destination']
    row = {'speaker_id':current['input']['speaker_id'], 'task_family':current['input']['task_family'], 'learning_language':current['input'].get('learning_language', current['input']['expected_language']), 'session_id':'prior', 'overall':4, 'final_score':3.68, 'wpm':82.8, 'top_priority_1':'Add the place you visited'}
    path = tmp_path/'history.csv'
    assess_speaking.append_history(path, row)
    monkeypatch.setattr('assessment_runtime.comparison.comparable_history_rows', lambda *_: [row])
    result = assess_speaking.build_progress_delta(path, current, practice={})
    assert result['score_delta']['overall'] == 0
    assert result['new_priorities'] == result['resolved_priorities'] == []
    assert result['previous_priorities'] != result['latest_priorities']


def test_cloud_broker_never_passes_key_to_worker_or_persisted_request(tmp_path, monkeypatch):
    from app_backend.config import build_backend_runtime_config
    from app_backend.contracts import AssessmentCreateRequest
    from app_backend.jobs import JobManager
    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8860)
    manager = JobManager(config)
    upload = manager.register_upload(data=b'fixture audio', filename='sample.wav')
    process = Mock()
    process.is_alive.return_value = False
    factory = Mock(return_value=process)
    monkeypatch.setattr(manager._ctx, 'Process', factory)
    runtime = SimpleNamespace(settings=CloudSettings(), primary=None)
    request = AssessmentCreateRequest(audio_id=upload.audio_id, whisper='small', provider='groq', llm_model='model', expected_language='it', feedback_language='en', speaker_id='fixture', task_family='free_monologue', theme='test', target_duration_sec=90, llm_api_key='must-not-leak')
    created = manager.submit(request, cloud_runtime=runtime)
    worker_request = factory.call_args.kwargs['args'][1]
    assert worker_request['cloud_broker'] and not worker_request['llm_api_key']
    assert 'must-not-leak' not in (config.jobs_dir/(created.assessment_id+'.json')).read_text()
    manager._processes.clear()


def test_groq_quota_uses_only_explicit_paid_fallback(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.responses_client import ResponsesError
    primary = ProviderConnection(connection_id='groq', provider_kind='groq', default_model='text-model')
    paid = connection('vendor/stronger', 'paid')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary, paid], active_connection_id='groq'))
    write_settings(tmp_path, CloudSettings(openrouter_modes={'paid':'paid'}, fallback_connection_id='paid', paid_fallback_enabled=True))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture')
    def dispatch(conn, _message):
        if conn.provider_kind == 'groq': raise ResponsesError('quota', status=429)
        return {'text':'{}','provider':'openrouter','model':conn.default_model}
    monkeypatch.setattr(runtime, '_complete', dispatch)
    message = {'operation':'completion','provider':'groq','model':'text-model'}
    assert runtime.handle(message)['model'] == paid.default_model
    runtime.fallback = False
    runtime.cancelled = lambda: True
    with pytest.raises(CloudPolicyError, match='cancelled'): runtime.handle(message)
    assert not runtime.fallback


@pytest.mark.parametrize('failure', [
    'timeout', 'connection_lost', 'server_error', 'cut_off', 'invalid_answer',
])
def test_billed_tutor_primary_does_not_send_paid_fallback_after_uncertain_failure(tmp_path, monkeypatch, failure):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.responses_client import ResponsesError
    from assessment_runtime.llm_client import PaidTutorOutputLimitError, PaidTutorInvalidAnswerError

    primary = ProviderConnection(connection_id='groq', provider_kind='groq', default_model='text-model')
    paid = connection('vendor/stronger', 'paid')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary, paid], active_connection_id='groq'))
    write_settings(tmp_path, CloudSettings(openrouter_modes={'paid': 'paid'},
        fallback_connection_id='paid', paid_fallback_enabled=True))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture')
    errors = {
        'timeout': ResponsesError('timed out'),
        'connection_lost': ResponsesError('connection lost'),
        'server_error': ResponsesError('server error', status=503),
        'cut_off': PaidTutorOutputLimitError(),
        'invalid_answer': PaidTutorInvalidAnswerError(),
    }
    calls = []
    def dispatch(conn, _message):
        calls.append(conn.connection_id)
        raise errors[failure]
    monkeypatch.setattr(runtime, '_complete', dispatch)
    with pytest.raises(type(errors[failure])):
        runtime.handle({'operation': 'completion', 'provider': 'groq', 'model': 'text-model', 'tutor_request': True})
    assert calls == ['groq']
    assert not runtime.fallback


def test_groq_429_may_send_one_paid_fallback_and_stops_if_it_fails(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.responses_client import ResponsesError

    primary = ProviderConnection(connection_id='groq', provider_kind='groq', default_model='text-model')
    paid = connection('vendor/stronger', 'paid')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary, paid], active_connection_id='groq'))
    write_settings(tmp_path, CloudSettings(openrouter_modes={'paid': 'paid'},
        fallback_connection_id='paid', paid_fallback_enabled=True))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture')
    calls = []
    def dispatch(conn, _message):
        calls.append(conn.connection_id)
        if conn.connection_id == 'groq': raise ResponsesError('quota', status=429)
        raise OpenRouterError('fallback unavailable', status=503)
    monkeypatch.setattr(runtime, '_complete', dispatch)
    with pytest.raises(OpenRouterError, match='fallback unavailable'):
        runtime.handle({'operation': 'completion', 'provider': 'groq', 'model': 'text-model', 'tutor_request': True})
    assert calls == ['groq', 'paid']


@pytest.mark.parametrize('provider', ['groq', 'chatgpt'])
@pytest.mark.parametrize('kind', ['tutor', 'coaching'])
def test_paid_openrouter_fallback_uses_destination_json_protocol(tmp_path, monkeypatch, provider, kind):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.llm_client import _generation_payload
    from assessment_runtime.responses_client import ResponsesError

    primary = ProviderConnection(connection_id='primary', provider_kind=provider, default_model='source-model')
    paid = connection('google/gemini-3.8-flash', 'paid')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary, paid], active_connection_id='primary'))
    write_settings(tmp_path, CloudSettings(openrouter_modes={'paid': 'paid'}, fallback_connection_id='paid', paid_fallback_enabled=True))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture')
    monkeypatch.setattr(runtime, '_key', lambda _: 'fixture')
    calls = []
    def reject_primary(**_kwargs):
        raise ResponsesError('quota', status=429)
    def accept_fallback(**kwargs):
        calls.append(kwargs)
        return {'text': '{}', 'provider': 'openrouter', 'model': paid.default_model}
    monkeypatch.setattr('assessment_runtime.responses_client.complete', reject_primary)
    monkeypatch.setattr('app_core.openrouter_cloud.complete', accept_fallback)
    schema = _generation_payload(provider, kind, target_duration_sec=90,
                                 feedback_language='en', practice_language='en')['response_format']['json_schema']
    message = {'operation': 'completion', 'provider': provider, 'model': primary.default_model,
               'prompt': 'synthetic tutor prompt', 'schema': schema, 'json_object': True, 'timeout': 2}

    assert runtime.handle(message)['fallback_reason'] == 'free_provider_quota_or_service'
    assert runtime.handle(message)['model'] == paid.default_model  # resumed fallback route
    assert len(calls) == 2
    assert all(call['schema'] is None and call['json_object'] is True for call in calls)


def test_groq_encodes_with_packaged_pyav_and_reuses_verified_chunks(tmp_path, monkeypatch):
    import io
    import wave
    import av
    import numpy as np
    from assessment_runtime.groq_asr import transcribe
    source = tmp_path / 'synthetic.wav'
    with wave.open(str(source), 'wb') as audio:
        audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(16000)
        audio.writeframes(np.zeros(32000, dtype='<i2').tobytes())
    import secrets
    replacement = secrets.token_hex()
    calls = []
    def handler(request):
        calls.append(request.headers['authorization'] == 'Bearer ' + replacement)
        body = request.read()
        start = body.index(b'fLaC')
        payload = body[start:body.index(b'\r\n--', start)]
        with av.open(io.BytesIO(payload)) as audio:
            assert audio.streams.audio[0].codec_context.sample_rate == 16000
            assert audio.streams.audio[0].codec_context.channels == 1
            assert sum(frame.samples for frame in audio.decode(audio=0)) == 32000
        return httpx.Response(200, json={'text':'I I think','words':[{'start':0,'end':.3,'word':'I'},{'start':.4,'end':.7,'word':'I'},{'start':.8,'end':1.1,'word':'think'}]})
    transport(monkeypatch, handler)
    monkeypatch.setenv('PATH', '')
    cache = StageCache(tmp_path / 'chunks')
    args = dict(api_key='fixture-key', model='whisper-large-v3', cached=cache.run, read_key=lambda: replacement)
    first = transcribe(source, **args)
    assert transcribe(source, **args) == first and len(calls) == 1
    assert first['text'] == 'I I think' and len(first['words']) == 3
    transcribe(source, **{**args, 'model':'whisper-large-v3-turbo'})
    assert calls == [True, True]


def test_reconciliation_preserves_audit_and_rejects_duplicate_or_unknown(tmp_path):
    ledger = SpendingLedger(tmp_path)
    identity = ledger.reserve(Decimal('0.1'), 5, 'paid')
    ledger.reconcile(identity, 0, source='user_confirmed_provider_cost')
    row = json.loads(ledger.path.read_text())['requests'][identity]
    assert row['reconciliation_source'] == 'user_confirmed_provider_cost' and row['reconciled_at']
    assert ledger.summary()['reserved_usd'] == 0
    with pytest.raises(CloudPolicyError): ledger.reconcile(identity, .2)
    with pytest.raises(CloudPolicyError): ledger.reconcile('missing', 0)


def test_cloud_routes_validate_connections_cost_confirmation_and_local_access(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    from test_app_backend_api import persist_runtime_settings_seed
    from app_core.state import AppState
    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8860)
    groq = ProviderConnection(connection_id='speech', provider_kind='groq', default_model='openai/gpt-oss-120b')
    state = AppState(prefs=AppPreferences(connections=[groq, connection()], active_connection_id='source'))
    persist_runtime_settings_seed(config, state)
    with TestClient(create_app(config), base_url='http://127.0.0.1:8860') as client:
        headers = {'X-Vostavo-Client':'desktop'}
        assert client.get('/v1/runtime/cloud').status_code == 403
        settings = CloudSettings(asr_provider='groq', asr_connection_id='speech', openrouter_modes={'source':'free'})
        assert client.put('/v1/runtime/cloud', headers=headers, json=settings.model_dump()).status_code == 200
        assert client.get('/v1/runtime/settings').json()['asr_provider'] == 'groq'
        bad = settings.model_copy(update={'asr_connection_id':'source'})
        assert client.put('/v1/runtime/cloud', headers=headers, json=bad.model_dump()).status_code == 400
        ledger = SpendingLedger(config.app_data.root)
        identity = ledger.reserve(Decimal('.1'), 5, 'source')
        path = f'/v1/runtime/cloud/spending/{identity}/reconcile'
        assert client.post(path, headers=headers, json={'actual_cost_usd':0,'provider_cost_confirmed':False}).status_code == 422
        assert ledger.summary()['reserved_usd'] == .1
        assert client.post(path, headers=headers, json={'actual_cost_usd':.02,'provider_cost_confirmed':True}).status_code == 200
        assert ledger.summary()['spent_usd'] == .02 and ledger.summary()['reserved_usd'] == 0
        assert client.post(path, headers=headers, json={'actual_cost_usd':0,'provider_cost_confirmed':True}).status_code == 400


def test_backend_reply_cache_retains_paid_success_after_worker_disappears(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection('vendor/model')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    write_settings(tmp_path, CloudSettings(openrouter_modes={'source':'paid'}))
    message = {'operation':'completion','provider':'openrouter','model':primary.default_model,'prompt':'same prompt','timeout':500,'schema':None}
    first = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', cache_root=tmp_path/'stages')
    produce = Mock(return_value={'text':'valid paid output','provider':'openrouter','model':primary.default_model,'cost_usd':.01,'reservation_id':'original-charge'})
    monkeypatch.setattr(first, '_complete', produce)
    assert first.handle(message)['cost_usd'] == .01
    assert produce.call_args[0][1]['timeout'] == 120
    restarted = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', cache_root=tmp_path/'stages')
    monkeypatch.setattr(restarted, '_complete', lambda *_: pytest.fail('A completed provider reply must not be paid for again'))
    result = restarted.handle(message)
    assert result['text'] == 'valid paid output' and result['cache_reused']
    assert result['cost_usd'] == 0 and result['original_cost_usd'] == .01


@pytest.mark.parametrize(('provider', 'endpoint_url', 'regenerate'), [
    ('ollama', 'http://localhost:11434/v1', True),
    ('ollama', 'https://ollama.com/v1', False),
    ('openrouter', None, False),
])
def test_broker_reply_cache_invalidates_v3_only_for_local_ollama(tmp_path, monkeypatch, provider, endpoint_url, regenerate):
    from app_backend.cloud_runtime import CloudRuntime
    primary = ProviderConnection(connection_id='source', provider_kind=provider, default_model='fixture',
                                 base_url=endpoint_url, secret_ref='reference')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id='source'))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', cache_root=tmp_path/'stages')
    message = {'operation': 'completion', 'provider': provider, 'model': 'fixture',
               'prompt': 'same Tutor prompt', 'timeout': 12, 'schema': None,
               'native_context_size': 16384}
    old_identity = {'connection_id': 'source', 'provider': provider, 'model': 'fixture',
                    'base_url': endpoint_url, 'mode': None, 'prompt': message['prompt'], 'schema': None,
                    'max_output_tokens': runtime.settings.max_output_tokens, 'json_object': False, 'version': 1}
    old_name = 'reply-' + hashlib.sha256(json.dumps(old_identity, sort_keys=True).encode()).hexdigest()
    StageCache(tmp_path/'stages'/'cloud-replies').run(old_name, old_identity, lambda: {
        'text': 'v3 reply', 'provider': provider, 'model': 'fixture', 'cost_usd': None})
    fresh = Mock(return_value={'text': 'v4 reply', 'provider': provider, 'model': 'fixture', 'cost_usd': None})
    monkeypatch.setattr(runtime, '_complete', fresh)
    result = runtime.handle(message)
    assert result['text'] == ('v4 reply' if regenerate else 'v3 reply')
    assert fresh.call_count == int(regenerate)


def test_brokered_ollama_tutor_repair_keeps_first_context_size(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.cloud_transport import completion
    from assessment_runtime.llm_client import LLMSchemaError, generate_tutor
    primary = ProviderConnection(connection_id='source', provider_kind='ollama', default_model='fixture',
                                 base_url='http://localhost:11434/v1')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id='source'))
    runtime = CloudRuntime(tmp_path, state, lambda _: '', cache_root=tmp_path/'stages')
    requests = []
    def broker(message):
        requests.append(message)
        reset = completion.set(None)  # Simulate the broker's separate process.
        try:
            return runtime.handle(message)
        finally:
            completion.reset(reset)
    replies = Mock(return_value={'message': {'content': '{}'}, 'done': True, 'done_reason': 'stop'})
    monkeypatch.setattr('assessment_runtime.llm_client._post_json', replies)
    reset = completion.set(broker)
    try:
        with pytest.raises(LLMSchemaError):
            generate_tutor('ollama', 'fixture', 'a' * 5000, transcript='learner transcript',
                           base_url='http://localhost:11434/v1')
    finally:
        completion.reset(reset)
    sent = [call.args[1] for call in replies.call_args_list]
    assert len(sent) == 2
    assert [payload['options']['num_ctx'] for payload in sent] == [16384, 16384]
    assert [message['native_context_size'] for message in requests if message['operation'] == 'completion'] == [16384, 16384]
    assert 'previous JSON failed' in sent[1]['messages'][0]['content']


def test_managed_openrouter_tutor_receives_full_output_budget(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection('google/gemini-3.8-flash')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key',
                           settings=CloudSettings(openrouter_modes={'source': 'paid'}))
    sent = []
    monkeypatch.setattr('app_core.openrouter_cloud.complete', lambda **kwargs:
                        (sent.append(kwargs) or {'text': 'complete'}))
    result = runtime.handle({'operation': 'completion', 'provider': 'openrouter',
                             'model': primary.default_model, 'prompt': 'Tutor response',
                             'timeout': 30, 'max_output_tokens': 8192, 'json_object': True})
    assert result['text'] == 'complete'
    assert sent[0]['settings'].max_output_tokens == 8192
    assert sent[0]['json_object'] is True


def test_managed_openrouter_tutor_requests_json_object_mode(tmp_path, monkeypatch):
    seen = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog('vendor/model:free'))
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}]})
    transport(monkeypatch, handler)
    result = complete(root=tmp_path, connection=connection(), api_key='fixture-key', mode='free',
                      settings=CloudSettings(max_output_tokens=8192), prompt='Tutor response', schema=None,
                      timeout=2, json_object=True)
    assert result['text'] == '{}'
    assert seen[0]['response_format'] == {'type': 'json_object'}
    assert seen[0]['max_tokens'] == 8192


def test_global_hydrogen_tutor_request_matches_quality_gate_fields(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection('google/gemini-4-hydrogen')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key',
                           settings=CloudSettings(openrouter_modes={'source': 'paid'}))
    sent = []
    timeouts = []
    reservations = []
    def handler(request):
        if request.url.path.endswith('/models'):
            data = catalog(primary.default_model, '.0000015', '.0000075')
            data['data'][0]['supported_parameters'].append('temperature')
            return httpx.Response(200, json=data)
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        sent.append(json.loads(request.content))
        timeouts.append(request.extensions['timeout']['read'])
        rows = json.loads((tmp_path / 'cloud-spending.json').read_text())['requests']
        reservations.append(Decimal(list(rows.values())[-1]['amount']))
        return httpx.Response(200, json={'usage': {'cost': .04}, 'choices': [{'message': {'content': '{}'}}]})
    transport(monkeypatch, handler)
    runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': primary.default_model,
                    'prompt': 'Tutor response', 'timeout': 300, 'max_output_tokens': 16384,
                    'schema': None, 'json_object': True, 'tutor_request': True})
    assert len(sent) == 1
    assert timeouts == [240]
    assert reservations[0] == Decimal('0.13749120')  # exact fixture reservation
    body = sent[0]
    assert body['model'] == 'google/gemini-4-hydrogen'
    assert body['max_tokens'] == 16384
    assert body['temperature'] == 0.2
    assert body['response_format'] == {'type': 'json_object'}
    assert {key: body['provider'][key] for key in ('zdr', 'data_collection', 'require_parameters')} == {
        'zdr': True, 'data_collection': 'deny', 'require_parameters': True}
    assert 'order' not in body['provider']
    assert 'reasoning' not in body
    runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': primary.default_model,
                    'prompt': 'Tutor response', 'timeout': 300, 'max_output_tokens': 8192,
                    'schema': None, 'json_object': True, 'tutor_request': True})
    original = {**sent[1], 'max_tokens': 16384}
    assert original == body


@pytest.mark.parametrize('language', ['en', 'it'])
@pytest.mark.parametrize('duration', [300, 1200])
def test_fast_speech_full_context_reservation_fits_displayed_current_price(tmp_path, monkeypatch, language, duration):
    import re
    from assessment_runtime.tutor import tutor_prompt
    from app_backend.uploads import MAX_UPLOAD_SECONDS, MAX_RECORDING_SECONDS
    assert {MAX_RECORDING_SECONDS, MAX_UPLOAD_SECONDS} == {300, 1200}
    cases = json.loads((Path(__file__).parent.parent / 'benchmarks/feedback_quality/corpus_synthetic.json').read_text())
    case = max((item for item in cases if item['language'] == language),
               key=lambda item: len(item['transcript'].encode('utf-8')))
    words = case['transcript'].split()
    count = duration * 300 // 60  # intentionally fast 300 spoken words per minute
    transcript = ' '.join((words * ((count + len(words) - 1) // len(words)))[:count])
    recent = [f"{transcript[i * 25:(i + 1) * 25]} → {transcript[(i + 1) * 25:(i + 2) * 25]}"
              for i in range(5)]
    prompt = tutor_prompt(transcript, language=language, feedback_language=language,
                          target_cefr='C1', theme=case['theme'], target_duration_sec=duration,
                          recent_errors=recent)
    prices = json.loads((Path(__file__).parent / 'fixtures/openrouter_text_prices.json').read_text())['google/gemini-4-hydrogen']
    shown = re.search(r'HYDROGEN_UPPER_COST_CENTS = "(\d+)"',
                      (Path(__file__).parent.parent / 'frontend/src/lib/setup/primaryTutorRoute.ts').read_text())
    assert shown is not None
    reservations = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json={'data': [{'id': 'google/gemini-4-hydrogen',
                'pricing': prices, 'supported_parameters': ['response_format', 'temperature']}]})
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        body = json.loads(request.content)
        assert body['max_tokens'] == 16384 and body['response_format'] == {'type': 'json_object'}
        rows = json.loads((tmp_path / 'cloud-spending.json').read_text())['requests']
        reservations.append(Decimal(list(rows.values())[-1]['amount']))
        return httpx.Response(200, json={'usage': {'cost': .01}, 'choices': [{'message': {'content': '{}'}}]})
    transport(monkeypatch, handler)
    complete(root=tmp_path, connection=connection('google/gemini-4-hydrogen'), api_key='fixture-key',
             mode='paid', settings=CloudSettings().model_copy(update={'max_output_tokens': 16384}),
             prompt=prompt, schema=None, timeout=240, json_object=True, tutor_request=True,
             tutor_temperature=.2)
    assert len(reservations) == 1
    assert reservations[0] <= Decimal(shown.group(1)) / 100, (language, duration, reservations[0])


def test_manual_paid_tutor_cutoff_uses_typed_failure_without_automatic_resend(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.llm_client import LLMClientError, PaidTutorOutputLimitError
    primary = connection('google/gemini-4-hydrogen')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', settings=CloudSettings())
    sent = Mock(side_effect=PaidTutorOutputLimitError(.014))
    monkeypatch.setattr('assessment_runtime.llm_client._chat_completion', sent)
    with pytest.raises(PaidTutorOutputLimitError):
        runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': primary.default_model,
                        'prompt': 'Tutor response', 'timeout': 180, 'max_output_tokens': 16384,
                        'json_object': True, 'tutor_request': True})
    sent.assert_called_once()
    assert sent.call_args.args[3] == 240


def test_paid_tutor_cutoff_settles_charge_without_caching_a_reply(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.llm_client import PaidTutorOutputLimitError
    primary = connection('google/gemini-4-hydrogen')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    cache_root = tmp_path / 'stages'
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', cache_root=cache_root,
                           settings=CloudSettings(openrouter_modes={'source': 'paid'}))
    sends = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog(primary.default_model, '.0000015', '.0000075'))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        sends.append(json.loads(request.content))
        return httpx.Response(200, json={'usage': {'cost': .063}, 'choices': [
            {'message': {'content': None}, 'finish_reason': 'length'}]})
    transport(monkeypatch, handler)
    message = {'operation': 'completion', 'provider': 'openrouter', 'model': primary.default_model,
               'prompt': 'Tutor response', 'timeout': 30, 'max_output_tokens': 16384,
               'json_object': True, 'tutor_request': True}
    with pytest.raises(PaidTutorOutputLimitError) as failure:
        runtime.handle(message)
    assert failure.value.cost_usd == .063
    assert len(sends) == 1 and sends[0]['max_tokens'] == 16384
    assert SpendingLedger(tmp_path).summary()['spent_usd'] == .063
    assert not (cache_root / 'cloud-replies' / 'manifest.json').exists()


@pytest.mark.parametrize(('reply', 'error_type', 'cost', 'message'), [
    (401, OpenRouterError, 0, 'saved key'),
    (403, OpenRouterError, 0, 'denied'),
    (402, OpenRouterError, 0, 'insufficient credits'),
    (404, OpenRouterError, 0, 'guardrail'),
    (429, OpenRouterError, 0, 'request limit'),
    ('connect', OpenRouterError, 0, 'could not be reached'),
    (408, PaidTutorRequestError, None, 'may be unknown'),
    (502, PaidTutorRequestError, None, 'may be unknown'),
    ('502-cost', PaidTutorRequestError, .021, 'charge of \\$0.021'),
    ('402-cost', PaidTutorRequestError, .005, 'charge of \\$0.005'),
    ('502-zero', PaidTutorRequestError, 0, 'reported no charge'),
    ('refusal-zero', PaidTutorRequestError, 0, 'reported no charge'),
    ('refusal', PaidTutorRequestError, .014, 'charge of \\$0.014'),
])
def test_paid_rejection_and_charge_text_agree_with_ledger(tmp_path, monkeypatch, reply, error_type, cost, message):
    primary = connection('vendor/paid')
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog(primary.default_model, '.000001', '.000001'))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        if reply == 'connect':
            raise httpx.ConnectError('fixture connection refused')
        if reply == 404:
            return httpx.Response(404, json={'error': {'message':
                'No endpoints matching your guardrail restrictions and data policy',
                'metadata': {'ineligibility_reasons': [{'reason': 'guardrail_blocked'}]}}})
        if reply == '502-cost':
            return httpx.Response(502, json={'error': 'temporary', 'usage': {'cost': .021}})
        if reply == '502-zero':
            return httpx.Response(502, json={'error': 'temporary', 'usage': {'cost': 0}})
        if reply == '402-cost':
            return httpx.Response(402, json={'error': 'credits', 'usage': {'cost': .005}})
        if reply == 'refusal':
            return httpx.Response(200, json={'usage': {'cost': .014}, 'choices': [
                {'message': {'refusal': 'cannot answer', 'content': None}}]})
        if reply == 'refusal-zero':
            return httpx.Response(200, json={'usage': {'cost': 0}, 'choices': [
                {'message': {'refusal': 'cannot answer', 'content': None}}]})
        return httpx.Response(reply, json={'error': 'fixture rejection'})
    transport(monkeypatch, handler)
    with pytest.raises(error_type, match=message) as failure:
        complete(root=tmp_path, connection=primary, api_key='fixture-key', mode='paid',
                 settings=CloudSettings().model_copy(update={'max_output_tokens': 16384}),
                 prompt='Tutor', schema=None, timeout=240, json_object=True, tutor_request=True)
    spent = SpendingLedger(tmp_path).summary()['spent_usd']
    if cost is None:
        assert spent == 0 and failure.value.cost_usd is None
    else:
        assert spent == cost and (getattr(failure.value, 'cost_usd', None) or 0) == cost


def test_malformed_paid_tutor_choices_keep_reported_charge(tmp_path, monkeypatch):
    from assessment_runtime.llm_client import PaidTutorRequestError
    primary = connection('google/gemini-4-hydrogen')
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog(primary.default_model, '.0000015', '.0000075'))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        return httpx.Response(200, json={'usage': {'cost': .001}, 'choices': [None]})
    transport(monkeypatch, handler)
    with pytest.raises(PaidTutorRequestError) as failure:
        complete(root=tmp_path, connection=primary, api_key='fixture-key', mode='paid',
                 settings=CloudSettings(max_output_tokens=8192), prompt='Tutor response', schema=None,
                 timeout=240, json_object=True, tutor_request=True)
    assert failure.value.cost_usd == .001


@pytest.mark.parametrize(('status', 'cost'), [(400, None), (404, None), (400, .003), (404, .003)])
def test_managed_paid_format_refusal_keeps_type_and_reported_charge(tmp_path, monkeypatch, status, cost):
    from assessment_runtime.llm_client import PaidTutorFormatError, PaidTutorRequestError
    primary = connection('vendor/paid')
    posts = []
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog(primary.default_model, '.000001', '.000002'))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        posts.append(json.loads(request.content))
        return httpx.Response(status, json={'error': 'response_format json_object is unsupported',
                                            **({'usage': {'cost': cost}} if cost is not None else {})})
    transport(monkeypatch, handler)
    with pytest.raises(PaidTutorRequestError if cost else PaidTutorFormatError) as failure:
        complete(root=tmp_path, connection=primary, api_key='fixture-key', mode='paid',
                 settings=CloudSettings().model_copy(update={'max_output_tokens': 16384}), prompt='Tutor', schema=None,
                 timeout=240, json_object=True, tutor_request=True)
    assert len(posts) == 1
    assert getattr(failure.value, 'cost_usd', None) == cost
    assert SpendingLedger(tmp_path).summary()['spent_usd'] == (cost or 0)


@pytest.mark.parametrize(('model', 'tutor_request', 'supports_temperature', 'expected'), [
    ('google/gemini-4-hydrogen', True, False, False),
    ('google/gemini-4-hydrogen', False, True, False),
    ('openai/gpt-6-luna', True, True, False),
])
def test_tutor_temperature_does_not_change_other_requests(tmp_path, monkeypatch, model, tutor_request,
                                                          supports_temperature, expected):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection(model)
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key',
                           settings=CloudSettings(openrouter_modes={'source': 'paid'}))
    sent = []
    def handler(request):
        if request.url.path.endswith('/models'):
            data = catalog(model, '.000001', '.000002')
            if supports_temperature:
                data['data'][0]['supported_parameters'].append('temperature')
            return httpx.Response(200, json=data)
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={'usage': {'cost': .001}, 'choices': [{'message': {'content': '{}'}}]})
    transport(monkeypatch, handler)
    runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': model, 'prompt': 'test',
                    'timeout': 30, 'max_output_tokens': 8192, 'json_object': True,
                    'tutor_request': tutor_request})
    assert ('temperature' in sent[0]) is expected


def test_hydrogen_tutor_temperature_invalidates_old_reply_cache(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection('google/gemini-4-hydrogen')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    settings = CloudSettings(openrouter_modes={'source': 'paid'})
    cache_root = tmp_path / 'stages'
    old_identity = {'connection_id': 'source', 'provider': 'openrouter', 'model': primary.default_model,
                    'base_url': primary.base_url, 'mode': 'paid', 'prompt': 'same prompt', 'schema': None,
                    'max_output_tokens': 8192, 'json_object': True, 'version': 1}
    old_name = 'reply-' + hashlib.sha256(json.dumps(old_identity, sort_keys=True).encode()).hexdigest()
    StageCache(cache_root / 'cloud-replies').run(old_name, old_identity, lambda: {'text': 'old reply'})
    sent = Mock(return_value={'text': 'new reply', 'cost_usd': .01})
    monkeypatch.setattr('app_core.openrouter_cloud.complete', sent)
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', cache_root=cache_root, settings=settings)
    result = runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': primary.default_model,
                             'prompt': 'same prompt', 'timeout': 30, 'max_output_tokens': 8192,
                             'json_object': True, 'tutor_request': True})
    assert result['text'] == 'new reply' and result['reply_cache_id'] != old_name
    assert sent.call_args.kwargs['tutor_temperature'] == .2


def test_paid_tutor_limit_invalidates_old_reply_cache(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection('google/gemini-4-hydrogen')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    cache_root = tmp_path / 'stages'
    old_identity = {'connection_id': 'source', 'provider': 'openrouter', 'model': primary.default_model,
                    'base_url': primary.base_url, 'mode': 'paid', 'prompt': 'same prompt', 'schema': None,
                    'max_output_tokens': 8192, 'json_object': True, 'version': 1, 'tutor_temperature': .2}
    old_name = 'reply-' + hashlib.sha256(json.dumps(old_identity, sort_keys=True).encode()).hexdigest()
    StageCache(cache_root / 'cloud-replies').run(old_name, old_identity, lambda: {'text': 'old cut-off reply'})
    sent = Mock(return_value={'text': 'new reply', 'cost_usd': .01})
    monkeypatch.setattr('app_core.openrouter_cloud.complete', sent)
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', cache_root=cache_root,
                           settings=CloudSettings(openrouter_modes={'source': 'paid'}))
    result = runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': primary.default_model,
                             'prompt': 'same prompt', 'timeout': 30, 'max_output_tokens': 16384,
                             'json_object': True, 'tutor_request': True})
    assert result['text'] == 'new reply' and result['reply_cache_id'] != old_name
    sent.assert_called_once()
    assert sent.call_args.kwargs['settings'].max_output_tokens == 16384


def test_old_manual_openrouter_route_uses_its_saved_model_without_a_managed_mode(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection('vendor/previously-saved-model')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id=primary.connection_id))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key', settings=CloudSettings())
    direct = Mock(return_value='saved-model-feedback')
    monkeypatch.setattr('assessment_runtime.llm_client._chat_completion', direct)
    result = runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': primary.default_model,
                             'prompt': 'Tutor response', 'timeout': 30})
    assert result['text'] == 'saved-model-feedback'
    assert direct.call_args.args[1] == primary.default_model
    assert direct.call_args.kwargs['api_key'] == 'fixture-key'


def test_cloud_asr_with_keyed_compatible_analysis_uses_backend_secret(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    primary = ProviderConnection(connection_id='compatible', provider_kind='openai_compatible', default_model='chosen', base_url='https://example.invalid/v1', auth_mode='bearer')
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id='compatible'))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'saved-compatible-key')
    complete = Mock(return_value='accepted')
    monkeypatch.setattr('assessment_runtime.llm_client._chat_completion', complete)
    assert runtime.handle({'operation':'completion','provider':'openai_compatible','model':'chosen','prompt':'test','timeout':30})['text'] == 'accepted'
    assert complete.call_args.kwargs['api_key'] == 'saved-compatible-key'
    assert complete.call_args.kwargs['base_url'] == 'https://example.invalid/v1'


def test_real_acoustic_stage_and_unknown_asr_survive_cache_roundtrip(tmp_path, monkeypatch):
    import assess_speaking
    import wave
    import numpy as np
    source = tmp_path / 'synthetic.wav'
    with wave.open(str(source), 'wb') as audio:
        audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(16000)
        audio.writeframes(np.zeros(16000*31, dtype='<i2').tobytes())
    speech = Mock(return_value={'text':'hello', 'words':[{'text':'hello','t0':0,'t1':1}], 'asr_model':'whisper-large-v3', 'diagnostic_policy':'groq_uncalibrated_v1'})
    args = dict(asr_provider='groq', cloud_asr=speech, stage_cache_dir=tmp_path/'stages', min_word_count=20, expected_language='en')
    first = assess_speaking.run_assessment(source, 'whisper-large-v3', **args)
    second = assess_speaking.run_assessment(source, 'whisper-large-v3', **args)
    assert first['metrics'] == second['metrics'] and speech.call_count == 1
    assert second['report']['requires_human_review'] and 'cloud_asr_preview' in second['report']['warnings']


@pytest.mark.parametrize('failure', ['timeout', 'wrong_reply'])
def test_rpc_failure_stops_further_dispatch_and_never_consumes_stale_reply(tmp_path, monkeypatch, failure):
    from app_backend.jobs import _job_worker
    from assessment_runtime.cloud_transport import completion
    from assessment_runtime.runner import AssessmentRunResult
    from assessment_runtime.llm_client import LLMClientError
    job = tmp_path / 'job.json'
    job.write_text(json.dumps({'assessment_id':'fixture','status':'queued'}))
    channel = Mock()
    channel.poll.return_value = failure != 'timeout'
    channel.recv.return_value = {'rpc_id':'old-rubric-reply','value':{'text':'old paid result'}}
    def execute(_request, **_kwargs):
        hook = completion.get()
        with pytest.raises(LLMClientError):
            hook({'operation':'completion','provider':'openrouter','model':'chosen','prompt':'rubric'})
        with pytest.raises(LLMClientError, match='transport stopped'):
            hook({'operation':'completion','provider':'openrouter','model':'chosen','prompt':'coaching'})
        return AssessmentRunResult(meta={},output={},stdout_json='{}',report={},report_path=None,saved_payload={})
    monkeypatch.setattr('app_backend.jobs.validate_audio_duration', lambda _, *, input_method: None)
    monkeypatch.setattr('app_backend.jobs.execute_assessment_run', execute)
    request = {'cloud_broker':True,'whisper':'tiny','provider':'openrouter','llm_model':'chosen',
               'theme':'test','task_family':'free_monologue','speaker_id':'fixture','target_duration_sec':90,'log_dir':str(tmp_path)}
    _job_worker(str(job), request, str(tmp_path/'synthetic.wav'), channel)
    assert channel.send.call_count == 1
    assert channel.send.call_args[0][0]['rpc_id']
    assert json.loads(job.read_text())['status'] == 'completed'


def test_pre_checkpoint_take_retains_identity_and_practice_date(tmp_path):
    cache = StageCache(tmp_path/'stages')
    cache.seed_attempt('old-take', '2026-10-01T09:00:00')
    assert cache.attempt_id() == 'old-take' and cache.created_at() == '2026-10-01T09:00:00'
    cache.seed_attempt('different-take')
    assert cache.attempt_id() == 'old-take'


@pytest.mark.parametrize(('language', 'transcript'), [
    ('en', 'hello world'), ('it', 'ciao mondo'),
])
def test_recovery_retries_context_limited_tutor_and_reuses_transcript(tmp_path, monkeypatch, language, transcript):
    import assess_speaking
    from assessment_runtime.llm_client import OllamaContextTooLongError, OLLAMA_TOO_LONG_MESSAGE
    from test_assess_speaking import _sample_tutor
    source = tmp_path/'synthetic.wav'; source.write_bytes(b'fixture')
    audio = Mock(return_value={'duration_sec':30.,'pauses':[]})
    speech = Mock(return_value={'detected_language':language,'language_probability':.99,'text':transcript,
                                'words':[{'text':word,'t0':i*.6,'t1':i*.6+.5} for i, word in enumerate(transcript.split())]})
    tutor = Mock(side_effect=[OllamaContextTooLongError(), (_sample_tutor(), '{}')])
    monkeypatch.setattr(assess_speaking, 'load_audio_features', audio)
    monkeypatch.setattr(assess_speaking, 'transcribe', speech)
    monkeypatch.setattr(assess_speaking, 'generate_tutor', tutor)
    args = dict(provider='ollama',llm_model='chosen',expected_language=language,feedback_language=language,
                min_word_count=1,stage_cache_dir=tmp_path/'stages')
    first = assess_speaking.run_assessment(source, **args)
    assert 'llm_context_too_long' in first['report']['warnings']
    assert OLLAMA_TOO_LONG_MESSAGE in first['report']['errors']
    assert first['transcript_full'] == transcript
    second = assess_speaking.run_assessment(source, **args)
    assert 'llm_context_too_long' not in second['report']['warnings']
    assert second['report']['tutor'] is not None
    assert second['transcript_full'] == transcript
    assert audio.call_count == speech.call_count == 1 and tutor.call_count == 2


def test_cloud_language_detection_never_fabricates_confidence():
    value = normalize({'text':'Ciao','words':[{'word':'Ciao','start':0,'end':.4}], 'language':'italian'})
    assert value['detected_language'] == 'it' and value['language_probability'] is None


def test_invalid_feedback_reply_is_unpublished_and_explicit_resume_can_regenerate(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    from assessment_runtime.cloud_transport import completion as hook
    from assessment_runtime.llm_client import generate_rubric, LLMSchemaError
    from test_assess_speaking import _sample_report
    primary = connection()
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary],active_connection_id='source'))
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture-key',cache_root=tmp_path/'stages')
    valid = json.dumps(_sample_report()['rubric'])
    provider = Mock(side_effect=[{'text':'{}','provider':'openrouter','model':primary.default_model},
                                 {'text':valid,'provider':'openrouter','model':primary.default_model}])
    monkeypatch.setattr(runtime,'_complete',provider)
    last = {}
    def dispatch(message):
        nonlocal last
        if message['operation'] == 'reject_reply': message = {**message, **last}
        result = runtime.handle(message)
        if message['operation'] == 'completion': last = {key:result[key] for key in ('reply_cache_id','reply_text_sha256')}
        return result
    token = hook.set(dispatch)
    try:
        args = dict(provider='openrouter',model=primary.default_model,prompt='same prompt',max_validation_retries=0)
        with pytest.raises(LLMSchemaError): generate_rubric(**args)
        assert generate_rubric(**args)[0].overall == 4
        assert generate_rubric(**args)[0].overall == 4 and provider.call_count == 2
    finally:
        hook.reset(token)


@pytest.mark.parametrize('status', [400,401,402,403,422,429,408,503])
def test_definite_paid_rejection_releases_estimate_but_uncertain_failure_retains_it(tmp_path, monkeypatch, status):
    sends = []
    def handler(request):
        if request.url.path.endswith('/models'): return httpx.Response(200,json=catalog('vendor/model','.000001','.000002'))
        if request.url.path.endswith('/key'): return httpx.Response(200,json={'data':{'limit':5,'limit_remaining':5}})
        sends.append(request)
        return httpx.Response(status,json={'error':{'code':status}})
    transport(monkeypatch,handler)
    with pytest.raises(OpenRouterError):
        complete(root=tmp_path,connection=connection('vendor/model'),api_key='fixture-key',mode='paid',settings=CloudSettings(),prompt='test',schema=None,timeout=2)
    assert len(sends) == 1
    summary = SpendingLedger(tmp_path).summary()
    assert bool(summary['unresolved_requests']) == (status in {408,503})
    assert summary['spent_usd'] == 0
    if status not in {408,503}:
        row = next(iter(json.loads((tmp_path/'cloud-spending.json').read_text())['requests'].values()))
        assert row['reconciliation_source'] == f'provider_rejected_http_{status}'


def test_stale_validation_rejection_cannot_discard_a_replacement_reply(tmp_path):
    cache = StageCache(tmp_path/'replies')
    name = 'reply-'+'a'*64
    cache.run(name, {'prompt':'same'}, lambda: {'text':'new valid result'})
    assert not cache.reject_reply(name, hashlib.sha256(b'old invalid result').hexdigest())
    assert cache.run(name, {'prompt':'same'}, lambda: pytest.fail('New valid result must remain published'))['text'] == 'new valid result'


@pytest.mark.parametrize('scenario', ['access', 'default', 'save', 'delete', 'rollback', 'slow_access'])
def test_saved_backup_survives_account_changes(tmp_path, monkeypatch, scenario):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app, _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_backend.contracts import AssessmentCreateResponse, JobStatus
    from app_backend.sharing import assessment_route
    from app_core.services import save_provider_connection, set_default_provider_connection

    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8861)
    state = _load_persisted_state(config)
    for identity in ('backup', 'active'):
        account = ProviderConnection(connection_id=identity, provider_kind='openrouter', label=identity,
            default_model='vendor/old', base_url='https://openrouter.ai/api/v1', auth_mode='bearer',
            secret_ref='cloud-' + identity, provider_metadata={'auth': 'openrouter-pkce'},
            last_test_status='failed' if scenario == 'rollback' else 'passed', last_tested_at='2026-12-26T12:00:00Z')
        save_provider_connection(state, account, api_key='fixture-' + identity)
    limit = Mock(return_value='ready')
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', limit)
    settings = CloudSettings(openrouter_modes={'backup': 'paid', 'active': 'paid'},
        fallback_connection_id='backup', paid_fallback_enabled=True, monthly_budget_usd=7)
    write_settings(config.app_data.root, settings)
    path = config.app_data.reports_dir/'workspace_prefs.json'
    before = path.read_bytes()
    headers = {'X-Vostavo-Client': 'desktop'}
    access = '/v1/runtime/cloud/openrouter/connections/backup/access'
    choice = {'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 2}

    def fail_after_save(current_state, connection_id, **kwargs):
        set_default_provider_connection(current_state, connection_id, **kwargs)
        raise OSError('later save failure')

    app = create_app(config)
    with TestClient(app, base_url='http://127.0.0.1:8861', raise_server_exceptions=False) as api:
        connections = '/v1/runtime/settings/connections/'
        if scenario == 'slow_access':
            from concurrent.futures import ThreadPoolExecutor

            def blocked_check(_):
                # Another window must be able to read and change preferences before this check returns.
                saved = window.submit(api.get, '/v1/runtime/settings').result(timeout=2).json()
                ready = window.submit(api.get, '/v1/readiness').result(timeout=2).json()
                assert saved['tutor_revision'] == ready['tutor']['revision']
                change = window.submit(api.patch, '/v1/runtime/preferences', json={'tutor_intent': 'local'})
                assert change.result(timeout=2).is_success
                return 'ready'

            with ThreadPoolExecutor(1) as window:
                limit.side_effect = blocked_check
                assert api.post(access, headers=headers, json=choice).status_code == 409
            assert read_settings(config.app_data.root) == settings
            saved = api.get('/v1/runtime/settings').json()
            assert (saved['active_connection_id'], saved['tutor_intent']) == ('active', 'local')
            return
        if scenario == 'rollback':
            monkeypatch.setattr('app_backend.cloud_routes.set_default_provider_connection', fail_after_save)
            assert api.post(access, headers=headers, json=choice).status_code == 500
            assert path.read_bytes() == before
            assert read_settings(config.app_data.root) == settings
            return
        if scenario == 'access':
            result = api.post(access, headers=headers, json=choice)
            assert result.status_code == 200
            settings.monthly_budget_usd = 2
        elif scenario == 'default':
            assert api.post(connections + 'backup/default', headers=headers).status_code == 200
        elif scenario == 'save':
            result = api.put('/v1/runtime/settings', headers=headers, json={'connection': {
                'connection_id': 'backup', 'label': 'backup', 'provider_choice': 'openrouter',
                'model': 'vendor/old', 'base_url': 'https://openrouter.ai/api/v1'}})
            assert result.status_code == 200, result.text
        else:
            assert api.delete(connections + 'active', headers=headers).status_code == 200

        assert read_settings(config.app_data.root) == settings
        saved = api.get('/v1/runtime/settings').json()
        assert saved['active_connection_id'] == ('__missing__' if scenario == 'delete' else 'backup')
        if scenario == 'delete':
            # The panel's existing "Remove unavailable accounts" action drops only the deleted ID.
            del settings.openrouter_modes['active']
        assert api.put('/v1/runtime/cloud', headers=headers, json=settings.model_dump()).status_code == 200
        assert read_settings(config.app_data.root) == settings
        route = api.post('/v1/assessment-route', json={}).json()
        if scenario == 'delete':
            assert not route['available'] and route['fallback'] is None
            assert not any(c['is_default'] for c in saved['connections'])
            return
        assert route['available'] and route['analysis']['connection_id'] == 'backup'
        assert route['fallback'] is None
        resting = _load_persisted_state(config)
        disabled = settings.model_copy(update={'paid_fallback_enabled': False})
        assert assessment_route(resting, disabled, {})['fingerprint'] == route['fingerprint']
        assert api.post(connections + 'active/default', headers=headers).status_code == 200
        restored = api.post('/v1/assessment-route', json={}).json()
        assert restored['available'] and restored['fallback']['connection_id'] == 'backup'
        assert restored['fingerprint'] != route['fingerprint']
        assert assessment_route(_load_persisted_state(config), disabled, {})['fingerprint'] != restored['fingerprint']
        # The previous receipt cannot authorize the restored destination.
        submit = Mock(return_value=AssessmentCreateResponse(assessment_id='fixture', status=JobStatus.QUEUED))
        monkeypatch.setattr(app.state.job_manager, 'submit', submit)
        body = {
            'audio_id': 'fixture', 'provider': 'openrouter', 'llm_model': 'vendor/old',
            'whisper': 'large-v3-turbo', 'expected_language': 'it', 'feedback_language': 'it',
            'speaker_id': 'fixture', 'task_family': 'free_monologue', 'theme': 'fixture',
            'target_duration_sec': 90, 'target_cefr': 'B1', 'cloud_feedback_consent': True,
            'sharing_fingerprint': route['fingerprint']}
        rejected = api.post('/v1/assessments', headers=headers, json=body)
        assert rejected.status_code == 409 and rejected.json()['detail']['code'] == 'sharing_changed'
        submit.assert_not_called()
        body['sharing_fingerprint'] = restored['fingerprint']
        assert api.post('/v1/assessments', headers=headers, json=body).status_code == 200
        submit.assert_called_once()


@pytest.mark.parametrize('identity', ['missing', 'speech'])
def test_backup_still_requires_saved_openrouter_account(tmp_path, identity):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app, _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_core.services import save_provider_connection

    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8861)
    state = _load_persisted_state(config)
    speech = ProviderConnection(connection_id='speech', provider_kind='groq', default_model='fixture',
        label='Speech', base_url='https://api.groq.com/openai/v1', secret_ref='cloud-speech')
    save_provider_connection(state, speech, api_key='fixture')
    settings = CloudSettings(openrouter_modes={identity: 'paid'}, fallback_connection_id=identity, paid_fallback_enabled=True)
    with TestClient(create_app(config), base_url='http://127.0.0.1:8861') as api:
        response = api.put('/v1/runtime/cloud', headers={'X-Vostavo-Client': 'desktop'}, json=settings.model_dump())
        assert response.status_code == 400
        assert not read_settings(config.app_data.root).paid_fallback_enabled


@pytest.mark.parametrize('mode', ['paid', 'free'])
def test_primary_backup_preserves_original_quota_error(tmp_path, monkeypatch, mode):
    from app_backend.cloud_runtime import CloudRuntime
    primary = connection()
    state = SimpleNamespace(prefs=AppPreferences(connections=[primary], active_connection_id='source'))
    settings = CloudSettings(openrouter_modes={'source': 'paid'}, fallback_connection_id='source', paid_fallback_enabled=True)
    # Also exercise a stale mode snapshot eligible for a free-provider retry.
    settings.openrouter_modes['source'] = mode
    runtime = CloudRuntime(tmp_path, state, lambda _: 'fixture', settings=settings)
    quota = OpenRouterError('Account quota reached', status=429)
    dispatch = Mock(side_effect=quota)
    monkeypatch.setattr(runtime, '_complete', dispatch)
    with pytest.raises(OpenRouterError) as caught:
        runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': primary.default_model})
    assert caught.value is quota
    dispatch.assert_called_once()
    assert not runtime.fallback


def test_paid_spending_rollover_matches_dispatch_and_leaves_other_routes_available(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    from app_core.tutor_status import resolve_tutor_status
    from app_core.runtime_resolver import RuntimeConfig

    clock = Mock()
    clock.now.return_value = datetime(2026, 12, 31, 23, 59, tzinfo=UTC)
    monkeypatch.setattr('app_core.cloud_policy.datetime', clock)
    ledger = SpendingLedger(tmp_path)
    ledger.reconcile(ledger.reserve(3, 5, 'paid'), 3)
    pending = ledger.reserve(2, 5, 'paid')

    def check(mode, budget=5):
        settings = CloudSettings(openrouter_modes={'source': mode} if mode else {}, monthly_budget_usd=budget)
        model = 'vendor/model:free' if mode == 'free' else 'vendor/model'
        runtime = RuntimeConfig(provider='openrouter', model=model, base_url='', api_key='fixture')
        return resolve_tutor_status(connection(model), runtime, settings, ledger=SpendingLedger(tmp_path))

    assert check('paid').action == 'review_limit'
    assert check('free').can_request and check(None).can_request
    with pytest.raises(CloudPolicyError):
        ledger.reserve(1, 5, 'paid')
    clock.now.return_value = datetime(2027, 1, 1, tzinfo=UTC)
    assert check('paid').can_request
    assert check('paid', 2).action == 'review_limit'
    assert ledger.summary()['unresolved_requests'] == [pending]
    ledger.reserve(3, 5, 'paid')
    ledger.path.write_text('{')
    assert check('free').can_request and check(None).can_request
    assert check('paid').action == 'review_limit'
    with pytest.raises(CloudPolicyError):
        ledger.reserve(1, 5, 'paid')


@pytest.mark.parametrize('denial', ['price', 'invalid_prices', 'unsupported', 'no_limit', 'limit', 'budget'])
def test_dispatch_refusal_offers_review_limit_without_post(tmp_path, monkeypatch, denial):
    def handler(request):
        assert request.method == 'GET'
        if request.url.path.endswith('/models'):
            prices = catalog('vendor/model', '.000001', '.000002')
            if denial == 'price':
                prices['data'][0].pop('pricing')
            if denial == 'invalid_prices':
                prices['data'][0]['pricing'] = ['prompt', 'completion']
            if denial == 'unsupported':
                prices['data'][0]['pricing']['extra_charge'] = '1'
            return httpx.Response(200, json=prices)
        return httpx.Response(200, json={'data': {'limit': None if denial == 'no_limit' else 5,
                                                  'limit_remaining': 0 if denial == 'limit' else 5}})

    transport(monkeypatch, handler)
    with pytest.raises(CloudPolicyError) as caught:
        complete(root=tmp_path, connection=connection('vendor/model'), api_key='fixture', mode='paid',
                 settings=CloudSettings(monthly_budget_usd=0.001 if denial == 'budget' else 5),
                 prompt='fixture', schema=None, timeout=1)
    assert caught.value.action == 'review_limit'
    assert not SpendingLedger(tmp_path).summary()['unresolved_requests']


@pytest.mark.parametrize('mode,lookup', [('free', 'models'), ('paid', 'models'), ('paid', 'key')])
@pytest.mark.parametrize('failure', ['offline', 'timeout', 503, 401, 403, 429, 'malformed', 'invalid_data'])
def test_lookup_failure_is_not_a_spending_refusal(tmp_path, monkeypatch, mode, lookup, failure):
    model = 'vendor/model:free' if mode == 'free' else 'vendor/model'

    def handler(request):
        assert request.method == 'GET'
        if not request.url.path.endswith('/' + lookup):
            assert lookup == 'key' and request.url.path.endswith('/models')
            return httpx.Response(200, json=catalog(model, '.000001', '.000002'))
        if failure == 'offline':
            raise httpx.ConnectError('offline')
        if failure == 'timeout':
            raise httpx.ReadTimeout('timeout')
        if failure == 'malformed':
            return httpx.Response(200, content=b'{')
        if failure == 'invalid_data':
            return httpx.Response(200, json={'data': None})
        return httpx.Response(failure)

    transport(monkeypatch, handler)
    with pytest.raises(OpenRouterError) as caught:
        complete(root=tmp_path, connection=connection(model), api_key='fixture', mode=mode,
                 settings=CloudSettings(), prompt='fixture', schema=None, timeout=1)
    assert getattr(caught.value, 'action', None) != 'review_limit'
    assert caught.value.status == (failure if isinstance(failure, int) else None)
    assert not SpendingLedger(tmp_path).summary()['unresolved_requests']


def test_free_model_on_paid_account_does_not_offer_review_limit(tmp_path, monkeypatch):
    def handler(request):
        assert request.method == 'GET'
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog('vendor/model:free'))
        return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})

    transport(monkeypatch, handler)
    SpendingLedger(tmp_path).path.write_text('{')
    with pytest.raises(CloudPolicyError) as caught:
        complete(root=tmp_path, connection=connection(), api_key='fixture', mode='paid',
                 settings=CloudSettings(), prompt='fixture', schema=None, timeout=1)
    assert getattr(caught.value, 'action', None) != 'review_limit'


def test_cancel_before_free_model_send_releases_paid_mode_reservation(tmp_path, monkeypatch):
    from assessment_runtime.cloud_transport import DispatchBlocked, take_dispatch

    def handler(request):
        assert request.method == 'GET'
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog('vendor/model:free'))
        return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})

    transport(monkeypatch, handler)
    guard = Mock()
    guard.mark.side_effect = DispatchBlocked('not_sent')
    token = take_dispatch.set(guard)
    try:
        with pytest.raises(DispatchBlocked, match='not_sent'):
            complete(root=tmp_path, connection=connection(), api_key='fixture', mode='paid',
                     settings=CloudSettings(), prompt='fixture', schema=None, timeout=1)
    finally:
        take_dispatch.reset(token)
    guard.mark.assert_called_once()
    assert not SpendingLedger(tmp_path).summary()['unresolved_requests']


@pytest.mark.parametrize('outcome', ['reported', 'unknown', 'damaged', 'io', 'rejected', 'timeout', 'nested-timeout', 'server-error'])
def test_late_paid_reply_survives_ledger_changes(tmp_path, monkeypatch, caplog, outcome):
    from datetime import UTC, datetime
    ledger = SpendingLedger(tmp_path)
    original = {}
    damage = '[' * 2000 + ']' * 2000 if outcome == 'nested-timeout' else '{'

    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json=catalog('vendor/model', '.000001', '.000002'))
        if request.url.path.endswith('/key'):
            return httpx.Response(200, json={'data': {'limit': 5, 'limit_remaining': 5}})
        original.update(json.loads(ledger.path.read_text())['requests'])
        if outcome in {'reported', 'unknown', 'timeout', 'server-error'}:
            ledger.path.write_text('{')
            ledger.restart()
            class Later(datetime):
                @classmethod
                def now(cls, tz=None):
                    return datetime(2099, 1, 1, tzinfo=UTC)
            monkeypatch.setattr('app_core.cloud_policy.datetime', Later)
        elif outcome == 'io':
            def fail(*args):
                raise OSError('private-path')
            monkeypatch.setattr('app_core.cloud_policy.atomic_json', fail)
        else:
            ledger.path.write_text(damage)
        if outcome == 'rejected':
            return httpx.Response(401)
        if outcome in {'timeout', 'nested-timeout'}:
            raise httpx.ReadTimeout('no reply')
        if outcome == 'server-error':
            return httpx.Response(503)
        return httpx.Response(200, json={'usage': {} if outcome == 'unknown' else {'cost': .02},
                                       'choices': [{'message': {'content': 'fixture feedback'}}]})

    transport(monkeypatch, handler)
    def send():
        return complete(root=tmp_path, connection=connection('vendor/model'), api_key='fixture', mode='paid',
                        settings=CloudSettings(), prompt='private-prompt', schema=None, timeout=1)
    failures = {'rejected': 401, 'timeout': None, 'nested-timeout': None, 'server-error': 503}
    if outcome in failures:
        with pytest.raises(OpenRouterError) as caught:
            send()
        assert caught.value.status == failures[outcome]
    else:
        assert send()['text'] == 'fixture feedback'
    if outcome in {'damaged', 'rejected', 'io', 'nested-timeout'}:
        assert 'spending' in caplog.text.lower() and not any(s in caplog.text for s in ('private-', 'fixture'))
        if outcome != 'io':
            assert ledger.path.read_text() == damage
        else:
            assert ledger.summary()['reserved_usd'] > 0
    else:
        identity, before = next(iter(original.items()))
        after = json.loads(ledger.path.read_text())['requests'][identity]
        assert after['month'] == before['month'] and after['connection_id'] == before['connection_id']
        if outcome in {'unknown', 'timeout', 'server-error'}:
            assert after == before
        else:
            assert after['status'] == 'reported' and after['amount'] == '0.02'


def test_spending_read_io_error_is_retryable(tmp_path, monkeypatch):
    ledger = SpendingLedger(tmp_path)
    monkeypatch.setattr(ledger, '_read', Mock(side_effect=PermissionError()))
    assert ledger.summary() == {'status': 'unavailable'}


def test_restart_spending_requires_local_confirmation_and_keeps_each_damaged_record(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8860)
    root = config.app_data.root
    ledger = SpendingLedger(root)
    route = '/v1/runtime/cloud/spending/restart'
    with TestClient(create_app(config), base_url='http://127.0.0.1:8860') as client:
        assert client.post(route, json={'confirmed': True}).status_code == 403
        client.headers.update({'X-Vostavo-Client': 'desktop'})
        assert client.post(route, json={'confirmed': True}).status_code == 409
        assert not ledger.path.exists()
        damages = [b'{\xff', b'{"version":2,"requests":{}}']
        for damage in damages:
            ledger.path.write_bytes(damage)
            for body in [{}, {'confirmed': False}]:
                assert client.post(route, json=body).status_code == 422
                assert ledger.path.read_bytes() == damage
            response = client.post(route, json={'confirmed': True})
            assert response.status_code == 200 and response.json()['spending']['status'] == 'ok'
            assert json.loads(ledger.path.read_bytes()) == {'version': 1, 'requests': {}}
        ledger.reserve(Decimal('0.12'), 5, 'paid')
        current = ledger.path.read_bytes()
        assert client.post(route, json={'confirmed': True}).status_code == 409
        assert ledger.path.read_bytes() == current
        monkeypatch.setattr(SpendingLedger, '_read', Mock(side_effect=PermissionError()))
        assert client.post(route, json={'confirmed': True}).status_code == 503
        assert ledger.path.read_bytes() == current
        assert sorted(p.read_bytes() for p in root.glob('cloud-spending.damaged-*.json')) == sorted(damages)


def test_restart_spending_rechecks_after_taking_lock(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from app_core import cloud_policy
    ledger = SpendingLedger(tmp_path)
    ledger.path.write_bytes(b'{')
    lock = cloud_policy.locked_file

    @contextmanager
    def repaired_while_waiting(path):
        with lock(path):
            ledger.path.write_bytes(b'{"version":1,"requests":{}}')
            yield

    monkeypatch.setattr(cloud_policy, 'locked_file', repaired_while_waiting)
    with pytest.raises(CloudPolicyError):
        ledger.restart()
    assert ledger.path.read_bytes() == b'{"version":1,"requests":{}}'
    assert not list(tmp_path.glob('cloud-spending.damaged-*.json'))


def test_nested_spending_record_is_repairable(tmp_path):
    ledger = SpendingLedger(tmp_path)
    ledger.path.write_text('[' * 2000 + ']' * 2000)
    assert ledger.summary() == {'status': 'unreadable'}
    ledger.restart()
    assert ledger.summary()['status'] == 'ok'


@pytest.mark.parametrize('failure', ['copy', 'replace', 'directory-sync'])
def test_restart_spending_storage_failure_preserves_damaged_record(tmp_path, monkeypatch, failure):
    import stat
    from app_core import cloud_policy
    ledger = SpendingLedger(tmp_path)
    prefix = b'{"version":1,"requests":{}}'
    damage = prefix + b'garbage'
    ledger.path.write_bytes(damage)
    if failure == 'copy':
        def interrupted_copy(source, destination):
            destination.write(source.read(len(prefix)))
            destination.flush()
            assert ledger.path.read_bytes() == damage
            raise OSError('interrupted copy')
        monkeypatch.setattr(cloud_policy.shutil, 'copyfileobj', interrupted_copy)
    elif failure == 'replace':
        monkeypatch.setattr(cloud_policy.os, 'replace', Mock(side_effect=PermissionError()))
    else:
        fsync = cloud_policy.os.fsync
        def fail_directory_sync(fd):
            if stat.S_ISDIR(cloud_policy.os.fstat(fd).st_mode):
                raise OSError('directory sync')
            fsync(fd)
        monkeypatch.setattr(cloud_policy.os, 'fsync', fail_directory_sync)
    with pytest.raises(OSError):
        ledger.restart()
    backups = [p.read_bytes() for p in tmp_path.glob('cloud-spending.damaged-*.json')]
    assert backups == ([] if failure == 'copy' else [damage])
    if failure == 'directory-sync':
        assert json.loads(ledger.path.read_bytes()) == {'version': 1, 'requests': {}}
        ledger.check_budget(1)
    else:
        assert ledger.path.read_bytes() == damage
        with pytest.raises(cloud_policy.SpendingLimitError):
            ledger.check_budget(1)
