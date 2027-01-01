"""Permanent offline cloud boundary regressions."""

import hashlib

import json

import threading

import time

import wave

from pathlib import Path

from types import SimpleNamespace

from urllib.parse import parse_qs, urlsplit

from unittest.mock import Mock

import httpx

import numpy as np

import pytest

from app_core.cloud_policy import CloudPolicyError, CloudSettings, SpendingLedger, read_settings, write_settings

from app_core.state import AppPreferences, ProviderConnection

from assessment_runtime.checkpoints import StageCache

@pytest.fixture(autouse=True)
def network_guard(monkeypatch):
    import socket
    import ipaddress
    import keyring.core
    from scripts.journey_keyring import MemoryKeyring
    monkeypatch.setattr(MemoryKeyring, '_secrets', {})
    monkeypatch.setattr(keyring.core, '_keyring_backend', MemoryKeyring())
    monkeypatch.setattr('app_core.secret_store._SESSION_SECRETS', {})
    original = socket.socket.connect
    def connect(sock, address):
        if sock.family != socket.AF_UNIX:
            try:
                allowed = address[0] == 'localhost' or ipaddress.ip_address(address[0]).is_loopback
            except ValueError:
                allowed = False
            if not allowed:
                raise PermissionError('Unexpected external socket in cloud account fixture')
        return original(sock, address)
    monkeypatch.setattr(socket.socket, 'connect', connect)


def make_audio(path, seconds=4):
    samples = np.random.default_rng(7).integers(-25000, 25000, int(16000*seconds), dtype=np.int16)
    with wave.open(str(path), 'wb') as output:
        output.setnchannels(1); output.setsampwidth(2); output.setframerate(16000)
        output.writeframes(samples.astype('<i2').tobytes())
    return path

def mock_transport(monkeypatch, handler):
    original = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: original(transport=httpx.MockTransport(handler), trust_env=False, **kw))

def test_actual_broker_asr_and_chunk_cache(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    audio = make_audio(tmp_path/'audio.wav', 2)
    speech = ProviderConnection(connection_id='speech',provider_kind='groq',secret_ref='test-only')
    state = SimpleNamespace(prefs=AppPreferences(connections=[speech],active_connection_id='speech'))
    write_settings(tmp_path, CloudSettings(asr_provider='groq',asr_connection_id='speech'))
    calls=[]
    def handler(request):
        calls.append(request.url.path)
        assert request.headers['Authorization']=='Bearer fixture'
        return httpx.Response(200,json={'text':'I I think','language':'english','words':[{'word':'I','start':.2,'end':.5},{'word':'I','start':.6,'end':.8},{'word':'think','start':1,'end':1.5}]})
    mock_transport(monkeypatch,handler)
    first = CloudRuntime(tmp_path,state,lambda _: 'fixture',audio_path=audio,cache_root=tmp_path/'stages')
    result = first.handle({'operation':'asr','language':'it'})
    restarted = CloudRuntime(tmp_path,state,lambda _: 'fixture',audio_path=audio,cache_root=tmp_path/'stages')
    assert restarted.handle({'operation':'asr'}) == result
    assert calls == ['/openai/v1/audio/transcriptions']
    assert result['detected_language']=='en'

@pytest.mark.parametrize('status',[401,403,429,500])
def test_actual_asr_http_failure_retains_input(tmp_path,monkeypatch,status):
    from assessment_runtime.groq_asr import transcribe, GroqASRError
    audio=make_audio(tmp_path/'audio.wav',2)
    digest=hashlib.file_digest(audio.open('rb'),'sha256').hexdigest()
    mock_transport(monkeypatch,lambda _: httpx.Response(status,json={'error':'fixture'}))
    with pytest.raises(GroqASRError): transcribe(audio,api_key='fixture',model='whisper-large-v3')
    assert hashlib.file_digest(audio.open('rb'),'sha256').hexdigest()==digest

@pytest.mark.parametrize('body', [b'<html>gateway response</html>', b'[]', b'null'])
def test_actual_asr_malformed_success_retains_input(tmp_path, monkeypatch, body):
    from assessment_runtime.groq_asr import transcribe, GroqASRError
    audio = make_audio(tmp_path / 'audio.wav', 2)
    original = audio.read_bytes()
    mock_transport(monkeypatch, lambda _: httpx.Response(200, content=body))
    with pytest.raises(GroqASRError, match='Retry the retained recording'):
        transcribe(audio, api_key='fixture', model='whisper-large-v3')
    assert audio.read_bytes() == original


def test_recursive_split_resumes_only_unfinished_chunk(tmp_path,monkeypatch):
    import assessment_runtime.groq_asr as groq
    audio=make_audio(tmp_path/'audio.wav')
    # Lower only the cap to exercise genuine PyAV encoding, recursive splitting
    # and resume without allocating a 20-minute file.
    monkeypatch.setattr(groq,'MAX_BYTES',105000)
    calls=[]
    fail_second=True
    def handler(request):
        name=request.content.split(b'filename="')[1].split(b'"')[0].decode()
        calls.append(name)
        if name=='0b.flac' and fail_second: return httpx.Response(429,json={'error':'fixture'})
        # The second range starts at 1 second due to its overlap.
        offset=0 if name=='0a.flac' else 1
        absolute=[(.5,.7,'I'),(1.5,1.7,'I'),(2.5,2.7,'think'),(3.5,3.7,'so')]
        words=[{'start':start-offset,'end':end-offset,'word':word} for start,end,word in absolute if start>=offset and end<=offset+3]
        return httpx.Response(200,json={'text':' '.join(w['word'] for w in words),'words':words})
    mock_transport(monkeypatch,handler)
    cache=StageCache(tmp_path/'chunks')
    with pytest.raises(groq.GroqASRError,match='quota'): groq.transcribe(audio,api_key='fixture',model='whisper-large-v3',cached=cache.run)
    fail_second=False
    result=groq.transcribe(audio,api_key='fixture',model='whisper-large-v3',cached=cache.run)
    assert calls==['0a.flac','0b.flac','0b.flac']
    assert result['text']=='I I think so'
    assert [w['t0'] for w in result['words']]==[.5,1.5,2.5,3.5]

def test_overlap_only_chunk_can_be_empty_without_losing_neighbor_speech():
    from assessment_runtime.groq_asr import normalize
    # A silent central range with legitimate speech only in the overlap.
    result=normalize({'text':'neighbor','words':[{'start':0,'end':.5,'word':'neighbor'}]},offset=1,keep_start=2,keep_end=4)
    assert result['words']==[]

def test_managed_probe_does_not_bypass_free_policy(tmp_path,monkeypatch):
    from app_core.openrouter_cloud import probe_policy
    from assessment_runtime.llm_client import _chat_completion, LLMClientError
    write_settings(tmp_path,CloudSettings(openrouter_modes={'free':'free'}))
    calls=[]
    def handler(request):
        calls.append(request.method)
        return httpx.Response(200,json={'data':[{'id':'vendor/model:free','pricing':{'prompt':'.1','completion':'0'},'supported_parameters':['response_format']}]})
    mock_transport(monkeypatch,handler)
    with probe_policy(tmp_path,'free','vendor/model:free','fixture'):
        with pytest.raises(LLMClientError,match='no longer free'):
            _chat_completion('openrouter','vendor/model:free','test',2,'fixture')
    assert calls==['GET']

@pytest.mark.parametrize('supports_json', [False, True])
def test_managed_tutor_probe_requires_and_forwards_json_mode(tmp_path, monkeypatch, supports_json):
    from app_core.openrouter_cloud import probe_policy
    from assessment_runtime.llm_client import LLMClientError, test_connection

    write_settings(tmp_path, CloudSettings(openrouter_modes={'free': 'free'}))
    seen = []
    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json={'data': [{
                'id': 'vendor/model:free', 'pricing': {'prompt': '0', 'completion': '0'},
                'supported_parameters': ['response_format'] if supports_json else [],
            }]})
        request_payload = json.loads(request.content)
        assert request_payload['response_format'] == {'type': 'json_object'}
        example = request_payload['messages'][0]['content'].split('exactly: ', 1)[1]
        return httpx.Response(200, json={'choices': [{'message': {'content': example}}]})

    mock_transport(monkeypatch, handler)
    with probe_policy(tmp_path, 'free', 'vendor/model:free', 'fixture'):
        if supports_json:
            assert test_connection(provider='openrouter', model='vendor/model:free', api_key='fixture')['ok']
        else:
            with pytest.raises(LLMClientError, match='does not advertise structured-output support'):
                test_connection(provider='openrouter', model='vendor/model:free', api_key='fixture')
    assert seen == (['/api/v1/models', '/api/v1/chat/completions'] if supports_json else ['/api/v1/models'])

def test_actual_managed_paid_broker_dispatch_and_cost(tmp_path,monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    conn=ProviderConnection(connection_id='paid',provider_kind='openrouter',default_model='vendor/model',secret_ref='fixture')
    state=SimpleNamespace(prefs=AppPreferences(connections=[conn],active_connection_id='paid'))
    write_settings(tmp_path,CloudSettings(openrouter_modes={'paid':'paid'}))
    seen=[]
    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith('/models'): return httpx.Response(200,json={'data':[{'id':'vendor/model','pricing':{'prompt':'.000001','completion':'.000002'},'supported_parameters':['response_format']}]})
        if request.url.path.endswith('/key'): return httpx.Response(200,json={'data':{'limit':5,'limit_remaining':5}})
        payload=json.loads(request.content)
        assert payload['response_format']['type']=='json_schema'
        assert payload['provider']['allow_fallbacks'] is False
        return httpx.Response(200,json={'choices':[{'message':{'content':'{"ok":true}'}}],'usage':{'cost':.01}})
    mock_transport(monkeypatch,handler)
    runtime=CloudRuntime(tmp_path,state,lambda _:'fixture',cache_root=tmp_path/'stages')
    message={'operation':'completion','provider':'openrouter','model':'vendor/model','prompt':'test','schema':{'name':'probe','schema':{'type':'object'}},'timeout':2}
    assert runtime.handle(message)['cost_usd']==.01
    assert runtime.handle(message)['cost_usd']==0
    assert SpendingLedger(tmp_path).summary()['spent_usd']==.01
    assert seen==['/api/v1/models','/api/v1/key','/api/v1/chat/completions']

def test_cancel_during_pkce_exchange_keeps_cancelled_status(monkeypatch):
    from app_core.openrouter_auth import OpenRouterAuth
    original=httpx.Client
    entered=threading.Event(); release=threading.Event()
    def handler(_request):
        entered.set(); assert release.wait(3)
        return httpx.Response(200,json={'key':'fixture'})
    mock_transport(monkeypatch,handler)
    publish=Mock(); owner=OpenRouterAuth(publish)
    attempt=owner.start(); query=parse_qs(urlsplit(attempt['authorization_url']).query)
    errors=[]
    def callback():
        try:
            with original(timeout=5) as client:
                client.get(query['callback_url'][0],params={'state':query['state'][0],'code':'fixture'})
        except Exception as exc: errors.append(type(exc).__name__)
    worker=threading.Thread(target=callback,daemon=True); worker.start()
    try:
        assert entered.wait(2)
        owner.close(); release.set(); worker.join(timeout=5)
        publish.assert_not_called()
        assert not worker.is_alive()
        assert owner.status(attempt['attempt_id'])['status']=='cancelled'
    finally:
        release.set();owner.close();worker.join(timeout=5)

def test_pkce_expiry_stops_listener():
    from app_core.openrouter_auth import OpenRouterAuth
    owner=OpenRouterAuth(Mock()); attempt=owner.start(); server=owner.server
    try:
        owner._expire(attempt['attempt_id'],server)
        assert owner.status(attempt['attempt_id'])=={'status':'expired'}
        assert owner.server is None and owner.timer is None
        owner.publish.assert_not_called()
    finally: owner.close()


def test_stale_pkce_cancellation_does_not_close_new_attempt():
    from app_core.openrouter_auth import OpenRouterAuth
    owner = OpenRouterAuth(Mock())
    first = owner.start()
    second = owner.start()
    try:
        assert not owner.cancel_attempt(first['attempt_id'])
        assert owner.status(second['attempt_id'])['status'] == 'waiting'
        assert owner.cancel_attempt(second['attempt_id'])
        assert owner.status(second['attempt_id'])['status'] == 'cancelled'
    finally:
        owner.close()

@pytest.mark.parametrize('storage',['persistent','unavailable','write-failure','readback-failure'])
def test_actual_pkce_routes_publish_saved_model_less_connection(tmp_path,monkeypatch,storage):
    persistent = storage == 'persistent'
    from fastapi.testclient import TestClient
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    from app_core.secret_store import SessionSecretStore,SERVICE_NAME,set_secret,SecretStoreStatus
    config=build_backend_runtime_config(app_data_dir=tmp_path/'app',cache_dir=tmp_path/'cache',port=8860)
    published={}
    if storage == 'unavailable':
        monkeypatch.setattr('app_core.secret_store._load_keyring_module',lambda:(None,SecretStoreStatus(persistent=False,backend_name='fixture-unavailable')))
    if storage == 'write-failure':
        monkeypatch.setattr('scripts.journey_keyring.MemoryKeyring.set_password', Mock(side_effect=OSError('fixture keyring write failure')))
    if storage == 'readback-failure':
        monkeypatch.setattr('scripts.journey_keyring.MemoryKeyring.get_password', lambda *_: '')
    def save_secret(ref,key,**kwargs):
        published[ref]=key
        return set_secret(ref,key,**kwargs)
    monkeypatch.setattr('app_core.services.set_secret',save_secret)
    app=create_app(config)
    original=httpx.Client
    with TestClient(app,base_url='http://127.0.0.1:8860') as api:
        mock_transport(monkeypatch,lambda _:httpx.Response(200,json={'key':'fixture-pkce-key'}))
        assert api.get('/v1/health').status_code==200
        start=api.post('/v1/runtime/cloud/openrouter/sign-in',headers={'X-Vostavo-Client':'desktop'})
        assert start.status_code==200
        attempt=start.json();params=parse_qs(urlsplit(attempt['authorization_url']).query)
        with original(timeout=3) as callback:
            assert callback.get(params['callback_url'][0],params={'state':params['state'][0],'code':'fixture'}).status_code==200
        status=api.get('/v1/runtime/cloud/openrouter/attempts/'+attempt['attempt_id'],headers={'X-Vostavo-Client':'desktop'})
        assert status.json()['status']=='connected'
        settings=api.get('/v1/runtime/settings').json()
        record=settings['connections'][0]
        assert status.json()['connection_id']==record['connection_id']
        assert status.json()['became_active'] is True
        assert record['provider_key']=='openrouter' and record['model']==''
        assert record['has_api_key'], 'Connected callback must leave a usable saved or session-only key'
        assert 'fixture-pkce-key' not in json.dumps(settings)
        if not persistent:
            ref=next(iter(published))
            assert SessionSecretStore().get_secret(SERVICE_NAME,ref)=='fixture-pkce-key'
            SessionSecretStore().delete_secret(SERVICE_NAME,ref)
            with TestClient(create_app(config), base_url='http://127.0.0.1:8860') as restarted:
                assert not restarted.get('/v1/runtime/settings').json()['connections'][0]['has_api_key']
        for path in config.app_data.root.rglob('*.json'):
            assert 'fixture-pkce-key' not in path.read_text()


def test_existing_signed_in_connection_needs_explicit_access_before_tutor_is_ready(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app, _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_core.services import save_provider_connection

    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8861)
    state = _load_persisted_state(config)
    connection = ProviderConnection(connection_id='signed-in', provider_kind='openrouter', label='OpenRouter',
        default_model='', base_url='https://openrouter.ai/api/v1', auth_mode='bearer',
        secret_ref='cloud-signed-in', provider_metadata={'auth': 'openrouter-pkce'})
    save_provider_connection(state, connection, api_key='fixture-key')
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'ready')
    headers = {'X-Vostavo-Client': 'desktop'}
    with TestClient(create_app(config), base_url='http://127.0.0.1:8861') as api:
        before = api.get('/v1/readiness?feedback_mode=openrouter').json()
        assert next(check for check in before['checks'] if check['key'] == 'ai_tutor')['state'] == 'needs_setup'
        assert read_settings(config.app_data.root).openrouter_modes == {}
        chosen = api.post('/v1/runtime/cloud/openrouter/connections/signed-in/access', headers=headers,
            json={'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1})
        assert chosen.status_code == 200
        assert chosen.json()['ready'] is True
        assert read_settings(config.app_data.root).openrouter_modes == {'signed-in': 'paid'}
        assert read_settings(config.app_data.root).monthly_budget_usd == 1
        invalid = api.post('/v1/runtime/cloud/openrouter/connections/signed-in/access', headers=headers,
            json={'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 0})
        assert invalid.status_code == 422
        assert read_settings(config.app_data.root).monthly_budget_usd == 1
        prior = api.get('/v1/runtime/settings').json()
        prior_cloud = read_settings(config.app_data.root)
        monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'limit_exhausted')
        exhausted = api.post('/v1/runtime/cloud/openrouter/connections/signed-in/access', headers=headers,
            json={'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1})
        assert exhausted.status_code == 400
        assert 'Raise its limit or wait for its reset' in exhausted.json()['detail']
        assert exhausted.json()['reason'] == 'limit_exhausted'
        payload = {'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1}
        path = '/v1/runtime/cloud/openrouter/connections/signed-in/access'
        assert api.post(path.replace('signed-in', 'missing'), headers=headers, json=payload).json()['reason'] == 'reconnect'
        assert api.post(path, headers=headers, json={**payload, 'model': 'other'}).json()['reason'] == 'paid_model'
        assert api.post(path, headers=headers, json={**payload, 'mode': 'free'}).json()['reason'] == 'free_model'
        monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'limit_required')
        assert api.post(path, headers=headers, json=payload).json()['reason'] == 'limit_required'
        monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'price_unavailable')
        price = api.post(path, headers=headers, json=payload)
        assert price.status_code == 400 and price.json()['reason'] == 'price_unavailable'
        assert 'limit' not in price.json()['detail'].lower()

        def offline(_key=None):
            from app_core.openrouter_cloud import OpenRouterError
            raise OpenRouterError('offline')

        monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', offline)
        unavailable = api.post(path, headers=headers, json=payload)
        assert unavailable.status_code == 503
        assert unavailable.json()['reason'] == 'limit_check_failed'
        monkeypatch.setattr('app_backend.cloud_routes.gate_passed_free_tutor_models', lambda: ['fixture:free'])
        monkeypatch.setattr('app_backend.cloud_routes.free_tutor_model_available', offline)
        free = api.post(path, headers=headers, json={**payload, 'mode': 'free', 'model': 'fixture:free'})
        assert free.status_code == 503
        assert free.json()['reason'] == 'free_check_failed'
        saved = api.get('/v1/runtime/settings').json()
        assert saved == prior
        assert read_settings(config.app_data.root) == prior_cloud
        assert saved['connections'][0]['model'] == 'google/gemini-4-hydrogen'
        after = api.get('/v1/readiness?feedback_mode=openrouter').json()
        assert next(check for check in after['checks'] if check['key'] == 'ai_tutor')['state'] == 'available'
        manual = ProviderConnection(connection_id='manual', provider_kind='openrouter', label='Manual',
            default_model='fixture', base_url=connection.base_url, auth_mode='bearer', secret_ref='cloud-manual')
        save_provider_connection(_load_persisted_state(config), manual, api_key='fixture-key')
        refusal = api.post(path.replace('signed-in', 'manual'), headers=headers, json=payload)
        assert refusal.status_code == 400
        assert refusal.json()['reason'] == 'manual_account'


@pytest.mark.parametrize(('previous_model', 'previous_mode', 'test_status', 'expected_status'), [
    ('vendor/old-model', 'paid', 'failed', ''),
    ('vendor/old-model', 'paid', 'passed', ''),
    ('google/gemini-4-hydrogen', 'free', 'passed', ''),
    ('google/gemini-4-hydrogen', 'paid', 'passed', 'passed'),
])
def test_access_change_discards_only_stale_connection_test(tmp_path, monkeypatch, previous_model, previous_mode,
                                                             test_status, expected_status):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app, _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_core.services import save_provider_connection

    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8861)
    state = _load_persisted_state(config)
    connection = ProviderConnection(connection_id='signed-in', provider_kind='openrouter', label='OpenRouter',
        default_model=previous_model, base_url='https://openrouter.ai/api/v1', auth_mode='bearer',
        secret_ref='cloud-signed-in', provider_metadata={'auth': 'openrouter-pkce'},
        last_test_status=test_status, last_tested_at='2026-12-26T12:00:00Z')
    save_provider_connection(state, connection, api_key='fixture-key')
    write_settings(config.app_data.root, CloudSettings(openrouter_modes={'signed-in': previous_mode}))
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'ready')
    with TestClient(create_app(config), base_url='http://127.0.0.1:8861') as api:
        chosen = api.post('/v1/runtime/cloud/openrouter/connections/signed-in/access',
            headers={'X-Vostavo-Client': 'desktop'},
            json={'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1})
        assert chosen.status_code == 200
        assert chosen.json()['ready'] is True
        assert api.get('/v1/runtime/settings').json()['tutor_revision'] == 2
        assert api.send(chosen.request).status_code == 200
        settings = api.get('/v1/runtime/settings').json()
        assert settings['tutor_revision'] == 2
        saved = settings['connections'][0]
        assert saved['model'] == 'google/gemini-4-hydrogen'
        assert saved['last_test_status'] == expected_status
        assert saved['last_tested_at'] == ('2026-12-26T12:00:00Z' if expected_status else '')


@pytest.mark.parametrize('auth', ['signed-in', 'typed-key'])
@pytest.mark.parametrize('mode', ['none', 'free', 'paid'])
@pytest.mark.parametrize('model', ['', 'google/gemini-4-hydrogen', 'vendor/older-model', 'vendor/older-model:free'])
def test_openrouter_readiness_matrix_never_calls_an_invalid_free_route_ready(tmp_path, auth, mode, model):
    from app_backend.app import _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_core.diagnostics import collect_readiness
    from app_core.services import save_provider_connection

    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8861)
    state = _load_persisted_state(config)
    connection = ProviderConnection(connection_id='matrix', provider_kind='openrouter', label='Matrix',
        default_model=model, base_url='https://openrouter.ai/api/v1', auth_mode='bearer',
        secret_ref='matrix-key', provider_metadata={'auth': 'openrouter-pkce'} if auth == 'signed-in' else {})
    save_provider_connection(state, connection, api_key='fixture-key')
    write_settings(config.app_data.root, CloudSettings(openrouter_modes={} if mode == 'none' else {'matrix': mode}))
    tutor = next(check for check in collect_readiness(_load_persisted_state(config), config.app_data).checks
                 if check.key == 'ai_tutor')
    ready = bool(model) and (auth == 'typed-key' or mode == 'paid') and (
        mode != 'free' or auth == 'typed-key' and model.endswith(':free'))
    assert (tutor.state == 'available') is ready


def test_typed_key_connection_does_not_replace_its_saved_model_from_sign_in_choice(tmp_path):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app, _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_core.services import save_provider_connection

    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8861)
    state = _load_persisted_state(config)
    connection = ProviderConnection(connection_id='typed-key', provider_kind='openrouter', label='Saved model',
        default_model='vendor/previously-saved-model', base_url='https://openrouter.ai/api/v1',
        auth_mode='bearer', secret_ref='cloud-typed-key')
    save_provider_connection(state, connection, api_key='fixture-key')
    headers = {'X-Vostavo-Client': 'desktop'}
    with TestClient(create_app(config), base_url='http://127.0.0.1:8861') as api:
        before = api.get('/v1/readiness?feedback_mode=openrouter').json()
        assert next(check for check in before['checks'] if check['key'] == 'ai_tutor')['state'] == 'available'
        chosen = api.post('/v1/runtime/cloud/openrouter/connections/typed-key/access', headers=headers,
            json={'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1})
        assert chosen.status_code == 400
        saved = api.get('/v1/runtime/settings').json()
        assert saved['connections'][0]['model'] == 'vendor/previously-saved-model'
        assert read_settings(config.app_data.root).openrouter_modes == {}


def test_access_failure_restores_persisted_preferences_and_budget(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app, _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_core.services import save_provider_connection, set_default_provider_connection

    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8861)
    state = _load_persisted_state(config)
    connection = ProviderConnection(connection_id='signed-in', provider_kind='openrouter', label='OpenRouter',
        default_model='vendor/old-model', base_url='https://openrouter.ai/api/v1', auth_mode='bearer',
        secret_ref='cloud-signed-in', provider_metadata={'auth': 'openrouter-pkce'},
        last_test_status='failed', last_tested_at='2026-12-26T12:00:00Z')
    save_provider_connection(state, connection, api_key='fixture-key')
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'ready')

    def fail_after_preferences_are_saved(current_state, connection_id, **kwargs):
        set_default_provider_connection(current_state, connection_id, **kwargs)
        raise OSError('later save failure')

    monkeypatch.setattr('app_backend.cloud_routes.set_default_provider_connection', fail_after_preferences_are_saved)
    headers = {'X-Vostavo-Client': 'desktop'}
    with TestClient(create_app(config), base_url='http://127.0.0.1:8861', raise_server_exceptions=False) as api:
        path = config.app_data.reports_dir/'workspace_prefs.json'
        before = path.read_bytes()
        response = api.post('/v1/runtime/cloud/openrouter/connections/signed-in/access', headers=headers,
            json={'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1})
        assert response.status_code == 500
        assert path.read_bytes() == before
        assert read_settings(config.app_data.root).model_dump() == CloudSettings().model_dump()
        restored = api.get('/v1/runtime/settings').json()['connections'][0]
        assert (restored['model'], restored['last_test_status'], restored['last_tested_at']) == (
            'vendor/old-model', 'failed', '2026-12-26T12:00:00Z')


@pytest.mark.parametrize('terminal', ['expired', 'replacement'])
def test_late_exchange_preserves_terminal_and_replacement(monkeypatch, terminal):
    from app_core.openrouter_auth import OpenRouterAuth
    original = httpx.Client
    entered, release = threading.Event(), threading.Event()
    def exchange(_):
        entered.set()
        assert release.wait(5)
        return httpx.Response(200, json={'key': 'fixture'})
    mock_transport(monkeypatch, exchange)
    owner = OpenRouterAuth(Mock())
    attempt = owner.start()
    query = parse_qs(urlsplit(attempt['authorization_url']).query)
    def callback():
        with original(timeout=5, trust_env=False) as client:
            assert client.get(query['callback_url'][0], params={'state': query['state'][0], 'code': 'fixture'}).status_code == 400
    thread = threading.Thread(target=callback)
    thread.start()
    try:
        assert entered.wait(3)
        if terminal == 'expired':
            owner._expire(attempt['attempt_id'], owner.server)
        else:
            replacement = owner.start()
        release.set()
        thread.join(5)
        assert not thread.is_alive()
        assert owner.status(attempt['attempt_id'])['status'] == ('expired' if terminal == 'expired' else 'cancelled')
        if terminal == 'replacement':
            assert owner.status(replacement['attempt_id'])['status'] == 'waiting'
            assert owner.timer is not None and not owner.timer.finished.is_set()
        owner.publish.assert_not_called()
    finally:
        release.set()
        owner.close()
        thread.join(5)


@pytest.mark.parametrize('start,end', [(float('nan'), 1), (0, float('inf')), (2, 1), ('bad', 1)])
def test_invalid_overlap_timing_is_not_discarded(start, end):
    from assessment_runtime.groq_asr import normalize, GroqASRError
    with pytest.raises(GroqASRError, match='timestamps'):
        normalize({'text': 'overlap', 'words': [{'word': 'overlap', 'start': start, 'end': end}]}, keep_start=20)


def test_half_open_partition_keeps_repetitions_and_rejects_missing_timing():
    from assessment_runtime.groq_asr import normalize, GroqASRError
    raw = {'text': 'I I', 'words': [{'word': 'I', 'start': .5, 'end': 1.5}, {'word': 'I', 'start': 2, 'end': 2.5}]}
    assert normalize(raw, keep_end=1)['words'] == []
    assert [w['text'] for w in normalize(raw, keep_start=1)['words']] == ['I', 'I']
    assert normalize({'text': '', 'words': []})['words'] == []
    with pytest.raises(GroqASRError, match='omitted'):
        normalize({'text': 'untimed', 'words': []})


@pytest.mark.parametrize('persistent', [True, False])
def test_pkce_preserves_prior_key_then_blank_model_update_and_inference(tmp_path, monkeypatch, persistent):
    from fastapi.testclient import TestClient
    from app_backend.app import create_app, _load_persisted_state, _saved_connection_api_key
    from app_backend.config import build_backend_runtime_config
    from app_backend.cloud_runtime import CloudRuntime
    from app_core.runtime_resolver import resolve_connection_runtime
    from app_core.secret_store import SecretStoreStatus
    if not persistent:
        monkeypatch.setattr('app_core.secret_store._load_keyring_module', lambda: (None, SecretStoreStatus(False, 'fixture-unavailable')))
    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8860)
    original = httpx.Client
    app = create_app(config)
    with TestClient(app, base_url='http://127.0.0.1:8860') as api:
        previous = api.put('/v1/runtime/settings', json={'connection': {'provider_choice': 'openrouter', 'model': 'vendor/old:free', 'api_key': 'fixture-old'}}).json()['active_connection_id']
        seen = []
        def handler(request):
            if request.url.path.endswith('/auth/keys'):
                return httpx.Response(200, json={'key': 'fixture-new'})
            if request.url.path.endswith('/models'):
                return httpx.Response(200, json={'data': [{'id': 'vendor/new:free', 'pricing': {'prompt': '0', 'completion': '0'}, 'supported_parameters': ['response_format']}]})
            assert request.headers['Authorization'] == 'Bearer fixture-new'
            seen.append(request.url.path)
            return httpx.Response(200, json={'choices': [{'message': {'content': '{"ok":true}'}}]})
        mock_transport(monkeypatch, handler)
        attempt = api.post('/v1/runtime/cloud/openrouter/sign-in', headers={'X-Vostavo-Client': 'desktop'}).json()
        query = parse_qs(urlsplit(attempt['authorization_url']).query)
        with original(timeout=3, trust_env=False) as callback:
            assert callback.get(query['callback_url'][0], params={'state': query['state'][0], 'code': 'fixture'}).status_code == 200
        settings = api.get('/v1/runtime/settings').json()
        assert settings['active_connection_id'] == previous
        new = next(c for c in settings['connections'] if c['connection_id'] != previous)
        assert new['model'] == '' and new['has_api_key']
        assert new['provider_metadata']['persistent'] is persistent
        assert new['provider_metadata']['auth'] == 'openrouter-pkce'
        assert new['provider_metadata']['http_referer'] == new['openrouter_http_referer']
        assert new['provider_metadata']['app_title'] == new['openrouter_app_title']
        with TestClient(create_app(config), base_url='http://127.0.0.1:8860') as reloaded:
            assert next(c for c in reloaded.get('/v1/runtime/settings').json()['connections'] if c['connection_id'] == new['connection_id'])['has_api_key']
        state = _load_persisted_state(config)
        assert resolve_connection_runtime(next(c for c in state.prefs.connections if c.connection_id == previous)).api_key == 'fixture-old'
        response = api.put('/v1/runtime/settings', json={'connection': {'connection_id': new['connection_id'], 'provider_choice': 'openrouter', 'base_url': new['base_url'], 'model': 'vendor/new:free', 'api_key': ''}})
        assert response.status_code == 200 and response.json()['active_connection_id'] == new['connection_id']
        state = _load_persisted_state(config)
        pending = next(c for c in state.prefs.connections if c.connection_id == new['connection_id'])
        assert pending.provider_metadata['auth'] == 'openrouter-pkce'
        assert not api.post('/v1/assessment-route', json={'provider': 'openrouter', 'llm_model': 'vendor/new:free'}).json()['available']
        with pytest.raises(CloudPolicyError, match='Finish configuring OpenRouter access'):
            CloudRuntime(config.app_data.root, state, _saved_connection_api_key).handle({
                'operation': 'completion', 'provider': 'openrouter', 'model': 'vendor/new:free',
                'prompt': 'fixture', 'timeout': 2,
            })
        write_settings(config.app_data.root, CloudSettings(openrouter_modes={new['connection_id']: 'free'}))
        runtime = CloudRuntime(config.app_data.root, _load_persisted_state(config), _saved_connection_api_key)
        assert runtime.handle({'operation': 'completion', 'provider': 'openrouter', 'model': 'vendor/new:free', 'prompt': 'fixture', 'timeout': 2})['text'] == '{"ok":true}'
        assert seen == ['/api/v1/chat/completions']
        assert api.delete('/v1/runtime/settings/connections/' + new['connection_id']).status_code == 200
        state = _load_persisted_state(config)
        assert resolve_connection_runtime(state.prefs.connections[0]).api_key == 'fixture-old'
        for path in config.app_data.root.rglob('*.json'):
            assert 'fixture-new' not in path.read_text() and 'fixture-old' not in path.read_text()


def test_failed_publication_cleans_only_new_secret(tmp_path, monkeypatch):
    from app_backend.app import create_app, _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_core.secret_store import set_secret, get_secret
    config = build_backend_runtime_config(app_data_dir=tmp_path/'app', cache_dir=tmp_path/'cache', port=8860)
    app = create_app(config)
    set_secret('fixture-prior-ref', 'fixture-prior')
    stored = []
    from app_core.services import _persist_connection_secret
    def store(conn, key):
        stored.append(conn.secret_ref)
        return _persist_connection_secret(conn, key)
    monkeypatch.setattr('app_core.services._persist_connection_secret', store)
    monkeypatch.setattr('app_core.services.save_state_preferences', Mock(side_effect=OSError('fixture write failure')))
    with pytest.raises(OSError):
        app.state.openrouter_auth.publish('fixture-new')
    assert get_secret(stored[0]) == ''
    assert get_secret('fixture-prior-ref') == 'fixture-prior'
    app.state.openrouter_auth.close()


def test_cancel_between_chunks_retains_success_and_cleans_temporary_files(tmp_path, monkeypatch):
    import assessment_runtime.groq_asr as groq
    audio = make_audio(tmp_path/'audio.wav')
    monkeypatch.setattr(groq, 'MAX_BYTES', 105000)
    paths, calls = [], []
    original_encode = groq.write_flac_range
    def encode(source, target, *args, **kwargs):
        paths.append(target)
        return original_encode(source, target, *args, **kwargs)
    monkeypatch.setattr(groq, 'write_flac_range', encode)
    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={'text':'I', 'words':[{'word':'I','start':.5,'end':.8}]})
    mock_transport(monkeypatch, handler)
    cache = StageCache(tmp_path/'chunks')
    with pytest.raises(groq.GroqASRError, match='stopped'):
        groq.transcribe(audio, api_key='fixture', model='whisper-large-v3-turbo', cached=cache.run, cancelled=lambda: bool(calls))
    assert len(calls) == 1 and audio.is_file()
    assert 'chunk-0a' in json.loads(cache.manifest.read_text())['stages']
    assert all(not path.exists() for path in paths)


def test_low_disk_fails_before_upload_and_retains_input(tmp_path, monkeypatch):
    import assessment_runtime.groq_asr as groq
    audio = make_audio(tmp_path/'audio.wav')
    monkeypatch.setattr(groq.shutil, 'disk_usage', lambda _: SimpleNamespace(free=groq.DISK_RESERVE))
    handler = Mock(side_effect=AssertionError('No upload permitted'))
    mock_transport(monkeypatch, handler)
    with pytest.raises(groq.GroqASRError, match='disk'):
        groq.transcribe(audio, api_key='fixture', model='whisper-large-v3')
    handler.assert_not_called()
    assert audio.is_file()


def test_restart_fallback_checks_free_again_and_reuses_paid_reply(tmp_path, monkeypatch):
    from app_backend.cloud_runtime import CloudRuntime
    free = ProviderConnection(connection_id='free',provider_kind='openrouter',default_model='vendor/free:free',secret_ref='fixture')
    paid = ProviderConnection(connection_id='paid',provider_kind='openrouter',default_model='vendor/paid',secret_ref='fixture')
    state = SimpleNamespace(prefs=AppPreferences(connections=[free,paid],active_connection_id='free'))
    write_settings(tmp_path, CloudSettings(openrouter_modes={'free':'free','paid':'paid'},fallback_connection_id='paid',paid_fallback_enabled=True))
    dispatched=[]
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200,json={'data':[{'id':c.default_model,'pricing':{'prompt':'0' if c is free else '.000001','completion':'0' if c is free else '.000001'},'supported_parameters':['response_format']} for c in (free,paid)]})
        if request.url.path.endswith('/key'):
            return httpx.Response(200,json={'data':{'limit':5,'limit_remaining':5}})
        model=json.loads(request.content)['model'];dispatched.append(model)
        return httpx.Response(429,json={'error':'quota'}) if model==free.default_model else httpx.Response(200,json={'choices':[{'message':{'content':'{"ok":true}'}}],'usage':{'cost':.01}})
    mock_transport(monkeypatch,handler)
    message={'operation':'completion','provider':'openrouter','model':free.default_model,'prompt':'fixture','timeout':2}
    first=CloudRuntime(tmp_path,state,lambda _:'fixture',cache_root=tmp_path/'stages')
    assert first.handle(message)['cost_usd']==.01
    restarted=CloudRuntime(tmp_path,state,lambda _:'fixture',cache_root=tmp_path/'stages')
    assert restarted.handle(message)['cache_reused']
    assert dispatched==['vendor/free:free','vendor/paid','vendor/free:free']
    assert SpendingLedger(tmp_path).summary()['spent_usd']==.01


@pytest.mark.parametrize("fail_after", [None, "write_settings", "save_workspace_prefs"])
def test_cloud_save_invalidates_only_changed_modes(tmp_path, monkeypatch, fail_after):
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    from app_core.runtime_connections import serialize_connections
    from assessment_runtime.theme_library import save_workspace_prefs
    from fastapi.testclient import TestClient

    config = build_backend_runtime_config(app_data_dir=tmp_path, port=8765)
    accounts = [ProviderConnection(connection_id=name, provider_kind="openrouter", default_model="vendor/model:free",
                                   last_test_status=status, last_tested_at="yesterday")
                for name, status in [("changed", "failed"), ("removed", "passed"), ("same", "failed")]]
    save_workspace_prefs(config.app_data.reports_dir, {"connections": serialize_connections(accounts)})
    old = CloudSettings(openrouter_modes={c.connection_id: "free" for c in accounts})
    write_settings(config.app_data.root, old)

    with TestClient(create_app(config), base_url="http://127.0.0.1:8765", raise_server_exceptions=False) as api:
        new = CloudSettings(openrouter_modes={"changed": "paid", "same": "free"})

        def save():
            return api.put("/v1/runtime/cloud", json=new.model_dump(), headers={"X-Vostavo-Client": "desktop"})

        if fail_after:
            write = write_settings if fail_after == "write_settings" else save_workspace_prefs

            def fail_once(*args):
                monkeypatch.setattr(f"app_backend.cloud_routes.{fail_after}", write)
                write(*args)
                raise OSError("fixture after replacement")

            monkeypatch.setattr(f"app_backend.cloud_routes.{fail_after}", fail_once)
            assert save().status_code == 500
            assert read_settings(config.app_data.root) == old
            unchanged = api.get("/v1/runtime/settings").json()
            assert unchanged["tutor_revision"] == 0
            assert [(c["last_test_status"], c["last_tested_at"]) for c in unchanged["connections"]] == [
                (c.last_test_status, "yesterday") for c in accounts]

        assert save().status_code == 200
        assert read_settings(config.app_data.root) == new
        result = api.get("/v1/runtime/settings").json()
        assert result["tutor_revision"] == 1
        saved = result["connections"]
        assert [(c["last_test_status"], c["last_tested_at"]) for c in saved] == [
            (c.last_test_status, "yesterday") if c.connection_id == "same" else ("", "") for c in accounts]


def test_secondary_edit_and_sign_in_preserve_tutor_intent(tmp_path):
    from app_backend.app import create_app, _load_persisted_state
    from app_backend.config import build_backend_runtime_config
    from app_core.runtime_resolver import resolve_connection_runtime
    from fastapi.testclient import TestClient

    config = build_backend_runtime_config(app_data_dir=tmp_path, port=8765)
    app = create_app(config)
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Vostavo-Client": "desktop"}) as api:
        path = "/v1/runtime/settings"
        assert api.patch("/v1/runtime/preferences", json={"tutor_intent": "local"}).status_code == 200
        draft = {"provider_choice": "openrouter", "model": "vendor/one", "api_key": "fixture-one"}
        first = api.put(path, json={"connection": draft}).json()
        active = first["active_connection_id"]
        assert first["tutor_revision"] == 2
        second, activated = app.state.openrouter_auth.publish("fixture-two")
        assert not activated
        before = api.get(path).json()
        assert (before["active_connection_id"], before["tutor_revision"]) == (active, 3)
        invalid = dict(draft, connection_id=second, model="", api_key="")
        assert api.put(path, json={"connection": invalid, "keep_active": True}).status_code == 400
        assert api.get(path).json() == before
        edit = dict(invalid, model="vendor/two", api_key="fixture-replaced")
        saved = api.put(path, json={"connection": edit, "keep_active": True}).json()
        assert (saved["active_connection_id"], saved["tutor_revision"]) == (active, 4)
        stale = dict(edit, model="vendor/stale", api_key="fixture-stale")
        assert api.put(path, json={"connection": stale, "keep_active": True, "expected_revision": 3}).status_code == 409
        assert api.get(path).json()["connections"] == saved["connections"]
        accounts = _load_persisted_state(config).prefs.connections
        assert {c.connection_id: resolve_connection_runtime(c).api_key for c in accounts} == {
            active: "fixture-one", second: "fixture-replaced"}
        for _ in range(2):
            switched = api.post(f"{path}/connections/{second}/default").json()
            assert (switched["tutor_intent"], switched["tutor_revision"]) == ("local", 5)
        removed = api.delete(f"{path}/connections/{second}").json()
        assert (removed["tutor_intent"], removed["tutor_revision"]) == ("local", 6)
        rename = dict(draft, connection_id=active, label="Renamed", api_key="")
        result = api.put(path, json={"connection": rename, "keep_active": True})
        assert result.status_code == 200
        assert result.json()["active_connection_id"] == "__missing__"
        assert not any(c["is_default"] for c in result.json()["connections"])


def test_cloud_settings_commit_one_tutor_revision(tmp_path, monkeypatch):
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    from fastapi.testclient import TestClient

    config = build_backend_runtime_config(app_data_dir=tmp_path, port=8765)
    with TestClient(create_app(config), base_url="http://127.0.0.1:8765",
                    headers={"X-Vostavo-Client": "desktop"}, raise_server_exceptions=False) as api:
        for _ in range(2):
            assert api.put("/v1/runtime/cloud", json={"monthly_budget_usd": 2}).status_code == 200
            assert api.get("/v1/runtime/settings").json()["tutor_revision"] == 1
        monkeypatch.setattr("app_backend.cloud_routes.save_workspace_prefs", Mock(side_effect=OSError("fixture")))
        assert api.put("/v1/runtime/cloud", json={"monthly_budget_usd": 3}).status_code == 500
        assert read_settings(config.app_data.root).monthly_budget_usd == 2
        assert api.get("/v1/runtime/settings").json()["tutor_revision"] == 1
