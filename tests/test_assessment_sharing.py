"""Destination acceptance must fail before work and remain stable after publication."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from app_backend.app import create_app
from app_backend.cloud_runtime import CloudRuntime
from app_backend.config import build_backend_runtime_config
from app_backend.contracts import AssessmentCreateResponse, JobStatus
from app_backend.sharing import assessment_route
from app_core.cloud_policy import CloudSettings, write_settings
from app_core.preference_lock import PREFERENCES_LOCK
from app_core.state import AppPreferences, ProviderConnection
from app_core.runtime_connections import serialize_connections
from assessment_runtime.theme_library import save_workspace_prefs


@pytest.fixture(autouse=True)
def local_tutor_development_mode(monkeypatch):
    monkeypatch.setenv('VOSTAVO_DEV_LOCAL_TUTOR', '1')


def connection(provider='ollama', **changes):
    return ProviderConnection(**{'connection_id': 'primary', 'provider_kind': provider,
                                 'default_model': 'fixture-model', 'base_url': 'http://localhost:11434/v1', **changes})


def state(*connections):
    return SimpleNamespace(prefs=AppPreferences(connections=list(connections), active_connection_id=connections[0].connection_id if connections else ''))


@pytest.mark.parametrize('endpoint,local', [('http://localhost:11434',True),('http://localhost.:11434',True),('http://127.0.0.1:11434',True),('http://[::1]:11434',True),('http://192.168.1.10:11434',False),('https://models.example.test/v1',False)])
def test_endpoint_locality_comes_from_actual_host(endpoint, local):
    route=assessment_route(state(connection(base_url=endpoint)),CloudSettings(),{})
    assert route['available'] and route['audio']['local'] is True
    assert route['analysis']['local'] is local
    assert len(route['fingerprint'])==64


def test_chatgpt_handoff_route_is_local_without_an_account_or_model(tmp_path):
    settings = CloudSettings(asr_provider='groq', asr_connection_id='speech',
                             paid_fallback_enabled=True, fallback_connection_id='fallback',
                             openrouter_modes={'fallback': 'paid'})
    route = assessment_route(state(), settings, {'provider': 'chatgpt_handoff', 'llm_model': '', 'whisper': 'large-v3-turbo'})
    assert route['available'] and route['audio']['local'] and route['analysis']['local']
    assert route['fallback'] is None and route['analysis']['model'] == ''
    assert 'chatgpt.com' not in json.dumps(route)

    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8766)
    write_settings(config.app_data.root, settings)
    app = create_app(config)
    client = TestClient(app)
    accepted = client.post('/v1/assessment-route', json={'provider': 'chatgpt_handoff', 'llm_model': '', 'whisper': 'large-v3-turbo'}).json()
    with patch.object(app.state.job_manager, 'submit', return_value=AssessmentCreateResponse(
        assessment_id='fixture', status=JobStatus.QUEUED)) as submit:
        response = client.post('/v1/assessments', json={**assessment_body(), 'provider': 'chatgpt_handoff',
            'llm_model': '', 'sharing_fingerprint': accepted['fingerprint']})
    assert response.status_code == 200, response.text
    request = submit.call_args.args[0]
    assert request.provider == 'chatgpt_handoff' and request.llm_model == '' and request.llm_api_key == ''
    assert submit.call_args.kwargs == {}


def test_release_allows_ollama_cloud_through_route_and_assessment(tmp_path, monkeypatch):
    monkeypatch.delenv('VOSTAVO_DEV_LOCAL_TUTOR', raising=False)
    cloud_connection = connection('ollama', base_url='https://ollama.com/api', is_local=False,
                                  provider_metadata={'deployment': 'cloud'}, secret_ref='cloud-secret')
    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8766)
    save_workspace_prefs(config.app_data.reports_dir, {
        'provider': 'ollama', 'model': cloud_connection.default_model, 'active_connection_id': 'primary',
        'connections': serialize_connections([cloud_connection]), 'setup_complete': True,
    })
    app = create_app(config)
    client = TestClient(app)
    route = client.post('/v1/assessment-route', json={'provider': 'ollama_cloud',
        'llm_model': cloud_connection.default_model}).json()
    assert route['available'] and route['analysis']['host'] == 'ollama.com' and not route['analysis']['local']
    with patch.object(app.state.job_manager, 'submit', return_value=AssessmentCreateResponse(
        assessment_id='fixture', status=JobStatus.QUEUED)) as submit:
        response = client.post('/v1/assessments', json={**assessment_body(), 'provider': 'ollama',
            'sharing_fingerprint': route['fingerprint'], 'cloud_feedback_consent': True})
    assert response.status_code == 200, response.text
    submit.assert_called_once()


def test_release_blocks_custom_loopback_tutor_route(monkeypatch):
    monkeypatch.delenv('VOSTAVO_DEV_LOCAL_TUTOR', raising=False)
    for host in ('localhost', 'localhost.', '127.0.0.1', '[::1]'):
        custom = connection('openai_compatible', base_url=f'http://{host}:8000/v1', is_local=False)
        route = assessment_route(state(custom), CloudSettings(), {})
        assert not route['available'] and route['analysis']['local']


def test_fingerprint_tracks_routes_but_not_authentication_or_model_catalog_refresh():
    primary=connection('chatgpt',base_url='',secret_ref='secret-private',provider_metadata={'models':[{'slug':'fixture-model'}]})
    speech=connection('groq',connection_id='speech',base_url='',secret_ref='speech-private')
    fallback=connection('openrouter',connection_id='fallback',base_url='',secret_ref='fallback-private')
    current=state(primary,speech,fallback)
    settings=CloudSettings(asr_provider='groq',asr_connection_id='speech',paid_fallback_enabled=True,fallback_connection_id='fallback',openrouter_modes={'fallback':'paid'})
    before=assessment_route(current,settings,{})
    assert before['available'] and before['audio']['host']=='api.groq.com'
    assert before['analysis']['host']=='api.openai.com' and before['fallback']['host']=='openrouter.ai'
    assert 'private' not in json.dumps(before)
    primary.provider_metadata={'models':[{'slug':'fixture-model'}, {'slug':'another'}], 'expires_at':42}
    primary.secret_ref='refreshed-private'
    assert assessment_route(current,settings,{})['fingerprint']==before['fingerprint']
    settings.paid_fallback_enabled=False
    assert assessment_route(current,settings,{})['fingerprint']!=before['fingerprint']


@pytest.mark.parametrize(('model', 'mode'), [
    ('google/gemini-3.8-flash', 'paid'), ('meta/muse-ember-1.1:free', 'free'),
])
def test_tutor_models_keep_audio_local_even_when_groq_asr_is_configured(tmp_path, model, mode):
    primary = connection('openrouter', default_model=model, base_url='', secret_ref='analysis-ref')
    speech = connection('groq', connection_id='speech', base_url='', secret_ref='speech-ref')
    current = state(primary, speech)
    cloud = CloudSettings(asr_provider='groq', asr_connection_id='speech', openrouter_modes={'primary': mode})
    route = assessment_route(current, cloud, {})
    assert route['available'] and route['audio']['provider'] == 'local'
    assert cloud.asr_provider == 'groq'  # The saved preference is not overwritten.

    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8766)
    save_workspace_prefs(config.app_data.reports_dir, {
        'provider': 'openrouter', 'model': primary.default_model, 'active_connection_id': 'primary',
        'connections': serialize_connections([primary, speech]), 'setup_complete': True,
    })
    write_settings(config.app_data.root, cloud)
    app = create_app(config)
    client = TestClient(app)
    accepted = client.post('/v1/assessment-route', json={
        'provider': 'openrouter', 'llm_model': primary.default_model, 'whisper': 'small',
    }).json()
    assert accepted['audio']['provider'] == 'local'
    with patch.object(app.state.job_manager, 'submit', return_value=AssessmentCreateResponse(
        assessment_id='fixture', status=JobStatus.QUEUED)) as submit:
        response = client.post('/v1/assessments', json={
            **assessment_body(), 'provider': 'openrouter', 'llm_model': primary.default_model,
            'sharing_fingerprint': accepted['fingerprint'], 'cloud_feedback_consent': True,
        })
    assert response.status_code == 200
    assert submit.call_args.kwargs['cloud_runtime'].settings.asr_provider == 'local'
    assert submit.call_args.args[0].whisper != 'small'


@pytest.mark.parametrize('changes', [{'base_url':'https://user:password@example.test/v1'}, {'base_url':'https://example.test/v1?key=private'}, {'default_model':'openrouter/auto'}, {'provider_kind':'unknown'}])
def test_unknown_or_secret_bearing_routes_are_unavailable(changes):
    route=assessment_route(state(connection(**changes)),CloudSettings(),{})
    assert not route['available'] and route['fingerprint']==''
    assert 'password' not in json.dumps(route) and 'private' not in json.dumps(route)


def test_non_string_model_in_sharing_selection_is_unavailable():
    primary = connection('openrouter', default_model='vendor/model:free', base_url='', secret_ref='key')
    route = assessment_route(state(primary), CloudSettings(), {'provider': 'openrouter', 'llm_model': 123})
    assert not route['available'] and route['fingerprint'] == ''


def test_path_changes_invalidate_acceptance_without_disclosing_paths():
    conn=connection('openai_compatible',base_url='https://example.test/private-model/v1')
    current=state(conn)
    before=assessment_route(current,CloudSettings(),{})
    assert 'private-model' not in json.dumps(before)
    conn.base_url='https://example.test/other/v1'
    assert assessment_route(current,CloudSettings(),{})['fingerprint']!=before['fingerprint']


def test_cloud_jobs_copy_settings_and_connections(tmp_path):
    primary=connection('groq',base_url='',secret_ref='private-ref')
    current=state(primary)
    settings=CloudSettings()
    runtime=CloudRuntime(tmp_path,current,lambda _: 'fixture-only',settings=settings)
    primary.default_model='changed';settings.asr_provider='groq'
    assert runtime.primary.default_model=='fixture-model'
    assert runtime.settings.asr_provider=='local'


def assessment_body():
    return {"audio_id":"fixture","provider":"ollama","llm_model":"fixture-model","whisper":"small","expected_language":"en","feedback_language":"en","speaker_id":"fixture","task_family":"free_monologue","theme":"fixture","target_duration_sec":90,"target_cefr":"B1"}

def client_with_local_route(tmp_path):
    config=build_backend_runtime_config(app_data_dir=tmp_path,cache_dir=tmp_path/'cache',port=8765)
    conn=connection()
    save_workspace_prefs(config.app_data.reports_dir, {'provider':'ollama','model':'fixture-model','active_connection_id':'primary','connections':serialize_connections([conn]),'whisper_model':'small','setup_complete':True})
    app=create_app(config)
    return app,TestClient(app)


@pytest.mark.parametrize('endpoint,needs_consent', [
    ('http://127.0.0.1:11435/v1', False),
    ('https://models.example.test/v1', True),
])
def test_compatible_endpoint_consent_follows_resolved_route(tmp_path, endpoint, needs_consent):
    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8765)
    conn = connection('openai_compatible', base_url=endpoint)
    save_workspace_prefs(config.app_data.reports_dir, {
        'provider': 'openai_compatible', 'model': conn.default_model, 'active_connection_id': conn.connection_id,
        'connections': serialize_connections([conn]), 'whisper_model': 'small', 'setup_complete': True,
    })
    app = create_app(config)
    client = TestClient(app)
    route = client.post('/v1/assessment-route', json={
        'provider': 'openai_compatible', 'llm_model': conn.default_model, 'llm_base_url': endpoint, 'whisper': 'small',
    }).json()
    assert route['available'] and route['analysis']['local'] is not needs_consent
    body = {**assessment_body(), 'provider': 'openai_compatible', 'llm_base_url': endpoint,
            'sharing_fingerprint': route['fingerprint']}
    with patch.object(app.state.job_manager, 'submit', return_value=AssessmentCreateResponse(
        assessment_id='fixture', status=JobStatus.QUEUED)) as submit:
        response = client.post('/v1/assessments', json=body)
        assert response.status_code == (400 if needs_consent else 200), response.text
        assert submit.call_count == (0 if needs_consent else 1)
        if needs_consent:
            accepted = client.post('/v1/assessments', json={**body, 'cloud_feedback_consent': True})
            assert accepted.status_code == 200, accepted.text


def test_api_rejects_missing_and_changed_acceptance_before_publication(tmp_path):
    app,client=client_with_local_route(tmp_path)
    route=client.post('/v1/assessment-route',json={'provider':'ollama','llm_model':'fixture-model','whisper':'small'}).json()
    assert route['available']
    body=assessment_body()
    with patch.object(app.state.job_manager,'submit') as submit:
        for receipt in ['', 'b'*64]:
            response=client.post('/v1/assessments',json={**body,'sharing_fingerprint':receipt})
            assert response.status_code==409 and response.json()['detail']['code']=='sharing_changed'
        submit.assert_not_called()
        submit.return_value=AssessmentCreateResponse(assessment_id='fixture',status=JobStatus.QUEUED)
        assert client.post('/v1/assessments',json={**body,'sharing_fingerprint':route['fingerprint']}).status_code==200
        submit.assert_called_once()


def test_preferences_cannot_change_between_acceptance_and_job_publication(tmp_path):
    app,client=client_with_local_route(tmp_path)
    route=client.get('/v1/runtime/sharing').json()
    entered=Event();release=Event();writer_entered=Event();writer_started=Event()
    def publish(*args,**kwargs):
        entered.set()
        assert release.wait(3)
        assert not writer_entered.is_set()
        return AssessmentCreateResponse(assessment_id='fixture',status=JobStatus.QUEUED)
    def writer():
        writer_started.set()
        with PREFERENCES_LOCK: writer_entered.set()
    with patch.object(app.state.job_manager,'submit',side_effect=publish),ThreadPoolExecutor(2) as pool:
        request=pool.submit(client.post,'/v1/assessments',json={**assessment_body(),'sharing_fingerprint':route['fingerprint']})
        assert entered.wait(3)
        write=pool.submit(writer)
        assert writer_started.wait(3)
        assert not writer_entered.is_set()
        release.set()
        assert request.result(timeout=3).status_code==200
        write.result(timeout=3)
    assert writer_entered.is_set()
