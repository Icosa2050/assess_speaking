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
def test_endpoint_locality_comes_from_actual_host(endpoint, local, monkeypatch):
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    account = connection(base_url=endpoint, is_local=local, secret_ref='' if local else 'endpoint-ref')
    route = assessment_route(state(account), CloudSettings(), {})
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
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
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


def test_fingerprint_tracks_routes_but_not_authentication_or_model_catalog_refresh(monkeypatch):
    monkeypatch.setattr('app_core.chatgpt_auth.cached_access_token', lambda _: 'fixture')
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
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
def test_tutor_models_keep_audio_local_even_when_groq_asr_is_configured(tmp_path, model, mode, monkeypatch):
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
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


@pytest.mark.parametrize('language', ['en', 'it'])
@pytest.mark.parametrize('case,reason', [
    ('failed', 'test_failed'), ('local', 'practice_only'), ('deleted', 'connection_missing'),
    ('key', 'credential_missing'), ('access', 'access_missing'), ('manual_free', 'model_unavailable'),
    ('managed_free', 'model_unavailable'), ('empty', 'model_not_selected'),
    ('exhausted', 'spending_limit'), ('unreadable', 'spending_limit'),
])
def test_blocked_tutor_agrees_at_lookup_submit_and_resume(tmp_path, monkeypatch, language, case, reason):
    from app_backend.jobs import _job_file

    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8765)
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: '' if case == 'key' else 'fixture')
    primary = connection('openrouter', base_url='', auth_mode='bearer', secret_ref='fixture-ref',
                         default_model='' if case == 'empty' else 'vendor/model',
                         provider_metadata={'auth': 'openrouter-pkce'} if case in {'managed_free', 'access'} else {},
                         last_test_status='failed' if case in {'failed', 'local', 'key'} else '')
    save_workspace_prefs(config.app_data.reports_dir, {
        'provider': 'openrouter', 'model': primary.default_model, 'active_connection_id': 'primary',
        'connections': serialize_connections([] if case == 'deleted' else [primary]),
        'tutor_intent': 'local' if case == 'local' else 'tutor', 'tutor_revision': 8,
    })
    if case in {'exhausted', 'unreadable'}:
        from app_core.cloud_policy import SpendingLedger
        write_settings(config.app_data.root, CloudSettings(openrouter_modes={'primary': 'paid'}))
        ledger = SpendingLedger(config.app_data.root)
        ledger.reserve(5, 5, 'primary')
        if case == 'unreadable':
            ledger.path.write_text('{')
    if case.endswith('_free'):
        write_settings(config.app_data.root, CloudSettings(openrouter_modes={'primary': 'free'}))
    app = create_app(config)
    client = TestClient(app)
    body = {**assessment_body(), 'expected_language': language, 'provider': 'openrouter',
            'llm_model': 'vendor/model', 'sharing_fingerprint': 'a' * 64, 'cloud_feedback_consent': True}
    config.jobs_dir.mkdir(parents=True, exist_ok=True)
    _job_file(config.jobs_dir, 'prior').write_text(json.dumps({
        'assessment_id': 'prior', 'request': body, 'status': 'failed', 'payload': {'report': {'session_id': 'old'}},
    }))
    expected = client.get('/v1/readiness').json()['tutor']
    assert (expected['reason'], expected['revision'], expected['can_request']) == (reason, 8, False)
    if reason == 'spending_limit':
        assert expected['action'] == 'review_limit'
    paths = ['/v1/assessments/prior/resume', '/v1/history/old/resume']
    with patch.object(app.state.job_manager, 'submit') as submit:
        for route in [client.post('/v1/assessment-route', json=body), client.get('/v1/runtime/sharing'),
                      *(client.get(path + '-route') for path in paths)]:
            data = route.json()
            assert not data['available'] and not data['fingerprint']
            assert data['tutor'] == expected
        for path in ['/v1/assessments', *paths]:
            response = client.post(path, json=body)
            assert response.status_code == 409
            assert response.json()['detail']['tutor'] == expected
        submit.assert_not_called()


@pytest.mark.parametrize("old,new,expected", [(False, True, True), (True, False, True), (False, False, False)])
def test_resume_can_tighten_cached_only_but_not_weaken_it(tmp_path, old, new, expected):
    import json
    from app_backend.jobs import _job_file
    app, client = client_with_local_route(tmp_path)
    jobs = app.state.runtime_config.jobs_dir
    jobs.mkdir(parents=True, exist_ok=True)
    _job_file(jobs, "prior").write_text(json.dumps({
        "assessment_id": "prior", "status": "failed", "request": {**assessment_body(), "cached_only": old},
        "payload": {"report": {"session_id": "old"}},
    }))
    with patch.object(app.state.job_manager, "submit", return_value=AssessmentCreateResponse(
            assessment_id="new", status=JobStatus.QUEUED)) as submit:
        for path in ["/v1/assessments/prior/resume", "/v1/history/old/resume"]:
            route = client.get(path + "-route").json()
            assert client.post(path, json={"sharing_fingerprint": route["fingerprint"], "cached_only": new}).is_success
            assert submit.call_args.args[0].cached_only is expected


@pytest.mark.parametrize("choice", ["local", "defer", "online"])
def test_explicit_local_audio_overrides_saved_groq_through_dispatch_and_both_resumes(tmp_path, monkeypatch, choice):
    import json
    from app_backend.jobs import _job_file
    app, client = client_with_local_route(tmp_path)
    config = app.state.runtime_config
    speech = connection("groq", connection_id="speech", base_url="", secret_ref="fixture")
    monkeypatch.setattr("app_core.runtime_resolver.get_secret", lambda _: "fixture")
    save_workspace_prefs(config.app_data.reports_dir, {"provider": "ollama", "active_connection_id": "primary",
        "connections": serialize_connections([connection(is_local=True), speech])})
    write_settings(config.app_data.root, CloudSettings(asr_provider="groq", asr_connection_id="speech"))
    config.jobs_dir.mkdir(parents=True, exist_ok=True)
    _job_file(config.jobs_dir, "prior").write_text(json.dumps({
        "assessment_id": "prior", "status": "failed", "request": assessment_body(),
        "payload": {"report": {"session_id": "old"}},
    }))
    old = client.get("/v1/runtime/sharing").json()
    assert old["available"] and old["audio"]["provider"] == "groq"
    legacy = client.get("/v1/runtime/sharing").content
    client.headers["X-Vostavo-Audio-Route"] = choice
    lookup = client.get("/v1/runtime/sharing")
    assert lookup.status_code == 200
    summary = lookup.json()
    if choice == "online":
        assert not summary["available"] and summary["reason"] == "online_unavailable"
    else:
        assert summary["audio"]["local"] and summary["fingerprint"] != old["fingerprint"]
    with patch.object(app.state.job_manager, "submit", return_value=AssessmentCreateResponse(
            assessment_id="new", status=JobStatus.QUEUED)) as submit:
        for path in ["/v1/assessments", "/v1/assessments/prior/resume", "/v1/history/old/resume"]:
            route = (client.get(path + "-route") if path.endswith("/resume")
                     else client.post("/v1/assessment-route", json=assessment_body())).json()
            assert route == summary
            body = {**assessment_body(), "sharing_fingerprint": route["fingerprint"]}
            if choice == "online":
                assert client.post(path, json=body).status_code == 422
                continue
            assert client.post(path, json=body).is_success
            assert not submit.call_args.kwargs.get("cloud_runtime")
            submit.call_args.kwargs["direct_key_reader"]()  # Final route check is local too.
        assert submit.call_count == (0 if choice == "online" else 3)
    del client.headers["X-Vostavo-Audio-Route"]
    assert client.get("/v1/runtime/sharing").content == legacy


def test_changed_revision_requires_consent_even_after_switching_back(tmp_path):
    app, client = client_with_local_route(tmp_path)
    before = client.get('/v1/runtime/sharing').json()
    for intent in ('local', 'tutor'):
        assert client.patch('/v1/runtime/preferences', json={'tutor_intent': intent}).is_success
    after = client.get('/v1/runtime/sharing').json()
    assert before['available'] and after['available'] and before['fingerprint'] != after['fingerprint']
    with patch.object(app.state.job_manager, 'submit') as submit:
        response = client.post('/v1/assessments', json={**assessment_body(), 'sharing_fingerprint': before['fingerprint']})
        assert response.status_code == 409
        assert response.json()['detail']['tutor'] == after['tutor']
        submit.assert_not_called()


def client_with_local_route(tmp_path):
    config=build_backend_runtime_config(app_data_dir=tmp_path,cache_dir=tmp_path/'cache',port=8765)
    conn=connection(is_local=True)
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


@pytest.mark.parametrize('provider', ['openrouter', 'chatgpt', 'groq', 'xai', 'ollama', 'lmstudio', 'openai_compatible'])
def test_external_analysis_requires_current_consent_and_saved_account(tmp_path, monkeypatch, provider):
    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8765)
    account = connection(provider, base_url='https://models.example.test/v1'
                         if provider in {'openrouter', 'ollama', 'lmstudio', 'openai_compatible'} else '',
                         auth_mode='bearer', secret_ref='selected-ref')
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    monkeypatch.setattr('app_core.chatgpt_auth.cached_access_token', lambda _: 'fixture')
    save_workspace_prefs(config.app_data.reports_dir, {
        'provider': provider, 'active_connection_id': 'primary', 'connections': serialize_connections([account]),
    })
    app = create_app(config)
    client = TestClient(app)
    route = client.get('/v1/runtime/sharing').json()
    assert route['available'] and not route['analysis']['local']
    if account.base_url:
        assert route['analysis']['host'] == 'models.example.test'
    body = {**assessment_body(), 'provider': provider, 'sharing_fingerprint': route['fingerprint']}
    with patch.object(app.state.job_manager, 'submit', return_value=AssessmentCreateResponse(
            assessment_id='new', status=JobStatus.QUEUED)) as submit:
        assert client.post('/v1/assessments', json=body).status_code == 400
        body['cloud_feedback_consent'] = True
        assert client.post('/v1/assessments', json={**body, 'sharing_fingerprint': 'b' * 64}).status_code == 409
        assert client.post('/v1/assessments', json={**body, 'llm_api_key': 'override'}).status_code == 400
        assert client.post('/v1/assessments', json={**body, 'llm_model': ''}).status_code == 409
        submit.assert_not_called()
        assert client.post('/v1/assessments', json=body).is_success
        submitted = submit.call_args.kwargs
        if 'cloud_runtime' in submitted:
            assert submitted['cloud_runtime'].primary.connection_id == route['analysis']['connection_id']
        else:
            assert submitted['llm_connection_id'] == route['analysis']['connection_id']
            assert callable(submitted['direct_key_reader'])
            if provider == 'openai_compatible':
                from app_core.cloud_policy import CloudPolicyError
                account.auth_mode = 'none'
                save_workspace_prefs(config.app_data.reports_dir, {
                    'active_connection_id': 'primary', 'connections': serialize_connections([account])})
                with pytest.raises(CloudPolicyError, match='changed'):
                    submitted['direct_key_reader']()


@pytest.mark.parametrize('stage', ['audio', 'text', 'backup', 'preflight', 'chatgpt', 'groq', 'xai', 'openai_compatible'])
def test_change_after_publication_stops_dispatch(tmp_path, monkeypatch, stage):
    from app_core.cloud_policy import CloudPolicyError, SpendingLedger

    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8765)
    provider = {'audio': 'openrouter', 'text': 'openrouter', 'backup': 'groq', 'preflight': 'openrouter'}.get(stage, stage)
    primary = connection(provider, base_url='https://models.example.test/v1' if provider == 'openai_compatible' else '',
                         auth_mode='bearer', secret_ref='primary-ref')
    monkeypatch.setattr('app_core.chatgpt_auth.cached_access_token', lambda _: 'fixture')
    monkeypatch.setattr('app_core.chatgpt_auth.access_token', lambda _: 'fixture')
    speech = connection('groq', connection_id='speech', base_url='', secret_ref='speech-ref')
    backup = connection('openrouter', connection_id='backup', base_url='', secret_ref='backup-ref')
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    monkeypatch.setattr('app_backend.app._saved_connection_api_key', lambda _: 'fixture')
    save_workspace_prefs(config.app_data.reports_dir, {
        'provider': primary.provider_kind, 'active_connection_id': 'primary',
        'connections': serialize_connections([primary, speech, backup]), 'tutor_revision': 2,
    })
    write_settings(config.app_data.root, CloudSettings(
        asr_provider='groq', asr_connection_id='speech', paid_fallback_enabled=True,
        fallback_connection_id='backup', openrouter_modes={'primary': 'paid', 'backup': 'paid'}))
    app = create_app(config)
    client = TestClient(app)
    route = client.get('/v1/runtime/sharing').json()
    assert route['available'] and route['audio']['connection_id'] == 'speech'
    assert route['fallback']['connection_id'] == 'backup'
    body = {**assessment_body(), 'provider': primary.provider_kind, 'sharing_fingerprint': route['fingerprint']}
    with patch.object(app.state.job_manager, 'submit', return_value=AssessmentCreateResponse(
            assessment_id='new', status=JobStatus.QUEUED)) as submit:
        assert client.post('/v1/assessments', json=body).status_code == 400
        submit.assert_not_called()
        assert client.post('/v1/assessments', json={**body, 'cloud_feedback_consent': True}).is_success
    runtime = submit.call_args.kwargs['cloud_runtime']
    runtime.audio_path = tmp_path / 'audio.wav'
    def change():
        assert client.patch('/v1/runtime/preferences', json={'tutor_intent': 'local'}).is_success

    def request(_client, method, url, **kwargs):
        assert method == 'GET'
        if url.endswith('/models'):
            return {'data': [{'id': primary.default_model, 'pricing': {'prompt': '0.000001', 'completion': '0.000001'}}]}
        change()
        return {'data': {'limit': 5, 'limit_remaining': 5}}

    def quota(**kwargs):
        from assessment_runtime.responses_client import ResponsesError
        change()
        raise ResponsesError('quota', status=429)

    if stage not in {'backup', 'preflight'}:
        change()
    monkeypatch.setattr('assessment_runtime.responses_client.complete', quota)
    monkeypatch.setattr('assessment_runtime.llm_client._chat_completion', lambda *_a, **_kw: pytest.fail('unexpected text'))
    monkeypatch.setattr('assessment_runtime.groq_asr.transcribe', lambda *_a, **_kw: pytest.fail('unexpected audio'))
    monkeypatch.setattr('app_core.openrouter_cloud.request_json', request)
    with pytest.raises(CloudPolicyError, match='changed'):
        runtime.handle({'operation': 'asr' if stage == 'audio' else 'completion',
                        'provider': primary.provider_kind, 'model': primary.default_model, 'prompt': 'fixture'})
    assert not SpendingLedger(config.app_data.root).summary()['unresolved_requests']


def test_failed_backup_test_keeps_confirmed_primary_available(tmp_path, monkeypatch):
    from app_backend.jobs import _job_file

    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8765)
    primary = connection('openrouter', base_url='', secret_ref='primary-ref')
    backup = connection('openrouter', connection_id='backup', base_url='', secret_ref='backup-ref')
    monkeypatch.setattr('app_core.runtime_resolver.get_secret', lambda _: 'fixture')
    monkeypatch.setattr('app_backend.app._saved_connection_api_key', lambda _: 'fixture')
    prefs = {'provider': 'openrouter', 'active_connection_id': 'primary'}
    save_workspace_prefs(config.app_data.reports_dir, {**prefs, 'connections': serialize_connections([primary, backup])})
    write_settings(config.app_data.root, CloudSettings(paid_fallback_enabled=True,
        fallback_connection_id='backup', openrouter_modes={'primary': 'paid', 'backup': 'paid'}))
    client = TestClient(create_app(config))
    body = {**assessment_body(), 'provider': 'openrouter', 'cloud_feedback_consent': True}
    config.jobs_dir.mkdir(parents=True, exist_ok=True)
    _job_file(config.jobs_dir, 'prior').write_text(json.dumps({
        'assessment_id': 'prior', 'request': body, 'status': 'failed', 'payload': {'report': {'session_id': 'old'}},
    }))
    with patch.object(client.app.state.job_manager, 'submit', return_value=AssessmentCreateResponse(
            assessment_id='new', status=JobStatus.QUEUED)) as submit:
        original = client.get('/v1/runtime/sharing').json()
        assert client.post('/v1/assessments', json={**body, 'sharing_fingerprint': original['fingerprint']}).is_success
        running = submit.call_args.kwargs['cloud_runtime']
        backup.last_test_status = 'failed'
        save_workspace_prefs(config.app_data.reports_dir, {**prefs, 'tutor_revision': 1,
            'connections': serialize_connections([primary, backup])})
        ready = client.get('/v1/readiness').json()['tutor']
        assert ready['can_request']
        for path in ['/v1/assessments', '/v1/assessments/prior/resume', '/v1/history/old/resume']:
            route = (client.get(path + '-route') if path.endswith('/resume')
                     else client.post('/v1/assessment-route', json=body)).json()
            assert route['available'] and route['tutor'] == ready
            assert route['fallback']['connection_id'] == 'backup'
            assert client.post(path, json={**body, 'sharing_fingerprint': route['fingerprint']}).is_success
        with patch('app_core.openrouter_cloud.complete', return_value={'text': 'ok'}) as complete:
            running.handle({'operation': 'completion', 'provider': 'openrouter', 'model': 'fixture-model', 'prompt': 'test'})
            assert complete.call_args.kwargs['connection'].connection_id == 'primary'


@pytest.mark.parametrize('broker,reason', [
    (False, 'sharing_changed'), (True, 'sharing_changed'), (True, 'review_limit'),
], ids=['direct', 'broker', 'spending-limit'])
@pytest.mark.parametrize('stage', ['first', 'schema', 'compatibility', 'coaching', 'resume'])
def test_worker_refusal_retains_take_and_reuses_transcript(tmp_path, monkeypatch, broker, stage, reason):
    from io import BytesIO
    from multiprocessing import Pipe
    from pathlib import Path
    from app_backend.contracts import AssessmentCreateRequest
    from unittest.mock import Mock
    from urllib.error import HTTPError
    from app_backend.jobs import SHARING_CHANGED, _job_worker, _read_json, _write_json
    from app_core.cloud_policy import CloudPolicyError, SpendingLimitError
    from test_assess_speaking import _sample_tutor

    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / 'cache', port=8765)
    manager = create_app(config).state.job_manager
    upload = manager.register_upload(data=b'fixture', filename='take.wav')
    manager._ctx = Mock()
    transcript = 'I travelled to a new country with my friends and had a wonderful time. ' * 10
    speech = Mock(return_value={'detected_language': 'en', 'language_probability': .99, 'text': transcript.strip(),
        'words': [{'text': word, 't0': i*.6, 't1': i*.6+.5} for i, word in enumerate(transcript.split())]})
    monkeypatch.setattr('app_backend.jobs.validate_audio_duration', lambda *args, **kwargs: 90)
    monkeypatch.setattr('assess_speaking.load_audio_features', lambda *args, **kwargs: {'duration_sec': 90., 'pauses': []})
    monkeypatch.setattr('assess_speaking.transcribe', speech)
    request = AssessmentCreateRequest(**{**assessment_body(), 'audio_id': upload.audio_id,
                                         'provider': 'openrouter', 'cloud_feedback_consent': True})
    allowed = True
    posts = 0

    def verify():
        if not allowed:
            if reason == 'review_limit':
                raise SpendingLimitError('Budget exhausted')
            raise CloudPolicyError(SHARING_CHANGED)
        return 'fixture'

    def post(req, **kwargs):
        nonlocal allowed, posts
        posts += 1
        value = _sample_tutor().to_dict()
        if stage == 'coaching' and posts > 1:
            value = {'summary': 'A connected answer.', 'fixes': [], 'next_step': 'Record a 90 seconds retry with an example.',
                     'feedback_language': 'en', 'practice_language': 'en'}
        if posts == 1 and stage in {'schema', 'compatibility'}:
            allowed = False
            if stage == 'compatibility':
                raise HTTPError(req.full_url, 400, 'response_format', {}, BytesIO(b'response_format unsupported'))
            value = {}
        return BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(value)}}]}).encode())

    monkeypatch.setattr('assessment_runtime.llm_client.open_remote_request', post)

    def run(prior=None):
        # Run the real submitted worker synchronously. Keep the child end of
        # the pipe open here instead of duplicating its handle in a subprocess.
        parent, child = Pipe()
        manager._ctx.Pipe.return_value = (parent, Mock())
        runtime = CloudRuntime(tmp_path, state(connection('openrouter', base_url='')), lambda _: 'fixture', verify_route=verify)
        with child:
            manager._submit(request.model_copy(update={'resume_assessment_id': prior['assessment_id'] if prior else ''}),
                            cloud_runtime=runtime if broker else None, direct_key_reader=None if broker else verify)
            job, worker, source, _ = manager._ctx.Process.call_args.kwargs['args']
            _job_worker(job, worker, source, child)
        return _read_json(Path(job))

    prior = None
    if stage == 'coaching':
        prior = run()
        saved = prior['payload']['report']
        saved['warnings'].append('coaching_unavailable')
        saved.pop('coaching', None)
        _write_json(config.jobs_dir / (prior['assessment_id'] + '.json'), prior)
        with pytest.raises(ValueError, match="older result can't be completed with a paid Tutor"):
            run(prior)
        assert posts == 1
        assert manager._resolve_audio_path(upload.audio_id).read_bytes() == b'fixture'
        return
    allowed = stage in {'schema', 'compatibility'}
    if stage == 'resume':
        prior = run()
        assert prior['status'] == 'failed'
    refused = run(prior)
    if stage in {'schema', 'compatibility'}:
        assert refused['status'] == 'completed', refused.get('error')
        warning = 'paid_tutor_invalid_answer' if stage == 'schema' else 'paid_tutor_format_unsupported'
        assert warning in refused['payload']['report']['warnings']
        assert refused['payload']['transcript_full'] == transcript.strip()
    else:
        assert refused['status'] == 'failed' and refused['error']['code'] == reason, refused.get('error')
    assert posts == int(stage in {'schema', 'compatibility', 'coaching'})
    assert manager._resolve_audio_path(upload.audio_id).read_bytes() == b'fixture'
    allowed = True
    resumed = run(refused)
    assert resumed['stage_cache_dir'] == refused['stage_cache_dir']
    assert resumed['status'] == 'completed', resumed.get('error')
    assert resumed['payload']['transcript_full'] == transcript.strip() and speech.call_count == 1
    assert resumed['payload']['report']['coaching' if stage == 'coaching' else 'tutor']
