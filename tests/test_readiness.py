"""Acceptance coverage for the learner readiness contract; probes never use the network."""
import json
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
import socket

import pytest


@pytest.fixture(autouse=True)
def enable_development_local_tutor(monkeypatch):
    monkeypatch.setenv("VOSTAVO_DEV_LOCAL_TUTOR", "1")


from fastapi.testclient import TestClient

from app_backend.app import create_app
from app_backend.config import build_backend_runtime_config
from app_backend.contracts import JobStatus, WhisperModelDownloadState
from app_core.cloud_policy import CloudSettings, write_settings
from app_core.runtime_connections import serialize_connections
from app_core.state import ProviderConnection
from assessment_runtime.theme_library import save_workspace_prefs


@pytest.fixture
def readiness_env(tmp_path, monkeypatch):
    # Bootstrap mutates environment variables: keep each scenario isolated.
    monkeypatch.setattr("os.environ", dict())
    monkeypatch.setenv("VOSTAVO_DEV_LOCAL_TUTOR", "1")
    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path / "cache", port=8765)
    secrets = {"ai-secret": "private-ai-key", "asr-secret": "private-asr-key"}
    monkeypatch.setattr("app_core.runtime_resolver.get_secret", lambda ref: secrets.get(ref, ""))
    monkeypatch.setattr("app_core.runtime_resolver.SessionSecretStore", lambda: Mock(get_secret=Mock(return_value="")))
    monkeypatch.setattr("app_core.services.secret_store_status", lambda **kwargs: Mock(persistent=True))
    health = Mock(return_value={"endpoint": "http://private-ai-key@localhost:11434/api/tags", "payload": {"models": [{"name": "tutor-model"}]}})
    monkeypatch.setattr("app_core.diagnostics.llm_health_check", health)
    cached = Mock(return_value={"cached": True, "cached_path": "/private/cache"})
    monkeypatch.setattr("app_core.diagnostics.describe_model_availability", cached)
    monkeypatch.setattr("app_core.diagnostics._media_available", lambda: True)
    # Fail loudly if an implementation adds a network call outside the diagnostic probe.
    def reject_network(*args, **kwargs):
        pytest.fail("No network in readiness tests")

    monkeypatch.setattr("urllib.request.urlopen", reject_network)
    monkeypatch.setattr("assessment_runtime.llm_client.open_remote_request", reject_network)
    # TestClient uses its own in-process transport, so native HTTP is safe to block.
    monkeypatch.setattr("httpx.HTTPTransport.handle_request", reject_network)
    with TestClient(create_app(config)) as client:
        yield config, client, secrets, health, cached


def save_selection(config, *, provider="ollama", model="tutor-model", asr="local", asr_connection="speech", metadata=None,
                   openrouter_mode="paid", test_status="", secondary_status=""):
    connections = [ProviderConnection(
        connection_id="tutor", provider_kind=provider, default_model=model,
        base_url="http://localhost:11434/v1" if provider in {"ollama", "lmstudio"} else "https://example.test/v1",
        is_default=True, is_local=provider in {"ollama", "lmstudio"}, secret_ref="ai-secret",
        provider_metadata=metadata or {}, last_test_status=test_status, last_tested_at="2026-12-25" if test_status else "",
    )] if provider else []
    connections.append(ProviderConnection(
        connection_id="speech", provider_kind="groq", default_model="unused-chat-model", secret_ref="asr-secret",
        last_test_status=secondary_status,
    ))
    if not provider:
        connections = []
    save_workspace_prefs(config.app_data.reports_dir, {
        "connections": serialize_connections(connections), "active_connection_id": "tutor",
        "whisper_model": "medium", "setup_complete": True,
    })
    write_settings(config.app_data.root, CloudSettings(
        asr_provider=asr, asr_connection_id=asr_connection if asr == "groq" else "",
        asr_model="whisper-large-v3-turbo",
        openrouter_modes={"tutor": openrouter_mode} if provider == "openrouter" and openrouter_mode else {},
    ))


def test_release_saved_local_connection_uses_practice_only(readiness_env, monkeypatch):
    config, client, _, health, _ = readiness_env
    save_selection(config, provider="ollama")
    monkeypatch.delenv("VOSTAVO_DEV_LOCAL_TUTOR")
    response = client.get("/v1/readiness")
    assert response.status_code == 200
    tutor = next(check for check in response.json()["checks"] if check["key"] == "ai_tutor")
    assert tutor == {"key": "ai_tutor", "state": "needs_setup", "blocking": False,
                     "reason": "practice_only", "detail_args": {"provider": "chatgpt_handoff"}}
    assert response.json()["tutor"]["reason"] == "route_disabled"
    assert response.json()["tutor"]["action"] == "keep_practising"
    assert health.call_count == 0
    assert client.get("/v1/runtime/sharing").json()["available"] is False


def test_release_custom_loopback_connection_uses_practice_only(readiness_env, monkeypatch):
    config, client, _, health, _ = readiness_env
    custom = ProviderConnection(connection_id="tutor", provider_kind="openai_compatible",
        default_model="local-model", base_url="http://[::1]:8000/v1", is_local=True,
        secret_ref="ai-secret", provider_metadata={"deployment": "custom"})
    save_workspace_prefs(config.app_data.reports_dir, {
        "connections": serialize_connections([custom]), "active_connection_id": "tutor",
        "whisper_model": "medium", "setup_complete": True,
    })
    monkeypatch.delenv("VOSTAVO_DEV_LOCAL_TUTOR")
    response = client.get("/v1/readiness")
    assert response.status_code == 200
    tutor = next(check for check in response.json()["checks"] if check["key"] == "ai_tutor")
    assert tutor["state"] == "needs_setup" and tutor["blocking"] is False
    assert client.get("/v1/runtime/sharing").json()["available"] is False
    health.assert_not_called()


def pending_free_tutor_model(monkeypatch, tmp_path):
    model = 'meta/muse-ember-1.1:free'
    path = tmp_path / 'pending_free_tutor_models.json'
    path.write_text(json.dumps({'default': model, 'allowed': [model], 'gate_passed': []}))
    monkeypatch.setattr('app_core.openrouter_cloud.FREE_TUTOR_MODELS_PATH', path)
    return model


@pytest.mark.parametrize("scenario,overrides", [
    ("everything_available", {}),
    ("ollama_stopped", {"ai_tutor": ("unavailable", "local_service_not_running")}),
    ("lmstudio_stopped", {"ai_tutor": ("unavailable", "local_service_not_running")}),
    ("ollama_timeout", {"ai_tutor": ("unavailable", "local_service_timeout")}),
    ("lmstudio_http", {"ai_tutor": ("unavailable", "local_service_http_error")}),
    ("ollama_unexpected", {"ai_tutor": ("unavailable", "local_service_unexpected_answer")}),
    ("local_model_missing", {"ai_tutor": ("needs_setup", "model_not_selected")}),
    ("lmstudio_available", {}),
    ("not_configured", {"ai_tutor": ("needs_setup", "not_configured")}),
    ("cloud_key_missing", {"ai_tutor": ("needs_setup", "credential_missing")}),
    ("cloud_available", {}),
    ("cloud_model_missing", {"ai_tutor": ("needs_setup", "not_configured")}),
    ("decoder_missing", {"media_decoder": ("unavailable", "media_decoder_missing")}),
    ("storage_unwritable", {"storage": ("unavailable", "storage_not_writable")}),
    ("saved_whisper_not_cached", {"speech_recognition": ("needs_setup", "model_not_cached")}),
    ("groq_available", {}),
    ("groq_key_missing", {"speech_recognition": ("needs_setup", "credential_missing")}),
    ("groq_connection_missing", {"speech_recognition": ("needs_setup", "not_configured")}),
    ("groq_wrong_provider", {"speech_recognition": ("needs_setup", "not_configured")}),
    ("multiple_failures", {
        "ai_tutor": ("unavailable", "local_service_not_running"),
        "speech_recognition": ("needs_setup", "model_not_cached"),
        "media_decoder": ("unavailable", "media_decoder_missing"),
        "storage": ("unavailable", "storage_not_writable"),
    }),
])
def test_readiness_acceptance(readiness_env, monkeypatch, scenario, overrides):
    config, client, secrets, health, cached = readiness_env
    provider = "openrouter" if scenario.startswith("cloud_") else "ollama"
    if scenario.startswith("lmstudio_"):
        provider = "lmstudio"
    if scenario == "not_configured":
        provider = ""
    asr = "groq" if scenario.startswith("groq_") else "local"
    asr_connection = {"groq_connection_missing": "removed", "groq_wrong_provider": "tutor"}.get(scenario, "speech")
    save_selection(config, provider=provider, model="" if scenario in {"cloud_model_missing", "local_model_missing"} else "tutor-model",
                   asr=asr, asr_connection=asr_connection)
    if scenario in {"ollama_stopped", "multiple_failures"}:
        health.side_effect = ConnectionRefusedError("private-ai-key: connection refused")
    if scenario == "lmstudio_stopped":
        health.side_effect = URLError(socket.gaierror("private-ai-key: name lookup failed"))
    if scenario == "ollama_timeout":
        health.side_effect = TimeoutError("private-ai-key: connection timed out")
    if scenario == "lmstudio_http":
        health.side_effect = HTTPError("http://private-ai-key@localhost:1234/v1/models", 404, "private-ai-key", {}, None)
    if scenario == "ollama_unexpected":
        health.side_effect = ValueError("private-ai-key: invalid response")
    if scenario == "cloud_key_missing":
        secrets.pop("ai-secret")
    if scenario == "groq_key_missing":
        secrets.pop("asr-secret")
    if scenario in {"decoder_missing", "multiple_failures"}:
        monkeypatch.setattr("app_core.diagnostics._media_available", lambda: False)
    if scenario in {"storage_unwritable", "multiple_failures"}:
        monkeypatch.setattr("app_core.diagnostics.tempfile.NamedTemporaryFile", Mock(side_effect=PermissionError("private-storage-detail")))
    if scenario == "saved_whisper_not_cached" or scenario.startswith("groq_") or scenario == "multiple_failures":
        cached.return_value = {"cached": False}

    # Query/draft values must never override the saved model or provider.
    response = client.get("/v1/readiness?whisper_model=tiny&asr_provider=local")
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"checks", "ready", "tutor", "tutor_intent"}
    assert payload["tutor_intent"] == "unset"
    assert payload["tutor"]["can_request"] is ("ai_tutor" not in overrides)
    assert payload["tutor"]["can_request"] == (payload["tutor"]["reason"] == "ready")
    assert [check["key"] for check in payload["checks"]] == ["ai_tutor", "speech_recognition", "media_decoder", "storage"]
    for check in payload["checks"]:
        assert (check["state"], check["reason"]) == overrides.get(check["key"], ("available", "available"))
        assert check["blocking"] is True
        assert set(check) == {"key", "state", "blocking", "reason", "detail_args"}
    assert payload["ready"] is (not overrides)
    assert payload["ready"] == all(check["state"] == "available" for check in payload["checks"] if check["blocking"])
    speech = payload["checks"][1]
    if asr == "local":
        cached.assert_called_once_with("large-v3-turbo")
        assert speech["detail_args"] == {"provider": "local", "model": "large-v3-turbo"}
    else:
        cached.assert_not_called()
        assert speech["detail_args"] == {"provider": "groq", "model": "whisper-large-v3-turbo"}
    if provider in {"ollama", "lmstudio"} and scenario != "local_model_missing":
        health.assert_called_once()
        assert health.call_args.kwargs["timeout_sec"] == 4.0
    else:
        health.assert_not_called()
    for private in ("private-ai-key", "private-asr-key", "private-storage-detail", "ai-secret", "asr-secret", "http://", "/private/cache"):
        assert private not in response.text


def test_readiness_is_typed_and_advertised(readiness_env):
    _, client, _, _, _ = readiness_env
    schema = client.get("/openapi.json").json()
    route = schema["paths"].get("/v1/readiness")
    assert route is not None
    assert route["get"]["responses"]["200"]["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/ReadinessResponse"}
    check = schema["components"]["schemas"]["ReadinessCheck"]["properties"]
    assert set(check["state"]["enum"]) == {"available", "needs_setup", "unavailable"}
    assert set(check["key"]["enum"]) == {"ai_tutor", "speech_recognition", "media_decoder", "storage"}
    assert set(check["reason"]["enum"]) == {"available", "spending_limit", "practice_only", "test_failed", "not_configured", "credential_missing", "local_service_unreachable", "local_service_not_running", "local_service_timeout", "local_service_http_error", "local_service_unexpected_answer", "model_not_selected", "model_not_cached", "model_unavailable", "media_decoder_missing", "storage_not_writable"}
    assert "/v1/readiness" in client.get("/v1/contract").json()["product_routes"]


def test_handoff_readiness_allows_practice_without_claiming_a_tutor(readiness_env):
    _, client, _, _, _ = readiness_env
    response = client.get('/v1/readiness?feedback_mode=chatgpt_handoff').json()
    tutor = next(check for check in response['checks'] if check['key'] == 'ai_tutor')
    assert tutor == {'key': 'ai_tutor', 'state': 'needs_setup', 'blocking': False,
                     'reason': 'practice_only', 'detail_args': {'provider': 'chatgpt_handoff'}}
    assert response['tutor']['reason'] == 'practice_only'
    assert response['tutor']['action'] == 'use_tutor'
    assert response['ready'] is True


@pytest.mark.parametrize("signed,key,mode,failed,reason,action", [
    (True, False, "", True, "credential_missing", "sign_in"),
    (False, False, "", True, "credential_missing", "edit_connection"),
    (True, True, "", True, "access_missing", "choose_access"),
    (True, True, "free", True, "model_unavailable", "choose_access"),
    (False, True, "free", True, "model_unavailable", "edit_connection"),
    (True, True, "paid", True, "test_failed", "test_connection"),
    (False, True, "", True, "test_failed", "test_connection"),
    (False, True, "", False, "ready", "review_send"),
    (True, True, "paid", False, "ready", "review_send"),
])
def test_tutor_access_priority(readiness_env, signed, key, mode, failed, reason, action):
    config, client, secrets, health, _ = readiness_env
    save_selection(config, provider="openrouter", openrouter_mode=mode,
                   metadata={"auth": "openrouter-pkce"} if signed else {},
                   test_status="failed" if failed else "", secondary_status="failed")
    if not key:
        secrets.pop("ai-secret")
    result = client.get("/v1/readiness").json()
    assert result["tutor"] == {"can_request": reason == "ready", "reason": reason,
                               "action": action, "revision": 0}
    assert (result["checks"][0]["state"] == "available") is result["tutor"]["can_request"]
    assert result["ready"] is result["tutor"]["can_request"]
    health.assert_not_called()


def test_unsupported_saved_provider_offers_edit_without_requesting_a_key(readiness_env):
    config, client, _, health, _ = readiness_env
    save_selection(config, provider="unsupported-provider")
    result = client.get("/v1/readiness").json()
    assert result["tutor"] == {"can_request": False, "reason": "connection_missing",
                               "action": "edit_connection", "revision": 0}
    check = next(item for item in result["checks"] if item["key"] == "ai_tutor")
    assert (check["state"], check["reason"]) == ("needs_setup", "not_configured")
    health.assert_not_called()


def test_ungated_saved_primary_free_model_is_not_ready(readiness_env, monkeypatch, tmp_path):
    config, client, _, _, _ = readiness_env
    model = pending_free_tutor_model(monkeypatch, tmp_path)
    save_selection(config, provider='openrouter', model=model,
                   metadata={'auth': 'openrouter-pkce'})
    write_settings(config.app_data.root, CloudSettings(openrouter_modes={'tutor': 'free'}))
    response = client.get('/v1/readiness').json()
    tutor = next(check for check in response['checks'] if check['key'] == 'ai_tutor')
    assert (tutor['state'], tutor['reason']) == ('needs_setup', 'model_unavailable')
    assert response['ready'] is False
    route = client.post('/v1/assessment-route', json={
        'provider': 'openrouter', 'llm_model': model,
    }).json()
    assert route['available'] is False


def test_ungated_candidate_with_paid_access_mode_is_ready(readiness_env, monkeypatch, tmp_path):
    config, client, _, _, _ = readiness_env
    model = pending_free_tutor_model(monkeypatch, tmp_path)
    save_selection(config, provider='openrouter', model=model,
                   metadata={'auth': 'openrouter-pkce'})
    write_settings(config.app_data.root, CloudSettings(openrouter_modes={'tutor': 'paid'}))
    response = client.get('/v1/readiness').json()
    tutor = next(check for check in response['checks'] if check['key'] == 'ai_tutor')
    assert (tutor['state'], tutor['reason']) == ('available', 'available')
    assert response['ready'] is True
    route = client.post('/v1/assessment-route', json={
        'provider': 'openrouter', 'llm_model': model,
    }).json()
    assert route['available'] is True


def test_pkce_connection_without_saved_access_mode_is_not_ready(readiness_env):
    config, client, _, _, _ = readiness_env
    save_selection(config, provider='openrouter', model='google/gemini-3.8-flash',
                   metadata={'auth': 'openrouter-pkce'}, openrouter_mode=None)
    response = client.get('/v1/readiness').json()
    tutor = next(check for check in response['checks'] if check['key'] == 'ai_tutor')
    assert (tutor['state'], tutor['reason']) == ('needs_setup', 'not_configured')
    assert response['ready'] is False

    write_settings(config.app_data.root, CloudSettings(openrouter_modes={'tutor': 'paid'}))
    response = client.get('/v1/readiness').json()
    tutor = next(check for check in response['checks'] if check['key'] == 'ai_tutor')
    assert (tutor['state'], tutor['reason']) == ('available', 'available')


def test_manual_openrouter_connection_keeps_readiness_without_a_managed_access_mode(readiness_env):
    config, client, _, _, _ = readiness_env
    save_selection(config, provider='openrouter', model='google/gemini-3.8-flash', openrouter_mode=None)
    response = client.get('/v1/readiness').json()
    tutor = next(check for check in response['checks'] if check['key'] == 'ai_tutor')
    assert (tutor['state'], tutor['reason']) == ('available', 'available')


def test_diagnostics_contract_is_unchanged(readiness_env):
    config, client, _, health, _ = readiness_env
    save_selection(config)
    response = client.get("/v1/diagnostics")
    assert response.status_code == 200
    assert set(response.json()) == {"items"}
    by_key = {item["key"]: item for item in response.json()["items"]}
    assert {"app_data", "media_decoder", "whisper", "runtime", "microphone"} <= by_key.keys()
    assert "runtime_local_health" not in by_key
    assert by_key["microphone"]["status"] == "info"
    for item in by_key.values():
        assert set(item) == {"key", "status", "title_key", "detail_key", "detail_args"}
    health.assert_not_called()


def test_complete_snapshot_is_ready_even_if_download_worker_is_active(readiness_env, monkeypatch):
    config, client, _, _, _ = readiness_env
    save_selection(config)
    job = WhisperModelDownloadState(status=JobStatus.RUNNING, stage="downloading", progress=0)
    monkeypatch.setattr(client.app.state.whisper_downloads, "status", lambda _model: job)
    monkeypatch.setattr("app_backend.app.whisper_model_status", lambda _model: {
        "model": "large-v3-turbo", "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "cached": True, "cached_path": "/private/cache/complete",
    })

    status = client.get("/v1/runtime/whisper-models/large-v3-turbo").json()
    assert (status["cached"], status["cached_path"]) == (True, "/private/cache/complete")
    speech = next(check for check in client.get("/v1/readiness").json()["checks"] if check["key"] == "speech_recognition")
    assert speech["state"] == "available"
    assert client.get("/v1/readiness").json()["ready"] is True
    diagnostic = next(item for item in client.get("/v1/diagnostics").json()["items"] if item["key"] == "whisper")
    assert diagnostic["status"] == "ok"

    job.status = JobStatus.COMPLETED
    assert client.get("/v1/runtime/whisper-models/large-v3-turbo").json()["cached"] is True
    assert client.get("/v1/readiness").json()["checks"][1]["state"] == "available"


def test_active_local_download_does_not_block_cloud_asr(readiness_env, monkeypatch):
    config, client, _, _, _ = readiness_env
    save_selection(config, asr="groq")
    job = WhisperModelDownloadState(status=JobStatus.RUNNING, stage="downloading", progress=0)
    monkeypatch.setattr(client.app.state.whisper_downloads, "status", lambda _model: job)
    speech = next(check for check in client.get("/v1/readiness").json()["checks"] if check["key"] == "speech_recognition")
    assert (speech["state"], speech["detail_args"]["provider"]) == ("available", "groq")


@pytest.mark.parametrize("model", ["google/gemini-3.8-flash", "anthropic/claude-sonnet-5.5", "meta/muse-ember-1.1:free"])
def test_cloud_tutor_readiness_requires_local_asr_even_with_saved_groq(readiness_env, model):
    config, client, secrets, _, cached = readiness_env
    save_selection(config, provider="openrouter", model=model, asr="groq")
    secrets.pop("asr-secret")
    cached.return_value = {"cached": False}

    response = client.get("/v1/readiness").json()
    speech = next(check for check in response["checks"] if check["key"] == "speech_recognition")
    assert (speech["state"], speech["reason"]) == ("needs_setup", "model_not_cached")
    assert speech["detail_args"] == {"provider": "local", "model": "large-v3-turbo"}
    cached.assert_called_once_with("large-v3-turbo")


@pytest.mark.parametrize("provider,models", [
    ("ollama", {"models": [{"name": "other-model"}]}),
    ("lmstudio", {"data": [{"id": "other-model"}]}),
    ("ollama", {"models": []}),
])
def test_reachable_local_service_requires_saved_model(readiness_env, provider, models):
    config, client, _, health, _ = readiness_env
    save_selection(config, provider=provider)
    health.return_value["payload"] = models
    response = client.get("/v1/readiness")
    assert response.status_code == 200
    check = response.json()["checks"][0]
    assert (check["state"], check["reason"], check["blocking"]) == ("needs_setup", "model_unavailable", True)
    assert check["detail_args"]["connection_scope"] == "local"
    assert response.json()["ready"] is False
    health.assert_called_once()


@pytest.mark.parametrize("has_key", [True, False])
@pytest.mark.parametrize("release", [False, True])
def test_ollama_cloud_checks_credential_without_network(readiness_env, monkeypatch, has_key, release):
    config, client, secrets, health, _ = readiness_env
    if release:
        monkeypatch.delenv("VOSTAVO_DEV_LOCAL_TUTOR")
    connection = ProviderConnection(
        connection_id="tutor", provider_kind="ollama", default_model="cloud-model",
        base_url="https://ollama.com/v1", is_local=False, secret_ref="ai-secret",
        provider_metadata={"deployment": "cloud"},
    )
    save_workspace_prefs(config.app_data.reports_dir, {
        "connections": serialize_connections([connection]), "active_connection_id": "tutor", "whisper_model": "medium",
    })
    if not has_key:
        secrets.pop("ai-secret")
    health.side_effect = AssertionError("Cloud services must not be probed")
    response = client.get("/v1/readiness")
    assert response.status_code == 200
    check = response.json()["checks"][0]
    expected = ("available", "available") if has_key else ("needs_setup", "credential_missing")
    assert (check["state"], check["reason"]) == expected
    assert check["blocking"] is True
    assert check["detail_args"]["connection_scope"] == "cloud"
    assert response.json()["ready"] is has_key
    health.assert_not_called()


@pytest.mark.parametrize("provider,saved_model,catalog_model,available", [
    ("ollama", "tutor-model", "tutor-model:latest", True),
    ("ollama", "tutor-model", "tutor-model:7b", False),
    ("ollama", "registry.local:5000/team/tutor-model", "registry.local:5000/team/tutor-model:latest", True),
    ("ollama", "tutor-model:7b", "tutor-model:latest", False),
    ("lmstudio", "tutor-model", "tutor-model:latest", False),
])
def test_local_model_aliases(readiness_env, provider, saved_model, catalog_model, available):
    config, client, _, health, _ = readiness_env
    save_selection(config, provider=provider, model=saved_model)
    health.return_value["payload"] = {"models": [{"name": catalog_model}]}
    response = client.get("/v1/readiness")
    assert response.status_code == 200
    check = response.json()["checks"][0]
    expected = ("available", "available") if available else ("needs_setup", "model_unavailable")
    assert (check["state"], check["reason"]) == expected
    assert check["blocking"] is True
    assert check["detail_args"]["model"] == saved_model
    assert response.json()["ready"] is available
    health.assert_called_once()


@pytest.mark.parametrize("transport", ["urllib", "httpx"])
def test_readiness_network_guard_covers_product_transports(readiness_env, transport):
    # Neither URI can reach a socket, even when the guard is absent during the red run.
    # Exercise the product's actual urllib helper, and httpx's native HTTP transport.
    with pytest.raises(pytest.fail.Exception, match="No network in readiness tests"):
        if transport == "urllib":
            from assessment_runtime.llm_client import _get_json
            _get_json("data:application/json,%7B%7D", {}, 0.1)
        else:
            import httpx
            with httpx.Client() as client:
                client.get("offline://readiness-test", timeout=0.1)


@pytest.mark.parametrize("old", ["passed", "failed"])
@pytest.mark.parametrize("change", ["model", "endpoint", "provider", "key", "label", "fresh", "secondary"])
def test_connection_test_scope(readiness_env, monkeypatch, old, change):
    from scripts.journey_keyring import MemoryKeyring
    monkeypatch.setattr(MemoryKeyring, "_secrets", {})
    monkeypatch.setattr("keyring.core._keyring_backend", MemoryKeyring())
    monkeypatch.setattr("app_core.secret_store._SESSION_SECRETS", {})
    config, client, _, health, _ = readiness_env
    save_selection(config, test_status=old, secondary_status="passed")
    headers = {"X-Vostavo-Client": "desktop"}
    restore = "/v1/runtime/settings/connections/speech/default"
    if change == "secondary":
        assert client.post(restore, headers=headers).status_code == 200
    draft = {"connection_id": "tutor", "provider_choice": "ollama_local",
             "label": "Renamed", "model": "tutor-model", "base_url": "http://localhost:11434/v1"}
    updates = {
        "model": {"model": "another-model"}, "endpoint": {"base_url": "http://localhost:1234/v1"},
        "provider": {"provider_choice": "lmstudio_local"}, "key": {"api_key": "fixture-only"},
        "label": {}, "fresh": {"model": "another-model"}, "secondary": {"model": "another-model"},
    }
    draft.update(updates[change])
    request = {"connection": draft, "ui_locale": "it"}
    if change == "fresh":
        request.update(last_test_status="passed", last_tested_at="2026-12-27T09:00:00Z")
    response = client.put("/v1/runtime/settings", headers=headers, json=request)
    assert response.status_code == 200
    if change == "secondary":
        # Settings restores the previously active account after a secondary save.
        assert client.post(restore, headers=headers).status_code == 200
    saved = client.get("/v1/runtime/settings").json()
    assert saved["active_connection_id"] == ("speech" if change == "secondary" else "tutor")
    accounts = {c["connection_id"]: c for c in saved["connections"]}
    expected = old if change == "label" else "passed" if change == "fresh" else ""
    assert accounts["tutor"]["last_test_status"] == expected
    assert accounts["tutor"]["last_tested_at"] == {"label": "2026-12-25", "fresh": "2026-12-27T09:00:00Z"}.get(change, "")
    assert accounts["speech"]["last_test_status"] == "passed"
    if change == "model":
        health.return_value = {"payload": {"models": [{"name": "another-model"}]}}
        assert client.get("/v1/readiness").json()["tutor"]["can_request"] is True


def test_replacing_credentials_even_with_same_reference_discards_test():
    from dataclasses import replace
    from app_core.runtime_connections import apply_connection_test
    previous = ProviderConnection(connection_id="same", auth_mode="bearer", secret_ref="same-ref",
                                  last_test_status="failed", last_tested_at="2026-12-25")
    updated = replace(previous)
    apply_connection_test(previous, updated, credential_changed=True)
    assert (updated.last_test_status, updated.last_tested_at) == ("", "")
    assert previous.last_test_status == "failed"


def test_saved_practice_intent_and_tutor_preview_are_independent(readiness_env):
    config, client, _, health, _ = readiness_env
    save_selection(config, provider="openrouter")
    assert client.patch("/v1/runtime/preferences", json={"tutor_intent": "local"}).status_code == 200
    local = client.get("/v1/readiness").json()
    assert local["checks"][0]["blocking"] is False
    assert local["tutor"]["revision"] == 1
    assert local["tutor"]["reason"] == "practice_only"
    preview = client.get("/v1/readiness?feedback_mode=openrouter").json()
    assert preview["checks"][0]["state"] == "available"
    assert (preview["tutor_intent"], preview["tutor"]["revision"]) == ("local", 1)
    assert client.get("/v1/readiness").json() == local
    assert client.patch("/v1/runtime/preferences", json={"tutor_intent": "tutor"}).status_code == 200
    current = client.get("/v1/readiness").json()
    assert current["checks"][0]["state"] == "available"
    assert (current["tutor_intent"], current["tutor"]["revision"]) == ("tutor", 2)
    assert client.get("/v1/readiness?feedback_mode=chatgpt_handoff").json()["checks"][0]["blocking"] is False
    health.assert_not_called()
