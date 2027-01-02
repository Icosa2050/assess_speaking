"""Offline account changes, using only a process-local keyring."""
import secrets
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app_backend.app import create_app, _load_persisted_state
from app_backend.config import build_backend_runtime_config
from app_core.runtime_resolver import resolve_connection_runtime
from app_core.secret_store import SERVICE_NAME, SecretStoreStatus, SessionSecretStore
from scripts.journey_keyring import MemoryKeyring

PATH = "/v1/runtime/settings"


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    ring = MemoryKeyring()
    monkeypatch.setattr(MemoryKeyring, "_secrets", {})
    monkeypatch.setattr("keyring.core._keyring_backend", ring)
    monkeypatch.setattr("app_core.secret_store._SESSION_SECRETS", {})
    config = build_backend_runtime_config(app_data_dir=tmp_path, port=8765)
    with TestClient(create_app(config), raise_server_exceptions=False) as api:
        yield config, api, ring


def save(api, key, identity="", provider="openrouter"):
    draft = {"provider_choice": provider, "model": "vendor/one", "connection_id": identity, "api_key": key}
    return api.put(PATH, json={"connection": draft, "clear_saved_secret": not key})


def selected(config):
    return _load_persisted_state(config).prefs.connections[0]


def uses(config, key):
    return resolve_connection_runtime(selected(config)).api_key == key


@pytest.mark.parametrize("change", ["replace", "clear", "delete"])
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("provider", ["openrouter", "groq", "xai"])
def test_unavailable_keyring_protects_persistent_keys_only(accounts, monkeypatch, change, persistent, provider):
    config, api, ring = accounts
    old, new = secrets.token_hex(), secrets.token_hex() if change == "replace" else ""
    unavailable = (None, SecretStoreStatus(False, "unavailable"))
    if not persistent:
        monkeypatch.setattr("app_core.secret_store._load_keyring_module", lambda: unavailable)
    saved = save(api, old, provider=provider).json()
    identity = saved["active_connection_id"]
    reference = selected(config).secret_ref
    with monkeypatch.context() as patch:
        patch.setattr("app_core.secret_store._load_keyring_module", lambda: unavailable)
        response = api.delete(f"{PATH}/connections/{identity}") if change == "delete" else save(api, new, identity, provider)
        if persistent and change != "delete":
            assert response.status_code == 400 and response.json()["detail"]["code"] == "storage_error"
            assert api.get(PATH).json()["tutor_revision"] == saved["tutor_revision"]
        else:
            assert response.status_code == 200
            assert response.json()["key_cleanup_pending"] is persistent
            if change != "delete":
                assert response.json()["connections"][0]["provider_metadata"]["persistent"] is False
                assert response.json()["connections"][0]["has_api_key"] is bool(new)
    if change == "delete":
        assert not api.get(PATH).json()["connections"]
        assert not SessionSecretStore().get_secret(SERVICE_NAME, reference)
        assert not api.post(f"{PATH}/retry-key-cleanup").json()["key_cleanup_pending"]
        assert not ring._secrets
    else:
        assert uses(config, old if persistent else new)
        assert not api.get(PATH).json()["key_cleanup_pending"]


@pytest.mark.parametrize("session_only", [False, True])
@pytest.mark.parametrize("change", ["replace", "clear", "delete"])
def test_failed_account_write_preserves_key(accounts, monkeypatch, change, session_only):
    config, api, ring = accounts
    if session_only:
        monkeypatch.setattr("app_core.secret_store._load_keyring_module", lambda: (None, SecretStoreStatus(False, "unavailable")))
    old = secrets.token_hex()
    saved = save(api, old).json()
    identity = saved["active_connection_id"]
    before = dict(ring._secrets)
    monkeypatch.setattr("assessment_runtime.theme_library.save_workspace_prefs", Mock(side_effect=OSError("fixture")))
    response = api.delete(f"{PATH}/connections/{identity}") if change == "delete" else save(
        api, secrets.token_hex() if change == "replace" else "", identity)
    assert response.status_code == 500
    assert uses(config, old)
    assert bool(ring._secrets == before)
    assert api.get(PATH).json()["tutor_revision"] == saved["tutor_revision"]


@pytest.mark.parametrize("after_commit", [False, True])
@pytest.mark.parametrize("delete_now", [False, True])
def test_interrupted_replacement_uses_committed_slot(accounts, monkeypatch, after_commit, delete_now):
    from app_backend.app import _save_runtime_settings
    from app_backend.contracts import RuntimeSettingsSaveRequest
    from assessment_runtime import theme_library

    class Interrupted(BaseException):
        pass

    config, api, ring = accounts
    old, new = secrets.token_hex(), secrets.token_hex()
    identity = save(api, old).json()["active_connection_id"]
    original = selected(config).secret_ref
    write = theme_library.save_workspace_prefs

    def interrupt(*args):
        if after_commit:
            write(*args)
        raise Interrupted()

    with monkeypatch.context() as patch:
        patch.setattr(theme_library, "save_workspace_prefs", interrupt)
        request = RuntimeSettingsSaveRequest(connection={"provider_choice": "openrouter", "model": "vendor/one",
                                                         "connection_id": identity, "api_key": new})
        with pytest.raises(Interrupted):
            _save_runtime_settings(_load_persisted_state(config), request)
    assert uses(config, new if after_commit else old)
    slots = set(ring._secrets)
    assert len(slots) == 2 and (SERVICE_NAME, original) in slots
    if not delete_now:
        assert save(api, secrets.token_hex(), identity).status_code == 200
        assert set(ring._secrets) < slots
    assert api.delete(f"{PATH}/connections/{identity}").status_code == 200
    assert not ring._secrets


@pytest.mark.parametrize("change", ["replace", "clear", "delete"])
def test_cleanup_retry_is_private_and_account_scoped(accounts, monkeypatch, caplog, change):
    config, api, ring = accounts
    first, second, replacement = (secrets.token_hex() for _ in range(3))
    identity = save(api, first).json()["active_connection_id"]
    old_ref = selected(config).secret_ref
    save(api, second)
    with monkeypatch.context() as patch:
        delete = ring.delete_password

        def fail(service, account):
            if account == old_ref:
                raise RuntimeError(first)
            return delete(service, account)

        patch.setattr(ring, "delete_password", fail)
        response = api.delete(f"{PATH}/connections/{identity}") if change == "delete" else save(
            api, replacement if change == "replace" else "", identity)
        assert response.status_code == 200 and response.json()["key_cleanup_pending"]
        assert api.get(PATH).json()["key_cleanup_pending"]
        assert uses(config, {"replace": replacement, "clear": "", "delete": second}[change])
    result = api.post(f"{PATH}/retry-key-cleanup")
    assert result.status_code == 200 and not result.json()["key_cleanup_pending"]
    assert (SERVICE_NAME, old_ref) not in ring._secrets
    assert bool(second in ring._secrets.values())
    output = caplog.text + response.text + result.text + (config.app_data.reports_dir / "workspace_prefs.json").read_text()
    assert all(key[:10] not in output and key[-10:] not in output for key in (first, second, replacement))


@pytest.mark.parametrize("failure", ["denied", "dropped"])
def test_failed_slot_write_does_not_replace_old_key(accounts, monkeypatch, caplog, failure):
    config, api, ring = accounts
    old, new = secrets.token_hex(), secrets.token_hex()
    saved = save(api, old).json()
    before = dict(ring._secrets)
    setter = Mock(side_effect=RuntimeError(new)) if failure == "denied" else Mock(return_value=None)
    monkeypatch.setattr(ring, "set_password", setter)
    result = save(api, new, saved["active_connection_id"])
    assert result.status_code == 400
    assert uses(config, old)
    assert bool(ring._secrets == before)
    assert api.get(PATH).json()["tutor_revision"] == saved["tutor_revision"]
    assert bool(new[:10] not in result.text + caplog.text)


def test_legacy_reference_remains_in_place_and_environment_fallback_stays_scoped(accounts, monkeypatch):
    from app_core.state import ProviderConnection
    from assessment_runtime.theme_library import save_workspace_prefs

    config, api, ring = accounts
    reference = "cloud-older-account"
    value = secrets.token_hex()
    ring.set_password(SERVICE_NAME, reference, value)
    get = Mock(wraps=ring.get_password)
    monkeypatch.setattr(ring, "get_password", get)
    save_workspace_prefs(config.app_data.reports_dir, {"connections": [{
        "connection_id": "older", "provider_kind": "openrouter", "secret_ref": reference,
        "default_model": "vendor/one", "auth_mode": "bearer"}]})
    assert api.get(PATH).json()["connections"][0]["has_api_key"]
    assert uses(config, value)
    assert {call.args[1] for call in get.call_args_list} == {reference}
    assert set(ring._secrets) == {(SERVICE_NAME, reference)}
    fallback = secrets.token_hex()
    monkeypatch.setenv("LLM_API_KEY", fallback)
    local = ProviderConnection(provider_kind="lmstudio", is_local=True, auth_mode="bearer", secret_ref="fixture")
    assert bool(resolve_connection_runtime(local).api_key == fallback)
    assert uses(config, value)


def test_retry_skips_a_slot_reused_by_a_later_commit(accounts, monkeypatch):
    config, api, ring = accounts
    identity = save(api, secrets.token_hex()).json()["active_connection_id"]
    original = selected(config).secret_ref
    with monkeypatch.context() as patch:
        patch.setattr(ring, "delete_password", Mock(side_effect=RuntimeError("locked")))
        assert save(api, secrets.token_hex(), identity).json()["key_cleanup_pending"]
    current = secrets.token_hex()
    assert save(api, current, identity).status_code == 200
    assert selected(config).secret_ref == original
    assert not api.post(f"{PATH}/retry-key-cleanup").json()["key_cleanup_pending"]
    assert uses(config, current)


def test_deleting_secondary_does_not_rewrite_active_key(accounts, monkeypatch):
    config, api, ring = accounts
    secondary = save(api, secrets.token_hex()).json()["active_connection_id"]
    active_key = secrets.token_hex()
    save(api, active_key)
    setter = Mock(wraps=ring.set_password)
    monkeypatch.setattr(ring, "set_password", setter)
    assert api.delete(f"{PATH}/connections/{secondary}").status_code == 200
    assert setter.call_count == 0
    assert uses(config, active_key)


def test_removing_disabled_record_does_not_clear_empty_reference(accounts, monkeypatch):
    from assessment_runtime.theme_library import save_workspace_prefs

    config, api, _ = accounts
    save_workspace_prefs(config.app_data.reports_dir, {"connections": [
        {"connection_id": "disabled", "provider_kind": "unknown-provider"}]})
    clear = Mock(return_value=True)
    monkeypatch.setattr("app_core.services.clear_key_slot", clear)
    assert api.delete(f"{PATH}/connections/disabled").status_code == 200
    clear.assert_not_called()


@pytest.mark.parametrize("change", ["replace", "twice", "clear", "delete", "provider", "endpoint", "model", "mode", "secondary", "budget"])
def test_running_assessment_reads_only_the_committed_account(accounts, monkeypatch, change):
    from app_backend.contracts import AssessmentCreateResponse, JobStatus
    from app_core.cloud_policy import CloudPolicyError, CloudSettings, write_settings
    from app_core.preference_lock import PREFERENCES_LOCK

    config, api, _ = accounts
    original = secrets.token_hex()
    identity = save(api, original).json()["active_connection_id"]
    write_settings(config.app_data.root, CloudSettings(openrouter_modes={identity: "paid"}))
    runtime = []

    def submit(request, *, cloud_runtime):
        runtime.append(cloud_runtime)
        return AssessmentCreateResponse(assessment_id="fixture", status=JobStatus.QUEUED)

    monkeypatch.setattr(api.app.state.job_manager, "submit", submit)
    route = api.get("/v1/runtime/sharing").json()
    assert api.post("/v1/assessments", json={
        "audio_id": "take", "provider": "openrouter", "llm_model": "vendor/one", "whisper": "small",
        "expected_language": "it", "feedback_language": "it", "speaker_id": "fixture",
        "task_family": "free_monologue", "theme": "travel", "target_duration_sec": 90,
        "sharing_fingerprint": route["fingerprint"], "cloud_feedback_consent": True,
    }).is_success

    if change in {"twice", "endpoint", "provider"}:
        assert save(api, secrets.token_hex(), identity).is_success
    key = secrets.token_hex()
    if change == "model":
        assert api.put(PATH, json={"connection": {"connection_id": identity, "provider_choice": "openrouter",
            "model": "vendor/two"}}).is_success
    elif change == "secondary":
        assert api.put(PATH, json={"keep_active": True, "connection": {"provider_choice": "groq",
            "model": "vendor/two", "api_key": key}}).is_success
    elif change in {"mode", "budget"}:
        settings = CloudSettings(openrouter_modes={} if change == "mode" else {identity: "paid"}, monthly_budget_usd=7)
        assert api.put("http://127.0.0.1:8765/v1/runtime/cloud", headers={"X-Vostavo-Client": "desktop"},
                       json=settings.model_dump()).is_success
        assert api.get("/v1/runtime/sharing").json()["tutor"]["revision"] > route["tutor"]["revision"]
    elif change == "delete":
        assert api.delete(f"{PATH}/connections/{identity}").is_success
    elif change == "endpoint":
        assert api.put(PATH, json={"connection": {"connection_id": identity, "provider_choice": "openrouter",
            "model": "vendor/one", "base_url": "https://other.example.test/v1", "api_key": key}}).is_success
    else:
        assert save(api, "" if change == "clear" else key, identity,
                    "groq" if change == "provider" else "openrouter").is_success

    sent = []
    def complete(**kwargs):
        assert not PREFERENCES_LOCK._is_owned()
        sent.append(kwargs["api_key"] == (original if change in {"secondary", "budget"} else key))
        return {"text": "fixture"}

    monkeypatch.setattr("app_core.openrouter_cloud.complete", complete)
    message = {"operation": "completion", "provider": "openrouter", "model": "vendor/one", "prompt": "fixture"}
    if change in {"replace", "twice", "secondary", "budget"}:
        runtime[0].handle(message)
        assert sent == [True]
    else:
        with pytest.raises(CloudPolicyError):
            runtime[0].handle(message)
        assert not sent


@pytest.mark.parametrize("locked", [True, False])
def test_keyless_local_delete_needs_no_keychain_cleanup(accounts, monkeypatch, locked):
    _, api, ring = accounts
    monkeypatch.setenv("VOSTAVO_DEV_LOCAL_TUTOR", "1")
    identity = save(api, "", provider="lmstudio_local").json()["active_connection_id"]
    if locked:
        monkeypatch.setattr(ring, "get_password", Mock(side_effect=RuntimeError("locked")))
    else:
        monkeypatch.setattr("app_core.secret_store._load_keyring_module", lambda: (None, SecretStoreStatus(False, "unavailable")))
    assert not api.delete(f"{PATH}/connections/{identity}").json()["key_cleanup_pending"]


def test_interrupted_first_key_on_local_account_is_still_tracked(accounts, monkeypatch):
    from app_backend.app import _save_runtime_settings
    from app_backend.contracts import RuntimeSettingsSaveRequest

    class Interrupted(BaseException):
        pass

    config, api, ring = accounts
    monkeypatch.setenv("VOSTAVO_DEV_LOCAL_TUTOR", "1")
    identity = save(api, "", provider="lmstudio_local").json()["active_connection_id"]
    with monkeypatch.context() as patch:
        patch.setattr("app_core.services.save_state_preferences", Mock(side_effect=Interrupted))
        request = RuntimeSettingsSaveRequest(connection={"provider_choice": "lmstudio_local", "model": "vendor/one",
            "connection_id": identity, "api_key": secrets.token_hex()})
        with pytest.raises(Interrupted):
            _save_runtime_settings(_load_persisted_state(config), request)
    assert bool(ring._secrets)
    assert api.get(PATH).json()["key_cleanup_pending"]
    assert api.delete(f"{PATH}/connections/{identity}").is_success
    assert not ring._secrets


def test_direct_worker_refreshes_key_and_stops_before_changed_destination(accounts, monkeypatch):
    from multiprocessing import Pipe
    from threading import Thread
    from types import SimpleNamespace
    from app_backend.contracts import AssessmentCreateResponse, JobStatus
    from app_backend.jobs import _job_worker, _read_json, _write_json
    from assessment_runtime.llm_client import _chat_completion

    config, api, _ = accounts
    old, new = secrets.token_hex(), secrets.token_hex()
    identity = save(api, old).json()["active_connection_id"]
    manager = api.app.state.job_manager
    accepted = []
    def submit(request, **kwargs):
        accepted.append((request, kwargs))
        return AssessmentCreateResponse(assessment_id="fixture", status=JobStatus.QUEUED)

    monkeypatch.setattr(manager, "submit", submit)
    receipt = api.get("/v1/runtime/sharing").json()["fingerprint"]
    body = {"audio_id": "take", "provider": "openrouter", "llm_model": "vendor/one", "whisper": "small",
            "expected_language": "en", "feedback_language": "en", "speaker_id": "fixture",
            "task_family": "free_monologue", "theme": "travel", "target_duration_sec": 90,
            "sharing_fingerprint": receipt, "cloud_feedback_consent": True}
    assert api.post("/v1/assessments", json=body).is_success
    request, kwargs = accepted[0]
    assert not request.llm_api_key
    sent = []
    def post(req, **options):
        expected = old if not sent else new
        sent.append(req.get_header("Authorization") == "Bearer " + expected)
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"choices":[{"message":{"content":"fixture"}}]}'
        return response

    def execute(*args, **kwargs):
        def send():
            _chat_completion("openrouter", "vendor/one", "fixture", 5, None)
        send()
        assert save(api, new, identity).is_success
        send()
        assert api.post("/v1/assessments", json=body).status_code == 409
        assert api.put(PATH, json={"connection": {"connection_id": identity, "provider_choice": "openrouter",
            "model": "vendor/two"}}).is_success
        send()

    monkeypatch.setattr("app_backend.jobs.validate_audio_duration", lambda *args, **kwargs: 90)
    monkeypatch.setattr("app_backend.jobs.execute_assessment_run", execute)
    monkeypatch.setattr("assessment_runtime.llm_client.open_remote_request", post)
    parent, child = Pipe()
    service = Thread(target=manager._serve_credentials, args=(SimpleNamespace(is_alive=lambda: True), parent, "", kwargs["direct_key_reader"]))
    job = config.jobs_dir / "direct.json"
    _write_json(job, {"status": "queued"})
    service.start()
    try:
        _job_worker(str(job), {**request.model_dump(), "log_dir": str(config.app_data.reports_dir),
                               "direct_account": True}, "fixture.wav", child)
    finally:
        child.close()
        service.join(2)
    assert sent == [True, True] and not service.is_alive()
    assert _read_json(job)["error"]["code"] == "sharing_changed"
