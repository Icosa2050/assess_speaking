"""Offline account changes, using only a process-local keyring."""
import secrets
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app_backend.app import create_app, _load_persisted_state
from app_backend.config import build_backend_runtime_config
from app_core.runtime_resolver import resolve_connection_runtime
from app_core.secret_store import SERVICE_NAME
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


def save(api, key, identity=""):
    draft = {"provider_choice": "openrouter", "model": "vendor/one", "connection_id": identity, "api_key": key}
    return api.put(PATH, json={"connection": draft, "clear_saved_secret": not key})


def selected(config):
    return _load_persisted_state(config).prefs.connections[0]


def uses(config, key):
    return resolve_connection_runtime(selected(config)).api_key == key


@pytest.mark.parametrize("change", ["replace", "clear", "delete"])
def test_failed_account_write_preserves_key(accounts, monkeypatch, change):
    config, api, ring = accounts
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
def test_interrupted_replacement_uses_committed_slot(accounts, monkeypatch, after_commit):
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
