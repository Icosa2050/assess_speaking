"""Unauthenticated local connections must not access the password store."""

from unittest import mock

from app_backend.app import _saved_connection_api_key
from app_core.runtime_resolver import resolve_connection_runtime
from app_core.services import _persist_connection_secret, build_client_snapshot, save_state_preferences
from app_core.state import AppPreferences, AppState, ProviderConnection


def test_auth_none_ollama_never_reads_or_deletes_keyring():
    connection = ProviderConnection(connection_id="local", provider_kind="ollama",
                                    base_url="http://localhost:11434", default_model="qwen3.5:4b",
                                    auth_mode="none", secret_ref="connection:local", is_local=True)
    with mock.patch("app_core.runtime_resolver.get_secret", side_effect=AssertionError("keyring read")), \
         mock.patch("app_backend.app.get_secret", side_effect=AssertionError("backend keyring read")), \
         mock.patch("app_core.services.delete_secret", side_effect=AssertionError("keyring delete")), \
         mock.patch("app_core.services.set_secret", side_effect=AssertionError("keyring write")), \
         mock.patch("app_core.services.secret_store_status", side_effect=AssertionError("keyring status")):
        assert resolve_connection_runtime(connection).api_key == ""
        assert _saved_connection_api_key(connection) == ""
        status = _persist_connection_secret(connection, "")
        assert _persist_connection_secret(connection, "stale-previous-key").backend_name == "not_required"
        snapshot = build_client_snapshot(AppState(prefs=AppPreferences(connections=[connection], active_connection_id="local")))
    assert status.backend_name == "not_required"
    assert snapshot["credential_state"] == "not_required"


def test_saving_auth_none_preferences_ignores_stale_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("VOSTAVO_HOME", str(tmp_path / "app"))
    connection = ProviderConnection(connection_id="local", provider_kind="ollama",
                                    base_url="http://localhost:11434", default_model="qwen3.5:4b",
                                    auth_mode="none", secret_ref="connection:local", is_local=True)
    state = AppState(prefs=AppPreferences(log_dir=str(tmp_path / "reports"),
                                         whisper_cache_dir=str(tmp_path / "whisper"),
                                         connections=[connection], active_connection_id="local",
                                         llm_api_key="stale-previous-key"))
    with mock.patch("app_core.services._persist_connection_secret", side_effect=AssertionError("secret write")), \
         mock.patch("app_core.services.secret_store_status", side_effect=AssertionError("keyring status")), \
         mock.patch("app_core.runtime_resolver.get_secret", side_effect=AssertionError("keyring read")):
        status = save_state_preferences(state, persist_draft=False)
    assert status.backend_name == "not_required"
    assert state.prefs.llm_api_key == ""


def test_legacy_ollama_cloud_connection_keeps_saved_key_lookup():
    connection = ProviderConnection(connection_id="cloud", provider_kind="ollama",
                                    base_url="https://ollama.com/v1", default_model="cloud-model",
                                    auth_mode="none", secret_ref="connection:cloud", is_local=False,
                                    provider_metadata={"deployment": "cloud"})
    with mock.patch("app_core.runtime_resolver.get_secret", return_value="saved-key") as resolver_read, \
         mock.patch("app_backend.app.get_secret", return_value="saved-key") as backend_read:
        assert resolve_connection_runtime(connection).api_key == "saved-key"
        assert _saved_connection_api_key(connection) == "saved-key"
    resolver_read.assert_called_once_with("connection:cloud")
    backend_read.assert_called_once_with("connection:cloud")
