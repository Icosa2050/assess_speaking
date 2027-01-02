"""The recommended Ollama model downloads only through a loopback API."""

import io
import json
from urllib import request
from threading import Event
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app_backend.app import create_app
from app_backend.config import build_backend_runtime_config
from app_backend.ollama_pulls import RECOMMENDED_OLLAMA_MODEL, _open_local_request, _read_update_line, local_ollama_pull_url, pull_ollama_model
from app_core.local_http import NoRedirect
from app_core.runtime_providers import runtime_base_url
from app_core.services import build_provider_connection
from app_core.runtime_connections import serialize_connections
from app_core.state import ProviderConnection
from assessment_runtime.theme_library import save_workspace_prefs


@pytest.fixture(autouse=True)
def enable_development_local_tutor(monkeypatch):
    monkeypatch.setenv("VOSTAVO_DEV_LOCAL_TUTOR", "1")


def test_release_does_not_offer_or_start_ollama_download(tmp_path, monkeypatch):
    monkeypatch.delenv("VOSTAVO_DEV_LOCAL_TUTOR")
    config = build_backend_runtime_config(app_data_dir=tmp_path / "app", cache_dir=tmp_path / "cache", port=8766)
    with patch("app_backend.app.pull_ollama_model") as pull, TestClient(create_app(config)) as client:
        assert client.get("/v1/runtime/ollama-model").json()["download"] is None
        response = client.post("/v1/runtime/ollama-model/pull")
        assert response.status_code == 400
        assert "unavailable" in response.json()["detail"]["detail"]
        pull.assert_not_called()


@pytest.mark.parametrize("candidate,expected", [
    ("http://localhost:11434", "http://localhost:11434/api/pull"),
    ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/api/pull"),
    ("http://[::1]:11434/api", "http://[::1]:11434/api/pull"),
    ("http://localhost:11434/proxy/v1", "http://localhost:11434/proxy/api/pull"),
    ("http://localhost:11434/proxy/api/pull", "http://localhost:11434/proxy/api/pull"),
])
def test_local_pull_url_accepts_loopback_base_variants(candidate, expected):
    assert local_ollama_pull_url(candidate) == expected


@pytest.mark.parametrize("candidate", [
    "https://localhost:11434", "http://example.test:11434", "http://user:secret@localhost:11434",
    "http://localhost:bad-port", "http://localhost:11434?token=secret",
])
def test_local_pull_url_rejects_nonlocal_or_credential_bearing_addresses(candidate):
    with pytest.raises(ValueError):
        local_ollama_pull_url(candidate)


def test_local_pull_ignores_environment_proxy_for_ipv6_loopback():
    with patch("app_backend.ollama_pulls.request.build_opener") as build_opener:
        _open_local_request(request.Request("http://[::1]:11434/api/pull"))
    handlers = build_opener.call_args.args
    assert any(isinstance(handler, request.ProxyHandler) and handler.proxies == {} for handler in handlers)
    assert NoRedirect in handlers


def test_trickling_update_cannot_outlive_download_deadline():
    class TricklingResponse:
        def __init__(self):
            self.reads = 0

        def read(self, _size):
            self.reads += 1
            return b"x"

    response = TricklingResponse()
    with patch("app_backend.ollama_pulls.time.monotonic", side_effect=[0.0, 0.1, 0.2, 0.3]):
        with pytest.raises(RuntimeError, match="timed out"):
            _read_update_line(response, 0.25)
    assert response.reads == 3


def test_malformed_saved_lm_studio_url_can_load_but_cannot_be_saved_again():
    assert runtime_base_url("lmstudio", "http://[::1") == "http://[::1"
    with pytest.raises(ValueError, match="valid local provider address"):
        build_provider_connection(provider_choice="lmstudio_local", label="LM Studio", model="test-model", base_url="http://[::1")


def test_pull_posts_fixed_model_and_reports_stream_progress():
    stream = io.BytesIO(b'{"status":"pulling","total":100,"completed":40}\n{"status":"verifying"}\n{"status":"success","total":100,"completed":100}\n')
    updates = []
    with patch("app_backend.ollama_pulls._open_local_request", return_value=stream) as open_url:
        pull_ollama_model(RECOMMENDED_OLLAMA_MODEL, base_url="http://localhost:11434/v1", progress_callback=updates.append)
    request = open_url.call_args.args[0]
    assert request.full_url == "http://localhost:11434/api/pull"
    assert json.loads(request.data) == {"name": RECOMMENDED_OLLAMA_MODEL, "stream": True}
    assert updates[1] == {"stage": "downloading"}
    assert updates[-1] == {"stage": "downloading", "total_bytes": 100, "downloaded_bytes": 100}


def test_pull_keeps_captured_local_proxy_destination():
    destination = "http://localhost:11434/proxy/api/pull"
    with patch("app_backend.ollama_pulls._open_local_request", return_value=io.BytesIO(b'{"status":"success"}\n')) as open_url:
        pull_ollama_model(RECOMMENDED_OLLAMA_MODEL, base_url=destination, progress_callback=lambda _event: None)
    assert open_url.call_args.args[0].full_url == destination


def test_pull_hides_provider_error_text():
    stream = io.BytesIO(b'{"error":"private-token@localhost:11434"}\n')
    with patch("app_backend.ollama_pulls._open_local_request", return_value=stream):
        with pytest.raises(RuntimeError) as caught:
            pull_ollama_model(RECOMMENDED_OLLAMA_MODEL, base_url="http://localhost:11434", progress_callback=lambda _event: None)
    assert "private-token" not in str(caught.value)


def test_pull_hides_malformed_provider_response():
    stream = io.BytesIO(b"\xffprivate-token\n")
    with patch("app_backend.ollama_pulls._open_local_request", return_value=stream):
        with pytest.raises(RuntimeError) as caught:
            pull_ollama_model(RECOMMENDED_OLLAMA_MODEL, base_url="http://localhost:11434", progress_callback=lambda _event: None)
    assert str(caught.value) == "Ollama could not download the model. Start Ollama and try again."


def test_pull_never_follows_local_server_redirect():
    assert NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://example.test/secret") is None


def test_pull_route_starts_job_and_reports_completion(tmp_path, monkeypatch):
    monkeypatch.setenv("VOSTAVO_HOME", str(tmp_path / "app"))
    monkeypatch.setenv("VOSTAVO_CACHE_HOME", str(tmp_path / "cache"))
    config = build_backend_runtime_config(app_data_dir=tmp_path / "app", cache_dir=tmp_path / "cache", port=8766)
    save_workspace_prefs(config.app_data.reports_dir, {
        "connections": serialize_connections([ProviderConnection(
            connection_id="tutor", provider_kind="ollama", default_model=RECOMMENDED_OLLAMA_MODEL,
            base_url="http://127.0.0.1:11555/v1", is_default=True, is_local=True,
        )]),
        "active_connection_id": "tutor", "setup_complete": True,
    })
    app = create_app(config)
    seen = []
    def fake_pull(model, *, base_url, progress_callback):
        seen.append((model, base_url))
        progress_callback({"stage": "downloading", "total_bytes": 100, "downloaded_bytes": 100})
    with patch("app_backend.app.pull_ollama_model", side_effect=fake_pull):
        with TestClient(app) as client:
            started = client.post("/v1/runtime/ollama-model/pull")
            assert started.status_code == 202
            assert app.state.ollama_downloads.wait(local_ollama_pull_url("http://127.0.0.1:11555/v1"), timeout=2)
            status = client.get("/v1/runtime/ollama-model")
            assert status.status_code == 200
            assert status.json()["destination"] == local_ollama_pull_url("http://127.0.0.1:11555/v1")
            assert status.json()["download"]["status"] == "completed"
            assert status.json()["download"]["progress"] == 1.0
    assert seen == [(RECOMMENDED_OLLAMA_MODEL, local_ollama_pull_url("http://127.0.0.1:11555/v1"))]


def test_pull_job_stays_with_its_original_ollama_address(tmp_path, monkeypatch):
    monkeypatch.setenv("VOSTAVO_HOME", str(tmp_path / "app"))
    monkeypatch.setenv("VOSTAVO_CACHE_HOME", str(tmp_path / "cache"))
    config = build_backend_runtime_config(app_data_dir=tmp_path / "app", cache_dir=tmp_path / "cache", port=8766)
    first = "http://127.0.0.1:11555/v1"
    second = "http://127.0.0.1:11556/v1"

    def save_address(base_url):
        save_workspace_prefs(config.app_data.reports_dir, {
            "connections": serialize_connections([ProviderConnection(
                connection_id="tutor", provider_kind="ollama", default_model=RECOMMENDED_OLLAMA_MODEL,
                base_url=base_url, is_default=True, is_local=True,
            )]),
            "active_connection_id": "tutor", "setup_complete": True,
        })

    save_address(first)
    app = create_app(config)
    first_started = Event()
    release_first = Event()
    second_started = Event()
    seen = []

    def fake_pull(model, *, base_url, progress_callback):
        seen.append((model, base_url))
        if base_url == first or base_url == local_ollama_pull_url(first):
            first_started.set()
            assert release_first.wait(2)
        else:
            second_started.set()

    try:
        with patch("app_backend.app.pull_ollama_model", side_effect=fake_pull):
            with TestClient(app) as client:
                assert client.post("/v1/runtime/ollama-model/pull").status_code == 202
                assert first_started.wait(1)
                save_address(second)
                status = client.get("/v1/runtime/ollama-model")
                assert status.status_code == 200
                assert status.json()["destination"] == local_ollama_pull_url(second)
                assert status.json()["download"] is None
                assert client.post("/v1/runtime/ollama-model/pull").status_code == 202
                assert second_started.wait(1)
    finally:
        release_first.set()
    assert [base for _, base in seen] == [local_ollama_pull_url(first), local_ollama_pull_url(second)]


def test_pull_route_requires_saved_local_ollama_connection(tmp_path, monkeypatch):
    monkeypatch.setenv("VOSTAVO_HOME", str(tmp_path / "app"))
    monkeypatch.setenv("VOSTAVO_CACHE_HOME", str(tmp_path / "cache"))
    config = build_backend_runtime_config(app_data_dir=tmp_path / "app", cache_dir=tmp_path / "cache", port=8766)
    app = create_app(config)
    with patch("app_backend.app.pull_ollama_model") as pull:
        with TestClient(app) as client:
            response = client.post("/v1/runtime/ollama-model/pull")
            assert response.status_code == 400
            assert "Save an Ollama connection" in response.json()["detail"]["detail"]
        pull.assert_not_called()
