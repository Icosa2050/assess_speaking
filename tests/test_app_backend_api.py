import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
import zipfile

from fastapi.testclient import TestClient

from assessment_runtime.llm_client import LLMClientError
from app_backend.app import create_app
from app_backend.config import build_backend_runtime_config
from app_backend.contracts import (
    AssessmentCreateResponse,
    AssessmentStatusResponse,
    CANONICAL_PRODUCT_API_ROUTES,
    CleanupTarget,
    JobStatus,
    LOCAL_RUNTIME_MANAGEMENT_ROUTES,
    LOCAL_SUPPORT_API_ROUTES,
)
from app_backend.maintenance import execute_cleanup, expired_support_bundle_candidates
import assessment_runtime.theme_library as theme_library_store
from app_core.bootstrap import bootstrap_app_environment
from app_core import secret_store
from app_core.runtime_connections import serialize_connections
from app_core.services import build_provider_connection, history_rows, save_provider_connection, set_default_provider_connection
from app_core.state import AppPreferences, AppState


class FakeKeyringModule:
    def __init__(self) -> None:
        self.secrets: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, account: str) -> str | None:
        return self.secrets.get((service, account))

    def set_password(self, service: str, account: str, value: str) -> None:
        self.secrets[(service, account)] = value

    def delete_password(self, service: str, account: str) -> None:
        self.secrets.pop((service, account), None)


def persist_runtime_settings_seed(config, state: AppState) -> None:
    theme_library_store.save_workspace_prefs(
        config.app_data.reports_dir,
        {
            "ui_locale": state.prefs.ui_locale,
            "provider": state.prefs.provider,
            "model": state.prefs.model,
            "llm_base_url": state.prefs.llm_base_url,
            "whisper_model": state.prefs.whisper_model,
            "whisper_cache_dir": state.prefs.whisper_cache_dir,
            "openrouter_http_referer": state.prefs.openrouter_http_referer,
            "openrouter_app_title": state.prefs.openrouter_app_title,
            "active_connection_id": state.prefs.active_connection_id,
            "connections": serialize_connections(list(state.prefs.connections or [])),
            "setup_complete": bool(state.prefs.setup_complete or state.prefs.connections),
            "log_dir": str(config.app_data.reports_dir),
        },
    )


class BackendApiTests(unittest.TestCase):
    def test_cloud_tutor_requires_explicit_consent_before_job_submission(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(app_data_dir=tmpdir, port=8782)
            app = create_app(config)
            client = TestClient(app)
            route = {"available": True, "fingerprint": "a" * 64,
                     "audio": {"local": True}, "analysis": {"local": False}, "fallback": None}
            with mock.patch("app_backend.sharing.assessment_route", return_value=route), mock.patch.object(
                app.state.job_manager, "submit"
            ) as submit:
                response = client.post("/v1/assessments", json={
                    "audio_id": "aud_fixture", "whisper": "small", "provider": "openrouter", "sharing_fingerprint": "a" * 64,
                    "llm_model": "google/gemini-3.8-flash", "expected_language": "en",
                    "feedback_language": "en", "speaker_id": "learner",
                    "task_family": "free_monologue", "theme": "travel",
                    "target_duration_sec": 90,
                })
            self.assertEqual(response.status_code, 400)
            self.assertIn("cloud Tutor sharing", response.json()["detail"]["detail"])
            submit.assert_not_called()

    def test_history_audio_supports_ranges_and_refuses_paths_outside_audio_storage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(app_data_dir=tmpdir, port=8765)
            client = TestClient(create_app(config))
            recording = config.app_data.uploads_dir / "test.wav"
            recording.parent.mkdir(parents=True, exist_ok=True)
            recording.write_bytes(b"RIFFaudio-data")
            with mock.patch("app_backend.app._find_history_payload", return_value={"meta": {"audio_path": str(recording)}}):
                response = client.get("/v1/history/session/audio", headers={"Range": "bytes=0-3"})
                self.assertEqual(response.status_code, 206)
                self.assertEqual(response.content, b"RIFF")
            for suffix in (".opus", ".aif", ".aiff"):
                supported = recording.with_suffix(suffix)
                supported.write_bytes(b"audio-data")
                with mock.patch("app_backend.app._find_history_payload", return_value={"meta": {"audio_path": str(supported)}}):
                    self.assertEqual(client.get("/v1/history/session/audio").status_code, 200)
            outside = Path(tmpdir) / "private.wav"
            outside.write_bytes(b"private")
            linked = recording.parent / "linked.wav"
            linked.symlink_to(outside)
            for forbidden in (outside, linked, recording.parent / "missing.wav"):
                with mock.patch("app_backend.app._find_history_payload", return_value={"meta": {"audio_path": str(forbidden)}}):
                    self.assertEqual(client.get("/v1/history/session/audio").status_code, 404)
            with mock.patch("app_backend.app._find_history_payload", return_value=None):
                self.assertEqual(client.get("/v1/history/unknown/audio").status_code, 404)

    def test_runtime_config_honors_app_data_and_cache_overrides(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(
                app_data_dir=app_dir,
                cache_dir=cache_dir,
                port=8764,
            )

        self.assertEqual(config.app_data.root, Path(app_dir).resolve())
        self.assertEqual(config.app_data.cache_root, Path(cache_dir).resolve())
        self.assertEqual(config.state_file, Path(app_dir).resolve() / "backend_state.json")
        self.assertEqual(config.jobs_dir, Path(app_dir).resolve() / "jobs")
        self.assertEqual(config.log_file, Path(app_dir).resolve() / "logs" / "backend.log")

    def test_health_and_samples_endpoints_work(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8765)
            client = TestClient(create_app(config))
            health = client.get("/v1/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ready")

            samples = client.get("/v1/samples")
            self.assertEqual(samples.status_code, 200)
            self.assertTrue(samples.json()["items"])

            storage = client.get("/v1/maintenance/storage")
            self.assertEqual(storage.status_code, 200)
            self.assertIn("areas", storage.json())
            self.assertIn("tmp", storage.json()["areas"])

    def test_diagnostics_and_runtime_endpoints_return_local_runtime_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8780)
            diagnostic_item = mock.Mock(
                key="runtime",
                status="ok",
                title_key="diagnostics.runtime_title",
                detail_key="diagnostics.runtime_detail",
                detail_args={"detail": "ready"},
            )
            with mock.patch("app_backend.app.collect_startup_diagnostics", return_value=[diagnostic_item]):
                client = TestClient(create_app(config))

                diagnostics = client.get("/v1/diagnostics")
                runtime = client.get("/v1/runtime")

        self.assertEqual(diagnostics.status_code, 200)
        self.assertEqual(diagnostics.json()["items"][0]["key"], "runtime")
        self.assertEqual(runtime.status_code, 200)
        self.assertFalse(runtime.json()["configured"])

    @mock.patch("app_backend.sharing.assessment_route", return_value={"available": True, "fingerprint": "a" * 64})
    def test_backend_api_returns_structured_errors_for_missing_resources_and_failed_actions(self, _route):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8781)
            app = create_app(config)
            client = TestClient(app)

            empty_upload = client.post(
                "/v1/uploads",
                files={"file": ("empty.wav", b"", "audio/wav")},
            )
            self.assertEqual(empty_upload.status_code, 400)
            self.assertEqual(empty_upload.json()["detail"]["code"], "validation_error")

            with mock.patch.object(app.state.job_manager, "get_status", return_value=None):
                missing_status = client.get("/v1/assessments/asmt_missing")
            self.assertEqual(missing_status.status_code, 404)
            self.assertEqual(missing_status.json()["detail"]["code"], "validation_error")

            with mock.patch.object(app.state.job_manager, "cancel", return_value=None):
                missing_cancel = client.post("/v1/assessments/asmt_missing/cancel")
            self.assertEqual(missing_cancel.status_code, 404)
            self.assertEqual(missing_cancel.json()["detail"]["code"], "validation_error")

            with mock.patch.object(
                app.state.job_manager,
                "submit",
                side_effect=FileNotFoundError("Uploaded audio aud_missing is not available anymore."),
            ):
                missing_audio = client.post(
                    "/v1/assessments",
                    json={
                        "audio_id": "aud_missing",
                        "sharing_fingerprint": "a" * 64,
                        "whisper": "small",
                        "provider": "openrouter",
                        "llm_model": "google/gemini-3.1-pro-preview",
                        "expected_language": "en",
                        "feedback_language": "en",
                        "speaker_id": "bern",
                        "task_family": "free_monologue",
                        "theme": "travel",
                        "target_duration_sec": 90,
                        "cloud_feedback_consent": True,
                    },
                )
            self.assertEqual(missing_audio.status_code, 404)
            self.assertEqual(missing_audio.json()["detail"]["code"], "validation_error")

            with mock.patch("app_backend.app.download_whisper_model", side_effect=OSError("disk denied")):
                failed_download = client.post("/v1/runtime/whisper-models/large-v3-turbo/download")
                self.assertEqual(failed_download.status_code, 202)
                self.assertTrue(app.state.whisper_downloads.wait("large-v3-turbo", timeout=5))
            failed_status = client.get("/v1/runtime/whisper-models/large-v3-turbo").json()["download"]
            self.assertEqual(failed_status["status"], "failed")
            self.assertEqual(failed_status["error"], {"code": "runtime_error", "detail": "disk denied"})

            unknown_model = client.post("/v1/runtime/whisper-models/not-a-model/download")
            self.assertEqual(unknown_model.status_code, 400)
            self.assertEqual(unknown_model.json()["detail"]["code"], "validation_error")

            missing_default = client.post("/v1/runtime/settings/connections/missing/default")
            self.assertEqual(missing_default.status_code, 404)
            self.assertEqual(missing_default.json()["detail"]["code"], "validation_error")

            missing_delete = client.delete("/v1/runtime/settings/connections/missing")
            self.assertEqual(missing_delete.status_code, 404)
            self.assertEqual(missing_delete.json()["detail"]["code"], "validation_error")

    def test_runtime_settings_defaults_stale_invalid_openrouter_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app_data_dir = Path(tmpdir) / "app-data"
            cache_dir = Path(tmpdir) / "cache"
            reports_dir = app_data_dir / "reports"
            config = build_backend_runtime_config(
                log_dir=reports_dir,
                app_data_dir=app_data_dir,
                cache_dir=cache_dir,
                port=8765,
            )
            keyring = FakeKeyringModule()
            keyring_status = secret_store.SecretStoreStatus(
                persistent=True,
                backend_name="mock-keyring",
            )

            with mock.patch("app_core.secret_store._load_keyring_module", return_value=(keyring, keyring_status)):
                bootstrap_app_environment(
                    log_dir=config.app_data.reports_dir,
                    app_data_dir=config.app_data.root,
                    cache_dir=config.app_data.cache_root,
                    whisper_cache_dir=config.app_data.whisper_cache_dir,
                )
                state = AppState(prefs=AppPreferences())
                state.prefs.log_dir = str(config.app_data.reports_dir)
                state.prefs.whisper_cache_dir = str(config.app_data.whisper_cache_dir)
                state.prefs.connections = [
                    build_provider_connection(
                        provider_choice="openrouter",
                        label="OpenRouter",
                        model="google/gemini-3.1-pro-preview",
                        base_url="https://openrouter.ai/api/v1",
                        api_key="saved-key",
                    )
                ]
                connection = state.prefs.connections[0]
                connection.provider_metadata["http_referer"] = "test-referer"
                connection.provider_metadata["app_title"] = ""
                connection.is_default = True
                state.prefs.active_connection_id = connection.connection_id
                state.prefs.setup_complete = True
                persist_runtime_settings_seed(config, state)

                with TestClient(create_app(config)) as client:
                    response = client.get("/v1/runtime/settings")

            self.assertEqual(response.status_code, 200)
            connection_payload = response.json()["connections"][0]
            self.assertEqual(connection_payload["openrouter_http_referer"], "http://localhost:8503")
            self.assertEqual(connection_payload["openrouter_app_title"], "Vostavo")

    def test_history_endpoint_serializes_real_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reports_dir = Path(tmpdir)
            report_path = reports_dir / "report.json"
            report_path.write_text(json.dumps({"report": {"session_id": "sess-1"}}), encoding="utf-8")
            (reports_dir / "history.csv").write_text(
                "timestamp,session_id,schema_version,speaker_id,learning_language,task_family,theme,"
                "audio,whisper,llm,label,target_duration_sec,duration_sec,wpm,word_count,duration_pass,"
                "topic_pass,language_pass,fluency,cohesion,accuracy,range,overall,final_score,band,"
                "requires_human_review,top_priority_1,top_priority_2,top_priority_3,"
                "grammar_error_categories,coherence_issue_categories,report_path\n"
                "2026-05-05T22:22:30,sess-1,2,manual-smoke,it,travel_narrative,Travel Story,"
                "sample.wav,large-v3,llama3.2:3b,,90,16.05,190.6,51,false,,true,,,,,,3.26,3,"
                "true,Keep speaking,Use connectors,Add detail,,,"
                f"{report_path}\n",
                encoding="utf-8",
            )
            client = TestClient(create_app(build_backend_runtime_config(log_dir=reports_dir, port=8775)))

            history = client.get("/v1/history")
            self.assertEqual(history.status_code, 200)
            row = history.json()["items"][0]
            self.assertEqual(datetime.fromisoformat(row["timestamp"]).timestamp(), datetime(2026, 5, 5, 22, 22, 30).timestamp())
            self.assertIsNotNone(datetime.fromisoformat(row["timestamp"]).tzinfo)
            self.assertEqual(row["session_id"], "sess-1")
            self.assertEqual(row["learning_language"], "it")
            self.assertEqual(row["top_priorities"], ["Keep speaking", "Use connectors", "Add detail"])

            detail = client.get("/v1/history/sess-1")
            self.assertEqual(detail.status_code, 200)
            self.assertEqual(detail.json()["payload"]["report"]["session_id"], "sess-1")

    def test_history_rows_normalizes_datetime_and_string_contract_fields(self):
        class FakeHistoryRecord:
            timestamp = datetime(2026, 5, 5, 22, 22, 30)
            session_id = 42
            speaker_id = None
            learning_language = "it"
            theme = 2026
            task_family = "travel_narrative"
            overall = ""
            wpm = 190.6
            report_path = Path("/tmp/report.json")
            requires_human_review = True
            duration_pass = False
            topic_pass = None
            language_pass = True
            min_words_pass = ""
            top_priorities = ("Keep speaking",)
            grammar_error_categories = ()
            coherence_issue_categories = ()
            final_score = 3.26
            band = 3

        with mock.patch("app_core.services.load_history_records", return_value=[FakeHistoryRecord()]):
            rows = history_rows(Path("/unused"))

        self.assertEqual(datetime.fromisoformat(rows[0]["timestamp"]).timestamp(), FakeHistoryRecord.timestamp.timestamp())
        self.assertIsNotNone(datetime.fromisoformat(rows[0]["timestamp"]).tzinfo)
        # Already-aware reports retain the same instant through serialization.
        FakeHistoryRecord.timestamp = datetime.fromisoformat("2026-05-05T22:22:30+05:30")
        with mock.patch("app_core.services.load_history_records", return_value=[FakeHistoryRecord()]):
            aware_rows = history_rows(Path("/unused"))
        self.assertEqual(aware_rows[0]["timestamp"], "2026-05-05T16:52:30+00:00")
        self.assertEqual(rows[0]["session_id"], "42")
        self.assertEqual(rows[0]["speaker_id"], "")
        self.assertEqual(rows[0]["learning_language"], "it")
        self.assertEqual(rows[0]["theme"], "2026")
        self.assertEqual(rows[0]["task_family"], "travel_narrative")
        self.assertEqual(rows[0]["report_path"], "/tmp/report.json")

    def test_history_detail_returns_not_found_for_invalid_history_csv_encoding(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reports_dir = Path(tmpdir)
            (reports_dir / "history.csv").write_bytes(b"\xff\xfe\xfd")
            client = TestClient(
                create_app(build_backend_runtime_config(log_dir=reports_dir, port=8776)),
                raise_server_exceptions=False,
            )

            detail = client.get("/v1/history/sess-1")

        self.assertEqual(detail.status_code, 404)
        self.assertIn("does not exist", detail.json()["detail"]["detail"])

    def test_history_detail_returns_not_found_when_history_csv_disappears(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reports_dir = Path(tmpdir)
            (reports_dir / "history.csv").write_text("session_id,report_path\nsess-1,/tmp/report.json\n", encoding="utf-8")
            client = TestClient(
                create_app(build_backend_runtime_config(log_dir=reports_dir, port=8777)),
                raise_server_exceptions=False,
            )

            with mock.patch("app_backend.app.Path.open", side_effect=OSError("gone")):
                detail = client.get("/v1/history/sess-1")

        self.assertEqual(detail.status_code, 404)
        self.assertIn("does not exist", detail.json()["detail"]["detail"])

    def test_contract_endpoint_freezes_phase2_local_api_surface(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8770)
            client = TestClient(create_app(config))

            contract = client.get("/v1/contract")
            self.assertEqual(contract.status_code, 200)
            payload = contract.json()
            self.assertEqual(payload["contract_version"], "phase2-local-v1")
            self.assertEqual(payload["session_mode"], "local_guest")
            self.assertEqual(payload["auth_mode"], "none")
            self.assertEqual(payload["tenancy_mode"], "none")
            self.assertEqual(payload["storage_mode"], "local_app_data")
            self.assertEqual(payload["product_routes"], list(CANONICAL_PRODUCT_API_ROUTES))
            self.assertEqual(payload["local_support_routes"], list(LOCAL_SUPPORT_API_ROUTES))
            self.assertEqual(payload["local_runtime_routes"], list(LOCAL_RUNTIME_MANAGEMENT_ROUTES))
            self.assertIn("/v1/runtime/settings/retry-key-cleanup", payload["local_runtime_routes"])
            self.assertNotIn("/v1/support-bundles", payload["product_routes"])
            self.assertNotIn("/v1/assessments", payload["local_support_routes"])

            openapi = client.get("/openapi.json")
            self.assertEqual(openapi.status_code, 200)
            paths = openapi.json()["paths"]
            self.assertEqual(paths["/v1/health"]["get"]["tags"], ["product-api"])
            self.assertEqual(paths["/v1/history"]["get"]["tags"], ["product-api"])
            self.assertEqual(paths["/v1/runtime/settings"]["get"]["tags"], ["local-runtime"])
            self.assertEqual(paths["/v1/maintenance/storage"]["get"]["tags"], ["local-support"])
            self.assertEqual(paths["/v1/support-bundles"]["post"]["tags"], ["local-support"])

    def test_local_guest_dev_origins_receive_cors_headers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8771)
            client = TestClient(create_app(config))

            response = client.options(
                "/v1/maintenance/storage",
                headers={
                    "Origin": "http://127.0.0.1:4173",
                    "Access-Control-Request-Method": "GET",
                },
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers.get("access-control-allow-origin"), "http://127.0.0.1:4173")

            tauri_response = client.options(
                "/v1/health",
                headers={
                    "Origin": "https://tauri.localhost",
                    "Access-Control-Request-Method": "GET",
                },
            )
            self.assertEqual(tauri_response.status_code, 200)
            self.assertEqual(tauri_response.headers.get("access-control-allow-origin"), "https://tauri.localhost")

    def test_upload_endpoint_persists_audio(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8766)
            client = TestClient(create_app(config))
            response = client.post(
                "/v1/uploads",
                files={"file": ("sample.wav", b"fake-audio", "audio/wav")},
            )
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertTrue(Path(payload["stored_path"]).exists())
            self.assertTrue(payload["audio_id"].startswith("aud_"))

    def test_uploads_with_alias_or_missing_extensions_remain_playable_in_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8766)
            client = TestClient(create_app(config))
            for name, mime, suffix in (("voice.oga", "audio/ogg", ".ogg"),
                                       ("voice.weba", "video/webm", ".webm"),
                                       ("voice", 'audio/mp4; codecs="mp4a.40.2"', ".m4a")):
                response = client.post("/v1/uploads", files={"file": (name, b"audio-data", mime)})
                self.assertEqual(response.status_code, 200)
                stored = Path(response.json()["stored_path"])
                self.assertEqual(stored.suffix, suffix)
                with mock.patch("app_backend.app._find_history_payload", return_value={"meta": {"audio_path": str(stored)}}):
                    self.assertEqual(client.get("/v1/history/session/audio").status_code, 200)

    def test_runtime_settings_endpoints_manage_saved_connections(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app_data_dir = Path(tmpdir) / "app-data"
            cache_dir = Path(tmpdir) / "cache"
            reports_dir = app_data_dir / "reports"
            config = build_backend_runtime_config(
                log_dir=reports_dir,
                app_data_dir=app_data_dir,
                cache_dir=cache_dir,
                port=8772,
            )
            keyring = FakeKeyringModule()
            keyring_status = secret_store.SecretStoreStatus(
                persistent=True,
                backend_name="mock-keyring",
            )

            with mock.patch("app_core.secret_store._load_keyring_module", return_value=(keyring, keyring_status)):
                bootstrap_app_environment(
                    log_dir=config.app_data.reports_dir,
                    app_data_dir=config.app_data.root,
                    cache_dir=config.app_data.cache_root,
                    whisper_cache_dir=config.app_data.whisper_cache_dir,
                )
                state = AppState(prefs=AppPreferences())
                state.prefs.log_dir = str(config.app_data.reports_dir)
                state.prefs.whisper_cache_dir = str(config.app_data.whisper_cache_dir)
                state.prefs.ui_locale = "it"
                state.prefs.whisper_model = "medium"

                primary = build_provider_connection(
                    provider_choice="openrouter",
                    label="Primary cloud",
                    model="google/gemini-3.1-pro-preview",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="saved-key",
                    openrouter_http_referer="https://example.test/app",
                    openrouter_app_title="Vostavo Desktop",
                )
                save_provider_connection(state, primary, api_key="saved-key", persist_draft=False)

                secondary = build_provider_connection(
                    provider_choice="lmstudio_local",
                    label="Desk LM Studio",
                    model="qwen-local",
                    base_url="http://localhost:1234/v1",
                    api_key="",
                )
                save_provider_connection(state, secondary, api_key="", persist_draft=False)
                self.assertTrue(set_default_provider_connection(state, primary.connection_id, persist_draft=False))
                persist_runtime_settings_seed(config, state)

                with mock.patch.dict(os.environ, {"VOSTAVO_SKIP_BOOTSTRAP": "0"}), TestClient(create_app(config)) as client:
                    fetched = client.get("/v1/runtime/settings")
                    self.assertEqual(fetched.status_code, 200)
                    payload = fetched.json()
                    self.assertEqual(payload["ui_locale"], "it")
                    self.assertEqual(payload["whisper_model"], "large-v3-turbo")
                    self.assertEqual(payload["active_connection_id"], primary.connection_id)
                    self.assertEqual(len(payload["connections"]), 2)
                    primary_payload = next(item for item in payload["connections"] if item["connection_id"] == primary.connection_id)
                    secondary_payload = next(item for item in payload["connections"] if item["connection_id"] == secondary.connection_id)
                    self.assertEqual(primary_payload["secret_state"], "present")
                    self.assertEqual(primary_payload["openrouter_http_referer"], "https://example.test/app")
                    self.assertEqual(primary_payload["openrouter_app_title"], "Vostavo Desktop")
                    self.assertEqual(secondary_payload["secret_state"], "absent")

                    updated = client.put(
                        "/v1/runtime/settings",
                        json={
                            "ui_locale": "de",
                            "whisper_model": "large-v3",
                            "clear_saved_secret": False,
                            "last_test_status": "passed",
                            "last_tested_at": "2026-04-30T12:00:00+00:00",
                            "connection": {
                                "connection_id": secondary.connection_id,
                                "provider_choice": "lmstudio_local",
                                "label": "Desk LM Studio Updated",
                                "model": "qwen-local-2",
                                "base_url": "http://localhost:1234/v1",
                                "api_key": "",
                                "openrouter_http_referer": "",
                                "openrouter_app_title": "",
                            },
                        },
                    )
                    self.assertEqual(updated.status_code, 200)
                    updated_payload = updated.json()
                    self.assertEqual(updated_payload["ui_locale"], "de")
                    self.assertEqual(updated_payload["whisper_model"], "large-v3-turbo")
                    self.assertEqual(updated_payload["active_connection_id"], secondary.connection_id)
                    updated_secondary = next(
                        item for item in updated_payload["connections"] if item["connection_id"] == secondary.connection_id
                    )
                    self.assertTrue(updated_secondary["is_default"])
                    self.assertEqual(updated_secondary["label"], "Desk LM Studio Updated")
                    self.assertEqual(updated_secondary["model"], "qwen-local-2")
                    self.assertEqual(updated_secondary["last_test_status"], "passed")
                    self.assertEqual(updated_secondary["last_tested_at"], "2026-04-30T12:00:00+00:00")
                    reloaded = client.get("/v1/runtime/settings")
                    reloaded_secondary = next(
                        item for item in reloaded.json()["connections"] if item["connection_id"] == secondary.connection_id
                    )
                    self.assertEqual(reloaded_secondary["last_test_status"], "passed")
                    self.assertEqual(reloaded_secondary["last_tested_at"], "2026-04-30T12:00:00+00:00")

                    unchanged = client.put(
                        "/v1/runtime/settings",
                        json={
                            "ui_locale": "de",
                            "whisper_model": "large-v3",
                            "connection": {
                                "connection_id": secondary.connection_id,
                                "provider_choice": "lmstudio_local",
                                "label": "Desk LM Studio Updated",
                                "model": "qwen-local-2",
                                "base_url": "http://localhost:1234/v1",
                                "api_key": "",
                            },
                        },
                    )
                    self.assertEqual(unchanged.status_code, 200)
                    unchanged_secondary = next(
                        item for item in unchanged.json()["connections"] if item["connection_id"] == secondary.connection_id
                    )
                    self.assertEqual(unchanged_secondary["last_test_status"], "passed")
                    self.assertEqual(unchanged_secondary["last_tested_at"], "2026-04-30T12:00:00+00:00")

                    defaulted = client.post(f"/v1/runtime/settings/connections/{primary.connection_id}/default")
                    self.assertEqual(defaulted.status_code, 200)
                    defaulted_payload = defaulted.json()
                    self.assertEqual(defaulted_payload["active_connection_id"], primary.connection_id)
                    defaulted_primary = next(
                        item for item in defaulted_payload["connections"] if item["connection_id"] == primary.connection_id
                    )
                    self.assertTrue(defaulted_primary["is_default"])

                    cleared = client.put(
                        "/v1/runtime/settings",
                        json={
                            "ui_locale": "de",
                            "whisper_model": "large-v3",
                            "clear_saved_secret": True,
                            "connection": {
                                "connection_id": primary.connection_id,
                                "provider_choice": "openrouter",
                                "label": "Primary cloud",
                                "model": "google/gemini-3.1-pro-preview",
                                "base_url": "https://openrouter.ai/api/v1",
                                "api_key": "",
                                "openrouter_http_referer": "https://example.test/app",
                                "openrouter_app_title": "Vostavo Desktop",
                            },
                        },
                    )
                    self.assertEqual(cleared.status_code, 200)
                    cleared_primary = next(
                        item for item in cleared.json()["connections"] if item["connection_id"] == primary.connection_id
                    )
                    self.assertEqual(cleared_primary["secret_state"], "missing")
                    self.assertFalse(cleared_primary["has_api_key"])

                    deleted = client.delete(f"/v1/runtime/settings/connections/{secondary.connection_id}")
                    self.assertEqual(deleted.status_code, 200)
                    self.assertEqual(len(deleted.json()["connections"]), 1)

    def test_runtime_settings_drops_saved_secret_when_provider_identity_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app_data_dir = Path(tmpdir) / "app-data"
            cache_dir = Path(tmpdir) / "cache"
            reports_dir = app_data_dir / "reports"
            config = build_backend_runtime_config(
                log_dir=reports_dir,
                app_data_dir=app_data_dir,
                cache_dir=cache_dir,
                port=8775,
            )
            keyring = FakeKeyringModule()
            keyring_status = secret_store.SecretStoreStatus(
                persistent=True,
                backend_name="mock-keyring",
            )

            with mock.patch("app_core.secret_store._load_keyring_module", return_value=(keyring, keyring_status)):
                bootstrap_app_environment(
                    log_dir=config.app_data.reports_dir,
                    app_data_dir=config.app_data.root,
                    cache_dir=config.app_data.cache_root,
                    whisper_cache_dir=config.app_data.whisper_cache_dir,
                )
                state = AppState(prefs=AppPreferences())
                state.prefs.log_dir = str(config.app_data.reports_dir)
                state.prefs.whisper_cache_dir = str(config.app_data.whisper_cache_dir)

                provider_changed = build_provider_connection(
                    provider_choice="openrouter",
                    label="Cloud source",
                    model="google/gemini-3.1-pro-preview",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="provider-key",
                    openrouter_http_referer="https://example.test/app",
                    openrouter_app_title="Vostavo Desktop",
                )
                save_provider_connection(state, provider_changed, api_key="provider-key", persist_draft=False)

                base_url_changed = build_provider_connection(
                    provider_choice="openrouter",
                    label="Gateway source",
                    model="google/gemini-3.1-pro-preview",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="gateway-key",
                    openrouter_http_referer="https://example.test/app",
                    openrouter_app_title="Vostavo Desktop",
                )
                save_provider_connection(state, base_url_changed, api_key="gateway-key", persist_draft=False)
                persist_runtime_settings_seed(config, state)

                with mock.patch.dict(os.environ, {"VOSTAVO_SKIP_BOOTSTRAP": "0"}), TestClient(create_app(config)) as client:
                    changed_provider = client.put(
                        "/v1/runtime/settings",
                        json={
                            "ui_locale": "en",
                            "whisper_model": "large-v3",
                            "clear_saved_secret": False,
                            "connection": {
                                "connection_id": provider_changed.connection_id,
                                "provider_choice": "lmstudio_local",
                                "label": "Local source",
                                "model": "qwen-local",
                                "base_url": "http://localhost:1234/v1",
                                "api_key": "",
                                "openrouter_http_referer": "",
                                "openrouter_app_title": "",
                            },
                        },
                    )
                    self.assertEqual(changed_provider.status_code, 200)
                    changed_provider_payload = next(
                        item
                        for item in changed_provider.json()["connections"]
                        if item["connection_id"] == provider_changed.connection_id
                    )
                    self.assertEqual(changed_provider_payload["provider_choice"], "lmstudio_local")
                    self.assertEqual(changed_provider_payload["secret_state"], "absent")
                    self.assertFalse(changed_provider_payload["has_api_key"])
                    self.assertNotIn((secret_store.SERVICE_NAME, provider_changed.secret_ref), keyring.secrets)

                    changed_url = client.put(
                        "/v1/runtime/settings",
                        json={
                            "ui_locale": "en",
                            "whisper_model": "large-v3",
                            "clear_saved_secret": False,
                            "connection": {
                                "connection_id": base_url_changed.connection_id,
                                "provider_choice": "openrouter",
                                "label": "Gateway source",
                                "model": "google/gemini-3.1-pro-preview",
                                "base_url": "https://gateway.example.test/v1",
                                "api_key": "",
                                "openrouter_http_referer": "https://example.test/app",
                                "openrouter_app_title": "Vostavo Desktop",
                            },
                        },
                    )
                    self.assertEqual(changed_url.status_code, 200)
                    changed_url_payload = next(
                        item
                        for item in changed_url.json()["connections"]
                        if item["connection_id"] == base_url_changed.connection_id
                    )
                    self.assertEqual(changed_url_payload["base_url"], "https://gateway.example.test/v1")
                    self.assertEqual(changed_url_payload["secret_state"], "missing")
                    self.assertFalse(changed_url_payload["has_api_key"])
                    self.assertNotIn((secret_store.SERVICE_NAME, base_url_changed.secret_ref), keyring.secrets)

    def test_runtime_settings_rejects_empty_model_before_touching_saved_secret(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app_data_dir = Path(tmpdir) / "app-data"
            config = build_backend_runtime_config(
                log_dir=app_data_dir / "reports",
                app_data_dir=app_data_dir,
                cache_dir=Path(tmpdir) / "cache",
                port=8776,
            )
            keyring = FakeKeyringModule()
            keyring_status = secret_store.SecretStoreStatus(persistent=True, backend_name="mock-keyring")

            with mock.patch("app_core.secret_store._load_keyring_module", return_value=(keyring, keyring_status)):
                bootstrap_app_environment(
                    log_dir=config.app_data.reports_dir,
                    app_data_dir=config.app_data.root,
                    cache_dir=config.app_data.cache_root,
                    whisper_cache_dir=config.app_data.whisper_cache_dir,
                )
                state = AppState(prefs=AppPreferences())
                state.prefs.log_dir = str(config.app_data.reports_dir)
                state.prefs.whisper_cache_dir = str(config.app_data.whisper_cache_dir)
                saved = build_provider_connection(
                    provider_choice="openai_compatible",
                    label="Gateway",
                    model="gateway-model",
                    base_url="https://gateway.example.test/v1",
                    api_key="gateway-key",
                )
                save_provider_connection(state, saved, api_key="gateway-key", persist_draft=False)
                persist_runtime_settings_seed(config, state)
                self.assertIn((secret_store.SERVICE_NAME, saved.secret_ref), keyring.secrets)

                with mock.patch.dict(os.environ, {"VOSTAVO_SKIP_BOOTSTRAP": "0"}), TestClient(create_app(config)) as client:
                    for clear_saved_secret, base_url in ((True, "https://gateway.example.test/v1"), (False, "https://other.example.test/v1")):
                        with self.subTest(clear_saved_secret=clear_saved_secret, base_url=base_url):
                            response = client.put(
                                "/v1/runtime/settings",
                                json={
                                    "ui_locale": "en",
                                    "whisper_model": "small",
                                    "clear_saved_secret": clear_saved_secret,
                                    "connection": {
                                        "connection_id": saved.connection_id,
                                        "provider_choice": "openai_compatible",
                                        "label": "Gateway",
                                        "model": "  ",
                                        "base_url": base_url,
                                        "api_key": "",
                                        "openrouter_http_referer": "",
                                        "openrouter_app_title": "",
                                    },
                                },
                            )
                            self.assertEqual(response.status_code, 400)
                            self.assertEqual(response.json()["detail"]["detail"], "Choose a provider model before saving.")
                            self.assertIn((secret_store.SERVICE_NAME, saved.secret_ref), keyring.secrets)

    def test_runtime_settings_does_not_persist_environment_fallback_as_saved_secret(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app_data_dir = Path(tmpdir) / "app-data"
            cache_dir = Path(tmpdir) / "cache"
            reports_dir = app_data_dir / "reports"
            config = build_backend_runtime_config(
                log_dir=reports_dir,
                app_data_dir=app_data_dir,
                cache_dir=cache_dir,
                port=8774,
            )
            keyring = FakeKeyringModule()
            keyring_status = secret_store.SecretStoreStatus(
                persistent=True,
                backend_name="mock-keyring",
            )

            with mock.patch("app_core.secret_store._load_keyring_module", return_value=(keyring, keyring_status)):
                bootstrap_app_environment(
                    log_dir=config.app_data.reports_dir,
                    app_data_dir=config.app_data.root,
                    cache_dir=config.app_data.cache_root,
                    whisper_cache_dir=config.app_data.whisper_cache_dir,
                )
                state = AppState(prefs=AppPreferences())
                state.prefs.log_dir = str(config.app_data.reports_dir)
                state.prefs.whisper_cache_dir = str(config.app_data.whisper_cache_dir)

                connection = build_provider_connection(
                    provider_choice="openrouter",
                    label="Cloud source",
                    model="google/gemini-3.1-pro-preview",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="saved-key",
                    openrouter_http_referer="https://example.test/app",
                    openrouter_app_title="Vostavo Desktop",
                )
                save_provider_connection(state, connection, api_key="saved-key", persist_draft=False)
                keyring.secrets.pop((secret_store.SERVICE_NAME, connection.secret_ref), None)
                persist_runtime_settings_seed(config, state)

                with mock.patch.dict(
                    os.environ,
                    {
                        "VOSTAVO_SKIP_BOOTSTRAP": "0",
                        "OPENROUTER_API_KEY": "env-only-key",
                        "LLM_API_KEY": "",
                    },
                    clear=False,
                ), TestClient(create_app(config)) as client:
                    response = client.put(
                        "/v1/runtime/settings",
                        json={
                            "ui_locale": "en",
                            "whisper_model": "large-v3",
                            "clear_saved_secret": False,
                            "connection": {
                                "connection_id": connection.connection_id,
                                "provider_choice": "openrouter",
                                "label": "Cloud source",
                                "model": "google/gemini-3.1-pro-preview",
                                "base_url": "https://openrouter.ai/api/v1",
                                "api_key": "",
                                "openrouter_http_referer": "https://example.test/app",
                                "openrouter_app_title": "Vostavo Desktop",
                            },
                        },
                    )

                self.assertEqual(response.status_code, 200)
                updated = next(
                    item for item in response.json()["connections"] if item["connection_id"] == connection.connection_id
                )
                self.assertEqual(updated["secret_state"], "missing")
                self.assertFalse(updated["has_api_key"])
                self.assertNotIn((secret_store.SERVICE_NAME, connection.secret_ref), keyring.secrets)

    def test_runtime_test_connection_and_whisper_endpoints_return_local_runtime_payloads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(app_data_dir=tmpdir, cache_dir=Path(tmpdir) / "cache", port=8773)
            client = TestClient(create_app(config))
            with mock.patch(
                "app_backend.app.test_runtime_connection",
                return_value={
                    "provider": "ollama",
                    "base_url": "http://localhost:11434/v1",
                    "service_base_url": "http://localhost:11434",
                    "health_endpoint": "http://localhost:11434/api/tags",
                    "models": ["llama3", "qwen2.5"],
                    "test_payload": {
                        "tested_at": "2026-04-30T12:00:00+00:00",
                        "content_preview": "ok",
                        "output_cutoff": True,
                    },
                },
            ) as mock_test, mock.patch(
                "app_backend.app.whisper_model_status",
                return_value={
                    "model": "large-v3-turbo",
                    "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                    "cached": False,
                    "cached_path": "",
                    "recommended": True,
                    "recommendation_reason": "Good practice tier",
                },
            ) as mock_status, mock.patch(
                "app_backend.app.download_whisper_model",
                return_value={
                    "model": "large-v3-turbo",
                    "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                    "cached": True,
                    "cached_path": "/tmp/large-v3-turbo",
                    "recommended": True,
                    "recommendation_reason": "Good practice tier",
                },
            ) as mock_download:
                tested = client.post(
                    "/v1/runtime/settings/test-connection",
                    json={
                        "connection": {
                            "provider_choice": "ollama_local",
                            "label": "Ollama",
                            "model": "",
                            "base_url": "http://localhost:11434",
                            "api_key": "",
                            "openrouter_http_referer": "",
                            "openrouter_app_title": "",
                        }
                    },
                )
                self.assertEqual(tested.status_code, 200)
                tested_payload = tested.json()
                self.assertEqual(tested_payload["provider"], "ollama")
                self.assertEqual(tested_payload["discovered_models"], ["llama3", "qwen2.5"])
                self.assertEqual(tested_payload["tested_at"], "2026-04-30T12:00:00+00:00")
                self.assertTrue(tested_payload["output_cutoff"])
                mock_test.assert_called_once()

                status = client.get("/v1/runtime/whisper-models/large-v3-turbo")
                self.assertEqual(status.status_code, 200)
                self.assertFalse(status.json()["cached"])
                mock_status.assert_called_once_with("large-v3-turbo")

                downloaded = client.post("/v1/runtime/whisper-models/large-v3-turbo/download")
                self.assertEqual(downloaded.status_code, 202)
                self.assertIn(downloaded.json()["download"]["status"], {"queued", "running", "completed"})
                self.assertTrue(client.app.state.whisper_downloads.wait("large-v3-turbo", timeout=5))
                mock_download.assert_called_once()
                self.assertEqual(mock_download.call_args.args, ("large-v3-turbo",))
                self.assertTrue(callable(mock_download.call_args.kwargs["progress_callback"]))

                finished = client.get("/v1/runtime/whisper-models/large-v3-turbo")
                self.assertEqual(finished.status_code, 200)
                self.assertEqual(finished.json()["download"]["status"], "completed")
                self.assertEqual(finished.json()["download"]["progress"], 1.0)

    def test_runtime_test_connection_provider_failure_has_structured_error_and_cors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8773)
            client = TestClient(create_app(config))
            with mock.patch(
                "app_backend.app.test_runtime_connection",
                side_effect=LLMClientError("HTTP 404: No endpoints match your zero-data-retention policy; secret-test-key"),
            ):
                response = client.post(
                    "/v1/runtime/settings/test-connection",
                    headers={"Origin": "http://localhost:4179"},
                    json={"connection": {
                        "provider_choice": "openrouter", "label": "OpenRouter",
                        "model": "qwen/qwen3-8b", "base_url": "https://openrouter.ai/api/v1",
                        "api_key": "secret-test-key",
                    }},
                )
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:4179")
            self.assertEqual(response.json()["detail"]["code"], "runtime_error")
            self.assertIn("zero-data-retention", response.json()["detail"]["detail"])
            self.assertNotIn("secret-test-key", response.text)
            self.assertIn("[redacted]", response.text)

    def test_runtime_test_connection_uses_saved_secret_when_key_field_is_blank(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app_data_dir = Path(tmpdir) / "app-data"
            cache_dir = Path(tmpdir) / "cache"
            reports_dir = app_data_dir / "reports"
            config = build_backend_runtime_config(
                log_dir=reports_dir,
                app_data_dir=app_data_dir,
                cache_dir=cache_dir,
                port=8774,
            )
            keyring = FakeKeyringModule()
            keyring_status = secret_store.SecretStoreStatus(
                persistent=True,
                backend_name="mock-keyring",
            )

            with mock.patch("app_core.secret_store._load_keyring_module", return_value=(keyring, keyring_status)):
                bootstrap_app_environment(
                    log_dir=config.app_data.reports_dir,
                    app_data_dir=config.app_data.root,
                    cache_dir=config.app_data.cache_root,
                    whisper_cache_dir=config.app_data.whisper_cache_dir,
                )
                state = AppState(prefs=AppPreferences())
                state.prefs.log_dir = str(config.app_data.reports_dir)
                state.prefs.whisper_cache_dir = str(config.app_data.whisper_cache_dir)
                connection = build_provider_connection(
                    provider_choice="openrouter",
                    label="OpenRouter",
                    model="google/gemini-3.1-pro-preview",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="saved-key",
                    openrouter_http_referer="https://example.test/app",
                    openrouter_app_title="Vostavo Desktop",
                )
                save_provider_connection(state, connection, api_key="saved-key", persist_draft=False)
                persist_runtime_settings_seed(config, state)
                client = TestClient(create_app(config))

                with mock.patch(
                    "app_backend.app.test_runtime_connection",
                    return_value={
                        "provider": "openrouter",
                        "base_url": "https://openrouter.ai/api/v1",
                        "service_base_url": "https://openrouter.ai/api/v1",
                        "health_endpoint": "https://openrouter.ai/api/v1/models",
                        "models": ["google/gemini-3.1-pro-preview"],
                        "test_payload": {
                            "tested_at": "2026-05-17T10:00:00+00:00",
                            "content_preview": "ok",
                        },
                    },
                ) as mock_test:
                    response = client.post(
                        "/v1/runtime/settings/test-connection",
                        json={
                            "connection": {
                                "connection_id": connection.connection_id,
                                "provider_choice": "openrouter",
                                "label": "OpenRouter",
                                "model": "google/gemini-3.1-pro-preview",
                                "base_url": "https://openrouter.ai/api/v1",
                                "api_key": "",
                                "openrouter_http_referer": "https://example.test/app",
                                "openrouter_app_title": "Vostavo Desktop",
                            }
                        },
                    )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(mock_test.call_args.kwargs["api_key"], "saved-key")

    @mock.patch("app_core.services.llm_health_check")
    @mock.patch("app_core.services.test_llm_connection")
    def test_runtime_test_connection_returns_models_discovered_from_ollama_tags(
        self, mock_test_connection, mock_health_check
    ):
        mock_health_check.return_value = {
            "provider": "ollama",
            "endpoint": "http://localhost:11434/api/tags",
            "payload": {
                "models": [
                    {"name": "qwen3.5:latest", "model": "qwen3.5:latest"},
                    {"name": "mistral-small3.1:latest", "model": "mistral-small3.1:latest"},
                    {"name": "gpt-oss:20b", "model": "gpt-oss:20b"},
                ]
            },
        }
        mock_test_connection.return_value = {
            "ok": True,
            "tested_at": "2026-05-15T13:00:00+00:00",
            "content_preview": "ok",
            "model": "qwen3.5:latest",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8774)
            client = TestClient(create_app(config))

            response = client.post(
                "/v1/runtime/settings/test-connection",
                json={
                    "connection": {
                        "provider_choice": "ollama_local",
                        "model": "",
                        "base_url": "http://localhost:11434",
                    }
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["discovered_models"],
            ["qwen3.5:latest", "mistral-small3.1:latest", "gpt-oss:20b"],
        )
        mock_test_connection.assert_called_once()

    @mock.patch("app_core.services.llm_health_check")
    @mock.patch("app_core.services.test_llm_connection")
    def test_runtime_model_discovery_does_not_generate_text(self, mock_test_connection, mock_health_check):
        mock_health_check.return_value = {
            "provider": "ollama", "endpoint": "http://localhost:11434/api/tags",
            "payload": {"models": [{"name": "qwen3.5:4b"}]},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(
                app_data_dir=Path(tmpdir) / "app", cache_dir=Path(tmpdir) / "cache", log_dir=tmpdir, port=8774,
            )
            client = TestClient(create_app(config))
            response = client.post("/v1/runtime/settings/test-connection", json={
                "discover_only": True,
                "connection": {"provider_choice": "ollama_local", "model": "", "base_url": "http://localhost:11434"},
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["discovered_models"], ["qwen3.5:4b"])
        mock_test_connection.assert_not_called()
        self.assertEqual(mock_health_check.call_args.kwargs["timeout_sec"], 3.0)

    @mock.patch("app_backend.sharing.assessment_route", return_value={"available": True, "fingerprint": "a" * 64})
    def test_assessment_routes_delegate_to_job_manager(self, _route):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8767)
            app = create_app(config)
            client = TestClient(app)
            fake_submit = AssessmentCreateResponse(assessment_id="asmt_1", status=JobStatus.QUEUED)
            fake_status = AssessmentStatusResponse(
                assessment_id="asmt_1",
                status=JobStatus.COMPLETED,
                phase="done",
                progress=1.0,
                summary=None,
                error=None,
                report_path=None,
                payload={"report": {"session_id": "sess-1"}},
            )
            with mock.patch.object(app.state.job_manager, "submit", return_value=fake_submit) as mock_submit, \
                    mock.patch.object(app.state.job_manager, "get_status", return_value=fake_status) as mock_status, \
                    mock.patch.object(app.state.job_manager, "cancel", return_value=fake_status) as mock_cancel:
                created = client.post(
                    "/v1/assessments",
                    json={
                        "audio_id": "aud_1",
                        "sharing_fingerprint": "a" * 64,
                        "whisper": "small",
                        "provider": "openrouter",
                        "llm_model": "google/gemini-3.1-pro-preview",
                        "expected_language": "en",
                        "feedback_language": "en",
                        "speaker_id": "bern",
                        "task_family": "free_monologue",
                        "theme": "travel",
                        "target_duration_sec": 90,
                        "dry_run": True,
                    },
                )
                self.assertEqual(created.status_code, 200)
                self.assertEqual(created.json()["assessment_id"], "asmt_1")
                mock_submit.assert_called_once()
                self.assertTrue(mock_submit.call_args.args[0].dry_run)

                status = client.get("/v1/assessments/asmt_1")
                self.assertEqual(status.status_code, 200)
                self.assertEqual(status.json()["status"], "completed")
                mock_status.assert_called_once_with("asmt_1")

                cancelled = client.post("/v1/assessments/asmt_1/cancel")
                self.assertEqual(cancelled.status_code, 200)
                self.assertEqual(cancelled.json()["phase"], "done")
                mock_cancel.assert_called_once_with("asmt_1")

    @mock.patch("app_backend.sharing.assessment_route", return_value={"available": True, "fingerprint": "a" * 64})
    def test_running_resume_route_conflict_returns_existing_job_id(self, _route):
        from app_backend.jobs import AssessmentResumeRunningError
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(build_backend_runtime_config(log_dir=tmpdir, port=8767))
            client = TestClient(app)
            with mock.patch.object(app.state.job_manager, "submit",
                                   side_effect=AssessmentResumeRunningError("asmt_running", "openrouter", "vendor/old")) as submit:
                response = client.post("/v1/assessments", json={
                    "audio_id": "aud_1", "sharing_fingerprint": "a" * 64,
                    "whisper": "small", "provider": "openrouter", "llm_model": "vendor/paid",
                    "expected_language": "en", "feedback_language": "it", "speaker_id": "learner",
                    "task_family": "free_monologue", "theme": "travel", "target_duration_sec": 90,
                    "dry_run": True, "resume_assessment_id": "asmt_prior",
                })
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json()["detail"]["code"], "resume_running")
            self.assertEqual(response.json()["detail"]["assessment_id"], "asmt_running")
            self.assertEqual(response.json()["detail"]["provider"], "openrouter")
            self.assertEqual(response.json()["detail"]["model"], "vendor/old")
            submit.assert_called_once()

    def test_history_resume_receipt_uses_the_retained_recording_identity(self):
        from app_backend.jobs import _write_json
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(app_data_dir=tmpdir, port=8767)
            app = create_app(config)
            client = TestClient(app)
            config.jobs_dir.mkdir(parents=True, exist_ok=True)
            _write_json(config.jobs_dir / ("asmt_" + "a" * 32 + ".json"), {
                "assessment_id": "asmt_" + "a" * 32, "status": "completed",
                "request": {"audio_id": "aud_" + "b" * 32, "speaker_id": "Saved Learner"},
                "payload": {"report": {"session_id": "saved-session"}},
            })
            receipt = {"assessment_id": "asmt_" + "c" * 32, "status": "failed", "report_id": None}
            with mock.patch.object(app.state.job_manager, "lookup_assessment_request", return_value=receipt) as lookup:
                response = client.get("/v1/history/saved-session/resume-request/receipt-one",
                                      params={"sharing_fingerprint": "f" * 64})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), receipt)
                lookup.assert_called_once_with("receipt-one", audio_id="aud_" + "b" * 32,
                                               speaker_id="Saved Learner", sharing_fingerprint="f" * 64)
            with mock.patch.object(app.state.job_manager, "lookup_assessment_request", return_value=None):
                self.assertEqual(client.get("/v1/history/saved-session/resume-request/receipt-one",
                                            params={"sharing_fingerprint": "f" * 64}).status_code, 404)
            with mock.patch.object(app.state.job_manager, "lookup_assessment_request") as lookup:
                self.assertEqual(client.get("/v1/history/another-session/resume-request/receipt-one",
                                            params={"sharing_fingerprint": "f" * 64}).status_code, 410)
                lookup.assert_not_called()

    def test_assessment_route_uses_saved_runtime_secret_when_request_omits_key(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app_data_dir = Path(tmpdir) / "app-data"
            cache_dir = Path(tmpdir) / "cache"
            reports_dir = app_data_dir / "reports"
            config = build_backend_runtime_config(
                log_dir=reports_dir,
                app_data_dir=app_data_dir,
                cache_dir=cache_dir,
                port=8776,
            )
            keyring = FakeKeyringModule()
            keyring_status = secret_store.SecretStoreStatus(
                persistent=True,
                backend_name="mock-keyring",
            )

            with mock.patch("app_core.secret_store._load_keyring_module", return_value=(keyring, keyring_status)):
                bootstrap_app_environment(
                    log_dir=config.app_data.reports_dir,
                    app_data_dir=config.app_data.root,
                    cache_dir=config.app_data.cache_root,
                    whisper_cache_dir=config.app_data.whisper_cache_dir,
                )
                state = AppState(prefs=AppPreferences())
                state.prefs.log_dir = str(config.app_data.reports_dir)
                state.prefs.whisper_cache_dir = str(config.app_data.whisper_cache_dir)
                connection = build_provider_connection(
                    provider_choice="openrouter",
                    label="OpenRouter",
                    model="google/gemini-3.1-pro-preview",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="saved-key",
                    openrouter_http_referer="https://example.test/app",
                    openrouter_app_title="Vostavo Desktop",
                )
                save_provider_connection(state, connection, api_key="saved-key", persist_draft=False)
                persist_runtime_settings_seed(config, state)
                app = create_app(config)
                client = TestClient(app)
                fake_submit = AssessmentCreateResponse(assessment_id="asmt_1", status=JobStatus.QUEUED)

                with mock.patch.object(app.state.job_manager, "submit", return_value=fake_submit) as mock_submit:
                    created = client.post(
                        "/v1/assessments",
                        json={
                            "audio_id": "aud_1",
                            "sharing_fingerprint": client.post("/v1/assessment-route", json={"provider": "openrouter", "llm_model": "google/gemini-3.1-pro-preview", "whisper": "small"}).json()["fingerprint"],
                            "whisper": "small",
                            "provider": "openrouter",
                            "llm_model": "google/gemini-3.1-pro-preview",
                            "expected_language": "en",
                            "feedback_language": "en",
                            "speaker_id": "bern",
                            "task_family": "free_monologue",
                            "theme": "travel",
                            "target_duration_sec": 90,
                            "dry_run": True,
                        },
                    )

                self.assertEqual(created.status_code, 200)
                submitted = mock_submit.call_args.args[0]
                self.assertFalse(submitted.llm_api_key)
                self.assertTrue(mock_submit.call_args.kwargs["direct_key_reader"]() == "saved-key")
                self.assertEqual(submitted.openrouter_http_referer, "https://example.test/app")
                self.assertEqual(submitted.openrouter_app_title, "Vostavo Desktop")

    def test_maintenance_cleanup_endpoint_supports_dry_run_and_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app_data_dir = Path(tmpdir) / "app-data"
            cache_dir = Path(tmpdir) / "cache"
            config = build_backend_runtime_config(app_data_dir=app_data_dir, cache_dir=cache_dir, port=8768)
            temp_file = config.app_data.temp_dir / "stale.tmp"
            temp_file.parent.mkdir(parents=True, exist_ok=True)
            temp_file.write_text("cleanup-me", encoding="utf-8")
            bundle_dir = config.app_data.temp_dir / "support-bundles"
            bundle_dir.mkdir(parents=True, exist_ok=True)
            fresh_bundle = bundle_dir / "fresh.zip"
            fresh_bundle.write_text("bundle", encoding="utf-8")
            old_job = config.jobs_dir / "old-job.json"
            old_job.parent.mkdir(parents=True, exist_ok=True)
            old_job.write_text('{"status":"completed","completed_at":"2026-03-01T00:00:00+00:00"}', encoding="utf-8")
            config.log_file.parent.mkdir(parents=True, exist_ok=True)
            config.log_file.write_text("active", encoding="utf-8")
            rotated_log = config.app_data.logs_dir / "backend.log.1"
            rotated_log.write_text("rotated", encoding="utf-8")
            report_file = config.app_data.reports_dir / "session.json"
            report_file.parent.mkdir(parents=True, exist_ok=True)
            report_file.write_text("report", encoding="utf-8")
            client = TestClient(create_app(config))

            dry_run = client.post("/v1/maintenance/cleanup", json={"target": "tmp", "dry_run": True})
            self.assertEqual(dry_run.status_code, 200)
            self.assertEqual(dry_run.json()["target"], "tmp")
            self.assertTrue(temp_file.exists())
            self.assertEqual(dry_run.json()["deleted_file_count"], 1)
            self.assertTrue(fresh_bundle.exists())

            cleaned = client.post("/v1/maintenance/cleanup", json={"target": "all_safe", "dry_run": False})
            self.assertEqual(cleaned.status_code, 200)
            self.assertFalse(temp_file.exists())
            self.assertTrue(fresh_bundle.exists())
            self.assertFalse(old_job.exists())
            self.assertFalse(rotated_log.exists())
            self.assertTrue(config.log_file.exists())
            self.assertTrue(report_file.exists())

            invalid = client.post("/v1/maintenance/cleanup", json={"target": "bad-target", "dry_run": True})
            self.assertEqual(invalid.status_code, 422)

    def test_expired_support_bundle_candidates_logs_unreadable_bundle_mtime(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8778)
            bundle = config.app_data.temp_dir / "support-bundles" / "stale.zip"

            with mock.patch("app_backend.maintenance._iter_files", return_value=[bundle]), mock.patch.object(
                Path,
                "stat",
                side_effect=OSError("unreadable"),
            ), self.assertLogs("app_backend.maintenance", level="WARNING") as logs:
                candidates = expired_support_bundle_candidates(config)

        self.assertEqual(candidates, [])
        self.assertIn("Could not inspect support bundle candidate", "\n".join(logs.output))

    def test_execute_cleanup_reports_stat_and_delete_failures_as_warnings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8779)
            stat_failure = config.app_data.temp_dir / "stat-failure.tmp"
            delete_failure = config.app_data.temp_dir / "delete-failure.tmp"

            with mock.patch(
                "app_backend.maintenance.cleanup_candidates",
                return_value=[stat_failure],
            ), mock.patch.object(Path, "stat", side_effect=OSError("gone")), self.assertLogs(
                "app_backend.maintenance",
                level="WARNING",
            ) as logs:
                stat_response = execute_cleanup(config, CleanupTarget.TMP)

            self.assertEqual(stat_response.deleted_file_count, 0)
            self.assertEqual(len(stat_response.warnings), 1)
            self.assertIn("Could not inspect cleanup candidate", "\n".join(logs.output))

            delete_failure.parent.mkdir(parents=True, exist_ok=True)
            delete_failure.write_text("stale", encoding="utf-8")
            with mock.patch(
                "app_backend.maintenance.cleanup_candidates",
                return_value=[delete_failure],
            ), mock.patch.object(Path, "unlink", side_effect=OSError("locked")), self.assertLogs(
                "app_backend.maintenance",
                level="WARNING",
            ) as logs:
                delete_response = execute_cleanup(config, CleanupTarget.TMP)

            self.assertEqual(delete_response.deleted_file_count, 0)
            self.assertEqual(delete_response.freed_bytes, 0)
            self.assertEqual(len(delete_response.warnings), 1)
            self.assertIn("Could not delete cleanup candidate", "\n".join(logs.output))

    def test_support_bundle_create_and_download_endpoints_work(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8769)
            config.log_file.parent.mkdir(parents=True, exist_ok=True)
            config.log_file.write_text(
                'runtime boot ok\nllm_api_key="top-secret"\nsecret_ref="connection:primary"\n',
                encoding="utf-8",
            )
            config.jobs_dir.mkdir(parents=True, exist_ok=True)
            (config.jobs_dir / "asmt_recent.json").write_text(
                json.dumps(
                    {
                        "assessment_id": "asmt_recent",
                        "status": "queued",
                        "request": {
                            "provider": "openrouter",
                            "llm_api_key": "job-secret",
                            "connection": {
                                "secret_ref": "connection:primary",
                            },
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            config.app_data.reports_dir.mkdir(parents=True, exist_ok=True)
            (config.app_data.reports_dir / "session.json").write_text('{"session_id":"sess_1"}', encoding="utf-8")
            config.app_data.recordings_dir.mkdir(parents=True, exist_ok=True)
            (config.app_data.recordings_dir / "sample.wav").write_bytes(b"fake-recording")
            config.app_data.uploads_dir.mkdir(parents=True, exist_ok=True)
            (config.app_data.uploads_dir / "sample.wav").write_bytes(b"fake-upload")

            with TestClient(create_app(config)) as client:
                with mock.patch(
                    "app_backend.app._serialize_diagnostics",
                    return_value=mock.Mock(
                        items=[
                            mock.Mock(
                                model_dump=mock.Mock(
                                    return_value={
                                        "key": "runtime_health",
                                        "status": "ok",
                                        "title_key": "diagnostics.runtime_title",
                                        "detail_key": "diagnostics.runtime_detail",
                                        "detail_args": {"detail": "healthy"},
                                    }
                                )
                            )
                        ]
                    ),
                ):
                    created = client.post(
                        "/v1/support-bundles",
                        json={
                            "include_runtime_health": True,
                            "client_snapshot": {
                                "has_active_connection": True,
                                "provider_requires_auth": True,
                                "has_saved_secret": False,
                                "credentials_missing": True,
                                "secure_storage_persistent": True,
                                "credential_state": "missing",
                                "llm_api_key": "leaked-from-client",
                                "secret_ref": "connection:primary",
                            },
                            "client_diagnostics": [
                                {
                                    "key": "runtime_api_key",
                                    "status": "error",
                                    "detail_args": {
                                        "api_key": "diag-secret",
                                        "secret_ref": "connection:primary",
                                    },
                                }
                            ],
                        },
                    )
                self.assertEqual(created.status_code, 200)
                payload = created.json()
                self.assertTrue(payload["bundle_id"].startswith("bundle_"))
                bundle_id = payload["bundle_id"]

                downloaded = client.get(f"/v1/support-bundles/{bundle_id}")
                self.assertEqual(downloaded.status_code, 200)
                self.assertEqual(downloaded.headers["content-type"], "application/zip")

                missing = client.get("/v1/support-bundles/bundle_missing")
                self.assertEqual(missing.status_code, 404)

                invalid = client.get("/v1/support-bundles/bundle_123.zip")
                self.assertEqual(invalid.status_code, 400)
                self.assertEqual(invalid.json()["detail"]["code"], "validation_error")

                traversal = client.get("/v1/support-bundles/..%2Fescape")
                self.assertIn(traversal.status_code, {400, 404})
                self.assertIsInstance(traversal.json(), dict)

            bundle_path = config.app_data.temp_dir / "support-bundles" / f"{bundle_id}.zip"
            self.assertTrue(bundle_path.exists())
            with zipfile.ZipFile(bundle_path) as archive:
                names = set(archive.namelist())
                self.assertIn("manifest.json", names)
                self.assertIn("backend_state.json", names)
                self.assertIn("backend_diagnostics.json", names)
                self.assertIn("runtime_metadata.json", names)
                self.assertIn("storage_summary.json", names)
                self.assertIn("client/client_snapshot.json", names)
                self.assertIn("client/client_diagnostics.json", names)
                self.assertTrue(any(name.startswith("jobs/") for name in names))
                self.assertIn("logs/backend.log", names)
                self.assertFalse(any(name.startswith("reports/") for name in names))
                self.assertFalse(any(name.startswith("recordings/") for name in names))
                self.assertFalse(any(name.startswith("uploads/") for name in names))

                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual(manifest["redaction"]["secret_ref_policy"], "full_redaction")
                self.assertGreaterEqual(manifest["redaction"]["removed_secret_refs"], 1)
                self.assertGreaterEqual(manifest["redaction"]["redacted_secret_values"], 3)

                runtime_metadata = json.loads(archive.read("runtime_metadata.json"))
                self.assertIn("auth_mode", runtime_metadata["runtime_metadata"])

                client_snapshot = json.loads(archive.read("client/client_snapshot.json"))
                self.assertNotIn("secret_ref", client_snapshot)
                self.assertEqual(client_snapshot["llm_api_key"], "[redacted]")

                client_diagnostics = json.loads(archive.read("client/client_diagnostics.json"))
                self.assertEqual(client_diagnostics[0]["detail_args"]["api_key"], "[redacted]")
                self.assertNotIn("secret_ref", client_diagnostics[0]["detail_args"])
                self.assertTrue(any(item["key"] == "runtime_health" for item in client_diagnostics))

                job_name = next(name for name in names if name.startswith("jobs/"))
                job_payload = json.loads(archive.read(job_name))
                self.assertEqual(job_payload["request"], {"provider": "openrouter"})
                self.assertNotIn("payload", job_payload)

                log_content = archive.read("logs/backend.log").decode("utf-8")
                self.assertNotIn("top-secret", log_content)
                self.assertNotIn("connection:primary", log_content)


if __name__ == "__main__":
    unittest.main()
