from __future__ import annotations

import csv
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Header, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.formparsers import MultiPartException
from starlette.requests import ClientDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from assessment_runtime.asr import KNOWN_WHISPER_MODELS, model_download_disk_space
from app_core.chatgpt_auth import ChatGPTAuthError, cached_access_token, access_token
from app_backend.chatgpt_routes import install_chatgpt_routes
from app_core.preference_lock import synchronized_preferences, PREFERENCES_LOCK

from app_backend.config import BackendRuntimeConfig, build_backend_runtime_config, clear_backend_state, write_backend_state
from app_backend.uploads import UploadRejected, parse_upload, upload_limits
from app_backend.contracts import (
    AssessmentCreateRequest,
    AssessmentCreateResponse,
    AssessmentStatusResponse,
    AssessmentRequestLookupResponse,
    CANONICAL_PRODUCT_API_ROUTES,
    ConnectionSecretState,
    DiagnosticsResponse,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
    HistoryDetailResponse,
    HistoryResponse,
    JobStatus,
    LOCAL_RUNTIME_MANAGEMENT_ROUTES,
    LOCAL_SUPPORT_API_ROUTES,
    LocalApiContractResponse,
    OllamaModelPullResponse,
    MaintenanceCleanupRequest,
    MaintenanceCleanupResponse,
    MaintenanceStorageResponse,
    ReadinessResponse,
    RuntimeConnectionTestRequest,
    RuntimeConnectionTestResponse,
    RuntimeResponse,
    RuntimeSettingsConnection,
    RuntimeSettingsResponse,
    RuntimeSettingsSaveRequest,
    RuntimePreferencesPatchRequest,
    RuntimePreferencesResponse,
    SamplesResponse,
    SampleItem,
    SupportBundleCreateRequest,
    SupportBundleCreateResponse,
    UploadResponse,
    UploadRequestLookupResponse,
    WhisperModelDownloadState,
    WhisperModelStatusResponse,
)
from assessment_runtime.llm_client import LLMClientError
from app_backend.jobs import AssessmentBusyError, AssessmentIdentityConflictError, AssessmentResumeRunningError, JobManager, SHARING_CHANGED
from app_backend.maintenance import execute_cleanup
from app_backend.whisper_downloads import WhisperDownloadManager
from app_backend.whisper_transfer import WhisperTransfer
from app_backend.ollama_pulls import RECOMMENDED_OLLAMA_MODEL, local_ollama_pull_url, pull_ollama_model
from app_core.tutor_capabilities import local_tutor_enabled
from app_backend.support_bundle import (
    build_storage_summary,
    create_support_bundle as create_support_bundle_archive,
    support_bundle_path,
)
from app_core.diagnostics import collect_readiness, collect_startup_diagnostics
from app_core.runtime_providers import (
    default_base_url,
    default_connection_label,
    default_setup_base_url,
    normalize_provider,
    normalize_setup_provider_choice,
    provider_kind_from_choice,
    requires_api_key,
    runtime_base_url,
)
from app_core.runtime_resolver import active_connection, resolve_connection_runtime
from app_core.runtime_connections import apply_connection_test, connection_needs_no_secret, connection_test_identity, deserialize_connections
from app_core.services import (
    KeyStorageError,
    build_provider_connection,
    delete_provider_connection,
    download_whisper_model,
    discover_runtime_models,
    history_rows,
    hydrate_state_from_storage,
    load_report_payload,
    provider_choice_for_connection,
    retry_key_cleanup,
    save_provider_connection,
    save_state_preferences,
    advance_tutor_revision,
    tutor_preferences,
    load_workspace_prefs,
    save_workspace_prefs,
    sanitize_setup_base_url,
    set_default_provider_connection,
    test_runtime_connection,
    whisper_model_status,
)
from app_core.secret_store import delete_secret, get_secret, SessionSecretStore, SERVICE_NAME
from app_core.state import (
    build_default_state,
    DEFAULT_UI_LOCALE,
    DEFAULT_WHISPER_MODEL,
    SUPPORTED_UI_LOCALES,
    normalize_openrouter_app_title,
    normalize_openrouter_http_referer,
)
from app_core.bootstrap import PROJECT_ROOT, bootstrap_app_environment

CONTRACT_TAG = "contract"
PRODUCT_API_TAG = "product-api"
LOCAL_RUNTIME_TAG = "local-runtime"
LOCAL_SUPPORT_TAG = "local-support"
LOCAL_GUEST_ORIGIN_REGEX = r"^(https?://(localhost|127\.0\.0\.1)(:\d+)?|https://tauri\.localhost|tauri://localhost)$"

OPENAPI_TAGS = [
    {
        "name": CONTRACT_TAG,
        "description": "Phase-2 local desktop contract metadata for the shared frontend and launcher.",
    },
    {
        "name": PRODUCT_API_TAG,
        "description": "Canonical shared product endpoints that stay stable between local desktop and future hosted work.",
    },
    {
        "name": LOCAL_RUNTIME_TAG,
        "description": "Local-desktop runtime management endpoints for saved connections and whisper tooling.",
    },
    {
        "name": LOCAL_SUPPORT_TAG,
        "description": "Local-desktop support extensions that do not redefine the canonical product API.",
    },
]


def _load_persisted_state(runtime_config: BackendRuntimeConfig):
    bootstrap_app_environment(
        log_dir=runtime_config.app_data.reports_dir,
        app_data_dir=runtime_config.app_data.root,
        cache_dir=runtime_config.app_data.cache_root,
        whisper_cache_dir=runtime_config.app_data.whisper_cache_dir,
    )
    state = build_default_state()
    state.prefs.log_dir = str(runtime_config.app_data.reports_dir)
    state.prefs.whisper_cache_dir = str(runtime_config.app_data.whisper_cache_dir)
    return hydrate_state_from_storage(state)


def _http_error(status_code: int, code: ErrorCode, detail: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail=ErrorResponse(code=code, detail=detail).model_dump())


def _sharing_changed(route: dict) -> HTTPException:
    error = _http_error(409, ErrorCode.SHARING_CHANGED,
                        "Sharing destinations changed or were not confirmed. Review the current route and submit again.")
    if "tutor" in route:
        error.detail["tutor"] = route["tutor"]
    return error


def _serialize_diagnostics(state, *, include_runtime_health: bool = False) -> DiagnosticsResponse:
    items = collect_startup_diagnostics(state, include_runtime_health=include_runtime_health)
    return DiagnosticsResponse(
        items=[
            {
                "key": item.key,
                "status": item.status,
                "title_key": item.title_key,
                "detail_key": item.detail_key,
                "detail_args": item.detail_args,
            }
            for item in items
        ]
    )


def _saved_connection_api_key(connection) -> str:
    if connection_needs_no_secret(connection):
        return ""
    secret_ref = str(getattr(connection, "secret_ref", "") or "").strip()
    if not secret_ref:
        return ""
    if connection.provider_kind == "chatgpt":
        return cached_access_token(secret_ref)
    if connection.provider_kind in {"xai", "groq", "openrouter"}:
        return SessionSecretStore().get_secret(SERVICE_NAME, secret_ref) or str(get_secret(secret_ref) or "")
    return str(get_secret(secret_ref) or "").strip()


def _connection_secret_state(connection) -> ConnectionSecretState:
    if _saved_connection_api_key(connection):
        return ConnectionSecretState.PRESENT
    if str(connection.auth_mode or "").strip().lower() == "bearer" or requires_api_key(connection.provider_kind):
        return ConnectionSecretState.MISSING
    return ConnectionSecretState.ABSENT


def _serialize_connection(connection) -> RuntimeSettingsConnection:
    provider_choice = provider_choice_for_connection(connection)
    metadata = {key: value for key, value in (connection.provider_metadata or {}).items() if not key.startswith("_")}
    if connection.provider_kind == "chatgpt" and SessionSecretStore().get_secret(SERVICE_NAME, connection.secret_ref):
        metadata["persistent"] = False
    if normalize_provider(connection.provider_kind) == "openrouter":
        metadata["http_referer"] = normalize_openrouter_http_referer(metadata.get("http_referer"))
        metadata["app_title"] = normalize_openrouter_app_title(metadata.get("app_title"))
    saved_api_key = _saved_connection_api_key(connection)
    return RuntimeSettingsConnection(
        connection_id=connection.connection_id,
        provider_key=normalize_provider(connection.provider_kind),
        provider_choice=provider_choice,
        provider_label=default_connection_label(provider_choice),
        label=connection.label,
        model=connection.default_model,
        base_url=connection.base_url,
        is_default=bool(connection.is_default),
        is_local=bool(connection.is_local),
        requires_api_key=requires_api_key(connection.provider_kind),
        has_api_key=bool(saved_api_key),
        secret_state=_connection_secret_state(connection),
        last_test_status=connection.last_test_status,
        last_tested_at=connection.last_tested_at,
        openrouter_http_referer=str(metadata.get("http_referer") or ""),
        openrouter_app_title=str(metadata.get("app_title") or ""),
        provider_metadata=metadata,
    )


def _check_tutor_revision(expected: int | None, revision: int) -> None:
    if expected is not None and expected != revision:
        raise _http_error(409, ErrorCode.CONFIG, "Tutor settings changed. Check again before saving.")


def _build_runtime_settings_response(state) -> RuntimeSettingsResponse:
    return RuntimeSettingsResponse(
        key_cleanup_pending=bool(load_workspace_prefs(state.prefs.log_dir).get("pending_key_cleanup")),
        tutor_intent=state.prefs.tutor_intent,
        tutor_revision=state.prefs.tutor_revision,
        ui_locale=str(state.prefs.ui_locale or ""),
        whisper_model=str(state.prefs.whisper_model or ""),
        active_connection_id=str(state.prefs.active_connection_id or ""),
        connections=[_serialize_connection(connection) for connection in list(state.prefs.connections or [])],
    )


def _runtime_settings_provider_identity(provider_choice: str, base_url: str) -> tuple[str, str]:
    normalized_choice = normalize_setup_provider_choice(provider_choice)
    provider_kind = provider_kind_from_choice(normalized_choice)
    sanitized_base_url = sanitize_setup_base_url(normalized_choice, base_url)
    resolved_base_url = str(
        sanitized_base_url or default_setup_base_url(normalized_choice) or default_base_url(provider_kind)
    ).strip()
    return normalized_choice, resolved_base_url.rstrip("/")


def _find_runtime_settings_connection(state, connection_id: str):
    resolved_connection_id = str(connection_id or "").strip()
    if not resolved_connection_id:
        return None
    return next(
        (
            item
            for item in list(state.prefs.connections or [])
            if item.connection_id == resolved_connection_id
        ),
        None,
    )


def _runtime_settings_draft_matches_existing(state, draft, existing_connection) -> bool:
    provider_choice = str(
        draft.provider_choice or provider_choice_for_connection(existing_connection, state.prefs.provider)
    ).strip()
    existing_identity = _runtime_settings_provider_identity(
        provider_choice_for_connection(existing_connection, state.prefs.provider),
        existing_connection.base_url,
    )
    draft_identity = _runtime_settings_provider_identity(provider_choice, str(draft.base_url or ""))
    return existing_identity == draft_identity


def _runtime_settings_test_connection_secret(state, draft) -> str:
    if provider_kind_from_choice(draft.provider_choice) == "chatgpt":
        connection = _find_runtime_settings_connection(state, draft.connection_id)
        if connection is None or connection.provider_kind != "chatgpt" or not _runtime_settings_draft_matches_existing(state, draft, connection):
            raise ChatGPTAuthError("Sign in with ChatGPT before testing this connection.")
        if draft.model not in {m['slug'] for m in connection.provider_metadata.get('models', [])}:
            raise ChatGPTAuthError("Choose an available ChatGPT model.")
        return access_token(connection.secret_ref)
    api_key = str(draft.api_key or "").strip()
    if api_key:
        return api_key
    existing_connection = _find_runtime_settings_connection(
        state,
        str(draft.connection_id or "").strip(),
    )
    if existing_connection is None:
        return ""
    if not _runtime_settings_draft_matches_existing(state, draft, existing_connection):
        return ""
    return _saved_connection_api_key(existing_connection)


def _save_runtime_settings(state, request: RuntimeSettingsSaveRequest):
    state.prefs.ui_locale = str(request.ui_locale or state.prefs.ui_locale or "").strip() or state.prefs.ui_locale
    state.prefs.whisper_model = DEFAULT_WHISPER_MODEL

    existing_connection = _find_runtime_settings_connection(
        state,
        str(request.connection.connection_id or "").strip(),
    )
    draft = request.connection
    if provider_kind_from_choice(draft.provider_choice) == "chatgpt" or (existing_connection and existing_connection.provider_kind == "chatgpt"):
        if (existing_connection is None or existing_connection.provider_kind != "chatgpt"
            or provider_kind_from_choice(draft.provider_choice) != "chatgpt" or draft.api_key or request.clear_saved_secret
            or draft.model != existing_connection.default_model
            or not _runtime_settings_draft_matches_existing(state, draft, existing_connection)):
            raise ChatGPTAuthError("Manage this account through Continue with ChatGPT.")
        # The normal Save action may update locale/Whisper, never replace account credentials.
        apply_connection_test(existing_connection, existing_connection,
                              status=request.last_test_status, tested_at=request.last_tested_at)
        save_state_preferences(state, persist_draft=False)
        return existing_connection
    provider_choice = str(draft.provider_choice or provider_choice_for_connection(existing_connection, state.prefs.provider)).strip()
    if not provider_choice:
        raise ValueError("Choose a provider before saving the runtime settings.")
    # Reject before any stored credential below is deleted or replaced.
    if not str(draft.model or "").strip():
        raise ValueError("Choose a provider model before saving.")

    api_key = str(draft.api_key or "").strip()
    preserve_existing_secret = False
    if not api_key and existing_connection is not None and not request.clear_saved_secret:
        existing_identity = _runtime_settings_provider_identity(
            provider_choice_for_connection(existing_connection, state.prefs.provider),
            existing_connection.base_url,
        )
        draft_identity = _runtime_settings_provider_identity(provider_choice, str(draft.base_url or ""))
        preserve_existing_secret = existing_identity == draft_identity

    if preserve_existing_secret and existing_connection is not None:
        api_key = _saved_connection_api_key(existing_connection)

    connection = build_provider_connection(
        provider_choice=provider_choice,
        label=str(draft.label or "").strip(),
        model=str(draft.model or "").strip(),
        base_url=str(draft.base_url or "").strip(),
        api_key=api_key,
        openrouter_http_referer=str(draft.openrouter_http_referer or "").strip(),
        openrouter_app_title=str(draft.openrouter_app_title or "").strip(),
        existing_connection=replace(existing_connection) if existing_connection else None,
    )
    credential_changed = not preserve_existing_secret
    # Keep managed access. Sign-in alone cannot verify subsequent manual changes.
    if (existing_connection and connection.provider_metadata.get("auth") == "openrouter-pkce"
            and (credential_changed or connection_test_identity(existing_connection) != connection_test_identity(connection))):
        connection.provider_metadata["needs_test"] = True
    apply_connection_test(existing_connection, connection, credential_changed=credential_changed,
                          status=request.last_test_status, tested_at=request.last_tested_at)
    save_provider_connection(
        state,
        connection,
        api_key=api_key,
        persist_draft=False,
        keep_active=request.keep_active,
        credential_changed=credential_changed,
    )
    return connection


def _assessment_request_with_saved_runtime_secret(
    state,
    request: AssessmentCreateRequest,
) -> AssessmentCreateRequest:
    if normalize_provider(request.provider) in {"chatgpt", "xai", "groq"}:
        request = request.model_copy(update={"provider": normalize_provider(request.provider)})
    if request.provider == "chatgpt":
        connection = active_connection(state.prefs)
        if connection is None or connection.provider_kind != "chatgpt":
            raise ChatGPTAuthError("Select a saved ChatGPT connection first.")
        if request.llm_model not in {m['slug'] for m in connection.provider_metadata.get('models', [])}:
            raise ChatGPTAuthError("Choose an available ChatGPT model in settings.")
        return request.model_copy(update={"llm_api_key": access_token(connection.secret_ref), "llm_base_url": "https://api.openai.com/v1"})
    if request.provider in {"xai", "groq"}:
        runtime_base_url(request.provider, request.llm_base_url)
    if str(request.llm_api_key or "").strip():
        return request
    connection = active_connection(state.prefs)
    if connection is None:
        return request
    runtime_state = resolve_connection_runtime(connection)
    if normalize_provider(request.provider) != runtime_state.provider:
        return request
    request_base_url = str(request.llm_base_url or "").strip().rstrip("/")
    runtime_base = str(runtime_state.base_url or "").strip().rstrip("/")
    if request_base_url and runtime_base and request_base_url != runtime_base:
        return request

    updates: dict[str, Any] = {}
    if runtime_state.api_key:
        updates["llm_api_key"] = runtime_state.api_key
    if not str(request.llm_base_url or "").strip() and runtime_state.base_url:
        updates["llm_base_url"] = runtime_state.base_url
    if runtime_state.provider == "openrouter":
        if not str(request.openrouter_http_referer or "").strip():
            updates["openrouter_http_referer"] = runtime_state.extra_headers.get("HTTP-Referer", "")
        if not str(request.openrouter_app_title or "").strip():
            updates["openrouter_app_title"] = runtime_state.extra_headers.get("X-Title", "")
    return request.model_copy(update=updates) if updates else request


def _find_history_payload(session_id: str, reports_dir: Path) -> dict[str, Any] | None:
    history_path = reports_dir / "history.csv"
    if not history_path.exists():
        return None
    try:
        with history_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("session_id") or "").strip() != session_id:
                    continue
                payload = load_report_payload(row.get("report_path") or "")
                if payload is not None:
                    return payload
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    return None


def _sample_items() -> list[SampleItem]:
    root = PROJECT_ROOT / "samples" / "cefr"
    items: list[SampleItem] = []
    if not root.exists():
        return items
    for language_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for cefr_dir in sorted(path for path in language_dir.iterdir() if path.is_dir()):
            for audio_file in sorted(path for path in cefr_dir.iterdir() if path.is_file()):
                items.append(
                    SampleItem(
                        sample_id=f"{language_dir.name}_{cefr_dir.name}_{audio_file.stem}",
                        language=language_dir.name,
                        cefr=cefr_dir.name,
                        title=audio_file.stem.replace("_", " "),
                        path=str(audio_file.resolve()),
                    )
                )
    return items


# An absent header preserves legacy clients. Online transcription needs separate approval.
AudioRoute = Annotated[Literal["local", "defer"] | None, Header(alias="X-Vostavo-Audio-Route")]
AudioPreview = Annotated[Literal["local", "defer", "online"] | None, Header(alias="X-Vostavo-Audio-Route")]


def create_app(config: BackendRuntimeConfig | None = None) -> FastAPI:
    runtime_config = config or build_backend_runtime_config()
    started_at = datetime.now(UTC)
    job_manager = JobManager(runtime_config)
    upload_slots = asyncio.Semaphore(2)
    
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        transfer.recover()
        write_backend_state(runtime_config, pid=os.getpid())
        try:
            yield
        finally:
            app.state.chatgpt_auth.close()
            app.state.openrouter_auth.close()
            app.state.transcriptions.shutdown()
            app.state.job_manager.shutdown()
            clear_backend_state(
                runtime_config.app_data.reports_dir,
                app_data_dir=runtime_config.app_data.root,
                cache_dir=runtime_config.app_data.cache_root,
            )

    app = FastAPI(
        title="Vostavo Local Backend",
        version="0.1.0",
        lifespan=_lifespan,
        docs_url=None if os.environ.get("VOSTAVO_SESSION_TOKEN") else "/docs",
        redoc_url=None if os.environ.get("VOSTAVO_SESSION_TOKEN") else "/redoc",
        openapi_url=None if os.environ.get("VOSTAVO_SESSION_TOKEN") else "/openapi.json",
        openapi_tags=OPENAPI_TAGS,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOCAL_GUEST_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.runtime_config = runtime_config
    app.state.started_at = started_at
    app.state.job_manager = job_manager
    # Resolve download_whisper_model at call time so tests can patch the module attribute.
    whisper_downloads = WhisperDownloadManager(
        lambda model_size, progress_callback: download_whisper_model(model_size, progress_callback=progress_callback)
    )
    transfer = WhisperTransfer(runtime_config.app_data.root, runtime_config.app_data.whisper_cache_dir)
    app.state.whisper_downloads = whisper_downloads
    def _whisper_download_active(download: WhisperModelDownloadState | None = None) -> bool:
        current = download if download is not None else whisper_downloads.status(DEFAULT_WHISPER_MODEL)
        active = current is not None and current.status in {JobStatus.QUEUED, JobStatus.RUNNING}
        if active and whisper_model_status(DEFAULT_WHISPER_MODEL).get("cached"):
            whisper_downloads.complete_cached(DEFAULT_WHISPER_MODEL)
            return False
        return active

    def saved_ollama_pull_destination() -> str:
        state = _load_persisted_state(runtime_config)
        connection = active_connection(state.prefs)
        if not connection or not connection.is_local or connection.provider_kind != "ollama":
            raise ValueError("Save an Ollama connection before downloading its model.")
        return local_ollama_pull_url(connection.base_url)

    def pull_recommended_ollama(destination: str, progress_callback) -> None:
        # The queued job owns this already-validated destination even if Setup
        # saves a different active connection before the worker starts.
        pull_ollama_model(RECOMMENDED_OLLAMA_MODEL, base_url=destination, progress_callback=progress_callback)

    ollama_downloads = WhisperDownloadManager(pull_recommended_ollama)
    app.state.ollama_downloads = ollama_downloads
    from app_backend.journal_routes import install_journal_routes
    install_journal_routes(app, runtime_config)
    install_chatgpt_routes(app, runtime_config, _load_persisted_state)
    from app_backend.cloud_routes import install_cloud_routes
    install_cloud_routes(app, runtime_config, _load_persisted_state)

    @app.exception_handler(ChatGPTAuthError)
    async def chatgpt_error(_request: Request, exc: ChatGPTAuthError):
        return JSONResponse(status_code=400, content={"detail": {"code": "configuration_error", "detail": str(exc)}})

    @app.middleware("http")
    async def local_origin_guard(request: Request, call_next):
        origin = request.headers.get("origin")
        # CORS alone does not reject cross-origin writes. Reject them before dispatch.
        if origin and request.method != "OPTIONS" and not re.fullmatch(LOCAL_GUEST_ORIGIN_REGEX, origin):
            return JSONResponse(status_code=403, content={"detail": {"code": "configuration_error", "detail": "Use the local Vostavo app."}})
        return await call_next(request)

    from app_backend.desktop_session import install_desktop_session, TOKEN_ENV, MEDIA_TOKEN_ENV
    install_desktop_session(app, os.environ.get(TOKEN_ENV, ""), runtime_config.port, os.environ.get(MEDIA_TOKEN_ENV, ""))

    @app.get("/v1/contract", response_model=LocalApiContractResponse, tags=[CONTRACT_TAG])
    def contract() -> LocalApiContractResponse:
        return LocalApiContractResponse(
            product_routes=list(CANONICAL_PRODUCT_API_ROUTES),
            local_support_routes=list(LOCAL_SUPPORT_API_ROUTES),
            local_runtime_routes=list(LOCAL_RUNTIME_MANAGEMENT_ROUTES),
        )

    @app.get("/v1/health", response_model=HealthResponse, tags=[PRODUCT_API_TAG])
    def health() -> HealthResponse:
        uptime = (datetime.now(UTC) - app.state.started_at).total_seconds()
        return HealthResponse(
            app_data_root=str(runtime_config.app_data.root),
            uptime_sec=uptime,
        )

    @app.get("/v1/diagnostics", response_model=DiagnosticsResponse, tags=[PRODUCT_API_TAG])
    def diagnostics() -> DiagnosticsResponse:
        state = _load_persisted_state(runtime_config)
        response = _serialize_diagnostics(state)
        if _whisper_download_active():
            for item in response.items:
                if item.key == "whisper":
                    item.status = "warning"
                    item.detail_key = "diagnostics.whisper_warning_detail"
                    item.detail_args = {"model": DEFAULT_WHISPER_MODEL}
        return response

    @app.get("/v1/readiness", response_model=ReadinessResponse, tags=[PRODUCT_API_TAG])
    def readiness(feedback_mode: str | None = None) -> ReadinessResponse:
        from app_core.cloud_policy import read_settings
        with PREFERENCES_LOCK:
            state = _load_persisted_state(runtime_config)
            settings = read_settings(runtime_config.app_data.root)
        # A caller can preview either mode without changing the saved choice.
        local = state.prefs.tutor_intent == "local" if feedback_mode is None else feedback_mode == "chatgpt_handoff"
        response = collect_readiness(state, runtime_config.app_data, chatgpt_handoff=local, settings=settings)
        if _whisper_download_active():
            for check in response.checks:
                if check.key == "speech_recognition" and check.detail_args.get("provider") == "local":
                    check.state = "needs_setup"
                    check.reason = "model_not_cached"
                    response.ready = False
        return response

    @app.get("/v1/runtime", response_model=RuntimeResponse, tags=[PRODUCT_API_TAG])
    def runtime() -> RuntimeResponse:
        state = _load_persisted_state(runtime_config)
        connection = active_connection(state.prefs)
        if connection is None:
            return RuntimeResponse(configured=False)
        runtime_state = resolve_connection_runtime(connection)
        return RuntimeResponse(
            configured=bool(runtime_state.model),
            provider=runtime_state.provider,
            model=runtime_state.model,
            base_url=runtime_state.base_url,
            requires_api_key=requires_api_key(runtime_state.provider),
            has_api_key=bool(runtime_state.api_key),
        )

    @app.get("/v1/runtime/settings", response_model=RuntimeSettingsResponse, tags=[LOCAL_RUNTIME_TAG])
    @synchronized_preferences
    def runtime_settings() -> RuntimeSettingsResponse:
        state = _load_persisted_state(runtime_config)
        from app_core.cloud_policy import read_settings
        cloud = read_settings(runtime_config.app_data.root)
        return _build_runtime_settings_response(state).model_copy(update={"asr_provider": cloud.asr_provider, "asr_model": cloud.asr_model})

    @app.post("/v1/runtime/settings/retry-key-cleanup", response_model=RuntimeSettingsResponse, tags=[LOCAL_RUNTIME_TAG])
    @synchronized_preferences
    def retry_cleanup() -> RuntimeSettingsResponse:
        retry_key_cleanup(runtime_config.app_data.reports_dir)
        return _build_runtime_settings_response(_load_persisted_state(runtime_config))

    @app.put("/v1/runtime/settings", response_model=RuntimeSettingsResponse, tags=[LOCAL_RUNTIME_TAG])
    @synchronized_preferences
    def save_runtime_settings(request: RuntimeSettingsSaveRequest) -> RuntimeSettingsResponse:
        state = _load_persisted_state(runtime_config)
        _check_tutor_revision(request.expected_revision, state.prefs.tutor_revision)
        from app_core.cloud_policy import read_settings
        mode = read_settings(runtime_config.app_data.root).openrouter_modes.get(request.connection.connection_id)
        if mode == "free" and (not request.connection.model.endswith(":free") or request.connection.model.startswith("openrouter/")):
            raise _http_error(400, ErrorCode.CONFIG, "Select an explicit :free model or change this connection's access policy first.")
        try:
            _save_runtime_settings(state, request)
        except KeyStorageError as exc:
            raise _http_error(400, ErrorCode.STORAGE, str(exc)) from exc
        except ValueError as exc:
            raise _http_error(400, ErrorCode.VALIDATION, str(exc)) from exc
        return _build_runtime_settings_response(state)

    @app.patch("/v1/runtime/preferences", response_model=RuntimePreferencesResponse, tags=[LOCAL_RUNTIME_TAG])
    @synchronized_preferences
    def save_runtime_preferences(request: RuntimePreferencesPatchRequest) -> RuntimePreferencesResponse:
        changes = request.model_dump(exclude_none=True, exclude={"expected_revision"})
        if not changes:
            raise _http_error(400, ErrorCode.VALIDATION, "Choose a preference to save.")
        if "ui_locale" in changes and changes["ui_locale"] not in SUPPORTED_UI_LOCALES:
            raise _http_error(400, ErrorCode.VALIDATION, "Choose a supported UI language.")
        prefs = load_workspace_prefs(runtime_config.app_data.reports_dir)
        intent, revision = tutor_preferences(prefs)
        _check_tutor_revision(request.expected_revision, revision)
        if request.tutor_intent is not None and request.tutor_intent != intent:
            advance_tutor_revision(prefs)
        prefs.update(changes)
        prefs["whisper_model"] = DEFAULT_WHISPER_MODEL
        save_workspace_prefs(runtime_config.app_data.reports_dir, prefs)
        intent, revision = tutor_preferences(prefs)
        return RuntimePreferencesResponse(
            tutor_intent=intent,
            tutor_revision=revision,
            ui_locale=str(prefs.get("ui_locale") or DEFAULT_UI_LOCALE),
            whisper_model=str(prefs.get("whisper_model") or DEFAULT_WHISPER_MODEL),
        )

    @app.post("/v1/runtime/settings/test-connection", response_model=RuntimeConnectionTestResponse, tags=[LOCAL_RUNTIME_TAG])
    def runtime_settings_test_connection(request: RuntimeConnectionTestRequest) -> RuntimeConnectionTestResponse:
        state = _load_persisted_state(runtime_config)
        draft = request.connection
        api_key = ""
        try:
            from app_core.cloud_policy import read_settings
            if read_settings(runtime_config.app_data.root).openrouter_modes.get(draft.connection_id):
                if draft.provider_choice != "openrouter" or draft.base_url.rstrip("/") != "https://openrouter.ai/api/v1":
                    raise ValueError("Managed OpenRouter access requires its fixed provider endpoint.")
            api_key = _runtime_settings_test_connection_secret(state, draft)
            from app_core.openrouter_cloud import probe_policy
            with probe_policy(runtime_config.app_data.root, draft.connection_id, draft.model, api_key):
                provider_choice = str(draft.provider_choice or "").strip()
                common = {
                    "provider": provider_choice,
                    "provider_choice": provider_choice,
                    "base_url": str(draft.base_url or "").strip(),
                    "api_key": api_key,
                    "openrouter_http_referer": str(draft.openrouter_http_referer or "").strip(),
                    "openrouter_app_title": str(draft.openrouter_app_title or "").strip(),
                }
                if request.discover_only:
                    if provider_choice not in {"ollama_local", "lmstudio_local"}:
                        raise ValueError("Choose a local provider to detect models.")
                    result = discover_runtime_models(**common, timeout_sec=3.0)
                else:
                    result = test_runtime_connection(**common, model=str(draft.model or "").strip())
        except ValueError as exc:
            raise _http_error(400, ErrorCode.VALIDATION, str(exc)) from exc
        except OSError as exc:
            raise _http_error(500, ErrorCode.RUNTIME, str(exc)) from exc
        except LLMClientError as exc:
            detail = str(exc)
            if api_key:
                detail = detail.replace(api_key, "[redacted]")
            raise _http_error(502, ErrorCode.RUNTIME, detail[:2048]) from exc
        tested_at = str((result.get("test_payload") or {}).get("tested_at") or "")
        content_preview = str((result.get("test_payload") or {}).get("content_preview") or "")
        return RuntimeConnectionTestResponse(
            provider=str(result.get("provider") or ""),
            base_url=str(result.get("base_url") or ""),
            service_base_url=str(result.get("service_base_url") or ""),
            health_endpoint=str(result.get("health_endpoint") or ""),
            discovered_models=[str(item) for item in list(result.get("models") or []) if str(item).strip()],
            tested_at=tested_at,
            content_preview=content_preview,
            output_cutoff=bool((result.get("test_payload") or {}).get("output_cutoff")),
        )

    @app.post(
        "/v1/runtime/settings/connections/{connection_id}/default",
        response_model=RuntimeSettingsResponse,
        tags=[LOCAL_RUNTIME_TAG],
    )
    @synchronized_preferences
    def runtime_settings_set_default(connection_id: str) -> RuntimeSettingsResponse:
        state = _load_persisted_state(runtime_config)
        if not set_default_provider_connection(state, connection_id, persist_draft=False):
            raise _http_error(404, ErrorCode.VALIDATION, f"Runtime connection {connection_id} does not exist.")
        return _build_runtime_settings_response(state)

    @app.delete(
        "/v1/runtime/settings/connections/{connection_id}",
        response_model=RuntimeSettingsResponse,
        tags=[LOCAL_RUNTIME_TAG],
    )
    @synchronized_preferences
    def runtime_settings_delete(connection_id: str) -> RuntimeSettingsResponse:
        state = _load_persisted_state(runtime_config)
        connection = _find_runtime_settings_connection(state, connection_id)
        if connection and connection.provider_kind == "chatgpt":
            raise ChatGPTAuthError("Use the ChatGPT Disconnect button to revoke this account.")
        if not delete_provider_connection(state, connection_id, persist_draft=False):
            raise _http_error(404, ErrorCode.VALIDATION, f"Runtime connection {connection_id} does not exist.")
        return _build_runtime_settings_response(state)

    def _whisper_status_response(
        model_size: str, download: WhisperModelDownloadState | None
    ) -> WhisperModelStatusResponse:
        status = whisper_model_status(model_size)
        cached = bool(status.get("cached"))
        if cached:
            download = whisper_downloads.complete_cached(model_size)
        try:
            disk = model_download_disk_space()
        except OSError:
            disk = {}
        return WhisperModelStatusResponse(
            model=str(status.get("model") or model_size),
            repo_id=str(status.get("repo_id") or ""),
            cached=cached,
            cached_path=str(status.get("cached_path") or "") if cached else "",
            recommended=bool(status.get("recommended")),
            recommendation_reason=str(status.get("recommendation_reason") or ""),
            disk_available_bytes=disk.get("available_bytes"),
            disk_download_bytes=disk.get("download_bytes", 0),
            disk_required_bytes=disk.get("required_bytes", 0),
            download=download,
        )

    @app.get("/v1/runtime/whisper-models/{model_size}", response_model=WhisperModelStatusResponse, tags=[LOCAL_RUNTIME_TAG])
    def runtime_whisper_model_status(model_size: str) -> WhisperModelStatusResponse:
        normalized = str(model_size or "").strip()
        if normalized not in KNOWN_WHISPER_MODELS:
            raise _http_error(400, ErrorCode.VALIDATION, "Only large-v3-turbo is available for local speech recognition.")
        return _whisper_status_response(normalized, whisper_downloads.status(normalized))

    @app.post(
        "/v1/runtime/whisper-models/{model_size}/download",
        response_model=WhisperModelStatusResponse,
        status_code=202,
        tags=[LOCAL_RUNTIME_TAG],
    )
    def runtime_whisper_model_download(model_size: str, cancellable: bool = False) -> WhisperModelStatusResponse:
        """Start (or join) a background download; poll the model status route for progress."""
        normalized = str(model_size or "").strip()
        if normalized not in KNOWN_WHISPER_MODELS:
            raise _http_error(400, ErrorCode.VALIDATION, "Only large-v3-turbo is available for local speech recognition.")
        if whisper_model_status(normalized).get("cached"):
            return _whisper_status_response(normalized, whisper_downloads.complete_cached(normalized))
        download = transfer.download if cancellable or transfer.needs_repair(normalized) else None
        job = whisper_downloads.start(normalized, download=download)
        return _whisper_status_response(normalized, job)

    @app.post("/v1/runtime/whisper-models/{model_size}/cancel", tags=[LOCAL_RUNTIME_TAG])
    def cancel_whisper_download(model_size: str) -> WhisperModelStatusResponse:
        if model_size not in KNOWN_WHISPER_MODELS:
            raise _http_error(400, ErrorCode.VALIDATION, "Unknown transcription model.")
        return _whisper_status_response(model_size, whisper_downloads.cancel(model_size))

    @app.get("/v1/runtime/ollama-model", response_model=OllamaModelPullResponse, tags=[LOCAL_RUNTIME_TAG])
    def runtime_ollama_model_status() -> OllamaModelPullResponse:
        if not local_tutor_enabled():
            return OllamaModelPullResponse()
        try:
            destination = saved_ollama_pull_destination()
        except ValueError:
            return OllamaModelPullResponse()
        return OllamaModelPullResponse(destination=destination, download=ollama_downloads.status(destination))

    @app.post("/v1/runtime/ollama-model/pull", response_model=OllamaModelPullResponse, status_code=202, tags=[LOCAL_RUNTIME_TAG])
    def runtime_ollama_model_pull() -> OllamaModelPullResponse:
        if not local_tutor_enabled():
            raise _http_error(400, ErrorCode.VALIDATION, "Local Tutor downloads are unavailable in this version.")
        try:
            destination = saved_ollama_pull_destination()
        except ValueError:
            raise _http_error(400, ErrorCode.VALIDATION, "Save an Ollama connection with a local address before downloading its model.") from None
        return OllamaModelPullResponse(destination=destination, download=ollama_downloads.start(destination))

    @app.get("/v1/maintenance/storage", response_model=MaintenanceStorageResponse, tags=[LOCAL_SUPPORT_TAG])
    def maintenance_storage() -> MaintenanceStorageResponse:
        return build_storage_summary(runtime_config)

    @app.post("/v1/maintenance/cleanup", response_model=MaintenanceCleanupResponse, tags=[LOCAL_SUPPORT_TAG])
    def maintenance_cleanup(request: MaintenanceCleanupRequest) -> MaintenanceCleanupResponse:
        return execute_cleanup(
            runtime_config,
            request.target,
            dry_run=request.dry_run,
        )

    @app.post("/v1/support-bundles", response_model=SupportBundleCreateResponse, tags=[LOCAL_SUPPORT_TAG])
    def create_support_bundle(request: SupportBundleCreateRequest) -> SupportBundleCreateResponse:
        try:
            if request.include_runtime_health:
                state = _load_persisted_state(runtime_config)
                diagnostics = _serialize_diagnostics(state, include_runtime_health=True)
                request = request.model_copy(
                    update={
                        "client_diagnostics": [
                            *list(request.client_diagnostics or []),
                            *[item.model_dump(mode="json") for item in diagnostics.items],
                        ]
                    }
                )
            return create_support_bundle_archive(runtime_config, request)
        except OSError as exc:
            raise _http_error(500, ErrorCode.STORAGE, str(exc)) from exc

    @app.get("/v1/support-bundles/{bundle_id}", tags=[LOCAL_SUPPORT_TAG])
    def download_support_bundle(bundle_id: str) -> FileResponse:
        try:
            bundle_path = support_bundle_path(runtime_config, bundle_id)
        except ValueError as exc:
            raise _http_error(400, ErrorCode.VALIDATION, str(exc)) from exc
        if not bundle_path.exists():
            raise _http_error(404, ErrorCode.VALIDATION, f"Support bundle {bundle_id} does not exist.")
        return FileResponse(bundle_path, media_type="application/zip", filename=bundle_path.name)

    @app.get("/v1/uploads/limits", tags=[PRODUCT_API_TAG])
    def current_upload_limits() -> dict[str, int]:
        return upload_limits(runtime_config.app_data.uploads_dir)

    @app.get("/v1/uploads/by-request/{request_id}", response_model=UploadRequestLookupResponse, tags=[PRODUCT_API_TAG])
    def upload_by_request(request_id: str, sha256: str, original_name: str) -> UploadRequestLookupResponse:
        audio_id = app.state.job_manager.lookup_upload_request(request_id, sha256=sha256, original_name=original_name)
        if not audio_id:
            raise _http_error(404, ErrorCode.VALIDATION, "Upload request is not retained.")
        return UploadRequestLookupResponse(audio_id=audio_id)

    @app.post("/v1/uploads", response_model=UploadResponse, tags=[PRODUCT_API_TAG])
    async def upload_audio(request: Request) -> UploadResponse:
        if upload_slots.locked():
            raise _http_error(429, ErrorCode.RUNTIME, "Two uploads are already in progress. Wait and retry.")
        await upload_slots.acquire()
        form = None
        try:
            request_id = request.headers.get("x-upload-request-id", "")
            replay = await run_in_threadpool(app.state.job_manager.has_saved_upload_request, request_id)
            form, file = await parse_upload(request, runtime_config.app_data.uploads_dir, replay=replay)
            return await run_in_threadpool(app.state.job_manager.register_upload_stream,
                                          source=file.file, filename=file.filename or "audio.wav",
                                          request_id=request_id, content_type=file.content_type or "")
        except UploadRejected as exc:
            raise _http_error(exc.status, ErrorCode(exc.code), exc.message) from exc
        except MultiPartException as exc:
            raise _http_error(400, ErrorCode.VALIDATION, exc.message) from exc
        except ClientDisconnect as exc:
            raise _http_error(499, ErrorCode.CANCELLATION, "Upload cancelled by the client.") from exc
        except OSError as exc:
            raise _http_error(507, ErrorCode.STORAGE, "Unable to save audio. Check free disk space and retry.") from exc
        finally:
            try:
                if form is not None:
                    await form.close()
            finally:
                upload_slots.release()

    @synchronized_preferences
    def committed_account_key(snapshot):
        # A running job keeps its destination, but a key replacement rotates the slot.
        from app_core.cloud_policy import CloudPolicyError
        prefs = load_workspace_prefs(runtime_config.app_data.reports_dir)
        accounts = deserialize_connections(prefs.get("connections"))
        current = next((item for item in accounts if item.connection_id == snapshot.connection_id), None)
        provider = snapshot.provider_kind
        if (not current or current.provider_kind != provider
                or runtime_base_url(provider, current.base_url) != runtime_base_url(provider, snapshot.base_url)):
            raise CloudPolicyError(SHARING_CHANGED)
        return _saved_connection_api_key(current)

    def route_settings(audio_route):
        from app_core.cloud_policy import read_settings
        settings = read_settings(runtime_config.app_data.root)
        return settings.model_copy(update={"asr_provider": "local"}) if audio_route is not None else settings

    @app.post("/v1/assessment-route", tags=[PRODUCT_API_TAG])
    def sharing_route(selection: dict, audio_route: AudioPreview = None):
        if audio_route == "online":
            return dict(version=1, available=False, reason="online_unavailable", fingerprint="",
                        audio=None, analysis=None, fallback=None)
        from app_backend.sharing import assessment_route
        from app_core.cloud_policy import SpendingLedger
        with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            root = runtime_config.app_data.root
            return assessment_route(_load_persisted_state(runtime_config), route_settings(audio_route), selection,
                                    ledger=SpendingLedger(root))

    def history_payload(session_id):
        return _find_history_payload(session_id, runtime_config.app_data.reports_dir) or app.state.journal.archived_payload(session_id)

    def take_route(selection=None, audio_route="local"):
        from app_backend.sharing import assessment_route
        from app_backend.take_request import PreviewLedger
        return assessment_route(_load_persisted_state(runtime_config), route_settings(audio_route), selection or {},
                                ledger=PreviewLedger(runtime_config.app_data.root))

    from app_backend.take_request import install_take_feedback
    def approval_account(connection_id):
        account = next((item for item in _load_persisted_state(runtime_config).prefs.connections
                        if item.connection_id == connection_id), None)
        return (account, _saved_connection_api_key(account)) if account else (None, '')

    def take_cloud_runtime(verify_route):
        from app_backend.cloud_runtime import CloudRuntime
        return CloudRuntime(runtime_config.app_data.root, _load_persisted_state(runtime_config),
                            committed_account_key, settings=route_settings('local'), verify_route=verify_route)

    install_take_feedback(app, take_route, lambda: resolve_connection_runtime(
        active_connection(_load_persisted_state(runtime_config).prefs)), history_payload,
        approval_account, take_cloud_runtime)

    @app.get("/v1/runtime/sharing", tags=[PRODUCT_API_TAG])
    def current_sharing_route(audio_route: AudioPreview = None):
        return sharing_route({}, audio_route)

    @app.get("/v1/assessments/by-request/{request_id}", response_model=AssessmentRequestLookupResponse, tags=[PRODUCT_API_TAG])
    def assessment_by_request(request_id: str, audio_id: str, speaker_id: str,
                              sharing_fingerprint: str) -> AssessmentRequestLookupResponse:
        found = app.state.job_manager.lookup_assessment_request(
            request_id, audio_id=audio_id, speaker_id=speaker_id, sharing_fingerprint=sharing_fingerprint)
        if found is None:
            raise _http_error(404, ErrorCode.VALIDATION, "Assessment request is not retained.")
        return AssessmentRequestLookupResponse(
            assessment_id=str(found["assessment_id"]), status=found["status"], report_id=found["report_id"],
        )

    @app.get("/v1/assessments/{assessment_id}/resume-route", tags=[PRODUCT_API_TAG])
    def assessment_resume_route(assessment_id: str, audio_route: AudioPreview = None):
        from app_backend.jobs import _read_json, _job_file
        with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            prior = _read_json(_job_file(runtime_config.jobs_dir, assessment_id))
            if not prior:
                raise _http_error(404, ErrorCode.VALIDATION, "Recovery data is no longer retained.")
            # ASR cache identity belongs to the retained recording. A resume
            # keeps that model while analysis/fallback use current preferences.
            return sharing_route({'whisper': prior['request']['whisper']}, audio_route)

    @app.get("/v1/history/{session_id}/resume-route", tags=[PRODUCT_API_TAG])
    def history_resume_route(session_id: str, audio_route: AudioPreview = None):
        from app_backend.jobs import _read_json
        for path in runtime_config.jobs_dir.glob("*.json"):
            prior = _read_json(path)
            if ((prior.get('payload') or {}).get('report') or {}).get('session_id') == session_id:
                return assessment_resume_route(prior['assessment_id'], audio_route)
        raise _http_error(404, ErrorCode.VALIDATION, "Recovery data is no longer retained.")

    @app.get("/v1/history/{session_id}/resume-request/{request_id}",
             response_model=AssessmentRequestLookupResponse, tags=[PRODUCT_API_TAG])
    def history_resume_request(session_id: str, request_id: str,
                               sharing_fingerprint: str) -> AssessmentRequestLookupResponse:
        from app_backend.jobs import _read_json
        retained = False
        for path in runtime_config.jobs_dir.glob("*.json"):
            prior = _read_json(path)
            report = (prior.get("payload") or {}).get("report") or {}
            if report.get("session_id") != session_id:
                continue
            retained = True
            saved_request = prior.get("request") or {}
            found = app.state.job_manager.lookup_assessment_request(
                request_id, audio_id=str(saved_request.get("audio_id") or ""),
                speaker_id=str(saved_request.get("speaker_id") or ""),
                sharing_fingerprint=sharing_fingerprint)
            if found is not None:
                return AssessmentRequestLookupResponse(
                    assessment_id=str(found["assessment_id"]), status=found["status"], report_id=found["report_id"])
        if not retained:
            raise _http_error(410, ErrorCode.VALIDATION, "Recovery data is no longer retained.")
        raise _http_error(404, ErrorCode.VALIDATION, "Assessment request is not retained.")

    @app.post("/v1/assessments", response_model=AssessmentCreateResponse, tags=[PRODUCT_API_TAG])
    def create_assessment(request: AssessmentCreateRequest, audio_route: AudioRoute = None) -> AssessmentCreateResponse:
        if normalize_provider(request.provider) in {"chatgpt", "xai", "groq"}:
            request = request.model_copy(update={"provider": normalize_provider(request.provider)})
        try:
            from app_core.cloud_policy import SpendingLedger
            # Serialize job publication with ChatGPT login and disconnect.
            with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
                state = _load_persisted_state(runtime_config)
                cloud = route_settings(audio_route)
                from assessment_runtime.tutor import CLOUD_TUTOR_MODELS
                if (request.llm_model in CLOUD_TUTOR_MODELS or
                        request.provider == "openrouter" and request.llm_model.endswith(":free") or
                        request.provider == "chatgpt_handoff"):
                    cloud = cloud.model_copy(update={"asr_provider": "local"})
                if cloud.asr_provider == "local":
                    request = request.model_copy(update={"whisper": DEFAULT_WHISPER_MODEL})
                from app_backend.sharing import assessment_route
                route = assessment_route(state, cloud, request.model_dump(), ledger=SpendingLedger(runtime_config.app_data.root))
                if (not route['available'] or not request.sharing_fingerprint
                        or request.sharing_fingerprint != route['fingerprint']
                        or not request.provider or (request.provider != 'chatgpt_handoff' and not request.llm_model)):
                    raise _sharing_changed(route)
                if not request.dry_run and not request.cloud_feedback_consent and any(
                    destination and not destination['local'] for destination in
                    (route['audio'], route['analysis'], route['fallback'])
                ):
                    raise _http_error(400, ErrorCode.VALIDATION, "Confirm cloud Tutor sharing before starting the assessment.")
                if request.provider == "chatgpt_handoff":
                    if request.llm_model or request.llm_base_url or request.llm_api_key:
                        raise ValueError("ChatGPT handoff uses no model, endpoint, or key. Refresh the local route and retry.")
                    return app.state.job_manager.submit(request.model_copy(update={
                        "whisper": DEFAULT_WHISPER_MODEL, "llm_model": "", "llm_api_key": "",
                    }))
                if request.llm_api_key:
                    raise ValueError("Use the saved account shown in the sharing confirmation.")

                def verify_route():
                    from app_core.cloud_policy import CloudPolicyError, SpendingLimitError
                    with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
                        live = _load_persisted_state(runtime_config)
                        root = runtime_config.app_data.root
                        current = assessment_route(live, route_settings(audio_route), {}, ledger=SpendingLedger(root))
                        if current.get("tutor", {}).get("action") == "review_limit":
                            raise SpendingLimitError("Review the spending limit before retrying.")
                        if not current["available"] or current["destination_fingerprint"] != route["destination_fingerprint"]:
                            raise CloudPolicyError(SHARING_CHANGED)
                        return active_connection(live.prefs)

                if cloud.asr_provider == "groq" or request.provider in {"chatgpt", "xai", "groq"} or cloud.openrouter_modes.get(state.prefs.active_connection_id):
                    from app_backend.cloud_runtime import CloudRuntime
                    selected = active_connection(state.prefs)
                    if selected is None or selected.provider_kind != request.provider or selected.default_model != request.llm_model:
                        raise ValueError("Select the saved analysis connection and model before starting.")
                    if request.provider == "chatgpt" and any(p["status"] in {"waiting", "processing"} for p in app.state.chatgpt_auth.pending.values()):
                        raise ChatGPTAuthError("Finish or cancel ChatGPT sign-in first.")

                    runtime = CloudRuntime(runtime_config.app_data.root, state, committed_account_key,
                                           settings=cloud, verify_route=verify_route)
                    return app.state.job_manager.submit(request, cloud_runtime=runtime)
                selected = active_connection(state.prefs)
                connection_id = selected.connection_id if selected and normalize_provider(selected.provider_kind) == normalize_provider(request.provider) else ""

                def direct_key_reader():
                    with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
                        return resolve_connection_runtime(verify_route()).api_key

                direct = _assessment_request_with_saved_runtime_secret(state, request)
                return app.state.job_manager.submit(direct.model_copy(update={"llm_api_key": ""}),
                    llm_connection_id=connection_id, direct_key_reader=direct_key_reader)
        except AssessmentIdentityConflictError as exc:
            raise _http_error(409, ErrorCode.SHARING_CHANGED, str(exc)) from exc
        except ValueError as exc:
            raise _http_error(400, ErrorCode.VALIDATION, str(exc)) from exc
        except AssessmentResumeRunningError as exc:
            raise HTTPException(status_code=409, detail={"code": ErrorCode.RESUME_RUNNING.value,
                "detail": str(exc), "assessment_id": exc.assessment_id,
                "provider": exc.provider, "model": exc.model}) from exc
        except AssessmentBusyError as exc:
            raise _http_error(409, ErrorCode.RUNTIME, str(exc)) from exc
        except FileNotFoundError as exc:
            raise _http_error(404, ErrorCode.VALIDATION, str(exc)) from exc
        except OSError as exc:
            raise _http_error(500, ErrorCode.STORAGE, str(exc)) from exc

    @app.post("/v1/history/{session_id}/resume", response_model=AssessmentCreateResponse, tags=[PRODUCT_API_TAG])
    def resume_history(session_id: str, body: dict, audio_route: AudioRoute = None) -> AssessmentCreateResponse:
        from app_backend.jobs import _read_json
        for path in runtime_config.jobs_dir.glob("*.json"):
            prior = _read_json(path)
            report = (prior.get("payload") or {}).get("report") or {}
            if report.get("session_id") == session_id:
                return resume_assessment(prior["assessment_id"], body, audio_route)
        raise _http_error(404, ErrorCode.VALIDATION, "Recovery data is no longer retained; make a new recording.")

    @app.post("/v1/assessments/{assessment_id}/resume", response_model=AssessmentCreateResponse, tags=[PRODUCT_API_TAG])
    def resume_assessment(assessment_id: str, body: dict, audio_route: AudioRoute = None) -> AssessmentCreateResponse:
        with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            from app_backend.jobs import _read_json, _job_file
            prior = _read_json(_job_file(runtime_config.jobs_dir, assessment_id))
            if not prior or prior.get("status") not in {"failed", "cancelled", "completed"}:
                raise _http_error(400, ErrorCode.VALIDATION, "Choose a stopped or completed retained assessment.")
            state = _load_persisted_state(runtime_config)
            selected = active_connection(state.prefs)
            if not selected:
                raise _sharing_changed(current_sharing_route(audio_route))
            request = AssessmentCreateRequest.model_validate({**prior["request"], "request_id": body.get("request_id", ""),
                "sharing_fingerprint": body.get("sharing_fingerprint", ""),
                "cloud_feedback_consent": body.get("cloud_feedback_consent") is True,
                "cached_only": prior["request"].get("cached_only", False) or body.get("cached_only") is True,
                "resume_assessment_id": assessment_id, "provider": selected.provider_kind, "llm_model": selected.default_model,
                "llm_base_url": selected.base_url, "llm_api_key": ""})
            return create_assessment(request, audio_route)

    @app.get("/v1/assessments/{assessment_id}", response_model=AssessmentStatusResponse, tags=[PRODUCT_API_TAG])
    def assessment_status(assessment_id: str) -> AssessmentStatusResponse:
        status = app.state.job_manager.get_status(assessment_id)
        if status is None:
            raise _http_error(404, ErrorCode.VALIDATION, f"Assessment {assessment_id} does not exist.")
        return status

    @app.post(
        "/v1/assessments/{assessment_id}/cancel",
        response_model=AssessmentStatusResponse,
        tags=[PRODUCT_API_TAG],
    )
    def cancel_assessment(assessment_id: str) -> AssessmentStatusResponse:
        try:
            status = app.state.job_manager.cancel(assessment_id)
        except AssessmentBusyError as exc:
            raise _http_error(409, ErrorCode.RUNTIME, str(exc)) from exc
        if status is None:
            raise _http_error(404, ErrorCode.VALIDATION, f"Assessment {assessment_id} does not exist.")
        return status

    @app.get("/v1/history", response_model=HistoryResponse, tags=[PRODUCT_API_TAG])
    def history() -> HistoryResponse:
        return HistoryResponse(items=history_rows(runtime_config.app_data.reports_dir))

    @app.get("/v1/history/{session_id}", response_model=HistoryDetailResponse, tags=[PRODUCT_API_TAG])
    def history_detail(session_id: str) -> HistoryDetailResponse:
        payload = history_payload(session_id)
        if payload is None:
            raise _http_error(404, ErrorCode.VALIDATION, f"History entry {session_id} does not exist.")
        return HistoryDetailResponse(payload=payload)

    @app.get("/v1/history/{session_id}/audio", tags=[PRODUCT_API_TAG])
    def history_audio(session_id: str) -> FileResponse:
        payload = _find_history_payload(session_id, runtime_config.app_data.reports_dir) or app.state.journal.archived_payload(session_id) or {}
        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        saved_path = meta.get("audio_path")
        path = Path(saved_path).resolve() if isinstance(saved_path, str) and saved_path else None
        roots = (runtime_config.app_data.uploads_dir.resolve(), runtime_config.app_data.recordings_dir.resolve())
        if path is None or not any(path.is_relative_to(root) for root in roots) or not path.is_file():
            raise _http_error(404, ErrorCode.VALIDATION, "The saved recording is no longer available.")
        if path.suffix.lower() not in {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".opus", ".webm", ".flac", ".aac", ".aiff", ".aif"}:
            raise _http_error(404, ErrorCode.VALIDATION, "The saved recording is no longer available.")
        return FileResponse(path)

    @app.get("/v1/samples", response_model=SamplesResponse, tags=[PRODUCT_API_TAG])
    def samples() -> SamplesResponse:
        return SamplesResponse(items=_sample_items())

    return app
