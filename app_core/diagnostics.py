from __future__ import annotations

import shutil
import logging
import errno
import socket
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from os import stat_result
from typing import Any, Literal
from urllib import error as url_error
from urllib.parse import urlsplit

from app_backend.config import (
    BACKEND_LOG_BACKUP_COUNT,
    BACKEND_LOG_FILENAME,
    BACKEND_LOG_MAX_BYTES,
    DEFAULT_JOB_METADATA_RETENTION_DAYS,
    SUPPORT_BUNDLE_DIRNAME,
)
from app_backend.jobs import prunable_job_metadata_files
from app_backend.contracts import ReadinessCheck, ReadinessResponse, TutorStatus
from assessment_runtime.asr import describe_model_availability
from assessment_runtime.llm_client import health_check as llm_health_check
from assessment_runtime.tutor import CLOUD_TUTOR_MODELS
from app_core.bootstrap import PROJECT_ROOT, bootstrap_app_environment, is_within_project_checkout
from app_core.services import build_client_snapshot, _health_payload_models, provider_choice_for_connection
from app_core.runtime_resolver import active_connection, resolve_connection_runtime
from app_core.app_data import AppDataPaths
from app_core.cloud_policy import CloudSettings, SpendingLedger, read_settings
from app_core.state import DEFAULT_WHISPER_MODEL
from app_core.tutor_status import resolve_tutor_status

logger = logging.getLogger(__name__)

DiagnosticStatus = Literal["ok", "warning", "error", "info"]
REDACTED_DETAIL_VALUE = "[redacted]"
_SECRET_DETAIL_ARG_TOKENS = ("api_key", "authorization", "password", "secret", "token")
MAINTENANCE_SETTINGS_PAGE = "/settings"
MAINTENANCE_ACTION_LABEL_KEY = "diagnostics.maintenance_open_settings"
TMP_WARNING_AGE_HOURS = 24
TMP_WARNING_FILE_COUNT = 10
TMP_WARNING_SIZE_BYTES = 50 * 1024 * 1024
JOB_WARNING_FILE_COUNT = 100
LOG_WARNING_FOOTPRINT_BYTES = BACKEND_LOG_MAX_BYTES * (BACKEND_LOG_BACKUP_COUNT + 1)


@dataclass(frozen=True)
class StartupDiagnostic:
    key: str
    status: DiagnosticStatus
    title_key: str
    detail_key: str
    detail_args: dict[str, Any] = field(default_factory=dict)


def _app_data_writable_diagnostic(paths) -> StartupDiagnostic:
    try:
        with tempfile.NamedTemporaryFile(dir=paths.temp_dir, delete=True):
            pass
    except OSError as exc:
        return StartupDiagnostic(
            key="app_data",
            status="error",
            title_key="diagnostics.app_data_title",
            detail_key="diagnostics.app_data_error_detail",
            detail_args={"path": str(paths.temp_dir), "detail": str(exc)},
        )
    return StartupDiagnostic(
        key="app_data",
        status="ok",
        title_key="diagnostics.app_data_title",
        detail_key="diagnostics.app_data_ok_detail",
        detail_args={"path": str(paths.temp_dir)},
    )


def _media_available() -> bool:
    try:
        import av
        return bool(av.library_versions)
    except (ImportError, OSError):
        return False


def _media_diagnostic() -> StartupDiagnostic:
    return StartupDiagnostic(
        key="media_decoder",
        status="ok" if _media_available() else "error",
        title_key="diagnostics.media_title",
        detail_key="diagnostics.media_ok_detail" if _media_available() else "diagnostics.media_error_detail",
    )


def _repo_local_override_diagnostic(paths) -> StartupDiagnostic | None:
    if not is_within_project_checkout(paths.root):
        return None
    return StartupDiagnostic(
        key="app_data_location",
        status="warning",
        title_key="diagnostics.app_data_location_title",
        detail_key="diagnostics.app_data_location_warning_detail",
        detail_args={"path": str(paths.root), "project_root": str(PROJECT_ROOT)},
    )


def _whisper_diagnostic(model_size: str) -> StartupDiagnostic:
    availability = describe_model_availability(model_size)
    if availability["cached"]:
        return StartupDiagnostic(
            key="whisper",
            status="ok",
            title_key="diagnostics.whisper_title",
            detail_key="diagnostics.whisper_ok_detail",
            detail_args={
                "model": model_size,
                "path": str(availability.get("cached_path") or ""),
            },
        )
    return StartupDiagnostic(
        key="whisper",
        status="warning",
        title_key="diagnostics.whisper_title",
        detail_key="diagnostics.whisper_warning_detail",
        detail_args={"model": model_size},
    )


def _runtime_diagnostics(state, *, include_runtime_health: bool) -> list[StartupDiagnostic]:
    connection = active_connection(state.prefs)
    if connection is None:
        return [
            StartupDiagnostic(
                key="runtime",
                status="warning",
                title_key="diagnostics.runtime_title",
                detail_key="diagnostics.runtime_warning_detail",
            )
        ]

    client_snapshot = build_client_snapshot(state)
    runtime = resolve_connection_runtime(connection)
    diagnostics = [
        StartupDiagnostic(
            key="runtime",
            status="ok",
            title_key="diagnostics.runtime_title",
            detail_key="diagnostics.runtime_ok_detail",
            detail_args={
                "provider": runtime.provider,
                "model": runtime.model,
                "credential_state": client_snapshot["credential_state"],
            },
        )
    ]
    if client_snapshot["provider_requires_auth"] and client_snapshot["credentials_missing"]:
        diagnostics.append(
            StartupDiagnostic(
                key="runtime_api_key",
                status="error",
                title_key="diagnostics.runtime_api_key_title",
                detail_key="diagnostics.runtime_api_key_error_detail",
                detail_args={
                    "provider": runtime.provider,
                    "model": runtime.model,
                    "base_url": runtime.base_url,
                    "credential_state": client_snapshot["credential_state"],
                    "secure_storage_persistent": client_snapshot["secure_storage_persistent"],
                },
            )
        )
    elif client_snapshot["provider_requires_auth"]:
        diagnostics.append(
            StartupDiagnostic(
                key="runtime_api_key",
                status="ok",
                title_key="diagnostics.runtime_api_key_title",
                detail_key="diagnostics.runtime_api_key_ok_detail",
                detail_args={
                    "provider": runtime.provider,
                    "model": runtime.model,
                    "base_url": runtime.base_url,
                    "credential_state": client_snapshot["credential_state"],
                },
            )
        )

    if include_runtime_health and connection.provider_kind in {"ollama", "lmstudio"}:
        diagnostic, _models = _runtime_health_diagnostic(runtime)
        diagnostics.append(diagnostic)
    return diagnostics


def _runtime_health_diagnostic(runtime) -> tuple[StartupDiagnostic, list[str]]:
    """Share the bounded probe and catalog while preserving diagnostic output."""
    try:
        result = llm_health_check(
            provider=runtime.provider,
            base_url=runtime.base_url,
            api_key=runtime.api_key,
            timeout_sec=4.0,
            openrouter_http_referer=runtime.extra_headers.get("HTTP-Referer", ""),
            openrouter_app_title=runtime.extra_headers.get("X-Title", ""),
        )
        return StartupDiagnostic(
            key="runtime_local_health",
            status="ok",
            title_key="diagnostics.runtime_local_health_title",
            detail_key="diagnostics.runtime_local_health_ok_detail",
            detail_args={
                "provider": runtime.provider,
                "endpoint": _safe_local_address(runtime.base_url),
            },
        ), _health_payload_models(result.get("payload"))
    except Exception as exc:  # quality: allow[broad-except] provider health errors should stay learner-facing
        return StartupDiagnostic(
            key="runtime_local_health",
            status="error",
            title_key="diagnostics.runtime_local_health_title",
            detail_key="diagnostics.runtime_local_health_error_detail",
            detail_args={"provider": runtime.provider, "detail": _local_probe_failure_reason(exc)},
        ), []


def _safe_local_address(base_url: str) -> str:
    """Only a loopback host and numeric port may appear in learner-facing copy."""
    try:
        parsed = urlsplit(base_url)
        if parsed.username or parsed.password or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            return ""
        host = f"[{parsed.hostname}]" if parsed.hostname == "::1" else parsed.hostname
        return f"{host}:{parsed.port}" if parsed.port else host
    except ValueError:
        return ""


def _local_probe_failure_reason(exc: Exception) -> str:
    """Classify transport failures without showing exception text or URLs."""
    seen: set[int] = set()
    current: object | None = exc
    while isinstance(current, BaseException) and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, url_error.HTTPError):
            return "local_service_http_error"
        if isinstance(current, (TimeoutError, socket.timeout)):
            return "local_service_timeout"
        if isinstance(current, (ConnectionRefusedError, socket.gaierror)):
            return "local_service_not_running"
        if isinstance(current, OSError) and current.errno in {errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH}:
            return "local_service_not_running"
        if isinstance(current, url_error.URLError):
            if isinstance(current.reason, str):
                reason = current.reason.lower()
                if "timed out" in reason:
                    return "local_service_timeout"
                if any(token in reason for token in ("connection refused", "name or service not known", "nodename nor servname provided")):
                    return "local_service_not_running"
            current = current.reason
        else:
            current = current.__cause__
    return "local_service_unexpected_answer"


def _microphone_diagnostic() -> StartupDiagnostic:
    return StartupDiagnostic(
        key="microphone",
        status="info",
        title_key="diagnostics.microphone_title",
        detail_key="diagnostics.microphone_info_detail",
    )


def _local_model_status(runtime) -> TutorStatus:
    health, models = _runtime_health_diagnostic(runtime)
    if health.status != "ok":
        return TutorStatus(reason=health.detail_args["detail"], action="check_again")
    model_names = {runtime.model}
    if runtime.provider == "ollama" and ":" not in runtime.model.rsplit("/", 1)[-1]:
        model_names.add(f"{runtime.model}:latest")
    if model_names.isdisjoint(models):
        return TutorStatus(reason="model_unavailable", action="edit_connection")
    return TutorStatus(reason="ready", action="review_send")


def _tutor_readiness(connection, settings: CloudSettings, *, chatgpt_handoff: bool, ledger: SpendingLedger) -> tuple[TutorStatus, ReadinessCheck]:
    runtime = resolve_connection_runtime(connection) if connection and not chatgpt_handoff else None
    status = resolve_tutor_status(connection, runtime, settings, practice_only=chatgpt_handoff, ledger=ledger)
    if status.reason in {"practice_only", "route_disabled"}:
        return status, ReadinessCheck(key="ai_tutor", state="needs_setup", blocking=False,
                                      reason="practice_only", detail_args={"provider": "chatgpt_handoff"})

    # Keep the existing bounded development-only probe outside saved access resolution.
    details = {}
    if runtime:
        details = {"provider": runtime.provider, "model": runtime.model}
        if runtime.provider in {"ollama", "lmstudio"}:
            details["connection_scope"] = "local" if runtime.is_local else "cloud"
            if runtime.is_local:
                details["address"] = _safe_local_address(runtime.base_url)
                if not runtime.model:
                    del details["model"]
                if status.can_request and provider_choice_for_connection(connection) in {"ollama_local", "lmstudio_local"}:
                    status = _local_model_status(runtime)

    # Project the saved decision onto the checklist still used by older clients.
    reason = {"ready": "available", "connection_missing": "not_configured",
              "access_missing": "not_configured"}.get(status.reason, status.reason)
    if reason == "model_not_selected" and details.get("connection_scope") != "local":
        reason = "not_configured"
    state = "available" if status.can_request else "needs_setup"
    if reason.startswith("local_service_"):
        state = "unavailable"
    return status, ReadinessCheck(key="ai_tutor", state=state, blocking=True, reason=reason, detail_args=details)


def _speech_recognition_readiness(state, settings: CloudSettings, *, force_local: bool = False) -> ReadinessCheck:
    selected = active_connection(state.prefs)
    local_tutor_asr = selected is not None and (
        selected.default_model in CLOUD_TUTOR_MODELS or
        selected.provider_kind == "openrouter" and selected.default_model.endswith(":free")
    )
    check = ReadinessCheck(key="speech_recognition", state="available", blocking=True, reason="available")
    if settings.asr_provider == "groq" and not local_tutor_asr and not force_local:
        check.detail_args = {"provider": "groq", "model": settings.asr_model}
        connection = next((item for item in state.prefs.connections
                           if item.connection_id == settings.asr_connection_id and item.provider_kind == "groq"), None)
        if connection is None:
            check.state, check.reason = "needs_setup", "not_configured"
        elif not resolve_connection_runtime(connection).api_key:
            check.state, check.reason = "needs_setup", "credential_missing"
    else:
        model = DEFAULT_WHISPER_MODEL
        check.detail_args = {"provider": "local", "model": model}
        if _whisper_diagnostic(model).status != "ok":
            check.state, check.reason = "needs_setup", "model_not_cached"
    return check


def collect_readiness(state, paths: AppDataPaths, *, chatgpt_handoff: bool = False,
                      settings: CloudSettings | None = None) -> ReadinessResponse:
    """Check saved practice prerequisites without maintenance scans or cloud calls.

    Local service probes use a bounded four-second timeout.
    Cloud availability means a saved selection and credential, not a live API test.
    """
    media = _media_diagnostic()
    storage = _app_data_writable_diagnostic(paths)
    if settings is None:
        settings = read_settings(paths.root)
    tutor, check = _tutor_readiness(active_connection(state.prefs), settings, chatgpt_handoff=chatgpt_handoff,
                                    ledger=SpendingLedger(paths.root))
    checks = [
        check,
        _speech_recognition_readiness(state, settings, force_local=not check.blocking),
        ReadinessCheck(
            key="media_decoder", blocking=True,
            state="available" if media.status == "ok" else "unavailable",
            reason="available" if media.status == "ok" else "media_decoder_missing",
        ),
        ReadinessCheck(
            key="storage", blocking=True,
            state="available" if storage.status == "ok" else "unavailable",
            reason="available" if storage.status == "ok" else "storage_not_writable",
        ),
    ]
    tutor.revision = state.prefs.tutor_revision
    return ReadinessResponse(tutor=tutor, tutor_intent=state.prefs.tutor_intent, checks=checks,
                             ready=all(c.state == "available" for c in checks if c.blocking))


def _iter_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [path for path in root.rglob("*") if path.is_file()]


def _existing_file_stats(paths: list[Path], operation: str) -> list[tuple[Path, stat_result]]:
    result = []
    for path in paths:
        try:
            result.append((path, path.stat()))
        except FileNotFoundError:
            try:
                display_path = "~/" + str(path.relative_to(Path.home()))
            except ValueError:
                display_path = str(path)
            logger.info("Diagnostics skipped a vanished file: operation=%s path=%s", operation, display_path)
    return result


def _bundle_root(paths) -> Path:
    return paths.temp_dir / SUPPORT_BUNDLE_DIRNAME


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _maintenance_detail_args(**extra: Any) -> dict[str, Any]:
    return {
        **extra,
        "target_page": MAINTENANCE_SETTINGS_PAGE,
        "action_label_key": MAINTENANCE_ACTION_LABEL_KEY,
    }


def _maintenance_tmp_diagnostic(paths) -> StartupDiagnostic | None:
    bundle_root = _bundle_root(paths)
    temp_files = _existing_file_stats(
        [path for path in _iter_files(paths.temp_dir) if not _is_within(path, bundle_root)], "inspect temporary files")
    if not temp_files:
        return None
    total_size = sum(metadata.st_size for _, metadata in temp_files)
    oldest_mtime = min(metadata.st_mtime for _, metadata in temp_files)
    oldest_age_hours = int(max(0, (datetime.now(UTC).timestamp() - oldest_mtime) // 3600))
    is_stale = oldest_age_hours >= TMP_WARNING_AGE_HOURS
    is_oversized = total_size >= TMP_WARNING_SIZE_BYTES or len(temp_files) >= TMP_WARNING_FILE_COUNT
    if not (is_stale or is_oversized):
        return None
    return StartupDiagnostic(
        key="maintenance_tmp",
        status="warning",
        title_key="diagnostics.maintenance_tmp_title",
        detail_key="diagnostics.maintenance_tmp_warning_detail",
        detail_args=_maintenance_detail_args(
            file_count=len(temp_files),
            size_bytes=total_size,
            oldest_age_hours=oldest_age_hours,
        ),
    )


def _maintenance_jobs_diagnostic(paths) -> StartupDiagnostic | None:
    job_files = sorted(paths.jobs_dir.glob("*.json")) if paths.jobs_dir.exists() else []
    stale_jobs = prunable_job_metadata_files(paths.jobs_dir, retention_days=DEFAULT_JOB_METADATA_RETENTION_DAYS)
    if not stale_jobs and len(job_files) < JOB_WARNING_FILE_COUNT:
        return None
    return StartupDiagnostic(
        key="maintenance_jobs",
        status="warning",
        title_key="diagnostics.maintenance_jobs_title",
        detail_key="diagnostics.maintenance_jobs_warning_detail",
        detail_args=_maintenance_detail_args(
            file_count=len(job_files),
            stale_count=len(stale_jobs),
            retention_days=DEFAULT_JOB_METADATA_RETENTION_DAYS,
        ),
    )


def _maintenance_logs_diagnostic(paths) -> StartupDiagnostic | None:
    log_files = _existing_file_stats(_iter_files(paths.logs_dir), "inspect backend logs")
    if not log_files:
        return None
    rotated_logs = [path for path, _ in log_files if path.name.startswith(f"{BACKEND_LOG_FILENAME}.")]
    unexpected_logs = [
        path for path, _ in log_files if path.name != BACKEND_LOG_FILENAME and not path.name.startswith(f"{BACKEND_LOG_FILENAME}.")
    ]
    total_size = sum(metadata.st_size for _, metadata in log_files)
    exceeds_footprint = (
        total_size > LOG_WARNING_FOOTPRINT_BYTES
        or len(rotated_logs) > BACKEND_LOG_BACKUP_COUNT
        or bool(unexpected_logs)
    )
    if not exceeds_footprint:
        return None
    return StartupDiagnostic(
        key="maintenance_logs",
        status="warning",
        title_key="diagnostics.maintenance_logs_title",
        detail_key="diagnostics.maintenance_logs_warning_detail",
        detail_args=_maintenance_detail_args(
            file_count=len(log_files),
            size_bytes=total_size,
            expected_size_bytes=LOG_WARNING_FOOTPRINT_BYTES,
            unexpected_count=len(unexpected_logs),
        ),
    )


def _maintenance_diagnostics(paths) -> list[StartupDiagnostic]:
    diagnostics = [
        _maintenance_tmp_diagnostic(paths),
        _maintenance_jobs_diagnostic(paths),
        _maintenance_logs_diagnostic(paths),
    ]
    return [item for item in diagnostics if item is not None]


def _sanitize_support_detail_args(value: Any) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, child in value.items():
            lowered = str(key).strip().lower()
            if lowered == "secret_ref":
                continue
            if any(token in lowered for token in _SECRET_DETAIL_ARG_TOKENS):
                sanitized[str(key)] = "" if child in (None, "") else REDACTED_DETAIL_VALUE
                continue
            sanitized[str(key)] = _sanitize_support_detail_args(child)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_support_detail_args(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_support_detail_args(item) for item in value]
    return value


def serialize_startup_diagnostics(items: list[StartupDiagnostic]) -> list[dict[str, Any]]:
    return [
        {
            "key": item.key,
            "status": item.status,
            "title_key": item.title_key,
            "detail_key": item.detail_key,
            "detail_args": _sanitize_support_detail_args(item.detail_args),
        }
        for item in items
    ]


def collect_startup_diagnostics(state, *, include_runtime_health: bool = True) -> list[StartupDiagnostic]:
    paths = bootstrap_app_environment(
        log_dir=getattr(state.prefs, "log_dir", ""),
        whisper_cache_dir=getattr(state.prefs, "whisper_cache_dir", ""),
    )
    diagnostics = [
        _app_data_writable_diagnostic(paths),
        _media_diagnostic(),
        _whisper_diagnostic(DEFAULT_WHISPER_MODEL),
    ]
    repo_local_override = _repo_local_override_diagnostic(paths)
    if repo_local_override is not None:
        diagnostics.append(repo_local_override)
    diagnostics.extend(_maintenance_diagnostics(paths))
    diagnostics.extend(_runtime_diagnostics(state, include_runtime_health=include_runtime_health))
    diagnostics.append(_microphone_diagnostic())
    return diagnostics


def collect_support_bundle_diagnostics(state, *, include_runtime_health: bool = False) -> list[dict[str, Any]]:
    return serialize_startup_diagnostics(
        collect_startup_diagnostics(state, include_runtime_health=include_runtime_health)
    )
