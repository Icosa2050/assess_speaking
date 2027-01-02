from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import json
import hashlib
import logging
import math
import platform
from pathlib import Path
import re
from typing import Any
from uuid import uuid4
import zipfile

from app_backend.config import BackendRuntimeConfig
from app_backend.contracts import (
    MaintenanceStorageResponse,
    StorageAreaSummary,
    SupportBundleCreateRequest,
    SupportBundleCreateResponse,
)
from app_core.app_data import TAKES_DIRNAME
from app_core.bootstrap import build_runtime_metadata

SUPPORT_BUNDLE_RETENTION_HOURS = 24
RECENT_JOB_LIMIT = 20
APP_VERSION = "0.1.0"
REDACTED_VALUE = "[redacted]"
BUNDLE_ID_PATTERN = re.compile(r"^bundle_[A-Za-z0-9]+$")
logger = logging.getLogger(__name__)
_SECRET_VALUE_FIELD_TOKENS = (
    "api_key",
    "authorization",
    "password",
    "secret",
    "token",
)
_SECRET_REF_FIELD = "secret_ref"
_TEXT_LIKE_SUFFIXES = {".json", ".log", ".txt", ".csv"}
_SAFE_BINARY_SUFFIXES = {".aiff", ".flac", ".jpeg", ".jpg", ".m4a", ".mp3", ".mp4", ".png", ".wav"}
_TEXT_REDACTION_PATTERNS = (
    (
        re.compile(r'(?im)("?(?:llm_api_key|openrouter_api_key|ollama_api_key|api_key|authorization|password|token)"?\s*[:=]\s*")([^"\n]*)(")'),
        lambda match: f'{match.group(1)}{REDACTED_VALUE}{match.group(3)}',
    ),
    (
        re.compile(r'(?im)("?secret_ref"?\s*[:=]\s*")([^"\n]*)(")'),
        lambda match: "",
    ),
)


@dataclass
class RedactionStats:
    removed_secret_refs: int = 0
    redacted_secret_values: int = 0
    skipped_unsupported_binaries: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "removed_secret_refs": self.removed_secret_refs,
            "redacted_secret_values": self.redacted_secret_values,
            "skipped_unsupported_binaries": self.skipped_unsupported_binaries,
        }


def _iter_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [path for path in root.rglob("*") if not path.is_symlink() and path.is_file()]


def _storage_area_summary(path: Path) -> StorageAreaSummary:
    files = _iter_files(path)
    return StorageAreaSummary(
        path=str(path),
        size_bytes=sum(file.stat().st_size for file in files),
        file_count=len(files),
    )


def build_storage_summary(runtime_config: BackendRuntimeConfig) -> MaintenanceStorageResponse:
    app_data = runtime_config.app_data
    areas = {
        "jobs": _storage_area_summary(app_data.jobs_dir),
        "logs": _storage_area_summary(app_data.logs_dir),
        "reports": _storage_area_summary(app_data.reports_dir),
        "recordings": _storage_area_summary(app_data.recordings_dir),
        "uploads": _storage_area_summary(app_data.uploads_dir),
        "tmp": _storage_area_summary(app_data.temp_dir),
        "cache": _storage_area_summary(app_data.cache_root),
    }
    return MaintenanceStorageResponse(
        app_data_root=str(app_data.root),
        cache_root=str(app_data.cache_root),
        areas=areas,
    )


def support_bundle_dir(runtime_config: BackendRuntimeConfig) -> Path:
    bundle_dir = runtime_config.app_data.temp_dir / "support-bundles"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    return bundle_dir


def support_bundle_path(runtime_config: BackendRuntimeConfig, bundle_id: str) -> Path:
    candidate = str(bundle_id or "").strip()
    if not BUNDLE_ID_PATTERN.fullmatch(candidate):
        raise ValueError("Invalid support bundle id.")
    bundle_root = support_bundle_dir(runtime_config).resolve()
    bundle_path = (bundle_root / f"{candidate}.zip").resolve()
    bundle_path.relative_to(bundle_root)
    return bundle_path


def _looks_like_secret_value_field(key: str) -> bool:
    lowered = key.strip().lower()
    if lowered == _SECRET_REF_FIELD:
        return False
    return any(token in lowered for token in _SECRET_VALUE_FIELD_TOKENS)


def _sanitize_text(content: str, stats: RedactionStats) -> str:
    redacted = content
    for pattern, replacer in _TEXT_REDACTION_PATTERNS:
        matches = list(pattern.finditer(redacted))
        if not matches:
            continue
        for match in matches:
            key = match.group(1).lower()
            if "secret_ref" in key:
                stats.removed_secret_refs += 1
            else:
                stats.redacted_secret_values += 1
        redacted = pattern.sub(replacer, redacted)
    # Support diagnostics do not need learner home paths or free-form bearer/key
    # values. Apply this to strings nested inside JSON as well as plain logs.
    for pattern in (
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*",
        r"(?i)\b(?:sk-|gsk_)[A-Za-z0-9_-]{8,}",
        r"(?i)(?:api_key|access_token|refresh_token|password|authorization|secret_ref)\s*[:=]\s*[^\s,;\"']+",
        r"(?:/Users/|/home/)[^\s\"'<>]+",
        r"/(?:private/)?(?:tmp|var/folders|Volumes|Applications|opt|srv|mnt|run)/[^\s\"'<>]+",
        r"[A-Za-z]:\\Users\\[^\r\n\"'<>]+",
    ):
        redacted, count = re.subn(pattern, REDACTED_VALUE, redacted)
        stats.redacted_secret_values += count
    return redacted


def _sanitize_for_bundle(value: Any, stats: RedactionStats) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, child in value.items():
            text_key = str(key)
            if text_key.strip().lower() == _SECRET_REF_FIELD:
                stats.removed_secret_refs += 1
                continue
            if _looks_like_secret_value_field(text_key):
                if child in (None, ""):
                    sanitized[text_key] = ""
                else:
                    sanitized[text_key] = REDACTED_VALUE
                    stats.redacted_secret_values += 1
                continue
            sanitized[text_key] = _sanitize_for_bundle(child, stats)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_for_bundle(item, stats) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_for_bundle(item, stats) for item in value]
    return _sanitize_text(value, stats) if isinstance(value, str) else value


_CLIENT_DIAGNOSTIC_KEYS = frozenset({
    "app_data", "app_data_location", "media_decoder", "whisper", "runtime",
    "runtime_api_key", "runtime_local_health", "runtime_health", "microphone",
    "maintenance_tmp", "maintenance_jobs", "maintenance_logs", "storage",
})
_CLIENT_SNAPSHOT_BOOLEANS = frozenset({
    "has_active_connection", "provider_requires_auth", "has_saved_secret",
    "credentials_missing", "secure_storage_persistent",
})


def _safe_client_snapshot(value: Any) -> dict[str, Any]:
    """Only fixed-shape facts cross the untrusted client-to-ZIP boundary."""
    if not isinstance(value, dict):
        return {}
    safe = {key: value[key] for key in _CLIENT_SNAPSHOT_BOOLEANS
            if isinstance(value.get(key), bool)}
    for key in ("draft_count", "saved_draft_count"):
        count = value.get(key)
        if isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= 3:
            safe[key] = count
    for key in ("keychain_mode", "draft_keychain_mode"):
        mode = value.get(key)
        if mode in ("device-only", "local-login", "unavailable", "unknown"):
            safe[key] = mode
    if value.get("credential_state") in ("missing", "available", "unavailable", "unknown"):
        safe["credential_state"] = value["credential_state"]
    if value.get("route") == "settings":
        safe["route"] = "settings"
    if value.get("ui_locale") in ("en", "it", "de", "fr", "es"):
        safe["ui_locale"] = value["ui_locale"]
    captures = value.get("microphone_captures")
    if isinstance(captures, list):
        safe_captures = []
        for capture in captures[-5:]:
            if not isinstance(capture, dict) or capture.get("outcome") not in ("encoded", "pcm", "short", "error"):
                continue
            item = {"outcome": capture["outcome"]}
            for key, maximum in (("decodedSeconds", 60), ("pcmSeconds", 60), ("wallSeconds", 60),
                                 ("blobBytes", 16 * 1024 * 1024), ("chunkCount", 1000),
                                 ("sampleRate", 384000), ("channelCount", 32)):
                number = capture.get(key)
                if key in ("decodedSeconds", "pcmSeconds") and number is None:
                    item[key] = None
                if isinstance(number, (int, float)) and not isinstance(number, bool) and 0 <= number <= maximum and math.isfinite(number):
                    item[key] = number
            mime = capture.get("mimeType")
            if isinstance(mime, str) and len(mime) <= 80 and re.fullmatch(r'audio/(?:webm|mp4|ogg|wav)(?:;codecs="?[A-Za-z0-9._-]+"?)?', mime):
                item["mimeType"] = mime
            safe_captures.append(item)
        safe["microphone_captures"] = safe_captures
    if "llm_api_key" in value:
        safe["llm_api_key"] = REDACTED_VALUE
    return safe


def _safe_client_diagnostics(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    safe = []
    for item in value[:100]:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str) or item["key"] not in _CLIENT_DIAGNOSTIC_KEYS:
            continue
        entry = {"key": item["key"]}
        if item.get("status") in ("ok", "warning", "error", "info"):
            entry["status"] = item["status"]
        # Keep the existing redaction signal without copying arbitrary detail_args.
        if isinstance(item.get("detail_args"), dict) and "api_key" in item["detail_args"]:
            entry["detail_args"] = {"api_key": REDACTED_VALUE}
        safe.append(entry)
    return safe


def _read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, (dict, list)) else None


def _write_json(archive: zipfile.ZipFile, name: str, payload: Any) -> None:
    archive.writestr(name, json.dumps(payload, ensure_ascii=False, indent=2))


def _backend_state_payload(runtime_config: BackendRuntimeConfig) -> dict[str, Any]:
    payload = _read_json(runtime_config.state_file)
    if isinstance(payload, dict):
        return payload
    return {
        "host": runtime_config.host,
        "port": runtime_config.port,
        "base_url": runtime_config.base_url,
        "app_data_root": str(runtime_config.app_data.root),
        "reports_dir": str(runtime_config.app_data.reports_dir),
        "jobs_dir": str(runtime_config.jobs_dir),
        "log_file": str(runtime_config.log_file),
    }


def _backend_diagnostics_payload(runtime_config: BackendRuntimeConfig) -> dict[str, Any]:
    diagnostics: list[dict[str, Any]] = []
    for key, path in (
        ("state_file", runtime_config.state_file),
        ("jobs_dir", runtime_config.jobs_dir),
        ("log_file", runtime_config.log_file),
        ("temp_dir", runtime_config.app_data.temp_dir),
    ):
        diagnostics.append(
            {
                "key": key,
                "status": "ok" if path.exists() else "warning",
                "path": str(path),
                "exists": path.exists(),
            }
        )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "items": diagnostics,
    }


def _recent_job_files(runtime_config: BackendRuntimeConfig) -> list[Path]:
    files = [path for path in runtime_config.jobs_dir.glob("*.json") if path.is_file()]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return files[:RECENT_JOB_LIMIT]


def _add_json_file_to_archive(
    archive: zipfile.ZipFile,
    *,
    entry_name: str,
    payload: Any,
    stats: RedactionStats,
) -> None:
    _write_json(archive, entry_name, _sanitize_for_bundle(payload, stats))


def _add_recent_jobs(archive: zipfile.ZipFile, runtime_config: BackendRuntimeConfig, stats: RedactionStats, *, include_reports: bool = False) -> None:
    for job_file in _recent_job_files(runtime_config):
        payload = _read_json(job_file)
        if payload is None:
            continue
        if not include_reports:
            # Job payloads contain transcripts/reports. Diagnostic packages must
            # respect the independent reports opt-in even for completed jobs.
            safe = {key: payload[key] for key in ('assessment_id','status','phase','progress','created_at','completed_at') if key in payload}
            for field in ('request','request_metadata'):
                if isinstance(payload.get(field),dict):
                    safe[field]={key:value for key,value in payload[field].items() if key in ('provider','llm_model','whisper','dry_run','sharing_fingerprint')}
            if isinstance(payload.get('error'),dict): safe['error']={'code':payload['error'].get('code')}
            payload=safe
        entry_name = _relative_entry(runtime_config.jobs_dir, job_file, folder_name="jobs")
        _add_json_file_to_archive(archive, entry_name=entry_name, payload=payload, stats=stats)


def _add_text_file_to_archive(
    archive: zipfile.ZipFile,
    *,
    entry_name: str,
    source: Path,
    stats: RedactionStats,
) -> None:
    try:
        content = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Skipping support bundle text file %s: %s", source, exc)
        return
    archive.writestr(entry_name, _sanitize_text(content, stats))


def _relative_entry(root: Path, path: Path, *, folder_name: str) -> str:
    relative_path = path.relative_to(root).as_posix()
    identifier = hashlib.sha256(relative_path.encode()).hexdigest()[:16]
    return f"{folder_name}/{identifier}{path.suffix.lower()}"


def _add_optional_tree(
    archive: zipfile.ZipFile,
    *,
    root: Path,
    folder_name: str,
    stats: RedactionStats,
) -> None:
    for path in _iter_files(root):
        # Reports contain the recordings directory. Only explicit recording
        # consent covers published take audio, never exercise or recovery data.
        relative = path.relative_to(root)
        if TAKES_DIRNAME in relative.parts:
            if folder_name == "recordings" and re.fullmatch(
                re.escape(TAKES_DIRNAME) + r"/[a-f0-9]{32}/audio\.(wav|mp3|webm|ogg|opus|m4a|mp4|aac|flac|aiff|aif)", relative.as_posix()
            ) and (path.parent / "take.json").is_file():
                try:
                    archive.write(path, arcname=_relative_entry(root, path, folder_name=folder_name))
                except OSError:
                    logger.warning("Skipped an unavailable saved recording.")
            continue
        entry_name = _relative_entry(root, path, folder_name=folder_name)
        suffix = path.suffix.lower()
        if suffix in _TEXT_LIKE_SUFFIXES:
            payload = _read_json(path)
            if payload is not None:
                _add_json_file_to_archive(archive, entry_name=entry_name, payload=payload, stats=stats)
            else:
                _add_text_file_to_archive(archive, entry_name=entry_name, source=path, stats=stats)
            continue
        if suffix not in _SAFE_BINARY_SUFFIXES:
            stats.skipped_unsupported_binaries += 1
            logger.warning("Skipping unsupported support bundle binary file %s.", path)
            continue
        try:
            archive.write(path, arcname=entry_name)
        except OSError as exc:
            logger.warning("Skipping support bundle file %s: %s", path, exc)


def create_support_bundle(
    runtime_config: BackendRuntimeConfig,
    request: SupportBundleCreateRequest,
    *, diagnostics_only: bool = False,
) -> SupportBundleCreateResponse:
    if diagnostics_only:
        # No caller-provided snapshots or opt-ins in the damaged-journal exit.
        request = SupportBundleCreateRequest()
    bundle_id = f"bundle_{uuid4().hex[:12]}"
    bundle_path = support_bundle_path(runtime_config, bundle_id)
    created_at = datetime.now(UTC)
    expires_at = created_at + timedelta(hours=SUPPORT_BUNDLE_RETENTION_HOURS)
    stats = RedactionStats()
    runtime_metadata = build_runtime_metadata(runtime_config.app_data).as_dict()

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        _add_json_file_to_archive(
            archive,
            entry_name="runtime_metadata.json",
            stats=stats,
            payload=
            {
                "platform": {
                    "system": platform.system(),
                    "release": platform.release(),
                    "platform": platform.platform(),
                    "python_version": platform.python_version(),
                },
                "app": {
                    "name": "Vostavo Local Backend",
                    "version": APP_VERSION,
                },
                "runtime_metadata": runtime_metadata,
            },
        )
        _add_json_file_to_archive(
            archive,
            entry_name="backend_state.json",
            payload=({"host": runtime_config.host, "port": runtime_config.port,
                      "recovery_files_present": {name: (runtime_config.app_data.root / "maintenance" / name).exists()
                          for name in ("transaction.json", "purge.json", "edit.json", "recovery-required.json")}} if diagnostics_only else _backend_state_payload(runtime_config)),
            stats=stats,
        )
        _add_json_file_to_archive(archive, entry_name="backend_diagnostics.json", payload=_backend_diagnostics_payload(runtime_config), stats=stats)
        _add_json_file_to_archive(
            archive,
            entry_name="client/client_snapshot.json",
            payload=_safe_client_snapshot(request.client_snapshot),
            stats=stats,
        )
        _add_json_file_to_archive(
            archive,
            entry_name="client/client_diagnostics.json",
            payload=_safe_client_diagnostics(request.client_diagnostics),
            stats=stats,
        )
        _add_json_file_to_archive(archive, entry_name="storage_summary.json", payload=build_storage_summary(runtime_config).model_dump(), stats=stats)
        if diagnostics_only and runtime_config.log_file.is_file() and not runtime_config.log_file.is_symlink():
            # Free-form log messages can contain transcripts or provider replies.
            # Export only severity counts; never copy message text into this ZIP.
            levels = dict.fromkeys(('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'), 0)
            with runtime_config.log_file.open(encoding='utf-8', errors='replace') as log:
                for line in log:
                    match = re.search(r'\b(DEBUG|INFO|WARNING|ERROR|CRITICAL)\b', line)
                    if match:
                        levels[match.group(1)] += 1
            _write_json(archive, 'logs/backend.log', {'message_text_omitted': True, 'levels': levels})
        elif not diagnostics_only and runtime_config.log_file.exists():
            _add_text_file_to_archive(
                archive,
                entry_name="logs/backend.log",
                source=runtime_config.log_file,
                stats=stats,
            )
        if not diagnostics_only:
            _add_recent_jobs(archive, runtime_config, stats, include_reports=request.include_reports)
        if request.include_reports:
            _add_optional_tree(
                archive,
                root=runtime_config.app_data.reports_dir,
                folder_name="reports",
                stats=stats,
            )
        if request.include_recordings:
            _add_optional_tree(
                archive,
                root=runtime_config.app_data.recordings_dir,
                folder_name="recordings",
                stats=stats,
            )
        if request.include_uploads:
            _add_optional_tree(
                archive,
                root=runtime_config.app_data.uploads_dir,
                folder_name="uploads",
                stats=stats,
            )
        _write_json(
            archive,
            "manifest.json",
            {
                "diagnostics_only": diagnostics_only,
                "bundle_id": bundle_id,
                "created_at": created_at.isoformat(),
                "expires_at": expires_at.isoformat(),
                "include_reports": request.include_reports,
                "include_recordings": request.include_recordings,
                "include_uploads": request.include_uploads,
                "runtime_metadata": _sanitize_for_bundle(runtime_metadata, stats),
                "redaction": {
                    **stats.as_dict(),
                    "secret_ref_policy": "full_redaction",
                },
            },
        )

    return SupportBundleCreateResponse(
        bundle_id=bundle_id,
        filename=bundle_path.name,
        size_bytes=bundle_path.stat().st_size,
        expires_at=expires_at,
    )
