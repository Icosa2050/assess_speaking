from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from urllib.parse import urlsplit

from pydantic import ValidationError

from app_backend.contracts import ErrorResponse
from app_core import backend_client
from app_core.app_data import build_app_data_paths, resolve_reports_dir
from app_core.bootstrap import PROJECT_ROOT, bootstrap_app_environment
from assessment_runtime.asr import describe_model_availability, ensure_model_downloaded, recommend_model_choice
from assessment_runtime.llm_client import (
    LLMClientError,
    health_check as llm_health_check,
    test_connection as test_llm_connection,
)
from assessment_runtime.recording_policy import MIN_REVIEW_SECONDS
import assessment_runtime.theme_library as theme_library_store
from scripts import progress_dashboard
from app_core.runtime_connections import connection_needs_no_secret, deserialize_connections, ensure_single_default_connection, serialize_connections
from app_core.runtime_providers import (
    DEFAULT_PROVIDER,
    connection_secret_ref,
    default_base_url,
    default_connection_label,
    default_setup_base_url,
    normalize_provider,
    provider_kind_from_choice,
    requires_api_key,
    resolved_base_url,
    runtime_base_url,
    service_base_url,
)
from app_core.runtime_resolver import active_connection, resolve_connection_runtime, sync_runtime_fields
from app_core.secret_store import clear_key_slot, other_key_slot, SecretStoreStatus, delete_secret, secret_store_status, set_secret, get_secret, SessionSecretStore, SERVICE_NAME
from app_core.state import (
    AssessmentJobState,
    DEFAULT_MODEL,
    DEFAULT_UI_LOCALE,
    DEFAULT_WHISPER_MODEL,
    ProviderConnection,
    TutorIntent,
    normalize_openrouter_app_title,
    normalize_openrouter_http_referer,
)
from app_core.tutor_capabilities import is_local_tutor_endpoint

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = build_app_data_paths().reports_dir
NEW_LANGUAGE_OPTION = "__new_language__"
BOOTSTRAP_KEY = "_vostavo_core_bootstrapped"
SKIP_BOOTSTRAP_ENV_VAR = "VOSTAVO_SKIP_BOOTSTRAP"


def _flag_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _dry_run_requested(request: dict[str, Any]) -> bool:
    return _flag_enabled(request.get("dry_run"))


def _secret_env_var_names(provider: str) -> tuple[str, ...]:
    normalized = normalize_provider(provider)
    if normalized == "openrouter":
        return ("OPENROUTER_API_KEY", "LLM_API_KEY")
    if normalized == "ollama":
        return ("OLLAMA_API_KEY", "LLM_API_KEY")
    return ("LLM_API_KEY",)

def _persist_connection_secret(connection: ProviderConnection, api_key: str) -> SecretStoreStatus:
    connection.secret_ref = str(connection.secret_ref or connection_secret_ref(connection.connection_id)).strip()
    if connection_needs_no_secret(connection):
        return SecretStoreStatus(persistent=False, backend_name="not_required")
    if not str(api_key or "").strip():
        return delete_secret(connection.secret_ref, env_var_names=_secret_env_var_names(connection.provider_kind))
    status = set_secret(connection.secret_ref, str(api_key).strip(), env_var_names=_secret_env_var_names(connection.provider_kind))
    if connection.provider_kind in {"xai", "groq", "openrouter"}:
        persistent = status.persistent and get_secret(connection.secret_ref) == str(api_key).strip()
        connection.provider_metadata["persistent"] = persistent
        if persistent:
            SessionSecretStore().delete_secret(SERVICE_NAME, connection.secret_ref)
        else:
            SessionSecretStore().set_secret(SERVICE_NAME, connection.secret_ref, str(api_key).strip())
    return status


def resolve_log_dir(log_dir: str | Path | None = None) -> Path:
    return resolve_reports_dir(log_dir)


def load_theme_library(log_dir: str | Path | None = None) -> dict:
    return theme_library_store.load_theme_library(resolve_log_dir(log_dir))


def load_workspace_prefs(log_dir: str | Path | None = None) -> dict:
    prefs = theme_library_store.load_workspace_prefs(resolve_log_dir(log_dir))
    if "whisper_model" in prefs:
        prefs["whisper_model"] = DEFAULT_WHISPER_MODEL
    return prefs


def tutor_preferences(prefs: dict) -> tuple[TutorIntent, int]:
    """Old profiles do not imply a choice, even if they contain a working account."""
    intent = prefs.get("tutor_intent")
    revision = prefs.get("tutor_revision")
    return (intent if intent in ("local", "tutor") else "unset",
            revision if type(revision) is int and revision >= 0 else 0)


def advance_tutor_revision(prefs: dict) -> None:
    prefs["tutor_revision"] = tutor_preferences(prefs)[1] + 1


def save_workspace_prefs(log_dir: str | Path | None, prefs: dict) -> None:
    theme_library_store.save_workspace_prefs(resolve_log_dir(log_dir), prefs)


def save_theme_library(log_dir: str | Path | None, library: dict) -> None:
    theme_library_store.save_theme_library(resolve_log_dir(log_dir), library)


def needs_runtime_setup(state) -> bool:
    prefs = getattr(state, "prefs", state)
    connections = list(getattr(prefs, "connections", []) or [])
    return not bool(connections) and not bool(getattr(prefs, "setup_complete", False))


def build_provider_connection(
    *,
    provider_choice: str,
    label: str,
    model: str,
    base_url: str = "",
    api_key: str = "",
    openrouter_http_referer: str = "",
    openrouter_app_title: str = "",
    existing_connection: ProviderConnection | None = None,
) -> ProviderConnection:
    if provider_kind_from_choice(provider_choice) == "chatgpt":
        raise ValueError("Use Sign in with ChatGPT to connect this account.")
    if provider_kind_from_choice(provider_choice) in {"xai", "groq", "openrouter"}:
        runtime_base_url(provider_kind_from_choice(provider_choice), base_url)
    # Never substitute a default here: the global default is a cloud model id
    # that a local Ollama or LM Studio server cannot run.
    if not str(model or "").strip():
        raise ValueError("Choose a provider model before saving.")
    connection = existing_connection or ProviderConnection(connection_id=uuid4().hex)
    connection.connection_id = str(connection.connection_id or uuid4().hex)
    connection.provider_kind = provider_kind_from_choice(provider_choice)
    connection.label = str(label or default_connection_label(provider_choice)).strip() or default_connection_label(provider_choice)
    connection.default_model = str(model).strip()
    sanitized_base_url = sanitize_setup_base_url(provider_choice, base_url)
    if provider_choice in {"ollama_local", "lmstudio_local"} and sanitized_base_url:
        try:
            parsed_url = urlsplit(sanitized_base_url)
            valid_url = parsed_url.scheme == "http" and bool(parsed_url.hostname) and parsed_url.port is not None
            valid_url = valid_url and not (parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment)
        except ValueError:
            valid_url = False
        if not valid_url:
            raise ValueError("Enter a valid local provider address.")
    connection.base_url = str(
        sanitized_base_url or default_setup_base_url(provider_choice) or default_base_url(connection.provider_kind)
    ).strip()
    connection.secret_ref = str(connection.secret_ref or connection_secret_ref(connection.connection_id)).strip()
    connection.is_local = provider_choice in {"ollama_local", "lmstudio_local"} or is_local_tutor_endpoint(connection.base_url)
    connection.auth_mode = "bearer" if requires_api_key(connection.provider_kind) or str(api_key or "").strip() else "none"
    metadata: dict[str, Any] = {}
    if connection.provider_kind == "openrouter":
        metadata = {
            "http_referer": normalize_openrouter_http_referer(
                openrouter_http_referer,
                require_valid=True,
            ),
            "app_title": normalize_openrouter_app_title(openrouter_app_title),
        }
        if (existing_connection is not None and existing_connection.provider_kind == "openrouter"
                and existing_connection.provider_metadata.get("auth") == "openrouter-pkce"):
            metadata["auth"] = "openrouter-pkce"
            if existing_connection.provider_metadata.get("needs_test"):
                metadata["needs_test"] = True
            # Older sign-ins omitted the defaults. Don't advance the revision just to spell them out.
            for name, default in (("http_referer", normalize_openrouter_http_referer(None)),
                                  ("app_title", normalize_openrouter_app_title(None))):
                if name not in existing_connection.provider_metadata and metadata[name] == default:
                    del metadata[name]
    elif connection.provider_kind == "ollama":
        metadata = {"deployment": "local" if provider_choice == "ollama_local" or connection.is_local else "cloud"}
    elif connection.provider_kind == "lmstudio":
        metadata = {"deployment": "local", "token_optional": True}
    elif connection.provider_kind == "openai_compatible":
        metadata = {"deployment": "custom"}
    connection.provider_metadata = metadata
    return connection


def provider_choice_for_connection(connection: ProviderConnection | None, fallback_provider: str = DEFAULT_PROVIDER) -> str:
    if connection is None:
        provider = normalize_provider(fallback_provider)
        if provider == "ollama":
            return "ollama_local"
        if provider == "lmstudio":
            return "lmstudio_local"
        return provider
    if connection.provider_kind == "ollama":
        deployment = str(connection.provider_metadata.get("deployment") or "").strip().lower()
        if deployment == "cloud" or not connection.is_local:
            return "ollama_cloud"
        return "ollama_local"
    if connection.provider_kind == "lmstudio":
        return "lmstudio_local"
    return connection.provider_kind


class KeyStorageError(ValueError):
    """The replacement could not be staged. The committed credential is unchanged."""


def _session_only(connection: ProviderConnection) -> bool:
    return (connection.provider_kind in {"openrouter", "groq", "xai"}
            and connection.provider_metadata.get("persistent") is False and not secret_store_status().persistent)


def retry_key_cleanup(log_dir) -> None:
    prefs = load_workspace_prefs(log_dir)
    pending = prefs.get("pending_key_cleanup", [])
    active = {item.secret_ref for item in deserialize_connections(prefs.get("connections"))}
    remaining = [ref for ref in pending if ref not in active and not clear_key_slot(ref)]
    if remaining != pending:
        prefs["pending_key_cleanup"] = remaining
        try:
            save_workspace_prefs(log_dir, prefs)
        except OSError:
            # The account already committed. A retry can safely confirm removal again.
            return


def save_provider_connection(
    state,
    connection: ProviderConnection,
    *,
    api_key: str = "",
    persist_draft: bool = False,
    keep_active: bool = False,
    credential_changed: bool = False,
) -> SecretStoreStatus:
    provided_api_key = str(api_key or "").strip()
    existing = list(getattr(state.prefs, "connections", []) or [])
    retire = []
    previous = next((c for c in existing if c.connection_id == connection.connection_id), None)
    session_change = (previous is not None and credential_changed and _session_only(previous)
                      and (not provided_api_key or connection.provider_kind in {"openrouter", "groq", "xai"}))
    if (previous and not session_change and previous.secret_ref and credential_changed and connection.provider_kind != "chatgpt"
            and (provided_api_key or not connection_needs_no_secret(previous))):
        reference = other_key_slot(previous.secret_ref)
        if any(c.connection_id != connection.connection_id and reference == c.secret_ref for c in existing):
            raise ValueError("This account needs a separate key. Add it as a new account.")
        if not clear_key_slot(reference):
            raise KeyStorageError("Could not prepare secure storage. Check your keychain and try again.")
        if connection_needs_no_secret(previous):
            # Keyless accounts have nothing to retire on deletion. Track a first
            # staged key before writing it, in case the app exits before commit.
            prefs = load_workspace_prefs(state.prefs.log_dir)
            prefs["pending_key_cleanup"] = sorted(set(prefs.get("pending_key_cleanup", []) + [reference]))
            save_workspace_prefs(state.prefs.log_dir, prefs)
        retire.append(previous.secret_ref)
        connection.secret_ref = reference
    updated: list[ProviderConnection] = []
    replaced = False
    for item in existing:
        if item.connection_id == connection.connection_id:
            updated.append(connection)
            replaced = True
        else:
            updated.append(item)
    if not replaced:
        updated.append(connection)
    state.prefs.connections, state.prefs.active_connection_id = ensure_single_default_connection(
        updated,
        active_connection_id=(state.prefs.active_connection_id or "__missing__") if keep_active else connection.connection_id,
    )
    state.prefs.setup_complete = bool(state.prefs.connections)
    if not keep_active:
        sync_runtime_fields(state.prefs)
    # Only the edited account owns this credential. Never re-save it under the active ID.
    state.prefs.llm_api_key = ""
    try:
        if connection.provider_kind == "chatgpt" or (previous and not credential_changed) or session_change:
            secret_status = secret_store_status()
            if previous and "persistent" in previous.provider_metadata:
                connection.provider_metadata.setdefault("persistent", previous.provider_metadata["persistent"])
        elif retire:
            # A session-only fallback cannot replace a key that has to survive a restart.
            secret_status = secret_store_status()
            if provided_api_key:
                secret_status = set_secret(connection.secret_ref, provided_api_key)
                if not secret_status.persistent or get_secret(connection.secret_ref) != provided_api_key:
                    raise KeyStorageError("Could not save your new key. Unlock your keychain and try again.")
                if connection.provider_kind in {"openrouter", "groq", "xai"}:
                    connection.provider_metadata["persistent"] = True
        else:
            secret_status = _persist_connection_secret(connection, provided_api_key)
        save_state_preferences(state, persist_draft=persist_draft, tutor_changed=credential_changed, retire=retire)
        if session_change:
            SessionSecretStore().set_secret(SERVICE_NAME, previous.secret_ref, provided_api_key)
            if active_connection(state.prefs) is connection:
                sync_runtime_fields(state.prefs)
    except Exception:  # quality: allow[broad-except] discard uncommitted credentials, preserving the original slot
        if retire or not previous and connection.provider_kind != "chatgpt":
            saved = load_workspace_prefs(state.prefs.log_dir)
            if not any(item.secret_ref == connection.secret_ref for item in deserialize_connections(saved.get("connections"))):
                if connection.secret_ref in saved.get("pending_key_cleanup", []):
                    retry_key_cleanup(state.prefs.log_dir)
                else:
                    clear_key_slot(connection.secret_ref)
        raise
    return secret_status


def set_default_provider_connection(
    state,
    connection_id: str,
    *,
    persist_draft: bool = False,
    access_changed: bool = False,
    tutor_intent: TutorIntent | None = None,
) -> bool:
    connection_id = str(connection_id or "").strip()
    existing = list(getattr(state.prefs, "connections", []) or [])
    if not connection_id or not any(item.connection_id == connection_id for item in existing):
        return False
    state.prefs.connections, state.prefs.active_connection_id = ensure_single_default_connection(
        existing,
        active_connection_id=connection_id,
    )
    state.prefs.setup_complete = bool(state.prefs.connections)
    sync_runtime_fields(state.prefs)
    save_state_preferences(state, persist_draft=persist_draft, tutor_changed=access_changed, tutor_intent=tutor_intent)
    return True


def delete_provider_connection(
    state,
    connection_id: str,
    *,
    persist_draft: bool = False,
) -> bool:
    connection_id = str(connection_id or "").strip()
    existing = list(getattr(state.prefs, "connections", []) or [])
    if not connection_id or not existing:
        return False

    remaining: list[ProviderConnection] = []
    removed: ProviderConnection | None = None
    for connection in existing:
        if connection.connection_id == connection_id and removed is None:
            removed = connection
        else:
            remaining.append(connection)
    if removed is None:
        return False

    retire = []
    session_only = _session_only(removed)
    if not session_only and removed.provider_kind != "chatgpt" and removed.secret_ref:
        retire = [removed.secret_ref, other_key_slot(removed.secret_ref)]
        if connection_needs_no_secret(removed):
            pending = load_workspace_prefs(state.prefs.log_dir).get("pending_key_cleanup", [])
            retire = [ref for ref in retire if ref in pending]

    next_active_id = state.prefs.active_connection_id
    if next_active_id == connection_id:
        next_active_id = "__missing__"

    state.prefs.connections, state.prefs.active_connection_id = ensure_single_default_connection(
        remaining,
        active_connection_id=next_active_id,
    )
    state.prefs.setup_complete = bool(state.prefs.connections)

    if active_connection(state.prefs) is None:
        state.prefs.active_connection_id = "__missing__" if remaining else ""
    # Removing a different account must never write the active account's resolved key.
    state.prefs.llm_api_key = ""
    save_state_preferences(state, persist_draft=persist_draft, retire=retire)
    if session_only:
        SessionSecretStore().delete_secret(SERVICE_NAME, removed.secret_ref)
    return True


def add_theme(
    library: dict,
    *,
    language_code: str,
    language_label: str,
    title: str,
    level: str,
    task_family: str,
) -> dict:
    return theme_library_store.add_theme(
        library,
        language_code=language_code,
        language_label=language_label,
        title=title,
        level=level,
        task_family=task_family,
    )


def language_codes(library: dict) -> list[str]:
    return theme_library_store.language_options(library)


def language_label(library: dict, language_code: str) -> str:
    return theme_library_store.language_label(library, language_code)


def themes_for_language_and_level(library: dict, language_code: str, level: str) -> list[dict]:
    return theme_library_store.themes_for_language_and_level(library, language_code, level)


def theme_option_label(theme_entry: dict) -> str:
    level = str(theme_entry.get("level") or "").upper()
    title = str(theme_entry.get("title") or "").strip()
    return f"{level} - {title}" if level else title


def theme_entry_id(theme_entry: dict) -> str:
    title = str(theme_entry.get("title") or "").strip().lower()
    title = re.sub(r"[^a-z0-9]+", "-", title).strip("-") or "theme"
    level = str(theme_entry.get("level") or "").strip().lower() or "b1"
    return f"{level}-{title}"


def validate_theme_submission(
    *,
    manage_mode: str,
    language_code: str,
    language_label_text: str,
    theme_title: str,
) -> dict[str, str]:
    errors: dict[str, str] = {}
    if manage_mode == NEW_LANGUAGE_OPTION:
        if not language_code.strip():
            errors["language_code"] = "language_code"
        if not language_label_text.strip():
            errors["language_label"] = "language_label"
    if not theme_title.strip():
        errors["theme_title"] = "theme_title"
    return errors


def build_practice_brief(
    *,
    task_family: str,
    theme: str,
    target_duration_sec: int,
    language_code: str,
) -> dict[str, Any]:
    theme = (theme or "").strip()
    minutes = round(float(target_duration_sec) / 60.0, 1)
    prompts = theme_library_store.practice_brief_templates()
    localized = prompts.get(language_code, prompts["en"])
    prompt_template = str(localized.get(task_family) or localized["free_monologue"])
    default_duration_key = "default_duration_minutes" if minutes >= 1 else "default_duration_seconds"
    duration_template = (localized.get("default_duration_one_minute") if minutes == 1 else None) or localized[default_duration_key]
    default_duration = str(duration_template).format(minutes=minutes, seconds=target_duration_sec)
    return {
        "prompt": prompt_template.format(theme=theme),
        "success_focus": [default_duration, *localized["success_focus"]],
    }


def _explicit_last_setup(prefs: dict[str, Any]) -> dict[str, Any]:
    payload = prefs.get("last_setup")
    return payload if isinstance(payload, dict) else {}


def _draft_preferences_from_state(state) -> dict[str, Any]:
    return {
        "speaker_id": str(state.draft.speaker_id or "").strip(),
        "learning_language": str(state.draft.learning_language or "").strip().lower(),
        "cefr_level": str(state.draft.cefr_level or "").strip().upper(),
        "theme": str(state.draft.theme_label or "").strip(),
        "task_family": str(state.draft.task_family or "").strip(),
        "target_duration_sec": int(state.draft.duration_sec or 90),
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _speaker_profiles(prefs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    payload = prefs.get("speaker_profiles")
    if not isinstance(payload, dict):
        return {}
    profiles: dict[str, dict[str, Any]] = {}
    for raw_speaker_id, raw_profile in payload.items():
        speaker_id = str(raw_speaker_id or "").strip()
        if not speaker_id or not isinstance(raw_profile, dict):
            continue
        profiles[speaker_id] = {
            "speaker_id": speaker_id,
            "learning_language": str(raw_profile.get("learning_language") or "").strip().lower(),
            "cefr_level": str(raw_profile.get("cefr_level") or "").strip().upper(),
            "theme": str(raw_profile.get("theme") or "").strip(),
            "task_family": str(raw_profile.get("task_family") or "").strip(),
            "target_duration_sec": raw_profile.get("target_duration_sec"),
            "updated_at": str(raw_profile.get("updated_at") or "").strip(),
        }
    return profiles


def _history_draft_preferences(record: object) -> dict[str, Any]:
    payload = load_report_payload(getattr(record, "report_path", ""))
    report = payload.get("report") if isinstance(payload, dict) and isinstance(payload.get("report"), dict) else {}
    report_input = report.get("input") if isinstance(report.get("input"), dict) else {}
    baseline = payload.get("baseline_comparison") if isinstance(payload, dict) and isinstance(payload.get("baseline_comparison"), dict) else {}
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    cefr_estimate = scores.get("cefr_estimate") if isinstance(scores.get("cefr_estimate"), dict) else {}
    meta = payload.get("meta") if isinstance(payload, dict) and isinstance(payload.get("meta"), dict) else {}
    practice = meta.get("practice") if isinstance(meta.get("practice"), dict) else {}
    saved_goal = practice.get("goal") if practice else baseline.get("level") or cefr_estimate.get("level")
    return {
        "speaker_id": str(getattr(record, "speaker_id", "") or report_input.get("speaker_id") or "").strip(),
        "learning_language": str(
            getattr(record, "learning_language", "")
            or report_input.get("learning_language")
            or report_input.get("expected_language")
            or report_input.get("language_profile_key")
            or ""
        ).strip().lower(),
        "cefr_level": str(saved_goal or "").strip().upper(),
        "theme": str(getattr(record, "theme", "") or report_input.get("theme") or "").strip(),
        "task_family": str(getattr(record, "task_family", "") or report_input.get("task_family") or "").strip(),
        "target_duration_sec": report_input.get("target_duration_sec") or getattr(record, "target_duration_sec", ""),
        "updated_at": str(getattr(getattr(record, "timestamp", None), "isoformat", lambda: "")() or "").strip(),
    }


def _latest_history_draft_preferences(log_dir: str | Path | None, *, speaker_id: str = "") -> dict[str, Any]:
    selected_speaker = str(speaker_id or "").strip()
    for record in reversed(load_history_records(log_dir)):
        record_speaker = str(getattr(record, "speaker_id", "") or "").strip()
        if selected_speaker and record_speaker != selected_speaker:
            continue
        draft = _history_draft_preferences(record)
        if draft.get("speaker_id") or draft.get("learning_language") or draft.get("theme"):
            return draft
    return {}


def _resolved_draft_preferences(
    prefs: dict[str, Any],
    *,
    log_dir: str | Path | None,
    current_speaker_id: str = "",
) -> dict[str, Any]:
    def _timestamp(value: dict[str, Any]) -> tuple[int, float]:
        raw = str(value.get("updated_at") or "").strip()
        if not raw:
            return (0, 0.0)
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return (0, 0.0)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        else:
            parsed = parsed.astimezone(UTC)
        return (1, parsed.timestamp())

    def _pick_more_recent(*candidates: dict[str, Any]) -> dict[str, Any]:
        populated = [candidate for candidate in candidates if candidate]
        if not populated:
            return {}
        return max(populated, key=_timestamp)

    explicit_last_setup = _explicit_last_setup(prefs)
    selected_speaker = str(current_speaker_id or "").strip()
    profiles = _speaker_profiles(prefs)
    history_fallback = _latest_history_draft_preferences(log_dir, speaker_id=selected_speaker)
    if selected_speaker and selected_speaker in profiles:
        return _pick_more_recent(profiles[selected_speaker], history_fallback)
    if explicit_last_setup:
        explicit_speaker = str(explicit_last_setup.get("speaker_id") or "").strip()
        if not selected_speaker or explicit_speaker == selected_speaker:
            return _pick_more_recent(explicit_last_setup, history_fallback)
    if history_fallback:
        return history_fallback
    if explicit_last_setup:
        return explicit_last_setup
    return {}


def _load_runtime_connections(prefs: dict[str, Any]) -> tuple[list[ProviderConnection], str]:
    connections = deserialize_connections(prefs.get("connections"))
    active_connection_id = str(prefs.get("active_connection_id") or "").strip()
    connections, active_connection_id = ensure_single_default_connection(connections, active_connection_id)
    return connections, active_connection_id


def build_client_snapshot(state) -> dict[str, Any]:
    connection = active_connection(state.prefs)
    if connection is None:
        return {
            "has_active_connection": False,
            "provider_requires_auth": False,
            "has_saved_secret": False,
            "credentials_missing": False,
            "secure_storage_persistent": secret_store_status().persistent,
            "credential_state": "no_connection",
        }

    runtime = resolve_connection_runtime(connection)
    provider_requires_auth = requires_api_key(runtime.provider)
    has_saved_secret = bool(runtime.api_key)
    credentials_missing = provider_requires_auth and not has_saved_secret
    credential_state = "not_required"
    if provider_requires_auth:
        credential_state = "saved" if has_saved_secret else "missing"
    return {
        "has_active_connection": True,
        "provider_requires_auth": provider_requires_auth,
        "has_saved_secret": has_saved_secret,
        "credentials_missing": credentials_missing,
        "secure_storage_persistent": (secret_store_status(
            env_var_names=_secret_env_var_names(connection.provider_kind)
        ).persistent if not connection_needs_no_secret(connection) else False),
        "credential_state": credential_state,
    }


def build_support_bundle_request(
    state,
    *,
    include_reports: bool = False,
    include_recordings: bool = False,
    include_uploads: bool = False,
    include_runtime_health: bool = False,
) -> dict[str, Any]:
    from app_core.diagnostics import collect_support_bundle_diagnostics

    return {
        "include_reports": bool(include_reports),
        "include_recordings": bool(include_recordings),
        "include_uploads": bool(include_uploads),
        "client_snapshot": build_client_snapshot(state),
        "client_diagnostics": collect_support_bundle_diagnostics(
            state,
            include_runtime_health=include_runtime_health,
        ),
    }


def create_support_bundle_archive(
    state,
    *,
    include_reports: bool = False,
    include_recordings: bool = False,
    include_uploads: bool = False,
    include_runtime_health: bool = False,
):
    request = build_support_bundle_request(
        state,
        include_reports=include_reports,
        include_recordings=include_recordings,
        include_uploads=include_uploads,
        include_runtime_health=include_runtime_health,
    )
    created = backend_client.create_support_bundle(
        request,
        log_dir=getattr(state.prefs, "log_dir", "") or None,
    )
    if not str(getattr(created, "bundle_id", "") or "").strip():
        raise RuntimeError("Support bundle could not be created.")
    return created


def export_support_bundle_archive(
    state,
    *,
    destination: str | Path,
    include_reports: bool = False,
    include_recordings: bool = False,
    include_uploads: bool = False,
    include_runtime_health: bool = False,
) -> Path:
    created = create_support_bundle_archive(
        state,
        include_reports=include_reports,
        include_recordings=include_recordings,
        include_uploads=include_uploads,
        include_runtime_health=include_runtime_health,
    )
    bundle_id = str(getattr(created, "bundle_id", "") or "").strip()
    if not bundle_id:
        raise RuntimeError("Support bundle could not be created.")
    return backend_client.download_support_bundle(
        bundle_id,
        destination=destination,
        log_dir=getattr(state.prefs, "log_dir", "") or None,
    )


def hydrate_state_from_storage(state) -> Any:
    if os.environ.get(SKIP_BOOTSTRAP_ENV_VAR) == "1":
        return state
    if hasattr(state, "__dict__") and getattr(state, BOOTSTRAP_KEY, False):
        return state
    bootstrap_app_environment(log_dir=getattr(state.prefs, "log_dir", "") or DEFAULT_LOG_DIR)
    prefs = load_workspace_prefs(getattr(state.prefs, "log_dir", "") or DEFAULT_LOG_DIR)
    library_log_dir = prefs.get("log_dir") or getattr(state.prefs, "log_dir", "") or DEFAULT_LOG_DIR
    library = load_theme_library(library_log_dir)
    state.prefs.ui_locale = str(prefs.get("ui_locale") or state.prefs.ui_locale or DEFAULT_UI_LOCALE)
    state.prefs.provider = normalize_provider(prefs.get("provider") or state.prefs.provider or DEFAULT_PROVIDER)
    state.prefs.model = str(prefs.get("model") or state.prefs.model or DEFAULT_MODEL)
    state.prefs.llm_base_url = resolved_base_url(
        state.prefs.provider,
        prefs.get("llm_base_url") or getattr(state.prefs, "llm_base_url", ""),
    )
    state.prefs.whisper_model = DEFAULT_WHISPER_MODEL
    state.prefs.whisper_cache_dir = str(
        prefs.get("whisper_cache_dir")
        or state.prefs.whisper_cache_dir
        or build_app_data_paths().whisper_cache_dir
    ).strip()
    state.prefs.llm_api_key = ""
    state.prefs.openrouter_http_referer = normalize_openrouter_http_referer(
        prefs.get("openrouter_http_referer") or state.prefs.openrouter_http_referer
    )
    state.prefs.openrouter_app_title = normalize_openrouter_app_title(
        prefs.get("openrouter_app_title") or state.prefs.openrouter_app_title
    )
    state.prefs.tutor_intent, state.prefs.tutor_revision = tutor_preferences(prefs)
    state.prefs.connections, state.prefs.active_connection_id = _load_runtime_connections(prefs)
    state.prefs.setup_complete = bool(prefs.get("setup_complete")) or bool(state.prefs.connections)
    state.prefs.log_dir = str(resolve_log_dir(prefs.get("log_dir") or state.prefs.log_dir or DEFAULT_LOG_DIR))
    bootstrap_app_environment(log_dir=state.prefs.log_dir, whisper_cache_dir=state.prefs.whisper_cache_dir)
    if state.prefs.connections and active_connection(state.prefs) is not None:
        sync_runtime_fields(state.prefs)

    explicit_last_setup = _explicit_last_setup(prefs)
    last_setup_speaker_id = str(explicit_last_setup.get("speaker_id") or "").strip()
    draft_prefs = _resolved_draft_preferences(
        prefs,
        log_dir=state.prefs.log_dir,
        current_speaker_id=str(state.draft.speaker_id or last_setup_speaker_id).strip(),
    )
    state.draft.speaker_id = str(state.draft.speaker_id or last_setup_speaker_id or "")
    state.draft.learning_language = str(
        draft_prefs.get("learning_language")
        or state.draft.learning_language
        or "it"
    ).strip().lower()
    state.draft.learning_language_label = language_label(library, state.draft.learning_language)
    state.draft.cefr_level = str(draft_prefs.get("cefr_level") or state.draft.cefr_level or "B1").upper()
    state.draft.duration_sec = int(float(draft_prefs.get("target_duration_sec") or state.draft.duration_sec or 90))
    state.draft.theme_label = str(draft_prefs.get("theme") or state.draft.theme_label or "").strip()
    state.draft.task_family = str(draft_prefs.get("task_family") or state.draft.task_family or "free_monologue")
    if state.draft.theme_label:
        matching = next(
            (
                item
                for item in themes_for_language_and_level(library, state.draft.learning_language, state.draft.cefr_level)
                if str(item.get("title") or "").strip() == state.draft.theme_label
            ),
            None,
        )
        if matching:
            state.draft.theme_id = theme_entry_id(matching)
            state.draft.task_family = str(matching.get("task_family") or state.draft.task_family)
        elif not state.draft.theme_id:
            state.draft.theme_id = theme_entry_id({"title": state.draft.theme_label, "level": state.draft.cefr_level})
        state.draft.prompt_text = build_practice_brief(
            task_family=state.draft.task_family,
            theme=state.draft.theme_label,
            target_duration_sec=state.draft.duration_sec,
            language_code=state.draft.learning_language,
        )["prompt"]
    setattr(state, BOOTSTRAP_KEY, True)
    return state


def save_state_preferences(state, *, persist_draft: bool = True, tutor_changed: bool = False,
                           tutor_intent: TutorIntent | None = None, retire: list[str] | None = None) -> SecretStoreStatus:
    bootstrap_app_environment(log_dir=state.prefs.log_dir, whisper_cache_dir=state.prefs.whisper_cache_dir)
    current_api_key = str(getattr(state.prefs, "llm_api_key", "") or "").strip()
    if state.prefs.connections:
        state.prefs.connections, state.prefs.active_connection_id = ensure_single_default_connection(
            list(state.prefs.connections or []),
            active_connection_id=state.prefs.active_connection_id,
        )
        if active_connection(state.prefs) is not None:
            sync_runtime_fields(state.prefs)
    active = active_connection(state.prefs)
    if (active is not None and current_api_key and active.provider_kind != "chatgpt"
            and not connection_needs_no_secret(active)):
        secret_status = _persist_connection_secret(active, current_api_key)
    elif active is not None and connection_needs_no_secret(active):
        secret_status = SecretStoreStatus(persistent=False, backend_name="not_required")
    else:
        secret_status = secret_store_status(env_var_names=_secret_env_var_names(state.prefs.provider))
    stored = load_workspace_prefs(state.prefs.log_dir or DEFAULT_LOG_DIR)
    prefs = {
        **(stored if isinstance(stored, dict) else {}),
        "ui_locale": state.prefs.ui_locale,
        "provider": normalize_provider(state.prefs.provider),
        "model": state.prefs.model,
        "llm_base_url": resolved_base_url(state.prefs.provider, getattr(state.prefs, "llm_base_url", "")),
        "whisper_model": state.prefs.whisper_model,
        "whisper_cache_dir": state.prefs.whisper_cache_dir,
        "openrouter_http_referer": state.prefs.openrouter_http_referer,
        "openrouter_app_title": state.prefs.openrouter_app_title,
        "active_connection_id": state.prefs.active_connection_id,
        "connections": serialize_connections(list(state.prefs.connections or [])),
        "setup_complete": bool(state.prefs.setup_complete or state.prefs.connections),
        "log_dir": str(resolve_log_dir(state.prefs.log_dir or DEFAULT_LOG_DIR)),
    }
    prefs.pop("openrouter_api_key", None)
    prefs.pop("llm_api_key", None)
    for legacy_key in (
        "speaker_id",
        "learning_language",
        "language",
        "cefr_level",
        "theme",
        "task_family",
        "target_duration_sec",
        "updated_at",
    ):
        prefs.pop(legacy_key, None)
    if persist_draft:
        draft_prefs = _draft_preferences_from_state(state)
        prefs["last_setup"] = draft_prefs
        profiles = _speaker_profiles(prefs)
        if draft_prefs["speaker_id"]:
            profiles[draft_prefs["speaker_id"]] = draft_prefs
        prefs["speaker_profiles"] = profiles
    if tutor_intent is not None and tutor_intent != tutor_preferences(prefs)[0]:
        prefs["tutor_intent"] = tutor_intent
        tutor_changed = True
    if (tutor_changed or prefs["connections"] != stored.get("connections", [])
            or prefs["active_connection_id"] != stored.get("active_connection_id", "")):
        advance_tutor_revision(prefs)
    if retire:
        prefs["pending_key_cleanup"] = sorted(set(prefs.get("pending_key_cleanup", []) + retire))
    save_workspace_prefs(state.prefs.log_dir or DEFAULT_LOG_DIR, prefs)
    if retire:
        retry_key_cleanup(state.prefs.log_dir)
    state.prefs.tutor_intent, state.prefs.tutor_revision = tutor_preferences(prefs)
    if state.prefs.connections and active_connection(state.prefs) is not None:
        sync_runtime_fields(state.prefs)
    state.prefs.setup_complete = bool(state.prefs.setup_complete or state.prefs.connections)
    return secret_status


def whisper_model_status(model_size: str) -> dict[str, Any]:
    availability = describe_model_availability(model_size)
    recommendation = recommend_model_choice()
    availability["recommended"] = recommendation.get("model") == model_size
    availability["recommendation_reason"] = recommendation.get("reason") or ""
    return availability


def download_whisper_model(model_size: str, *, progress_callback=None) -> dict[str, Any]:
    ensure_model_downloaded(model_size, progress_callback=progress_callback)
    return whisper_model_status(model_size)


def sanitize_setup_base_url(provider_choice: str = "", base_url: str = "") -> str:
    candidate = str(base_url or "").strip().rstrip("/")
    normalized_choice = str(provider_choice or "").strip().lower()
    if not candidate:
        return ""
    if normalized_choice == "ollama_local":
        for suffix in ("/api/v1", "/v1", "/api"):
            if candidate.lower().endswith(suffix):
                candidate = candidate[: -len(suffix)].rstrip("/")
                break
    elif normalized_choice == "lmstudio_local" and candidate.lower().endswith("/v1"):
        candidate = f"{candidate[:-len('/v1')].rstrip('/')}/v1"
    return candidate.rstrip("/")


def _runtime_setup_test_timeout(provider_choice: str = "", base_url: str = "", timeout_sec: float = 10.0) -> float:
    selected_choice = str(provider_choice or "").strip().lower()
    candidate = str(base_url or "").strip().lower()
    is_local_setup_provider = selected_choice in {"ollama_local", "lmstudio_local"}
    is_localhost_endpoint = "localhost" in candidate or "127.0.0.1" in candidate
    if selected_choice in {"chatgpt", "xai", "groq"}:
        return max(float(timeout_sec), 60.0)
    if selected_choice == "openrouter":
        return max(float(timeout_sec), 60.0)
    if is_local_setup_provider or is_localhost_endpoint:
        return max(float(timeout_sec), 30.0)
    return float(timeout_sec)


def _health_payload_models(payload: dict[str, Any] | None) -> list[str]:
    if not isinstance(payload, dict):
        return []
    discovered: list[str] = []
    for collection_key in ("data", "models"):
        items = payload.get(collection_key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            for value_key in ("id", "name", "model", "slug"):
                candidate = str(item.get(value_key) or "").strip()
                if candidate:
                    if candidate not in discovered:
                        discovered.append(candidate)
                    break
    return discovered


def _first_model_from_health_payload(payload: dict[str, Any] | None) -> str:
    models = _health_payload_models(payload)
    return models[0] if models else ""


def discover_runtime_models(
    *,
    provider: str,
    provider_choice: str = "",
    base_url: str = "",
    api_key: str = "",
    openrouter_http_referer: str = "",
    openrouter_app_title: str = "",
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    normalized_provider = provider_kind_from_choice(provider_choice or provider)
    sanitized_base_url = sanitize_setup_base_url(provider_choice, base_url)
    if provider_choice and not sanitized_base_url:
        sanitized_base_url = default_setup_base_url(provider_choice)
    health_result = llm_health_check(
        provider=normalized_provider,
        base_url=sanitized_base_url or runtime_base_url(normalized_provider, sanitized_base_url),
        api_key=api_key,
        timeout_sec=timeout_sec,
        openrouter_http_referer=openrouter_http_referer,
        openrouter_app_title=openrouter_app_title,
    )
    health_payload = health_result.get("payload") or {}
    return {
        "provider": normalized_provider,
        "base_url": runtime_base_url(normalized_provider, sanitized_base_url),
        "service_base_url": service_base_url(normalized_provider, sanitized_base_url),
        "health_endpoint": str(health_result.get("endpoint") or ""),
        "health_payload": health_payload,
        "models": _health_payload_models(health_payload),
    }


def test_runtime_connection(
    *,
    provider: str,
    model: str,
    provider_choice: str = "",
    base_url: str = "",
    api_key: str = "",
    openrouter_http_referer: str = "",
    openrouter_app_title: str = "",
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    normalized_provider = provider_kind_from_choice(provider_choice or provider)
    sanitized_base_url = sanitize_setup_base_url(provider_choice, base_url)
    if provider_choice and not sanitized_base_url:
        sanitized_base_url = default_setup_base_url(provider_choice)
    timeout_sec = _runtime_setup_test_timeout(provider_choice, sanitized_base_url or base_url, timeout_sec)
    resolved_url = runtime_base_url(normalized_provider, sanitized_base_url)
    health_result = llm_health_check(
        provider=normalized_provider,
        base_url=sanitized_base_url or resolved_url,
        api_key=api_key,
        timeout_sec=min(timeout_sec, 10.0) if normalized_provider == "openrouter" else timeout_sec,
        openrouter_http_referer=openrouter_http_referer,
        openrouter_app_title=openrouter_app_title,
    )
    health_payload = health_result.get("payload") or {}
    resolved_model = str(model or "").strip() or _first_model_from_health_payload(health_payload)
    if not resolved_model:
        raise ValueError("Enter a model name or use a provider that exposes models in the health check.")
    test_payload = test_llm_connection(
        provider=normalized_provider,
        model=resolved_model,
        base_url=resolved_url,
        api_key=api_key,
        timeout_sec=timeout_sec,
        openrouter_http_referer=openrouter_http_referer,
        openrouter_app_title=openrouter_app_title,
    )
    return {
        "provider": normalized_provider,
        "base_url": resolved_url,
        "service_base_url": service_base_url(normalized_provider, sanitized_base_url),
        "health_endpoint": str(health_result.get("endpoint") or ""),
        "models": _health_payload_models(health_payload),
        "health_payload": health_payload,
        "models_payload": health_payload,
        "test_payload": test_payload,
    }


# Keep the public helper name for call sites, but prevent pytest from
# mis-collecting it as a module-level test function.
test_runtime_connection.__test__ = False


def _validate_local_assessment_runtime(request: dict[str, Any]) -> str | None:
    if _dry_run_requested(request):
        return None
    provider = normalize_provider(request.get("provider"))
    if provider not in {"ollama", "lmstudio"}:
        return None
    model = str(request.get("llm_model") or "").strip()
    if not model:
        return "Enter a model name before submitting the assessment."
    try:
        health_result = llm_health_check(
            provider=provider,
            base_url=request.get("llm_base_url"),
            api_key=str(request.get("llm_api_key") or "").strip() or None,
            timeout_sec=10.0,
            openrouter_http_referer=str(request.get("openrouter_http_referer") or "").strip() or None,
            openrouter_app_title=str(request.get("openrouter_app_title") or "").strip() or None,
        )
    except LLMClientError as exc:
        return str(exc)
    available_models = _health_payload_models(health_result.get("payload"))
    if available_models and model not in available_models:
        preview = ", ".join(available_models[:5])
        if len(available_models) > 5:
            preview = f"{preview}, ..."
        provider_label = "Ollama" if provider == "ollama" else "LM Studio"
        return (
            f"Configured {provider_label} model '{model}' is not currently available."
            + (f" Available models: {preview}." if preview else "")
        )
    return None


def parse_cli_json(stdout: str) -> dict | None:
    stdout = stdout.strip()
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        start = stdout.find("{")
        end = stdout.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = stdout[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                return None
    return None


def load_latest_report_payload(log_dir: str | Path | None, *, label: str = "") -> dict | None:
    resolved = resolve_log_dir(log_dir)
    history_path = resolved / "history.csv"
    if history_path.exists():
        with history_path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for row in reversed(rows):
            if label and row.get("label") != label:
                continue
            payload = load_report_payload(row.get("report_path") or "")
            if payload is not None:
                return payload
    for report_path in sorted(resolved.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        payload = load_report_payload(report_path)
        if payload is not None:
            return payload
    return None


def load_report_payload(report_path: str | Path | None) -> dict | None:
    if not report_path:
        return None
    path = Path(report_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    from assessment_runtime.eligibility import annotate_payload
    return annotate_payload(payload) if isinstance(payload, dict) else None


def create_assessment_request(
    *,
    audio_path: Path,
    log_dir: str | Path | None,
    whisper: str,
    provider: str,
    llm_model: str,
    expected_language: str,
    feedback_language: str,
    speaker_id: str,
    task_family: str,
    theme: str,
    target_duration_sec: int,
    label: str = "",
    notes: str = "",
    target_cefr: str | None = None,
    language_profile_key: str | None = None,
    llm_base_url: str = "",
    llm_api_key: str = "",
    openrouter_http_referer: str = "",
    openrouter_app_title: str = "",
    dry_run: bool | None = None,
    sharing_fingerprint: str = "",
) -> dict[str, Any]:
    return {
        "audio_path": str(audio_path),
        "sharing_fingerprint": sharing_fingerprint,
        "log_dir": str(resolve_log_dir(log_dir)),
        "whisper": whisper,
        "provider": normalize_provider(provider),
        "llm_model": llm_model,
        "llm_base_url": resolved_base_url(provider, llm_base_url),
        "expected_language": expected_language,
        "language_profile_key": language_profile_key,
        "feedback_language": feedback_language,
        "llm_api_key": llm_api_key,
        "openrouter_http_referer": openrouter_http_referer,
        "openrouter_app_title": openrouter_app_title,
        "speaker_id": speaker_id,
        "task_family": task_family,
        "theme": theme,
        "target_duration_sec": int(target_duration_sec),
        "label": label,
        "notes": notes,
        "target_cefr": target_cefr,
        "dry_run": _flag_enabled(os.getenv("ASSESS_SPEAKING_DRY_RUN")) if dry_run is None else bool(dry_run),
    }


def _backend_assessment_payload(request: dict[str, Any], *, audio_id: str) -> dict[str, Any]:
    return {
        "audio_id": audio_id,
        "sharing_fingerprint": request.get("sharing_fingerprint", ""),
        "whisper": request["whisper"],
        "provider": request["provider"],
        "llm_model": request["llm_model"],
        "expected_language": request["expected_language"],
        "feedback_language": request.get("feedback_language") or request["expected_language"],
        "speaker_id": request["speaker_id"],
        "task_family": request["task_family"],
        "theme": request["theme"],
        "target_duration_sec": int(request["target_duration_sec"]),
        "target_cefr": request.get("target_cefr"),
        "language_profile_key": request.get("language_profile_key"),
        "label": request.get("label", ""),
        "notes": request.get("notes", ""),
        "llm_base_url": request.get("llm_base_url", ""),
        "llm_api_key": request.get("llm_api_key", ""),
        "openrouter_http_referer": request.get("openrouter_http_referer", ""),
        "openrouter_app_title": request.get("openrouter_app_title", ""),
        "dry_run": _dry_run_requested(request),
    }


def _job_state_from_backend_status(status: Any) -> AssessmentJobState:
    raw_progress = getattr(status, "progress", 0.0)
    try:
        progress = float(raw_progress or 0.0)
    except (TypeError, ValueError):
        progress = 0.0
    return AssessmentJobState(
        assessment_id=str(getattr(status, "assessment_id", "") or ""),
        status=str(getattr(getattr(status, "status", None), "value", getattr(status, "status", "")) or ""),
        phase=str(getattr(status, "phase", "") or ""),
        progress=progress,
        error=str(getattr(getattr(status, "error", None), "detail", "") or ""),
        report_path=str(getattr(status, "report_path", "") or ""),
    )


def _parse_backend_error_detail(exc: Exception) -> str:
    try:
        parsed = ErrorResponse.model_validate_json(str(exc))
        return parsed.detail
    except (ValidationError, ValueError, TypeError):
        return str(exc)


def submit_assessment_request(request: dict[str, Any]) -> tuple[AssessmentJobState | None, str | None]:
    runtime_error = _validate_local_assessment_runtime(request)
    if runtime_error:
        return None, runtime_error
    try:
        if not request.get("sharing_fingerprint"):
            route = backend_client.get_sharing_route(
                {key: request.get(key, "") for key in ("provider", "llm_model", "llm_base_url", "whisper")},
                log_dir=request.get("log_dir"),
            )
            # Legacy local clients can accept a route confined to this computer.
            # External destinations require the caller to display and confirm it.
            if not (
                route.get("available") and route.get("fingerprint")
                and (route.get("audio") or {}).get("local") is True
                and (route.get("analysis") or {}).get("local") is True
                and route.get("fallback") is None
            ):
                return None, "Review and confirm the sharing route before submitting this recording."
            request = {**request, "sharing_fingerprint": route["fingerprint"]}
        upload = backend_client.upload_audio_path(
            request["audio_path"],
            filename=Path(str(request["audio_path"])).name,
            log_dir=request.get("log_dir"),
        )
        created = backend_client.create_assessment(
            _backend_assessment_payload(request, audio_id=upload.audio_id),
            log_dir=request.get("log_dir"),
        )
        return (
            AssessmentJobState(
                assessment_id=created.assessment_id,
                status=created.status.value,
                phase=created.status.value,
                progress=0.0,
            ),
            None,
        )
    except RuntimeError as exc:
        return None, _parse_backend_error_detail(exc)


def poll_assessment_request(
    assessment_id: str,
    *,
    log_dir: str | Path | None = None,
) -> tuple[AssessmentJobState | None, dict | None, str | None]:
    try:
        status = backend_client.get_assessment_status(assessment_id, log_dir=log_dir)
    except RuntimeError as exc:
        return None, None, _parse_backend_error_detail(exc)

    job = _job_state_from_backend_status(status)
    if job.status == "completed":
        payload = status.payload
        if payload is None and job.report_path:
            payload = load_report_payload(job.report_path)
        if payload is None:
            return job, None, "Assessment completed but no report payload could be loaded."
        return job, payload, None
    if job.status in {"failed", "cancelled"}:
        return job, None, job.error or "Assessment did not complete."
    return job, None, None


def prime_assessment_request_status(
    assessment_id: str,
    *,
    log_dir: str | Path | None = None,
    delays_sec: tuple[float, ...] = (0.0, 0.25, 0.5),
) -> tuple[AssessmentJobState | None, dict | None, str | None]:
    last_job: AssessmentJobState | None = None
    for delay_sec in delays_sec:
        if delay_sec > 0:
            time.sleep(delay_sec)
        job, payload, error = poll_assessment_request(assessment_id, log_dir=log_dir)
        if job is not None:
            last_job = job
            if payload is not None:
                return job, payload, None
            if error:
                return job, None, error
            if job.status != "queued" or job.progress > 0:
                return job, None, None
        elif error:
            return None, None, error
    return last_job, None, None


def cancel_assessment_request(
    assessment_id: str,
    *,
    log_dir: str | Path | None = None,
) -> tuple[AssessmentJobState | None, str | None]:
    try:
        status = backend_client.cancel_assessment(assessment_id, log_dir=log_dir)
        return _job_state_from_backend_status(status), None
    except RuntimeError as exc:
        return None, _parse_backend_error_detail(exc)


def execute_assessment_request(request: dict[str, Any]) -> tuple[dict | None, str | None]:
    created, error = submit_assessment_request(request)
    if error:
        return None, error
    if created is None:
        return None, "Assessment could not be submitted."
    deadline = time.monotonic() + 300.0
    while time.monotonic() < deadline:
        _job, payload, error = poll_assessment_request(created.assessment_id, log_dir=request.get("log_dir"))
        if payload is not None:
            return payload, None
        if error:
            return None, error
        time.sleep(0.2)
    return None, "Assessment timed out before the local backend finished."


def _uploaded_file_bytes(uploaded_file) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        return bytes(uploaded_file.getvalue())
    if hasattr(uploaded_file, "getbuffer"):
        return bytes(uploaded_file.getbuffer())
    if hasattr(uploaded_file, "read"):
        data = uploaded_file.read()
        if isinstance(data, bytes):
            return data
    raise TypeError("Uploaded file must provide bytes via getvalue(), getbuffer(), or read().")


def store_uploaded_audio(
    uploaded_file,
    *,
    target_dir: str | Path | None,
    filename: str | None = None,
    previous_digest: str = "",
    previous_path: str = "",
) -> tuple[Path | None, str]:
    data = _uploaded_file_bytes(uploaded_file)
    digest = hashlib.sha1(data).hexdigest()
    if digest == previous_digest and previous_path and Path(previous_path).exists():
        return Path(previous_path), digest
    suffix = Path(filename or getattr(uploaded_file, "name", "") or "audio.wav").suffix or ".wav"
    resolved = resolve_log_dir(target_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=resolved) as tmp:
        tmp.write(data)
        return Path(tmp.name), digest


def cleanup_temp_audio(path_str: str, *, allowed_root: str | Path | None = None) -> None:
    if not path_str:
        return
    path = Path(path_str)
    try:
        root = resolve_log_dir(allowed_root or DEFAULT_LOG_DIR)
        if path.exists() and root in path.resolve().parents:
            path.unlink()
    except OSError:
        logger.warning("Could not clean up temporary audio %s.", path, exc_info=True)
        return


def load_history_records(log_dir: str | Path | None = None) -> list[object]:
    resolved = resolve_log_dir(log_dir)
    history_path = resolved / "history.csv"
    if not history_path.exists():
        return []
    return progress_dashboard.load_history(history_path)


def _history_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        # Legacy reports store server-local naive times. Resolve them on the
        # server so browsers in other timezones see the same instant.
        return value.astimezone(UTC).isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def history_rows(log_dir: str | Path | None = None) -> list[dict[str, Any]]:
    rows = []
    for record in load_history_records(log_dir):
        payload = load_report_payload(getattr(record, "report_path", "")) or {}
        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
        report = payload.get("report") if isinstance(payload.get("report"), dict) else {}
        checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
        from assessment_runtime.eligibility import eligibility
        assessment_eligibility = eligibility({**report, "checks": checks}, metrics)
        assessable = assessment_eligibility["state"] == "assessable"
        duration = getattr(record, "duration_sec", None)
        words = getattr(record, "word_count", None)
        rows.append(
            {
                "eligibility": assessment_eligibility,
                "content_validity_pass": checks.get("content_validity_pass"),
                "practice": meta.get("practice") if isinstance(meta.get("practice"), dict) else None,
                "feedback_mode": "chatgpt_handoff" if meta.get("provider") == "chatgpt_handoff" else "",
                "duration_sec": duration,
                "word_count": words,
                "elapsed_wpm": words * 60 / duration if words is not None and duration and duration > 0 else None,
                "pause_count": metrics.get("pause_count"),
                "pause_total_sec": metrics.get("pause_total_sec"),
                "timestamp": _history_str(getattr(record, "timestamp", "")),
                "session_id": _history_str(getattr(record, "session_id", "")),
                "speaker_id": _history_str(getattr(record, "speaker_id", "")),
                "learning_language": _history_str(getattr(record, "learning_language", "")),
                "theme": _history_str(getattr(record, "theme", "")),
                "task_family": _history_str(getattr(record, "task_family", "")),
                "overall": getattr(record, "overall", "") if assessable else None,
                "wpm": getattr(record, "wpm", ""),
                "report_path": _history_str(getattr(record, "report_path", "")),
                "requires_human_review": getattr(record, "requires_human_review", ""),
                "duration_pass": getattr(record, "duration_pass", ""),
                "topic_pass": getattr(record, "topic_pass", ""),
                "language_pass": getattr(record, "language_pass", ""),
                "min_words_pass": getattr(record, "min_words_pass", ""),
                "top_priorities": list(getattr(record, "top_priorities", ()) or ()),
                "grammar_error_categories": list(getattr(record, "grammar_error_categories", ()) or ()),
                "coherence_issue_categories": list(getattr(record, "coherence_issue_categories", ()) or ()),
                "final_score": getattr(record, "final_score", "") if assessable else None,
                "band": getattr(record, "band", "") if assessable else None,
            }
        )
    return rows


def load_history_detail_payload(
    session_id: str,
    *,
    log_dir: str | Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return backend_client.load_history_detail(session_id, log_dir=log_dir), None
    except RuntimeError as exc:
        return None, _parse_backend_error_detail(exc)


def _local_sample_trials() -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "samples" / "cefr"
    items: list[dict[str, Any]] = []
    if not root.exists():
        return items
    for language_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for cefr_dir in sorted(path for path in language_dir.iterdir() if path.is_dir()):
            for audio_file in sorted(path for path in cefr_dir.iterdir() if path.is_file()):
                items.append(
                    {
                        "sample_id": f"{language_dir.name}_{cefr_dir.name}_{audio_file.stem}",
                        "language": language_dir.name,
                        "cefr": cefr_dir.name,
                        "title": audio_file.stem.replace("_", " "),
                        "path": str(audio_file.resolve()),
                    }
                )
    return items


def list_sample_trials(
    *,
    log_dir: str | Path | None = None,
    language_code: str = "",
    cefr_level: str = "",
) -> list[dict[str, Any]]:
    try:
        items = backend_client.load_samples(log_dir=log_dir)
    except RuntimeError:
        items = _local_sample_trials()

    normalized_language = str(language_code or "").strip().lower()
    normalized_cefr = str(cefr_level or "").strip().upper()
    trials: list[dict[str, Any]] = []
    for item in items:
        language = str(item.get("language") or "").strip().lower()
        cefr = str(item.get("cefr") or "").strip().upper()
        path = Path(str(item.get("path") or ""))
        if normalized_language and language != normalized_language:
            continue
        if normalized_cefr and cefr != normalized_cefr:
            continue
        trials.append(
            {
                "sample_id": str(item.get("sample_id") or ""),
                "language": language,
                "cefr": cefr,
                "title": str(item.get("title") or "").strip(),
                "path": str(path),
                "available": path.exists(),
            }
        )
    return trials


def review_summary(payload: dict | None) -> dict[str, Any]:
    payload = payload or {}
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    report = payload.get("report") if isinstance(payload.get("report"), dict) else {}
    report_input = report.get("input") if isinstance(report.get("input"), dict) else {}
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    coaching = report.get("coaching") if isinstance(report.get("coaching"), dict) else {}
    rubric = report.get("rubric") if isinstance(report.get("rubric"), dict) else {}
    payload_metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    report_metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    recorded_duration = next((value for value in (
        payload_metrics.get("duration_sec"), report_metrics.get("duration_sec"))
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)), None)
    effective_metrics = {**report_metrics, **payload_metrics}
    if recorded_duration is not None:
        effective_metrics["duration_sec"] = recorded_duration
    from assessment_runtime.eligibility import eligibility
    assessment_eligibility = eligibility(report, effective_metrics)
    assessable = assessment_eligibility["state"] == "assessable"
    progress_delta = report.get("progress_delta") if isinstance(report.get("progress_delta"), dict) else {}
    if not assessable:
        progress_delta = {}
    duration_pass = (
        recorded_duration >= MIN_REVIEW_SECONDS
        if recorded_duration is not None
        else _gate_value(checks, "duration_pass")
    )
    display_checks = {**checks, "duration_pass": duration_pass}
    failed_gates = [
        gate
        for gate in ("language_pass", "topic_pass", "content_validity_pass", "duration_pass", "min_words_pass")
        if display_checks.get(gate) is False
    ]
    return {
        "report_id": str(report.get("session_id") or payload.get("report_path") or ""),
        "label": str(meta.get("label") or payload.get("label") or ""),
        "transcript": str(payload.get("transcript_full") or payload.get("transcript_preview") or report.get("transcript_preview") or ""),
        "notes": str(payload.get("notes") or ""),
        "learning_language": str(
            report_input.get("expected_language")
            or report_input.get("learning_language")
            or meta.get("learning_language")
            or payload.get("learning_language")
            or ""
        ).strip().lower(),
        "eligibility": assessment_eligibility,
        "score_overall": scores.get("final") if assessable else None,
        "band": (scores.get("band") or "") if assessable else "",
        "mode": str(scores.get("mode") or ""),
        "llm_score": scores.get("llm") if assessable else None,
        "deterministic_score": scores.get("deterministic") if assessable else None,
        "coach_summary": str(coaching.get("summary") or coaching.get("coach_summary") or ""),
        "strengths": [str(item) for item in coaching.get("strengths", []) if str(item).strip()],
        "priorities": ([str(item) for item in coaching.get("top_3_priorities", []) if str(item).strip()]
                       or [str(item.get("why") or "") for item in coaching.get("fixes", []) if isinstance(item, dict)]),
        "next_focus": str(coaching.get("next_focus") or coaching.get("next_step") or ""),
        "next_exercise": str(coaching.get("next_exercise") or coaching.get("next_step") or ""),
        "warnings": [str(item) for item in report.get("warnings", []) if str(item).strip()],
        "requires_human_review": not assessable or bool(report.get("requires_human_review")),
        "failed_gates": failed_gates,
        "gates": {
            "language_pass": _gate_value(checks, "language_pass"),
            "topic_pass": _gate_value(checks, "topic_pass"),
            "content_validity_pass": _gate_value(checks, "content_validity_pass"),
            "duration_pass": duration_pass,
            "min_words_pass": _gate_value(checks, "min_words_pass"),
        },
        "recurring_grammar": [
            _humanize_issue_name(item.get("type") or item.get("category") or "")
            for item in rubric.get("recurring_grammar_errors", [])
            if isinstance(item, dict) and str(item.get("type") or item.get("category") or "").strip()
        ],
        "recurring_coherence": [
            _humanize_issue_name(item.get("type") or item.get("category") or "")
            for item in rubric.get("coherence_issues", [])
            if isinstance(item, dict) and str(item.get("type") or item.get("category") or "").strip()
        ],
        "progress_items": _build_progress_delta_items(progress_delta),
        "baseline": payload.get("baseline_comparison") if assessable and isinstance(payload.get("baseline_comparison"), dict) else None,
        "report": report,
        "payload": payload,
    }


def _humanize_issue_name(value: str) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    return value.replace("_", " ").capitalize()


def _build_progress_delta_items(progress_delta: dict[str, Any]) -> list[dict[str, Any]]:
    if not progress_delta:
        return []
    items: list[dict[str, Any]] = []
    score_delta = progress_delta.get("score_delta") if isinstance(progress_delta.get("score_delta"), dict) else {}
    if progress_delta.get("previous_session_id"):
        items.append({"kind": "previous_session", "value": str(progress_delta["previous_session_id"])})
    for key in ("final", "overall", "wpm"):
        value = score_delta.get(key)
        if isinstance(value, (int, float)) and value != 0:
            items.append({"kind": f"delta_{key}", "value": float(value)})
    for key in ("new_priorities", "resolved_priorities"):
        values = [str(item) for item in progress_delta.get(key, []) if str(item).strip()]
        if values:
            items.append({"kind": key, "value": values})
    repeating_grammar = [str(item) for item in progress_delta.get("repeating_grammar_categories", []) if str(item).strip()]
    if repeating_grammar:
        items.append({"kind": "repeating_grammar", "value": [_humanize_issue_name(item) for item in repeating_grammar]})
    repeating_coherence = [str(item) for item in progress_delta.get("repeating_coherence_categories", []) if str(item).strip()]
    if repeating_coherence:
        items.append({"kind": "repeating_coherence", "value": [_humanize_issue_name(item) for item in repeating_coherence]})
    return items


def _gate_value(checks: dict[str, Any], key: str) -> bool | None:
    value = checks.get(key)
    if value is True or value is False:
        return value
    return None
