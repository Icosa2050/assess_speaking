from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from app_core.state import DEFAULT_MODEL, ProviderConnection, normalize_openrouter_app_title, normalize_openrouter_http_referer
from app_core.runtime_providers import connection_secret_ref, default_base_url, default_connection_label, normalize_provider, runtime_base_url, SUPPORTED_PROVIDERS
from app_core.tutor_capabilities import is_local_tutor_endpoint


def connection_test_identity(item: ProviderConnection) -> tuple:
    endpoint = item.base_url.rstrip("/")
    if item.provider_kind in {"ollama", "lmstudio"}:
        endpoint = runtime_base_url(item.provider_kind, endpoint)
    headers = ()
    if item.provider_kind == "openrouter":
        headers = (normalize_openrouter_http_referer(item.provider_metadata.get("http_referer")),
                   normalize_openrouter_app_title(item.provider_metadata.get("app_title")))
    return (item.connection_id, item.provider_kind, item.default_model, endpoint,
            item.is_local, item.auth_mode, item.secret_ref, headers)


def apply_connection_test(
    previous: ProviderConnection | None, updated: ProviderConnection, *,
    credential_changed: bool = False, mode_changed: bool = False,
    status: str | None = None, tested_at: str | None = None,
) -> None:
    """Keep evidence only for the settings tested. Never compare or record key material."""
    if (status is None and previous and not (credential_changed or mode_changed)
            and connection_test_identity(previous) == connection_test_identity(updated)):
        status, tested_at = previous.last_test_status, previous.last_tested_at
    updated.last_test_status = status or ""
    updated.last_tested_at = (tested_at or "").strip() if status else ""


def _is_local_url(url: str) -> bool:
    try:
        candidate = urlsplit(str(url or "").strip())
    except ValueError:
        return False
    return candidate.scheme == "http" and candidate.hostname in {"localhost", "127.0.0.1", "::1"}


def connection_needs_no_secret(connection: ProviderConnection) -> bool:
    if connection.auth_mode != "none":
        return False
    if connection.provider_kind == "ollama":
        return (connection.is_local or _is_local_url(connection.base_url)
                or (connection.provider_metadata or {}).get("deployment") == "local")
    return connection.provider_kind in {"lmstudio", "openai_compatible"}


def deserialize_connections(raw_connections: object) -> list[ProviderConnection]:
    if not isinstance(raw_connections, list):
        return []
    connections: list[ProviderConnection] = []
    for raw in raw_connections:
        if not isinstance(raw, dict):
            continue
        connection_id = str(raw.get("connection_id") or "").strip() or uuid4().hex
        raw_kind = str(raw.get("provider_kind") or raw.get("provider") or "").strip().lower()
        provider_kind = raw_kind if raw_kind and raw_kind not in SUPPORTED_PROVIDERS else normalize_provider(raw_kind)
        provider_metadata = raw.get("provider_metadata") if isinstance(raw.get("provider_metadata"), dict) else {}
        connection = ProviderConnection(
            connection_id=connection_id,
            provider_kind=provider_kind,
            label=str(raw.get("label") or default_connection_label(provider_kind)).strip() or default_connection_label(provider_kind),
            base_url=str(raw.get("base_url") or default_base_url(provider_kind)).strip(),
            default_model=str(raw.get("default_model") or raw.get("model") or ("" if provider_kind in {"chatgpt", "xai", "groq", "openrouter", "ollama", "lmstudio"} else DEFAULT_MODEL)).strip(),
            auth_mode="bearer" if str(raw.get("auth_mode") or "").strip().lower() == "bearer" else "none",
            secret_ref=str(raw.get("secret_ref") or connection_secret_ref(connection_id)).strip() or connection_secret_ref(connection_id),
            is_default=bool(raw.get("is_default")),
            is_local=(is_local_tutor_endpoint(str(raw.get("base_url") or "")) if provider_kind == "openai_compatible"
                      else bool(raw.get("is_local")) or is_local_tutor_endpoint(str(raw.get("base_url") or ""))),
            last_test_status=str(raw.get("last_test_status") or "").strip(),
            last_tested_at=str(raw.get("last_tested_at") or "").strip(),
            provider_metadata=dict(provider_metadata),
        )
        if provider_kind not in SUPPORTED_PROVIDERS:
            connection.provider_metadata = {"disabled": True, "_unsupported_record": raw}
            connection.default_model = ""
            connection.secret_ref = ""
        connections.append(connection)
    return connections


def serialize_connections(connections: list[ProviderConnection]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for connection in connections:
        if (connection.provider_metadata or {}).get("_unsupported_record") is not None:
            payload.append(dict(connection.provider_metadata["_unsupported_record"]))
            continue
        payload.append(
            {
                "connection_id": connection.connection_id,
                "provider_kind": connection.provider_kind,
                "label": connection.label,
                "base_url": connection.base_url,
                "default_model": connection.default_model,
                "auth_mode": connection.auth_mode,
                "secret_ref": connection.secret_ref,
                "is_default": connection.is_default,
                "is_local": connection.is_local,
                "last_test_status": connection.last_test_status,
                "last_tested_at": connection.last_tested_at,
                "provider_metadata": dict(connection.provider_metadata or {}),
            }
        )
    return payload


def ensure_single_default_connection(
    connections: list[ProviderConnection],
    active_connection_id: str = "",
) -> tuple[list[ProviderConnection], str]:
    normalized = list(connections or [])
    if not normalized:
        return [], ""
    chosen_active = str(active_connection_id or "").strip()
    if chosen_active == "__missing__":
        for item in normalized:
            item.is_default = False
        return normalized, chosen_active
    if not chosen_active or not any(item.connection_id == chosen_active for item in normalized):
        chosen_default = next((item.connection_id for item in normalized if item.is_default), "")
        chosen_active = chosen_default or normalized[0].connection_id
    saw_default = False
    for connection in normalized:
        connection.is_default = connection.connection_id == chosen_active
        if connection.is_default:
            saw_default = True
    if not saw_default:
        normalized[0].is_default = True
        chosen_active = normalized[0].connection_id
    return normalized, chosen_active
