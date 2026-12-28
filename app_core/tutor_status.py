"""Resolve Tutor access from the selected account without testing a provider."""
from __future__ import annotations

from app_backend.contracts import TutorStatus
from app_core.cloud_policy import CloudSettings, SpendingLedger, SpendingLimitError
from app_core.openrouter_cloud import OpenRouterError, gate_passed_free_tutor_models
from app_core.runtime_providers import SUPPORTED_PROVIDERS, requires_api_key
from app_core.runtime_resolver import RuntimeConfig, active_connection, resolve_connection_runtime
from app_core.services import provider_choice_for_connection
from app_core.state import AppPreferences, ProviderConnection
from app_core.tutor_capabilities import is_local_tutor_connection, local_tutor_enabled


def _missing_key(connection: ProviderConnection, runtime: RuntimeConfig) -> bool:
    needs_key = (requires_api_key(runtime.provider) or connection.auth_mode == "bearer"
                 or provider_choice_for_connection(connection) == "ollama_cloud")
    return needs_key and not runtime.api_key


def keep_active_on_sign_in(prefs: AppPreferences) -> bool:
    """Keep a configured account through temporary failures and pending access choices."""
    connection = active_connection(prefs)
    if not connection or connection.provider_kind not in SUPPORTED_PROVIDERS or not connection.default_model.strip():
        return False
    if is_local_tutor_connection(connection) and not local_tutor_enabled():
        return False
    return not _missing_key(connection, resolve_connection_runtime(connection))


def _eligible_free_model(model: str, *, signed_in: bool) -> bool:
    if not model.endswith(":free") or model.startswith("openrouter/"):
        return False
    try:
        return not signed_in or model in gate_passed_free_tutor_models()
    except OpenRouterError:
        return False


def resolve_tutor_status(
    connection: ProviderConnection | None,
    runtime: RuntimeConfig | None,
    settings: CloudSettings,
    *,
    practice_only: bool = False,
    ledger: SpendingLedger | None = None,
) -> TutorStatus:
    if practice_only:
        return TutorStatus(reason="practice_only", action="use_tutor")
    if connection and connection.provider_kind not in SUPPORTED_PROVIDERS:
        return TutorStatus(reason="connection_missing", action="edit_connection")
    if is_local_tutor_connection(connection) and not local_tutor_enabled():
        return TutorStatus(reason="route_disabled", action="keep_practising")
    if connection is None or runtime is None:
        return TutorStatus(reason="connection_missing", action="sign_in")

    openrouter = connection.provider_kind == "openrouter"
    signed_in = openrouter and connection.provider_metadata.get("auth") == "openrouter-pkce"
    if _missing_key(connection, runtime):
        reconnect = signed_in or connection.provider_kind == "chatgpt"
        return TutorStatus(reason="credential_missing", action="sign_in" if reconnect else "edit_connection")

    mode = settings.openrouter_modes.get(connection.connection_id) if openrouter else None
    if signed_in and mode is None:
        return TutorStatus(reason="access_missing", action="choose_access")
    if mode == "free" and not _eligible_free_model(runtime.model, signed_in=signed_in):
        return TutorStatus(reason="model_unavailable", action="choose_access" if signed_in else "edit_connection")
    if not runtime.model:
        return TutorStatus(reason="model_not_selected", action="choose_access" if signed_in else "edit_connection")
    if connection.last_test_status == "failed":
        return TutorStatus(reason="test_failed", action="test_connection")
    if mode == "paid" and not runtime.model.endswith(":free") and ledger is not None:
        try:
            ledger.check_budget(settings.monthly_budget_usd)
        except (SpendingLimitError, OSError):
            return TutorStatus(reason="spending_limit", action="review_limit")
    return TutorStatus(reason="ready", action="review_send")
