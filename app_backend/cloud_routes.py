"""Local cloud preferences and browser authorization management."""
from dataclasses import replace
from typing import Literal
from pydantic import BaseModel, Field

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from app_core.cloud_policy import CloudPolicyError, CloudSettings, SpendingLedger, read_settings, usable_fallback_id, write_settings
from app_core.openrouter_auth import OpenRouterAuth
from app_core.openrouter_cloud import PAID_TUTOR_MODEL, OpenRouterError, paid_key_limit_status, free_tutor_model_available, gate_passed_free_tutor_models
from app_core.diagnostics import collect_readiness
from app_core.runtime_connections import apply_connection_test
from app_core.preference_lock import synchronized_preferences
from app_core.secret_store import delete_secret
from app_core.services import save_provider_connection, set_default_provider_connection
from app_core.services import advance_tutor_revision, resolve_log_dir
from app_core.runtime_resolver import resolve_connection_runtime
from app_core.tutor_status import keep_active_on_sign_in
from app_core.state import ProviderConnection, normalize_openrouter_app_title, normalize_openrouter_http_referer
from uuid import uuid4
from assessment_runtime.theme_library import load_workspace_prefs, restore_workspace_prefs, save_workspace_prefs, workspace_prefs_path


class SpendingReconciliation(BaseModel):
    actual_cost_usd: float = Field(ge=0, allow_inf_nan=False)
    provider_cost_confirmed: Literal[True]


class SpendingRestart(BaseModel):
    confirmed: Literal[True]


class OpenRouterAccessChoice(BaseModel):
    expected_revision: int | None = Field(default=None, ge=0, strict=True)
    tutor_intent: Literal['tutor'] | None = None
    mode: Literal['free', 'paid']
    model: str
    monthly_budget_usd: float = Field(gt=0, le=1000, allow_inf_nan=False)


class AccessRefused(HTTPException):
    def __init__(self, status, reason, detail):
        super().__init__(status, detail)
        self.reason = reason


def install_cloud_routes(app, config, load_state):
    @app.exception_handler(AccessRefused)
    async def access_refused(_request: Request, error: AccessRefused):
        return JSONResponse({'reason': error.reason, 'detail': error.detail}, status_code=error.status_code)

    root = config.app_data.root
    def local(request: Request):
        if request.url.hostname not in {'localhost', '127.0.0.1', '::1'} or request.headers.get('X-Vostavo-Client') != 'desktop':
            raise HTTPException(403, detail='Use the local Vostavo app.')
    router = APIRouter(prefix='/v1/runtime/cloud', dependencies=[Depends(local)])

    @router.get('')
    def settings():
        return {'settings': read_settings(root).model_dump(), 'spending': SpendingLedger(root).summary()}

    @router.post('/spending/restart')
    def restart_spending(request: SpendingRestart):
        ledger = SpendingLedger(root)
        try:
            ledger.restart()
        except CloudPolicyError as exc:
            raise HTTPException(409, detail=str(exc)) from None
        except OSError:
            raise HTTPException(503, detail='Could not start a new spending record. Try again.') from None
        return {'spending': ledger.summary()}

    @router.post('/spending/{request_id}/reconcile')
    def reconcile(request_id: str, request: SpendingReconciliation):
        try:
            SpendingLedger(root).reconcile(request_id, request.actual_cost_usd, source='user_confirmed_provider_cost')
        except CloudPolicyError as exc:
            raise HTTPException(400, detail=str(exc)) from None
        except OSError:
            raise HTTPException(503, detail='Could not update spending. Try again.') from None
        return {'spending': SpendingLedger(root).summary()}

    @router.put('')
    @synchronized_preferences
    def save(settings: CloudSettings):
        state = load_state(config)
        connections = {item.connection_id: item for item in state.prefs.connections}
        if settings.asr_provider == 'groq':
            connection = connections.get(settings.asr_connection_id)
            if not connection or connection.provider_kind != 'groq':
                raise HTTPException(400, detail='Choose a saved Groq connection for transcription.')
        for identity, mode in settings.openrouter_modes.items():
            connection = connections.get(identity)
            if not connection or connection.provider_kind != 'openrouter':
                raise HTTPException(400, detail='Choose a saved OpenRouter connection.')
            if mode == 'free' and (not connection.default_model.endswith(':free') or connection.default_model.startswith('openrouter/')):
                raise HTTPException(400, detail='Free-only access needs an explicitly selected :free model.')
        # Validate the saved selection independently of which account is active today.
        if fallback_id := usable_fallback_id(settings):
            fallback = connections.get(fallback_id)
            if not fallback or fallback.provider_kind != 'openrouter':
                raise HTTPException(400, detail='Select a saved OpenRouter fallback connection.')
        previous = read_settings(root)
        prefs_dir = config.app_data.reports_dir
        prefs = load_workspace_prefs(prefs_dir)
        for record in prefs.get("connections") or []:
            identity = str(record.get("connection_id") or "").strip() if isinstance(record, dict) else None
            connection = connections.get(identity)
            if (connection and connection.provider_kind == "openrouter"
                    and previous.openrouter_modes.get(identity) != settings.openrouter_modes.get(identity)):
                apply_connection_test(connection, connection, mode_changed=True)
                record.update(last_test_status=connection.last_test_status, last_tested_at=connection.last_tested_at)
        if previous != settings:
            advance_tutor_revision(prefs)
            path = workspace_prefs_path(prefs_dir)
            before = path.read_bytes() if path.exists() else None
            try:
                write_settings(root, settings)
                save_workspace_prefs(prefs_dir, prefs)
            except Exception:  # quality: allow[broad-except] restore the prior modes, test results and revision
                try:
                    write_settings(root, previous)
                finally:
                    restore_workspace_prefs(prefs_dir, before)
                raise
        return {'settings': settings.model_dump(), 'spending': SpendingLedger(root).summary()}

    @synchronized_preferences
    def publish(key):
        state = load_state(config)
        preserve_previous = keep_active_on_sign_in(state.prefs)
        identity = uuid4().hex
        connection = ProviderConnection(connection_id=identity, provider_kind='openrouter', label='OpenRouter',
            base_url='https://openrouter.ai/api/v1', default_model='', auth_mode='bearer', secret_ref='cloud-' + identity,
            provider_metadata={'auth': 'openrouter-pkce',
                               'http_referer': normalize_openrouter_http_referer(None),
                               'app_title': normalize_openrouter_app_title(None)})
        apply_connection_test(None, connection, credential_changed=True)
        try:
            save_provider_connection(state, connection, api_key=key, persist_draft=False,
                                     keep_active=preserve_previous)
        except Exception:  # quality: allow[broad-except] failed publication cleans up only this new credential
            delete_secret(connection.secret_ref)
            raise
        return identity, state.prefs.active_connection_id == identity

    manager = OpenRouterAuth(publish)
    app.state.openrouter_auth = manager

    @router.post('/openrouter/sign-in')
    def start():
        return manager.start()

    @router.get('/openrouter/free-tutor-route')
    def free_tutor_route():
        try:
            return {'model': free_tutor_model_available(), 'mode': 'free'}
        except OpenRouterError as exc:
            raise HTTPException(exc.status or 503, detail=str(exc), headers={'Retry-After': exc.retry_after} if exc.retry_after else None) from None

    @router.get('/openrouter/attempts/{attempt_id}')
    def status(attempt_id: str):
        return manager.status(attempt_id)

    @router.get('/openrouter/connections/{connection_id}/paid-readiness')
    def paid_readiness(connection_id: str):
        state = load_state(config)
        connection = next((item for item in state.prefs.connections if item.connection_id == connection_id
                           and item.provider_kind == 'openrouter'), None)
        if not connection:
            return {'status': 'reconnect'}
        api_key = resolve_connection_runtime(connection).api_key
        if not api_key:
            return {'status': 'reconnect'}
        try:
            return {'status': paid_key_limit_status(api_key)}
        except (OpenRouterError, CloudPolicyError):
            raise HTTPException(503, detail='Could not check the OpenRouter key limit. Try again.') from None

    @synchronized_preferences
    def access_account(connection_id, expected_revision):
        state = load_state(config)
        if expected_revision is not None and state.prefs.tutor_revision != expected_revision:
            raise HTTPException(409, detail='Tutor settings changed. Check again before saving.')
        connection = next((item for item in state.prefs.connections if item.connection_id == connection_id
                           and item.provider_kind == 'openrouter'), None)
        if connection is None:
            raise AccessRefused(404, 'reconnect', 'This connection is missing. Sign in again.')
        if connection.provider_metadata.get('auth') != 'openrouter-pkce':
            raise AccessRefused(400, 'manual_account', 'Edit this connection in Setup to keep or change its saved model.')
        key = resolve_connection_runtime(connection).api_key
        if not key:
            raise AccessRefused(400, 'reconnect', 'This connection needs a key. Sign in again.')
        return state, connection, key

    @router.post('/openrouter/connections/{connection_id}/access')
    def choose_access(connection_id: str, choice: OpenRouterAccessChoice):
        state, _, key = access_account(connection_id, choice.expected_revision)
        if choice.mode == 'paid':
            if choice.model != PAID_TUTOR_MODEL:
                raise AccessRefused(400, 'paid_model', 'Choose the tested Tutor model.')
            try:
                limit_status = paid_key_limit_status(key)
            except (OpenRouterError, CloudPolicyError):
                raise AccessRefused(503, 'limit_check_failed', 'Could not check the spending limit. Try again.') from None
            if limit_status == 'price_unavailable':
                raise AccessRefused(400, 'price_unavailable', 'This Tutor model cannot be used right now. Try again later or practise without feedback.')
            if limit_status == 'limit_exhausted':
                raise AccessRefused(400, 'limit_exhausted', "This key's spending limit is used up. Raise its limit or wait for its reset, then check again.")
            if limit_status != 'ready':
                raise AccessRefused(400, 'limit_required', 'Set a spending limit on this account key before using paid Tutor feedback.')
        else:
            if choice.model not in gate_passed_free_tutor_models():
                raise AccessRefused(400, 'free_model', 'No free Tutor model has passed the quality check yet.')
            try:
                free_tutor_model_available()
            except OpenRouterError:
                raise AccessRefused(503, 'free_check_failed', 'Could not confirm that free feedback is available. Try again later.') from None
        return commit_access(connection_id, choice, state.prefs.tutor_revision, key)

    @synchronized_preferences
    def commit_access(connection_id, choice, revision, checked_key):
        state, connection, key = access_account(connection_id, choice.expected_revision)
        if state.prefs.tutor_revision != revision or key != checked_key:
            raise HTTPException(409, detail='Tutor settings changed. Check again before saving.')
        previous_connections = state.prefs.connections
        previous_active = state.prefs.active_connection_id
        previous_settings = read_settings(root)
        prefs_dir = resolve_log_dir(state.prefs.log_dir)
        prefs_path = workspace_prefs_path(prefs_dir)
        previous_prefs = prefs_path.read_bytes() if prefs_path.exists() else None
        updated = replace(connection, default_model=choice.model, provider_metadata=connection.provider_metadata.copy())
        if choice.mode == 'paid':  # Only this choice checked the saved key and selected the tested model.
            updated.provider_metadata.pop('needs_test', None)
        apply_connection_test(connection, updated,
                              mode_changed=previous_settings.openrouter_modes.get(connection_id) != choice.mode)
        state.prefs.connections = [updated if c is connection else replace(c) for c in previous_connections]
        settings = previous_settings.model_copy(deep=True)
        settings.openrouter_modes[connection_id] = choice.mode
        settings.monthly_budget_usd = choice.monthly_budget_usd
        try:
            write_settings(root, settings)
            if not set_default_provider_connection(state, connection_id, persist_draft=False,
                                                   access_changed=settings != previous_settings, tutor_intent=choice.tutor_intent):
                raise ValueError('This connection is missing. Sign in again.')
        except Exception:  # quality: allow[broad-except] restore the prior access choice on any save failure
            state.prefs.connections = previous_connections
            state.prefs.active_connection_id = previous_active
            try:
                write_settings(root, previous_settings)
            finally:
                restore_workspace_prefs(prefs_dir, previous_prefs)
            raise
        saved = load_state(config)
        check = next(item for item in collect_readiness(saved, config.app_data).checks if item.key == 'ai_tutor')
        return {'ready': check.state == 'available', 'reason': check.reason,
                'tutor_intent': saved.prefs.tutor_intent, 'tutor_revision': saved.prefs.tutor_revision,
                'connection_id': connection_id, 'model': choice.model, 'mode': choice.mode}

    @router.post('/openrouter/attempts/{attempt_id}/open-browser')
    def open_browser(attempt_id: str):
        if not manager.open_browser(attempt_id):
            raise HTTPException(400, detail='Open the provided sign-in link in your browser.')
        return {'opened': True}

    @router.post('/openrouter/key-settings/open-browser')
    def open_key_settings():
        if not manager.open_browser():
            raise HTTPException(400, detail='Open the key settings link in your browser.')
        return {'opened': True}

    @router.post('/openrouter/cancel')
    def cancel():
        manager.close()
        return {'status': 'cancelled'}

    @router.post('/openrouter/attempts/{attempt_id}/cancel')
    def cancel_attempt(attempt_id: str):
        return {'status': 'cancelled' if manager.cancel_attempt(attempt_id) else 'not_active'}

    app.include_router(router)
