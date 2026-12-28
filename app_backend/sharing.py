"""Versioned, secret-free acceptance identity for actual assessment destinations."""
from __future__ import annotations
import hashlib
import json
from urllib.parse import urlsplit
from app_core.cloud_policy import usable_fallback_id
from app_core.runtime_resolver import active_connection, resolve_connection_runtime
from app_core.runtime_providers import normalize_provider, runtime_base_url, SUPPORTED_PROVIDERS, SETUP_PROVIDER_CHOICES, provider_kind_from_choice
from app_core.state import DEFAULT_WHISPER_MODEL
from assessment_runtime.tutor import CLOUD_TUTOR_MODELS
from app_core.tutor_status import resolve_tutor_status
from app_core.tutor_capabilities import is_local_tutor_connection, is_local_tutor_endpoint, local_tutor_enabled


def _fingerprint(canonical):
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def destination(provider, model, connection_id='', base_url='', mode=''):
    if provider not in SUPPORTED_PROVIDERS and provider not in SETUP_PROVIDER_CHOICES:
        raise ValueError("Unknown provider")
    provider = provider_kind_from_choice(provider)
    fixed = {'chatgpt': 'https://api.openai.com/v1', 'groq': 'https://api.groq.com/openai/v1', 'xai': 'https://api.x.ai/v1'}
    if provider == 'openrouter' and mode:
        fixed['openrouter'] = 'https://openrouter.ai/api/v1'
    endpoint = fixed.get(provider) or runtime_base_url(provider, base_url)
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Choose a provider endpoint without credentials, query or fragment.')
    host = parsed.hostname.lower()
    local = is_local_tutor_endpoint(endpoint)
    if provider not in {'ollama', 'lmstudio', 'openai_compatible', 'openrouter', 'groq', 'xai', 'chatgpt'} or not model or str(model).lower() in {'auto', 'openrouter/auto'}:
        raise ValueError('Choose a known provider and explicit model before sharing.')
    return {'provider': provider, 'connection_id': connection_id, 'model': model, 'host': host,
            'local': local, 'mode': mode}, endpoint.rstrip('/')


def assessment_route(state, settings, selection, *, ledger=None):
    if selection.get('provider') == 'chatgpt_handoff':
        # Manual handoff only transcribes on this Mac. No account, model, or
        # configured cloud fallback is part of this route.
        audio = {'provider': 'local', 'model': DEFAULT_WHISPER_MODEL, 'connection_id': '', 'host': '', 'local': True, 'mode': ''}
        analysis = {'provider': 'chatgpt_handoff', 'model': '', 'connection_id': '', 'host': '', 'local': True, 'mode': ''}
        canonical = {'version': 1, 'audio': audio, 'analysis': analysis, 'fallback': None, 'endpoints': {}}
        return {**canonical, 'available': True,
                'fingerprint': _fingerprint(canonical)}
    selected = active_connection(state.prefs)
    raw_provider = selection.get('provider') or (selected.provider_kind if selected else state.prefs.provider)
    provider = provider_kind_from_choice(raw_provider)
    model = selection.get('llm_model') or (selected.default_model if selected else '')
    if isinstance(model, str) and (model in CLOUD_TUTOR_MODELS or (provider == 'openrouter' and model.endswith(':free'))):
        settings = settings.model_copy(update={'asr_provider': 'local'})
    base = selection.get('llm_base_url') or (selected.base_url if selected else '')
    whisper = DEFAULT_WHISPER_MODEL
    route = {'version': 1, 'available': False, 'audio': None, 'analysis': None, 'fallback': None, 'fingerprint': ''}
    practice_only = state.prefs.tutor_intent == 'local'
    try:
        runtime = resolve_connection_runtime(selected) if selected and not practice_only else None
    except ValueError:
        return route
    tutor = resolve_tutor_status(selected, runtime, settings, practice_only=practice_only, ledger=ledger)
    tutor.revision = state.prefs.tutor_revision
    route['tutor'] = tutor.model_dump()
    endpoints = {}
    try:
        if not isinstance(model, str):
            raise ValueError('Choose a valid analysis model.')
        if raw_provider not in SUPPORTED_PROVIDERS and raw_provider not in SETUP_PROVIDER_CHOICES:
            raise ValueError("Unknown provider")
        if selected and (provider != normalize_provider(selected.provider_kind) or model != selected.default_model or (selection.get('llm_base_url') and runtime_base_url(provider, base) != runtime_base_url(provider, selected.base_url))):
            raise ValueError('The selected analysis connection changed. Refresh its sharing route.')
        if settings.asr_provider == 'local':
            route['audio'] = {'provider': 'local', 'model': whisper, 'connection_id': '', 'host': '', 'local': True, 'mode': ''}
        else:
            speech = next((c for c in state.prefs.connections if c.connection_id == settings.asr_connection_id and c.provider_kind == 'groq'), None)
            if not speech or not resolve_connection_runtime(speech).api_key:
                raise ValueError('Select a saved Groq transcription account.')
            route['audio'], endpoints['audio'] = destination('groq', settings.asr_model, speech.connection_id)
        if not selected:
            raise ValueError('Select a saved analysis account.')
        mode = settings.openrouter_modes.get(selected.connection_id, '')
        # A manual OpenRouter account uses its saved URL in the direct worker.
        # The cloud broker (also used for Groq audio) always uses the official URL.
        if provider == 'openrouter' and settings.asr_provider == 'groq':
            base = ''
        route['analysis'], endpoints['analysis'] = destination(provider, model, selected.connection_id, base, mode)
        if (is_local_tutor_connection(selected) or route['analysis']['local']) and not local_tutor_enabled():
            raise ValueError('Local Tutor is unavailable in this release.')
        if not tutor.can_request:
            return route
        if fallback_id := usable_fallback_id(settings, selected.connection_id):
            alternate = next((c for c in state.prefs.connections if c.connection_id == fallback_id and c.provider_kind == 'openrouter'), None)
            # A failed backup probe must not block a healthy primary. Still
            # validate the destination and disclose it before any fallback.
            if not alternate or resolve_tutor_status(
                    alternate, resolve_connection_runtime(alternate), settings
            ).reason not in {'ready', 'test_failed'}:
                raise ValueError('The enabled fallback account is unavailable.')
            route['fallback'], endpoints['fallback'] = destination(alternate.provider_kind, alternate.default_model, alternate.connection_id, alternate.base_url, settings.openrouter_modes.get(alternate.connection_id, ''))
        canonical = {key: route[key] for key in ('version', 'audio', 'analysis', 'fallback')}
        canonical['endpoints'] = endpoints
        canonical['auth_mode'] = selected.auth_mode
        # Running jobs follow the same destination across key rotations.
        route['destination_fingerprint'] = _fingerprint(canonical)
        canonical['tutor_revision'] = tutor.revision
        route['fingerprint'] = _fingerprint(canonical)
        route['available'] = True
    except (ValueError, TypeError):
        # Return partial known destinations without reflecting secret endpoint text.
        route['available'] = False
    return route
