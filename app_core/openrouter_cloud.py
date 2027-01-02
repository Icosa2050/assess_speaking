"""Policy-enforced OpenRouter calls, with live price evidence and durable reservations."""
from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
import json
from pathlib import Path
import re
from typing import NamedTuple

import httpx

from assessment_runtime.cloud_transport import DispatchBlocked, mark_deadline_dispatched, take_dispatch

from app_core.cloud_policy import CloudPolicyError, SpendingLedger, SpendingLimitError, money

BASE = 'https://openrouter.ai/api/v1'
PAID_TUTOR_MODEL = 'google/gemini-4-hydrogen'
FREE_TUTOR_MODELS_PATH = Path(__file__).with_name('free_tutor_models.json')
PRIVATE_PROVIDER_POLICY = {'zdr': True, 'data_collection': 'deny'}
GUARDRAIL_URL = 'https://openrouter.ai/workspaces/default/guardrails'
HYDROGEN_TUTOR_TEMPERATURE = 0.2
FREE_TUTOR_TOTAL_DEADLINE_SEC = 120
PAID_TUTOR_TOTAL_DEADLINE_SEC = 240
OPENROUTER_PREFLIGHT_TIMEOUT_SEC = 20


class OpenRouterError(CloudPolicyError):
    def __init__(self, detail, status=None, retry_after=None, cost_usd=None, not_sent=False,
                 format_unsupported=False):
        super().__init__(detail)
        self.status = status
        self.retry_after = retry_after
        self.cost_usd = cost_usd
        self.not_sent = not_sent
        self.format_unsupported = format_unsupported


class OpenRouterLimitError(OpenRouterError):
    action = 'review_limit'


class TextPrices(NamedTuple):
    prompt: Decimal
    completion: Decimal
    request: Decimal

    def max_price(self):
        return {'prompt': float(self.prompt * 1_000_000), 'completion': float(self.completion * 1_000_000),
                'request': float(self.request)}


_INPUT = {'prompt', 'input_cache_read', 'input_cache_write', 'input_cache_write_1h'}
_OUTPUT = {'completion', 'internal_reasoning'}
# This payload contains just text, without attachments, tools or search plugins.
_NON_TEXT = {'image', 'image_output', 'image_token', 'audio', 'audio_output', 'input_audio_cache', 'web_search'}


def _tier_prices(tier):
    if not isinstance(tier, dict):
        raise CloudPolicyError('Invalid price tier.')
    fields = tier.copy()
    if 'min_prompt_tokens' in fields:
        threshold = fields.pop('min_prompt_tokens')
        if type(threshold) is not int or threshold < 0 or {'utc_start', 'utc_end'} & fields.keys():
            raise CloudPolicyError('Invalid token threshold.')
    else:
        for name in ('utc_start', 'utc_end'):
            clock = fields.pop(name, None)
            if type(clock) is not int or not 0 <= clock < 2400 or clock % 100 >= 60:
                raise CloudPolicyError('Invalid price window.')
    return fields


def text_prices(pricing) -> TextPrices:
    """Bound each text charge independently, even across token and time tiers."""
    if not isinstance(pricing, dict) or not {'prompt', 'completion'} <= pricing.keys():
        raise CloudPolicyError('Missing text prices.')
    base = pricing.copy()
    tiers = base.pop('overrides', [])
    if not isinstance(tiers, list):
        raise CloudPolicyError('Invalid price tiers.')
    prompt = completion = request = Decimal(0)
    # Including the base in every maximum accounts for omitted (inherited) fields.
    for fields in [base, *map(_tier_prices, tiers)]:
        for name, value in fields.items():
            if name == 'overrides' or not re.fullmatch(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', str(value)):
                raise CloudPolicyError('Invalid price.')
            rate = money(value)
            if rate and not -324 <= rate.adjusted() <= 308:
                raise CloudPolicyError('Price out of range.')
            if name in _INPUT:
                prompt = max(prompt, rate)
            elif name in _OUTPUT:
                completion = max(completion, rate)
            elif name == 'request':
                request = max(request, rate)
            elif name not in _NON_TEXT and rate:
                raise CloudPolicyError('Unknown text charge.')
    result = TextPrices(prompt, completion, request)
    # Never round a routing cap away from the amount used to reserve spending.
    caps = result.max_price()
    if (money(caps['prompt']) / 1_000_000, money(caps['completion']) / 1_000_000, money(caps['request'])) != result:
        raise CloudPolicyError('Cannot represent the price cap.')
    return result


def _check_free_prices(prices):
    try:
        if 'overrides' in prices:
            raise CloudPolicyError('Tiered free pricing.')
        is_paid = any(money(value) != 0 for value in prices.values())
    except CloudPolicyError as exc:
        raise OpenRouterError('Could not verify free pricing. Try again later or choose Other ways.') from exc
    if is_paid:
        raise OpenRouterError('This feedback model is no longer free. Choose Other ways.')


def _free_tutor_config() -> tuple[str, list[str]]:
    """Only Tutor-gate results may enable the managed free route.

    Muse Ember is a test candidate in the allowlist, not a released Tutor.
    """
    try:
        configured = json.loads(FREE_TUTOR_MODELS_PATH.read_text(encoding='utf-8'))
        model = configured['default']
        allowed = configured['allowed']
        gate_passed = configured['gate_passed']
        if (not isinstance(model, str) or not model.endswith(':free') or model.startswith('openrouter/')
                or not isinstance(allowed, list) or model not in allowed
                or not all(isinstance(item, str) and item.endswith(':free') and not item.startswith('openrouter/') for item in allowed)
                or not isinstance(gate_passed, list) or not all(isinstance(item, str) and item in allowed for item in gate_passed)):
            raise ValueError('Invalid free Tutor model list')
        return model, gate_passed
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise OpenRouterError('Free feedback is unavailable. Try again later or choose Other ways.') from exc


def gate_passed_free_tutor_models() -> set[str]:
    return set(_free_tutor_config()[1])


def ungated_primary_tutor_model(model: str) -> bool:
    candidate, gate_passed = _free_tutor_config()
    return model == candidate and model not in gate_passed


def free_tutor_model() -> str:
    """Return a validated first-run model; never promote an allowlist candidate."""
    _, gate_passed = _free_tutor_config()
    if not gate_passed:
        raise OpenRouterError('No free Tutor model has passed the quality check yet. Choose Other ways.')
    return gate_passed[0]


def free_tutor_model_available() -> str:
    """Check every published price before first-run setup; complete() checks again per call."""
    model = free_tutor_model()
    with httpx.Client(timeout=20, follow_redirects=False) as client:
        catalog = request_json(client, 'GET', BASE + '/models', free_model=True, timeout=20)
    entries = catalog.get('data')
    if not isinstance(entries, list):
        raise OpenRouterError('Could not verify free pricing. Try again later or choose Other ways.')
    item = next((entry for entry in entries if isinstance(entry, dict) and entry.get('id') == model), None)
    prices = item.get('pricing') if isinstance(item, dict) else None
    if not isinstance(prices, dict) or not {'prompt', 'completion'} <= prices.keys():
        raise OpenRouterError('This free feedback model is unavailable. Try again later or choose Other ways.')
    _check_free_prices(prices)
    return model


def private_route_error(model: str, body: object) -> str | None:
    """Explain a paid route rejected after OpenRouter applies privacy or guardrails."""
    error = body.get('error') if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return None
    message = str(error.get('message') or '').lower()
    if 'endpoints' not in message or 'matching your guardrail restrictions and data policy' not in message:
        return None
    metadata = error.get('metadata')
    reasons = metadata.get('ineligibility_reasons') if isinstance(metadata, dict) else None
    codes = {str(item.get('reason') or '').lower() for item in reasons if isinstance(item, dict)} if isinstance(reasons, list) else set()
    guardrail_blocked = any('guardrail' in code and 'zdr' not in code for code in codes)
    privacy_blocked = any('zdr' in code or 'data-collection' in code for code in codes)
    if guardrail_blocked and privacy_blocked:
        cause = 'The OpenRouter workspace guardrail blocks some endpoints and no private (zero-retention) route remains'
    elif guardrail_blocked or (isinstance(metadata, dict) and metadata.get('failed_routing_step') == 'Filter by Guardrails' and not privacy_blocked):
        cause = 'The OpenRouter workspace guardrail blocks every endpoint'
    elif privacy_blocked:
        cause = 'No private (zero-retention) endpoint is available under the paid privacy policy'
    else:
        cause = 'No private (zero-retention) endpoint is available, or the OpenRouter workspace guardrail blocks it'
    return f'{cause} for {model}. Choose another model in Vostavo, or check the OpenRouter guardrail: {GUARDRAIL_URL}'


def request_json(client, method, url, *, private_model=None, free_model=False, **kwargs):
    try:
        if method == 'POST':
            from assessment_runtime.cloud_transport import mark_request_dispatched
            mark_request_dispatched()
        response = client.request(method, url, **kwargs)
        if response.status_code >= 400:
            try:
                error_body = response.json()
                usage = error_body.get('usage') if isinstance(error_body, dict) else None
                reported_cost = (float(money(usage['cost'])) if isinstance(usage, dict) and
                                 usage.get('cost') is not None else None)
            except (ValueError, TypeError, KeyError, CloudPolicyError):
                reported_cost = None
            if free_model and response.status_code == 429:
                retry_after = response.headers.get('retry-after')
                detail = (f'Free feedback is busy. Try again in {retry_after} seconds or choose Other ways.'
                          if retry_after and retry_after.isdecimal() else
                          'Free feedback has reached its limit. Try again later or choose Other ways.')
                raise OpenRouterError(detail, response.status_code, retry_after)
            if free_model and response.status_code in {404, 503}:
                raise OpenRouterError('No free feedback endpoint is available. Try again later or choose Other ways.',
                                      response.status_code, response.headers.get('retry-after'))
            format_refusal = (response.status_code in {400, 404} and
                              ('response_format' in response.text.lower() or 'json_object' in response.text.lower()))
            if format_refusal:
                raise OpenRouterError('This model cannot return the format Tutor feedback needs. Choose another model or connection.',
                                      response.status_code, cost_usd=reported_cost, format_unsupported=True)
            if response.status_code == 404 and private_model:
                try:
                    detail = private_route_error(private_model, response.json())
                except ValueError:
                    detail = None
                if detail:
                    raise OpenRouterError(detail, response.status_code, response.headers.get('retry-after'), reported_cost)
            detail = {
                401: 'OpenRouter rejected the saved key. Reconnect the account.',
                402: 'OpenRouter reported insufficient credits. Check the account balance or choose another connection.',
                403: 'OpenRouter denied the request. Check the account or choose another connection.',
                429: 'OpenRouter has reached its request limit. Try later or choose another connection.',
            }.get(response.status_code, 'OpenRouter authentication, quota or service request failed.')
            raise OpenRouterError(detail, response.status_code,
                                  response.headers.get('retry-after'), reported_cost)
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError('Unexpected response')
        return data
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise OpenRouterError('OpenRouter could not be reached. Check the connection and try again.', not_sent=True) from None
    except (httpx.HTTPError, ValueError):
        raise OpenRouterError('OpenRouter request failed; its remote outcome may be unknown.') from None


def paid_key_limit_status(api_key: str) -> str:
    """Check the same provider key requirement used by managed paid requests."""
    with httpx.Client(timeout=20, follow_redirects=False) as client:
        limit = request_json(client, 'GET', BASE + '/key',
                             headers={'Authorization': 'Bearer ' + api_key}, timeout=20).get('data', {})
    try:
        if not isinstance(limit, dict) or limit.get('limit') is None or limit.get('limit_remaining') is None or money(limit['limit']) <= 0:
            return 'limit_required'
        if money(limit['limit_remaining']) <= 0:
            return 'limit_exhausted'
    except CloudPolicyError:
        raise OpenRouterError('OpenRouter key limit could not be verified.') from None
    # This optional public lookup never receives the key. Dispatch checks again.
    try:
        with httpx.Client(timeout=4, follow_redirects=False) as client:
            entries = request_json(client, 'GET', BASE + '/models', timeout=4).get('data')
    except OpenRouterError:
        return 'ready'
    if isinstance(entries, list) and all(isinstance(row, dict) for row in entries):
        item = next((row for row in entries if row.get('id') == PAID_TUTOR_MODEL), {})
        try:
            text_prices(item.get('pricing'))
        except CloudPolicyError:
            return 'price_unavailable'
    return 'ready'


def completion_payload(model, prompt, settings, rates, item, mode, schema, json_object, tutor_temperature):
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': settings.max_output_tokens,
               'provider': {'allow_fallbacks': False, 'require_parameters': True}, 'usage': {'include': True}}
    if model == PAID_TUTOR_MODEL and tutor_temperature is not None and 'temperature' in item.get('supported_parameters', []):
        payload['temperature'] = tutor_temperature
    if mode == 'paid' and not model.endswith(':free'):
        payload['provider'].update(PRIVATE_PROVIDER_POLICY)
    payload['provider']['max_price'] = rates.max_price()
    if schema:
        payload['response_format'] = {'type': 'json_schema', 'json_schema': schema}
    elif json_object:
        payload['response_format'] = {'type': 'json_object'}
    return payload


def reservation_amount(payload, rates, max_output_tokens):
    # UTF-8 bytes conservatively bound token count without a provider-specific tokenizer.
    inputs = len(json.dumps(payload, ensure_ascii=False).encode('utf-8')) + 1024
    return (rates.prompt * inputs + rates.completion * max_output_tokens + rates.request) * Decimal('1.1')


def _paid_key_limit(client, api_key, read_key, timeout, refusal=OpenRouterLimitError):
    for _ in range(2):
        limit = request_json(client, 'GET', BASE + '/key', headers={'Authorization': 'Bearer ' + api_key},
                             timeout=min(timeout, OPENROUTER_PREFLIGHT_TIMEOUT_SEC)).get('data')
        current = read_key() if read_key else api_key
        if current == api_key:
            break
        api_key = current
    else:
        raise OpenRouterError('The account key keeps changing. Check the account and try again.')
    if not isinstance(limit, dict) or 'limit' not in limit:
        raise OpenRouterError('OpenRouter key limit could not be verified.')
    if limit['limit'] is None or money(limit['limit']) <= 0:
        raise refusal('Set a provider-side spending limit on this key before enabling managed paid requests.')
    if limit.get('limit_remaining') is None:
        raise OpenRouterError('OpenRouter key limit could not be verified.')
    return limit, api_key


def quote_paid_tutor(*, root: Path, connection, api_key: str, read_key, settings, prompt: str) -> Decimal:
    """Fetch only public prices and the key limit; never submit learner text."""
    model = connection.default_model
    if not model or model.endswith(':free') or not api_key:
        raise OpenRouterError('The selected model price could not be verified.')
    with httpx.Client(timeout=OPENROUTER_PREFLIGHT_TIMEOUT_SEC, follow_redirects=False) as client:
        catalog = request_json(client, 'GET', BASE + '/models', timeout=OPENROUTER_PREFLIGHT_TIMEOUT_SEC)
        entries = catalog.get('data')
        if not isinstance(entries, list) or not all(isinstance(row, dict) for row in entries):
            raise OpenRouterError('The model catalog could not be verified.')
        item = next((row for row in entries if row.get('id') == model), {})
        try:
            rates = text_prices(item.get('pricing'))
        except CloudPolicyError as exc:
            raise OpenRouterError('The selected model price could not be verified.') from exc
        if 'response_format' not in item.get('supported_parameters', []):
            raise OpenRouterError('The selected model does not advertise structured-output support.')
        effective = settings.model_copy(update={'max_output_tokens': max(settings.max_output_tokens, 16384)})
        payload = completion_payload(model, prompt, effective, rates, item, 'paid', None, True,
                                     HYDROGEN_TUTOR_TEMPERATURE if model == PAID_TUTOR_MODEL else None)
        estimate = reservation_amount(payload, rates, effective.max_output_tokens)
        try:
            limit, _ = _paid_key_limit(client, api_key, read_key, OPENROUTER_PREFLIGHT_TIMEOUT_SEC)
        except OpenRouterError as exc:
            if 'key limit could not be verified' in str(exc).lower():
                raise OpenRouterLimitError(str(exc)) from exc
            raise
        if money(limit['limit_remaining']) < estimate:
            raise OpenRouterLimitError('Provider-side remaining key budget is insufficient.')
        SpendingLedger(root).check_reservation(estimate, settings.monthly_budget_usd)
        return estimate


def complete(*, root: Path, connection, api_key: str, mode: str, settings, prompt: str, schema: dict | None, timeout: float,
             json_object: bool = False, tutor_temperature: float | None = None, tutor_request: bool = False, read_key=None) -> dict:
    model = connection.default_model
    free_model = bool(model and model.endswith(':free'))
    if connection.provider_metadata.get('auth') == 'openrouter-pkce' and mode == 'free' and ungated_primary_tutor_model(model):
        raise OpenRouterError('This free Tutor model has not passed the quality check. Choose Other ways.')
    if not model or not api_key or mode not in {'free', 'paid'}:
        raise OpenRouterError('Select an explicit OpenRouter access mode, model and saved key.')
    if mode == 'free' and (not free_model or model.startswith('openrouter/')):
        raise OpenRouterError('Free-only access requires a pinned :free model; paid models and automatic routers are disabled.')
    paid_tutor = tutor_request and mode == 'paid' and not free_model
    tutor_deadline = PAID_TUTOR_TOTAL_DEADLINE_SEC if paid_tutor else FREE_TUTOR_TOTAL_DEADLINE_SEC
    with httpx.Client(timeout=min(timeout, tutor_deadline), follow_redirects=False) as client:
        catalog = request_json(client, 'GET', BASE + '/models', free_model=mode == 'free', timeout=min(timeout, OPENROUTER_PREFLIGHT_TIMEOUT_SEC))
        entries = catalog.get('data')
        if not isinstance(entries, list) or not all(isinstance(row, dict) for row in entries):
            raise OpenRouterError('The model catalog could not be verified.')
        item = next((row for row in entries if row.get('id') == model), {})
        refusal = OpenRouterLimitError if mode == 'paid' and not free_model else OpenRouterError
        prices = item.get('pricing')
        if not isinstance(prices, dict) or not {'prompt', 'completion'} <= prices.keys():
            raise refusal('The selected model price could not be verified.')
        if free_model:
            _check_free_prices(prices)
        try:
            rates = text_prices(prices)
        except CloudPolicyError as exc:
            raise refusal('The selected model price could not be verified.') from exc
        if 'response_format' not in item.get('supported_parameters', []) and (schema or json_object):
            raise OpenRouterError('The selected model does not advertise structured-output support.')
        payload = completion_payload(model, prompt, settings, rates, item, mode, schema, json_object, tutor_temperature)
        reservation = None
        guard = None
        ledger = SpendingLedger(root)
        # Bind the provider limit to the key used for this send, even if it
        # rotates during the catalog lookup or the first limit check.
        if mode == 'free' and read_key:
            api_key = read_key()
        if mode == 'paid':
            limit, api_key = _paid_key_limit(client, api_key, read_key, timeout, refusal)
            estimate = reservation_amount(payload, rates, settings.max_output_tokens)
            if money(limit['limit_remaining']) < estimate:
                raise refusal('Provider-side remaining key budget is insufficient.')
            guard = take_dispatch.get() if not free_model else None
            if guard:
                guard.price_for_send(ledger, estimate, settings.monthly_budget_usd, connection.connection_id)
            else:
                try:
                    reservation, original = ledger.reserve_for_send(estimate, settings.monthly_budget_usd, connection.connection_id)
                except SpendingLimitError as exc:
                    # A paid account can select a :free model. Keep the existing
                    # dispatch guard, but a spending change cannot fix a free route.
                    if free_model:
                        raise OpenRouterError(str(exc)) from None
                    raise
        try:
            def send():
                return request_json(client, 'POST', BASE + '/chat/completions',
                                    private_model=model if mode == 'paid' and not free_model else None,
                                    free_model=mode == 'free', json=payload,
                                    headers={'Authorization': 'Bearer ' + api_key})
            if tutor_request:
                from assessment_runtime.total_deadline import with_total_deadline
                result = with_total_deadline(send, min(timeout, tutor_deadline))
            else:
                result = send()
        except DispatchBlocked:
            if reservation:
                ledger.record_reply(reservation, original, 0, source='not_sent')
            raise
        except (OpenRouterError, TimeoutError) as exc:
            if guard and getattr(exc, 'not_sent', False):
                guard.failed(exc)
            if guard:
                reservation_row = guard.reservation
                if reservation_row:
                    reservation, original = reservation_row
            if isinstance(exc, TimeoutError):
                # The deadline returns while its POST thread may still run.
                mark_deadline_dispatched()
            status = getattr(exc, 'status', None)
            reported_cost = getattr(exc, 'cost_usd', None)
            rejected_before_generation = bool(getattr(exc, 'not_sent', False) or
                                              (status and 400 <= status < 500 and status != 408))
            if reservation and reported_cost is not None:
                ledger.record_reply(reservation, original, reported_cost)
            elif reservation and rejected_before_generation:
                # These are explicit pre-generation rejections. HTTP 200 errors,
                # timeouts and server failures still have an unknown billing outcome.
                ledger.record_reply(reservation, original, 0, source=f'provider_rejected_http_{status or "not_sent"}')
            elif reservation:
                # A restart during the request may have removed this pending charge.
                ledger.record_reply(reservation, original, None)
            if paid_tutor and getattr(exc, 'format_unsupported', False) and not reported_cost:
                from assessment_runtime.llm_client import PaidTutorFormatError
                raise PaidTutorFormatError(str(exc)) from exc
            if paid_tutor and ((reported_cost is not None and
                                (reported_cost > 0 or not rejected_before_generation)) or
                               (reported_cost is None and not rejected_before_generation)):
                from assessment_runtime.llm_client import PaidTutorRequestError
                raise PaidTutorRequestError(reported_cost) from exc
            if isinstance(exc, TimeoutError):
                raise OpenRouterError('OpenRouter Tutor response timed out; its remote outcome may be unknown.') from exc
            raise
        if guard:
            reservation_row = guard.reservation
            if reservation_row:
                reservation, original = reservation_row
        if reservation:
            ledger.record_reply(reservation, original, (result.get('usage') or {}).get('cost'))
        from assessment_runtime.llm_client import (LLMClientError, PaidTutorInvalidAnswerError,
                                                   PaidTutorOutputLimitError, _extract_assistant_message_text)
        choices = result.get('choices')
        if (tutor_request and mode == 'paid' and not free_model and isinstance(choices, list) and choices
                and isinstance(choices[0], dict) and choices[0].get('finish_reason') == 'length'):
            try:
                reported_cost = (result.get('usage') or {}).get('cost')
                known_cost = float(money(reported_cost)) if reported_cost is not None else None
            except CloudPolicyError:
                known_cost = None
            raise PaidTutorOutputLimitError(known_cost)
        try:
            text = _extract_assistant_message_text(result)
        except LLMClientError as exc:
            if not paid_tutor:
                raise
            try:
                reported_cost = (result.get('usage') or {}).get('cost')
                known_cost = float(money(reported_cost)) if reported_cost is not None else None
            except CloudPolicyError:
                known_cost = None
            if 'returned no assistant text' in str(exc).lower():
                raise PaidTutorInvalidAnswerError(known_cost) from exc
            from assessment_runtime.llm_client import PaidTutorRequestError
            raise PaidTutorRequestError(known_cost) from exc
        return {'text': text, 'provider': 'openrouter', 'model': model,
                'route': result.get('provider'), 'cost_usd': (result.get('usage') or {}).get('cost'), 'reservation_id': reservation}


@contextmanager
def probe_policy(root, connection_id, model, api_key):
    from app_core.cloud_policy import read_settings
    from app_core.state import ProviderConnection
    from assessment_runtime.cloud_transport import completion
    from assessment_runtime.llm_client import LLMClientError
    settings = read_settings(root)
    mode = settings.openrouter_modes.get(connection_id)
    if not mode:
        yield
        return
    connection = ProviderConnection(connection_id=connection_id, provider_kind='openrouter', default_model=model)
    def dispatch(message):
        try:
            return complete(root=root, connection=connection, api_key=api_key, mode=mode, settings=settings,
                            prompt=message['prompt'], schema=message.get('schema'), timeout=message['timeout'],
                            json_object=bool(message.get('json_object')))
        except CloudPolicyError as exc:
            raise LLMClientError(str(exc)) from None
    token = completion.set(dispatch)
    try:
        yield
    finally:
        completion.reset(token)
