"""LLM provider access for OpenRouter, Ollama, LM Studio, and compatible APIs."""

from __future__ import annotations

import http.client
import errno
import json
import os
import re
import socket
import ssl
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Callable
from urllib import error, request
from urllib.parse import urlsplit

from assess_core.schemas import CompactFeedback, CompactFix, PRACTICE_LANGUAGES, UI_LANGUAGES, RubricResult, SchemaValidationError
from app_core.local_http import NoRedirect, open_local_request
from app_core.runtime_providers import normalize_provider, runtime_base_url, service_base_url
from app_core.tutor_billing import tutor_request_may_bill
from app_core.tutor_capabilities import is_local_tutor_endpoint
from assessment_runtime.output_validation import (
    UncertainTranscriptEvidenceError,
    generation_json_schema,
    normalize_evidence,
    validate_compact_generation,
    validate_rubric_generation,
)
from assessment_runtime.feedback_claims import contains_example
from assessment_runtime.tutor import TutorFeedback, tutor_json_schema

DEFAULT_OPENROUTER_HTTP_REFERER = "http://localhost:8503"
DEFAULT_OPENROUTER_APP_TITLE = "Vostavo"
OLLAMA_INFERENCE_PROFILE = "ollama_native_schema_no_thinking_v4"
OLLAMA_REMOTE_INFERENCE_PROFILE = "ollama_native_schema_no_thinking_v3"
LMSTUDIO_INFERENCE_PROFILE = "lmstudio_bounded_v1"
OPENROUTER_INFERENCE_PROFILE = "openrouter_json_schema_v1"
OLLAMA_MIN_CONTEXT = 8192
OLLAMA_MAX_CONTEXT = 16384
OLLAMA_TEMPLATE_RESERVE = 1024
OLLAMA_REPAIR_RESERVE = 1024
OLLAMA_TOO_LONG_MESSAGE = (
    "This recording is too long for the local model. Try a shorter recording and assess it again."
)
REDIRECT_REFUSED_MESSAGE = "The server redirected the request. Check the server address in Settings."


class LLMClientError(RuntimeError):
    def __init__(self, detail: str, *, status: int | None = None, not_sent: bool = False,
                 cost_usd: float | None = None, safe_detail: bool = False) -> None:
        super().__init__(detail)
        self.status = status
        self.not_sent = not_sent
        self.cost_usd = cost_usd
        self.safe_detail = safe_detail


class TutorOutputLimitError(LLMClientError):
    """A fixed, provider-independent cut-off signal for free Tutor repair."""

    def __init__(self, detail: str = "Chat completion was truncated before a final answer") -> None:
        super().__init__(detail)


class PaidTutorOutputLimitError(LLMClientError):
    """A paid Tutor reply ended before feedback was available."""

    def __init__(self, cost_usd: float | None = None) -> None:
        super().__init__("Paid Tutor feedback stopped at the output limit.")
        self.cost_usd = cost_usd


class OllamaContextTooLongError(LLMClientError):
    def __init__(self, *, status: int | None = None, cost_usd: float | None = None) -> None:
        super().__init__(OLLAMA_TOO_LONG_MESSAGE, status=status, cost_usd=cost_usd)


class LLMSchemaError(LLMClientError):
    """The provider answered, but its output failed the required schema."""


class PaidTutorInvalidAnswerError(LLMSchemaError):
    """A paid Tutor reply could not be used; consent cannot fund a repair call."""

    def __init__(self, cost_usd: float | None = None) -> None:
        detail = "Paid Tutor feedback could not be used. The recording and transcript are saved."
        if cost_usd == 0:
            detail += " The provider reported no charge."
        super().__init__(detail)
        self.cost_usd = cost_usd


class PaidTutorFormatError(LLMClientError):
    """A paid Tutor model refused the JSON format required for feedback."""


class PaidTutorRequestError(LLMClientError):
    """A paid Tutor request ended without a usable reply; charge may be known."""

    def __init__(self, cost_usd: float | None = None, *, redirect_status: int | None = None) -> None:
        detail = ("Paid Tutor request failed; its charge may be unknown." if cost_usd is None else
                  "Paid Tutor request failed; the provider reported no charge." if cost_usd == 0 else
                  f"Paid Tutor request failed; the provider reported a charge of ${cost_usd:g}.")
        if redirect_status is not None:
            detail += " " + REDIRECT_REFUSED_MESSAGE
        super().__init__(detail, status=redirect_status)
        self.cost_usd = cost_usd


class LLMTranscriptUncertaintyError(LLMSchemaError):
    """Claimed issues could not be separated from uncertain ASR evidence."""


def _http_error_detail(exc: error.HTTPError, limit: int = 600) -> str:
    try:
        return exc.read(limit).decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException):
        return "provider error body could not be read"


def open_remote_request(req: request.Request, *, timeout: float):
    return request.build_opener(NoRedirect).open(req, timeout=timeout)


def _open_request(req: request.Request, timeout_sec: float):
    opener = open_local_request if is_local_tutor_endpoint(req.full_url) else open_remote_request
    return opener(req, timeout=timeout_sec)


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_sec: float) -> dict[str, Any]:
    from assessment_runtime.cloud_transport import before_send, mark_request_dispatched
    if read_key := before_send.get():
        headers = headers.copy()
        headers.pop("Authorization", None)
        if key := read_key():
            headers["Authorization"] = f"Bearer {key}"
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        mark_request_dispatched()
        with _open_request(req, timeout_sec) as response:
            raw = response.read().decode("utf-8")
    except error.HTTPError as exc:
        if 300 <= exc.code < 400:
            raise LLMClientError(f"HTTP {exc.code}: {REDIRECT_REFUSED_MESSAGE}",
                                 status=exc.code, safe_detail=True) from exc
        provider_policy = payload.get('provider')
        private_openrouter = (url.startswith('https://openrouter.ai/api/v1/')
                              and isinstance(provider_policy, dict) and provider_policy.get('zdr') is True)
        detail = _http_error_detail(exc, 4096)
        try:
            from app_core.cloud_policy import CloudPolicyError, money
            body = json.loads(detail)
            usage = body.get('usage') if isinstance(body, dict) else None
            reported_cost = (float(money(usage['cost'])) if isinstance(usage, dict) and
                             usage.get('cost') is not None else None)
        except (ValueError, TypeError, KeyError, CloudPolicyError):
            reported_cost = None
        format_refusal = (exc.code in {400, 404} and
                          ('response_format' in detail.lower() or 'json_object' in detail.lower()))
        if (exc.code == 400 and
                'the prompt is longer than the context length currently available to the model' in detail.lower()):
            raise OllamaContextTooLongError(status=exc.code, cost_usd=reported_cost) from exc
        host = (urlsplit(url).hostname or '').lower()
        provider_is_openrouter = host == 'openrouter.ai' or host.endswith('.openrouter.ai')
        model_missing = ('model_not_found' in detail.lower() or
                         'not found, try pulling' in detail.lower() or
                         re.search(r'\bmodel\b[^\n]{0,120}?\b(not found|does not exist)\b', detail, re.I))
        if exc.code in {400, 404} and model_missing and not provider_is_openrouter:
            raise LLMClientError(f'HTTP {exc.code}: The model was not found.',
                                 status=exc.code, cost_usd=reported_cost, safe_detail=True) from exc
        if private_openrouter and exc.code == 404 and not format_refusal:
            from app_core.openrouter_cloud import private_route_error
            try:
                mapped = private_route_error(str(payload.get('model') or ''), json.loads(detail))
            except json.JSONDecodeError:
                mapped = None
            if mapped:
                raise LLMClientError(mapped, status=exc.code, cost_usd=reported_cost, safe_detail=True) from exc
        if url.startswith('https://openrouter.ai/api/v1/') and 400 <= exc.code < 500 and exc.code != 408:
            if format_refusal:
                safe = 'This model does not support response_format json_object. Choose another model or connection.'
            else:
                safe = {
                    401: 'OpenRouter rejected the saved key. Reconnect the account.',
                    402: 'OpenRouter reported insufficient credits. Check the account balance or choose another connection.',
                    403: 'OpenRouter denied the request. Check the account or choose another connection.',
                    429: 'OpenRouter has reached its request limit. Try later or choose another connection.',
                }.get(exc.code, f'OpenRouter rejected the request (HTTP {exc.code}). Choose another model or connection.')
            raise LLMClientError(safe, status=exc.code, cost_usd=reported_cost, safe_detail=True) from exc
        safe = ("This model does not support response_format json_object. Choose another model or connection."
                if format_refusal else
                f"HTTP {exc.code}: The provider rejected the request. Check the account, model or connection.")
        raise LLMClientError(safe, status=exc.code, cost_usd=reported_cost, safe_detail=True) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise LLMClientError(f"Request timed out after {timeout_sec:.1f}s") from exc
    except error.URLError as exc:
        not_sent = (isinstance(exc.reason, (ConnectionRefusedError, socket.gaierror,
                                            ssl.SSLCertVerificationError)) or
                    isinstance(exc.reason, OSError) and exc.reason.errno in
                    {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN})
        detail = ('OpenRouter could not be reached. Check the connection and try again.' if not_sent and
                  url.startswith('https://openrouter.ai/api/v1/') else f"Network error: {exc.reason}")
        raise LLMClientError(detail, not_sent=not_sent) from exc
    except (OSError, http.client.HTTPException, UnicodeError) as exc:
        raise LLMClientError(f"Provider response could not be read: {type(exc).__name__}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"Invalid JSON response: {raw[:300]}") from exc
    if not isinstance(parsed, dict):
        typename = type(parsed).__name__
        raise LLMClientError(f"Unexpected JSON response type: expected object, got {typename}")
    return parsed


def _get_json(url: str, headers: dict[str, str], timeout_sec: float) -> dict[str, Any]:
    req = request.Request(url, headers=headers, method="GET")
    try:
        with _open_request(req, timeout_sec) as response:
            raw = response.read().decode("utf-8")
    except error.HTTPError as exc:
        if 300 <= exc.code < 400:
            raise LLMClientError(f"HTTP {exc.code}: {REDIRECT_REFUSED_MESSAGE}",
                                 status=exc.code, safe_detail=True) from exc
        detail = _http_error_detail(exc)
        raise LLMClientError(f"HTTP {exc.code}: {detail}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise LLMClientError(f"Request timed out after {timeout_sec:.1f}s") from exc
    except error.URLError as exc:
        raise LLMClientError(f"Network error: {exc.reason}") from exc
    except (OSError, http.client.HTTPException, UnicodeError) as exc:
        raise LLMClientError(f"Provider response could not be read: {type(exc).__name__}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"Invalid JSON response: {raw[:300]}") from exc
    if not isinstance(parsed, dict):
        typename = type(parsed).__name__
        raise LLMClientError(f"Unexpected JSON response type: expected object, got {typename}")
    return parsed


def extract_json_object(content: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        raise SchemaValidationError("LLM content is neither string nor JSON object")
    # Some thinking models place their analysis in the content channel even
    # when the request asks for a final JSON answer only.
    content = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    if not content:
        raise SchemaValidationError("LLM content is empty")
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = None
    depth = 0
    in_string = False
    escape = False
    for index, char in enumerate(content):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
            continue
        if char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidate = content[start : index + 1]
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    start = None
                    continue
                if isinstance(parsed, dict):
                    return parsed
                start = None
    raise SchemaValidationError("Could not find valid JSON object in LLM content")


def _coerce_message_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    fragments: list[str] = []
    for item in value:
        if isinstance(item, str):
            if item:
                fragments.append(item)
            continue
        if not isinstance(item, dict) or item.get("type") not in {"text", "output_text"}:
            continue
        for key in ("text", "content"):
            candidate = item.get(key)
            if isinstance(candidate, str) and candidate:
                fragments.append(candidate)
                break
    return "".join(fragments)


def _extract_assistant_message_text(result: dict[str, Any]) -> str:
    try:
        choice = result["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMClientError("Unexpected chat completion payload: missing assistant message") from exc
    if not isinstance(message, dict):
        raise LLMClientError("Unexpected chat completion payload: assistant message is not an object")
    if choice.get("finish_reason") == "length":
        raise TutorOutputLimitError()
    if message.get("refusal"):
        raise LLMClientError("Chat completion refused the request")
    candidate = _coerce_message_text(message.get("content"))
    if candidate.strip():
        return candidate
    raise LLMClientError("Chat completion returned no assistant text")


def _local_ollama_url(base_url: str | None) -> str | None:
    url = service_base_url("ollama", base_url)
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return None
    return f"{url}/api/chat"


def ollama_inference_profile(base_url: str | None) -> str:
    return OLLAMA_INFERENCE_PROFILE if _local_ollama_url(base_url) else OLLAMA_REMOTE_INFERENCE_PROFILE


def _ollama_context_size(prompt: str, num_predict: int, *, repair_room: bool = False) -> int:
    # UTF-8 bytes conservatively choose a window; they cannot prove that the
    # model's tokenized prompt will overflow it. Reserve room for the template
    # and, when needed, the validation-repair instructions.
    estimated = (len(prompt.encode("utf-8")) + OLLAMA_TEMPLATE_RESERVE + num_predict
                 + (OLLAMA_REPAIR_RESERVE if repair_room else 0))
    return OLLAMA_MIN_CONTEXT if estimated <= OLLAMA_MIN_CONTEXT else OLLAMA_MAX_CONTEXT


def _ollama_retry_context(provider: str, base_url: str | None, prompt: str,
                          num_predict: int, max_validation_retries: int) -> int | None:
    if normalize_provider(provider) == "ollama" and _local_ollama_url(base_url):
        return _ollama_context_size(prompt, num_predict, repair_room=max_validation_retries > 0)
    return None


def _ollama_native_payload(model: str, prompt: str, extra_payload: dict[str, Any] | None,
                           require_json_object: bool, num_ctx: int | None = None) -> dict[str, Any]:
    num_predict = (6144 if (extra_payload or {}).get("response_format", {}).get("json_schema", {}).get("name")
                   == "assess_speaking_tutor" else 2048)
    context_size = num_ctx if num_ctx is not None else _ollama_context_size(prompt, num_predict)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "truncate": False,
        "shift": False,
        "options": {"temperature": 0.2, "num_ctx": context_size,
                    "num_predict": num_predict},
    }
    response_format = (extra_payload or {}).get("response_format") or {}
    if response_format.get("type") == "json_schema":
        payload["format"] = response_format["json_schema"]["schema"]
    elif require_json_object:
        payload["format"] = "json"
    return payload


def _extract_ollama_native_text(result: dict[str, Any]) -> str:
    if result.get("done_reason") == "length" or result.get("done") is False:
        raise TutorOutputLimitError("Ollama response was truncated before a final answer")
    message = result.get("message")
    if not isinstance(message, dict):
        raise LLMClientError("Unexpected Ollama response: missing assistant message")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMClientError("Ollama returned no assistant text")
    return content


def _bounded_validation_error(exc: Exception) -> str:
    return str(exc).encode("utf-8")[:600].decode("utf-8", errors="ignore")


def _chat_completion(
    provider: str,
    model: str,
    prompt: str,
    timeout_sec: float,
    openrouter_api_key: str | None,
    *,
    base_url: str | None = None,
    api_key: str | Callable[[], str] | None = None,
    openrouter_http_referer: str | None = None,
    openrouter_app_title: str | None = None,
    extra_payload: dict[str, Any] | None = None,
    require_json_object: bool = False,
    native_context_size: int | None = None,
    tutor_request: bool = False,
    reply_metadata: dict[str, Any] | None = None,
) -> str:
    normalized_provider = normalize_provider(provider)
    from assessment_runtime.cloud_transport import completion
    transport = completion.get()
    if transport is not None:
        message = {"operation": "completion", "provider": normalized_provider, "model": model, "prompt": prompt,
                   "timeout": timeout_sec, "schema": (extra_payload or {}).get("response_format", {}).get("json_schema"),
                   "max_output_tokens": (extra_payload or {}).get("max_tokens"),
                   "json_object": require_json_object, "tutor_request": tutor_request}
        if native_context_size is not None:
            message["native_context_size"] = native_context_size
        return transport(message)["text"]
    if normalized_provider in {"chatgpt", "xai", "groq"}:
        from assessment_runtime.responses_client import complete, ResponsesError
        schema = (extra_payload or {}).get("response_format", {}).get("json_schema")
        try:
            return complete(provider=normalized_provider, model=model, prompt=prompt,
                            api_key=(api_key() if callable(api_key) else api_key) or "", timeout_sec=timeout_sec, schema=schema)
        except ResponsesError as exc:
            raise LLMClientError(str(exc), status=exc.status, not_sent=exc.not_sent) from None
    headers = {"Content-Type": "application/json"}
    resolved_url = runtime_base_url(normalized_provider, base_url)
    resolved_api_key = api_key
    if normalized_provider == "openrouter":
        resolved_api_key = api_key or openrouter_api_key
    if normalized_provider == "openrouter":
        from assessment_runtime.cloud_transport import before_send
        if before_send.get() is None:
            if not resolved_api_key:
                raise LLMClientError("OPENROUTER_API_KEY is not set.")
            headers["Authorization"] = f"Bearer {resolved_api_key}"
        referer = openrouter_http_referer or os.getenv(
            "OPENROUTER_HTTP_REFERER", DEFAULT_OPENROUTER_HTTP_REFERER
        )
        title = openrouter_app_title or os.getenv(
            "OPENROUTER_APP_TITLE", DEFAULT_OPENROUTER_APP_TITLE
        )
        headers["HTTP-Referer"] = referer
        headers["X-OpenRouter-Title"] = title
        headers["X-Title"] = title
    elif normalized_provider in {"ollama", "lmstudio", "openai_compatible"}:
        if resolved_api_key:
            headers["Authorization"] = f"Bearer {resolved_api_key}"
    else:
        raise LLMClientError(f"Unsupported provider '{provider}'.")

    if normalized_provider == "ollama" and (native_url := _local_ollama_url(base_url)):
        native_payload = _ollama_native_payload(model, prompt, extra_payload, require_json_object,
                                                num_ctx=native_context_size)
        try:
            result = _post_json(native_url, native_payload, headers, timeout_sec)
        except LLMClientError as exc:
            if (str(exc).startswith("HTTP 400:") and
                    "the prompt is longer than the context length currently available to the model" in str(exc).lower()):
                raise OllamaContextTooLongError() from exc
            raise
        if result.get("done_reason") == "length":
            prompt_tokens, output_tokens = result.get("prompt_eval_count"), result.get("eval_count")
            if (isinstance(prompt_tokens, int) and isinstance(output_tokens, int) and
                    prompt_tokens + output_tokens >= native_payload["options"]["num_ctx"]):
                raise OllamaContextTooLongError()
        return _extract_ollama_native_text(result)

    url = f"{resolved_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    if normalized_provider == "ollama":
        # Short structured feedback should return an answer within the request budget.
        # Ollama maps "none" to no thinking for models supporting this control.
        payload.update(reasoning_effort="none", max_tokens=4096)
    elif normalized_provider in {"lmstudio", "openrouter", "openai_compatible"}:
        payload["max_tokens"] = 4096
    if extra_payload:
        payload.update(extra_payload)
    if normalized_provider in {"openrouter", "ollama"} and require_json_object:
        payload.setdefault("response_format", {"type": "json_object"})
    if normalized_provider == "openrouter" and not model.endswith(":free"):
        # Managed calls return through cloud_transport above. For direct calls,
        # a pinned :free model remains a free route without private routing.
        from app_core.openrouter_cloud import PRIVATE_PROVIDER_POLICY
        payload["provider"] = {**payload.get("provider", {}), **PRIVATE_PROVIDER_POLICY}
    paid_tutor = tutor_request and tutor_request_may_bill(normalized_provider, model, base_url)
    from assessment_runtime.cloud_transport import mark_deadline_dispatched, track_request_dispatched
    with track_request_dispatched() as sent:
        try:
            if normalized_provider == "openrouter" and tutor_request:
                from assessment_runtime.total_deadline import with_total_deadline
                result = with_total_deadline(lambda: _post_json(url, payload, headers, timeout_sec), timeout_sec)
            else:
                result = _post_json(url, payload, headers, timeout_sec)
        except TimeoutError as exc:
            # A total-deadline thread can still reach the POST after the caller
            # times out, so its billing outcome must remain unknown.
            mark_deadline_dispatched()
            if paid_tutor:
                raise PaidTutorRequestError() from exc
            raise LLMClientError(f"Request timed out after {timeout_sec:.1f}s") from exc
        except LLMClientError as exc:
            if normalized_provider != "openrouter":
                raise
            rejected_before_generation = exc.not_sent or (exc.status is not None and 400 <= exc.status < 500 and exc.status != 408)
            paid_outcome = paid_tutor and (exc.cost_usd is not None and
                (exc.cost_usd > 0 or not rejected_before_generation) or
                sent['dispatched'] and exc.cost_usd is None and not rejected_before_generation)
            if payload.get("response_format", {}).get("type") == "json_schema":
                # Generation must never silently downgrade endpoint/schema constraints.
                if paid_outcome:
                    raise PaidTutorRequestError(exc.cost_usd, redirect_status=exc.status if exc.status is not None
                                                and 300 <= exc.status < 400 else None) from exc
                raise
            message = str(exc).lower()
            if "truncated" in message:
                raise
            format_refusal = require_json_object and ("response_format" in message or "json_object" in message)
            if paid_tutor and format_refusal and rejected_before_generation and not exc.cost_usd:
                raise PaidTutorFormatError("This model cannot return the format Tutor feedback needs. Choose another model or connection.") from exc
            if paid_outcome:
                raise PaidTutorRequestError(exc.cost_usd, redirect_status=exc.status if exc.status is not None
                                            and 300 <= exc.status < 400 else None) from exc
            if paid_tutor or not format_refusal:
                raise
            fallback_payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            if extra_payload:
                fallback_payload.update(extra_payload)
            if "provider" in payload:
                fallback_payload["provider"] = payload["provider"]
            result = _post_json(url, fallback_payload, headers, timeout_sec)
    if paid_tutor and reply_metadata is not None:
        from app_core.cloud_policy import CloudPolicyError, money
        usage = result.get("usage") if isinstance(result, dict) else None
        try:
            reply_metadata["cost_usd"] = (float(money(usage["cost"])) if isinstance(usage, dict) and
                                          usage.get("cost") is not None else None)
        except CloudPolicyError:
            reply_metadata["cost_usd"] = None
    try:
        return _extract_assistant_message_text(result)
    except LLMClientError as exc:
        if paid_tutor:
            from app_core.cloud_policy import CloudPolicyError, money
            usage = result.get("usage") if isinstance(result, dict) else None
            try:
                reported_cost = (float(money(usage["cost"])) if isinstance(usage, dict) and
                                 usage.get("cost") is not None else None)
            except CloudPolicyError:
                reported_cost = None
            if 'truncated' in str(exc).lower():
                raise PaidTutorOutputLimitError(reported_cost) from exc
            if 'returned no assistant text' in str(exc).lower():
                raise PaidTutorInvalidAnswerError(reported_cost) from exc
            raise PaidTutorRequestError(reported_cost) from exc
        raise


def _generation_payload(provider: str, kind: str, *, target_duration_sec: float | None = None,
                        feedback_language: str | None = None,
                        practice_language: str | None = None) -> dict[str, Any] | None:
    normalized_provider = normalize_provider(provider)
    if kind in {"tutor", "coaching"} and normalized_provider == "openrouter":
        # Gemini 3.8 Flash has no strict-schema endpoint on OpenRouter. Check
        # Tutor and retained-coaching contracts locally after generation.
        return None
    if normalized_provider not in {"openrouter", "ollama", "chatgpt", "xai", "groq"}:
        return None
    payload = {
        "response_format": {"type": "json_schema", "json_schema": {
            "name": f"assess_speaking_{kind}", "strict": True,
            "schema": (tutor_json_schema() if kind == "tutor" else
                       generation_json_schema(kind, target_duration_sec=target_duration_sec,
                                              feedback_language=feedback_language,
                                              practice_language=practice_language)),
        }},
    }
    if normalized_provider == "openrouter":
        payload["provider"] = {"require_parameters": True}
    return payload


def _reject_cloud_reply() -> None:
    from assessment_runtime.cloud_transport import completion
    transport = completion.get()
    if transport is not None:
        transport({"operation": "reject_reply"})


def _last_tutor_route() -> dict[str, Any] | None:
    from assessment_runtime.cloud_transport import provenance
    records = provenance.get()
    return records[-1] if isinstance(records, list) and records and isinstance(records[-1], dict) else None


def _tutor_route_may_bill(route: dict[str, Any] | None, primary_may_bill: bool,
                          actual_may_bill: bool | None = None) -> bool:
    # Broker replies classify the selected connection with its actual endpoint.
    if isinstance(actual_may_bill, bool):
        return actual_may_bill
    if route is None:
        return primary_may_bill
    if isinstance(route.get("tutor_may_bill"), bool):
        return route["tutor_may_bill"]
    return primary_may_bill or tutor_request_may_bill(
        str(route.get("provider") or ""), str(route.get("model") or ""), route.get("base_url"))


def _validated_local_ollama_rubric(rubric: RubricResult, transcript: str | None,
                                   asr_words: list[dict[str, Any]] | None) -> RubricResult:
    # Optional style advice must not invalidate grounded scores or error
    # findings. Required findings still fail closed on bad or uncertain ASR.
    if rubric.style_suggestions is None:
        validate_rubric_generation(rubric, transcript, asr_words)
        return rubric
    core = replace(rubric, style_suggestions=[])
    validate_rubric_generation(core, transcript, asr_words)
    accepted = []
    for style in rubric.style_suggestions:
        candidate = replace(core, style_suggestions=[*accepted, style])
        try:
            validate_rubric_generation(candidate, transcript, asr_words)
        except SchemaValidationError:
            continue
        accepted.append(style)
    return replace(core, style_suggestions=accepted)


def _clean_local_ollama_quotes(payload: dict[str, Any], transcript: str | None) -> dict[str, Any]:
    # A small model may add quotation marks or append a correction to an
    # example. Keep only the quoted source when it is complete-word evidence.
    if not transcript:
        return payload

    def clean(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        candidate = value.strip()
        correction = re.search(r"\s+(?:->|→)\s+Correct(?:ion)?\s*:\s*\S", candidate, re.IGNORECASE)
        if correction:
            source_quote = candidate[:correction.start()].strip()
            if len(source_quote) >= 3 and (source_quote[0], source_quote[-1]) in {
                ('"', '"'), ("'", "'"), ('“', '”'), ('«', '»')
            }:
                source_quote = source_quote[1:-1].strip()
            if source_quote and contains_example(transcript, source_quote):
                return source_quote
        if len(candidate) >= 3 and (candidate[0], candidate[-1]) in {
            ('"', '"'), ("'", "'"), ('“', '”'), ('«', '»')
        }:
            inner = candidate[1:-1].strip()
            if inner and contains_example(transcript, inner):
                return inner
        return value

    output = dict(payload)
    if isinstance(output.get("evidence_quotes"), list):
        output["evidence_quotes"] = [clean(quote) for quote in output["evidence_quotes"]]
    for field in ("recurring_grammar_errors", "coherence_issues", "lexical_gaps"):
        if isinstance(output.get(field), list):
            output[field] = [dict(issue, examples=[clean(quote) for quote in issue.get("examples", [])])
                             if isinstance(issue, dict) and isinstance(issue.get("examples"), list) else issue
                             for issue in output[field]]
    if isinstance(output.get("style_suggestions"), list):
        output["style_suggestions"] = [dict(style, original=clean(style.get("original")))
                                       if isinstance(style, dict) else style for style in output["style_suggestions"]]
    return output


def _complete_local_ollama_fix(fix: CompactFix, transcript: str | None) -> CompactFix:
    if not transcript or fix.better.endswith((".", "!", "?")) or len(fix.better) >= 100:
        return fix
    if normalize_evidence(fix.better).rstrip(" .!?") == normalize_evidence(fix.you_said).rstrip(" .!?"):
        return fix
    source = normalize_evidence(transcript)
    quote = normalize_evidence(fix.you_said)
    start = source.find(quote)
    if start < 0 or source.find(quote, start + 1) >= 0:
        return fix
    before = source[:start].rstrip()
    after = source[start + len(quote):].lstrip()
    if (before and before[-1] not in ".!?;,:" or
            after and after[0] not in ".!?;,:" and quote[-1] not in ".!?"):
        return fix
    return replace(fix, better=fix.better + ".")


def _safe_spoken_next_step(language: str, duration_sec: float) -> str:
    duration = f"{duration_sec:g}"
    return {
        "en": f"Record another {duration} seconds and add one concrete detail to your answer.",
        "it": f"Registra una nuova risposta di {duration} secondi e aggiungi un dettaglio concreto.",
        "de": f"Sprich erneut {duration} Sekunden und ergänze ein konkretes Detail.",
        "fr": f"Enregistre une nouvelle réponse de {duration} secondes et ajoute un détail concret.",
        "es": f"Graba otra respuesta de {duration} segundos y añade un detalle concreto.",
    }[language]


def _validated_local_ollama_compact(report: CompactFeedback, *, transcript: str | None,
                                    feedback_language: str, practice_language: str,
                                    target_duration_sec: float | None,
                                    rubric: dict[str, Any]) -> CompactFeedback:
    kwargs = dict(transcript=transcript, feedback_language=feedback_language,
                  practice_language=practice_language, target_duration_sec=target_duration_sec,
                  rubric=rubric)
    core = replace(report, fixes=[])
    try:
        validate_compact_generation(core, **kwargs)
    except SchemaValidationError as exc:
        if target_duration_sec is None or not str(exc).startswith("next_step:"):
            raise
        core = replace(core, next_step=_safe_spoken_next_step(feedback_language, target_duration_sec))
        validate_compact_generation(core, **kwargs)
    accepted: list[CompactFix] = []
    for fix in report.fixes:
        candidate = replace(core, fixes=[*accepted, _complete_local_ollama_fix(fix, transcript)])
        try:
            validate_compact_generation(candidate, **kwargs)
        except SchemaValidationError:
            continue
        accepted = candidate.fixes
    return replace(core, fixes=accepted)


def generate_rubric(
    provider: str,
    model: str,
    prompt: str,
    timeout_sec: float = 30.0,
    openrouter_api_key: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    openrouter_http_referer: str | None = None,
    openrouter_app_title: str | None = None,
    max_validation_retries: int = 1,
    transcript: str | None = None,
    asr_words: list[dict[str, Any]] | None = None,
) -> tuple[RubricResult, str]:
    attempt_prompt = prompt
    native_context_size = _ollama_retry_context(provider, base_url, prompt, 2048, max_validation_retries)
    last_error: Exception | None = None
    uncertainty_error: UncertainTranscriptEvidenceError | None = None
    for attempt in range(max_validation_retries + 1):
        raw = _chat_completion(
            provider,
            model,
            attempt_prompt,
            timeout_sec,
            openrouter_api_key,
            base_url=base_url,
            api_key=api_key,
            openrouter_http_referer=openrouter_http_referer,
            openrouter_app_title=openrouter_app_title,
            require_json_object=True,
            extra_payload=_generation_payload(provider, "rubric"),
            native_context_size=native_context_size,
        )
        try:
            payload = extract_json_object(raw)
            if normalize_provider(provider) == "ollama" and _local_ollama_url(base_url):
                payload = _clean_local_ollama_quotes(payload, transcript)
            rubric = RubricResult.from_dict(payload)
            if normalize_provider(provider) == "ollama" and _local_ollama_url(base_url):
                rubric = _validated_local_ollama_rubric(rubric, transcript, asr_words)
            else:
                validate_rubric_generation(rubric, transcript, asr_words)
            return rubric, raw
        except (SchemaValidationError, LLMClientError) as exc:
            _reject_cloud_reply()
            last_error = exc
            if isinstance(exc, UncertainTranscriptEvidenceError):
                uncertainty_error = exc
            if attempt < max_validation_retries:
                attempt_prompt = (
                    prompt
                    + "\n\nThe previous answer failed output validation."
                    + f"\nError: {_bounded_validation_error(exc)}\nReturn only valid JSON in the requested schema and feedback language."
                )
    if uncertainty_error is not None:
        raise LLMTranscriptUncertaintyError(
            f"Failed to produce trustworthy transcript-grounded rubric output: {uncertainty_error}; final validation: {last_error}"
        )
    raise LLMSchemaError(f"Failed to produce valid rubric output: {last_error}")


def generate_tutor(
    provider: str, model: str, prompt: str, *, transcript: str,
    asr_words: list[dict[str, Any]] | None = None, timeout_sec: float = 30.0,
    openrouter_api_key: str | None = None, base_url: str | None = None,
    api_key: str | Callable[[], str] | None = None,
    openrouter_http_referer: str | None = None,
    openrouter_app_title: str | None = None,
    max_validation_retries: int = 1,
) -> tuple[TutorFeedback, str]:
    """One provider call per attempt; validate only JSON structure and quote grounding."""
    last_error: Exception | None = None
    attempt_prompt = prompt
    paid_openrouter = normalize_provider(provider) == "openrouter" and not model.endswith(":free")
    billed_tutor = tutor_request_may_bill(provider, model, base_url)
    # An Italian reply on 1 Jan 2027 used 10,301 output tokens and completed;
    # the former 8,192-token limit would have cut it off.
    output_limit = 16384 if paid_openrouter else 8192
    native_context_size = _ollama_retry_context(provider, base_url, prompt, 6144, max_validation_retries)
    for attempt in range(max_validation_retries + 1):
        reply_metadata: dict[str, Any] = {}
        from assessment_runtime.cloud_transport import provenance, track_request_dispatched
        routes = provenance.get()
        routes_before = len(routes) if isinstance(routes, list) else 0
        with track_request_dispatched() as send_state:
            try:
                raw = _chat_completion(
                    provider, model, attempt_prompt, max(timeout_sec, 240) if paid_openrouter else timeout_sec, openrouter_api_key,
                    base_url=base_url, api_key=api_key,
                    openrouter_http_referer=openrouter_http_referer,
                    openrouter_app_title=openrouter_app_title,
                    require_json_object=True,
                    extra_payload={**(_generation_payload(provider, "tutor") or {}), "max_tokens": output_limit},
                    native_context_size=native_context_size,
                    tutor_request=True,
                    reply_metadata=reply_metadata,
                )
            except LLMClientError as exc:
                if isinstance(exc, (PaidTutorOutputLimitError, PaidTutorInvalidAnswerError,
                                    PaidTutorRequestError, PaidTutorFormatError)):
                    raise
                route = _last_tutor_route() if isinstance(routes, list) and len(routes) > routes_before else None
                active_billed = _tutor_route_may_bill(route, billed_tutor,
                                                      getattr(exc, "tutor_may_bill", None))
                if active_billed and (exc.not_sent or not send_state['dispatched'] or
                        exc.status is not None and 400 <= exc.status < 500 and exc.status != 408 and
                        (exc.cost_usd is None or exc.cost_usd == 0)):
                    raise
                cost = (exc.cost_usd if exc.cost_usd is not None else
                        route.get("cost_usd") if route else reply_metadata.get("cost_usd"))
                if active_billed and "returned no assistant text" in str(exc).lower():
                    if route is not None:
                        route["failure"] = "paid_tutor_invalid_answer"
                    raise PaidTutorInvalidAnswerError(cost) from exc
                if active_billed and "truncated" in str(exc).lower():
                    if route is not None:
                        route["failure"] = "paid_tutor_output_limit"
                    raise PaidTutorOutputLimitError(cost) from exc
                if active_billed:
                    if route is not None:
                        route["failure"] = "llm_unavailable"
                    raise PaidTutorRequestError(cost, redirect_status=exc.status if exc.status is not None
                                                and 300 <= exc.status < 400 else None) from exc
                if attempt >= max_validation_retries or "truncated" not in str(exc).lower():
                    raise
                last_error = exc
                continue
        if paid_openrouter and "cost_usd" in reply_metadata:
            from assessment_runtime.cloud_transport import provenance
            records = provenance.get()
            if isinstance(records, list):
                records.append({"provider": "openrouter", "model": model,
                                "cost_usd": reply_metadata["cost_usd"]})
        try:
            return TutorFeedback.from_dict(extract_json_object(raw), transcript, asr_words), raw
        except SchemaValidationError as exc:
            _reject_cloud_reply()
            last_error = exc
            last_record = _last_tutor_route() if isinstance(routes, list) and len(routes) > routes_before else None
            paid_reply = _tutor_route_may_bill(last_record, billed_tutor)
            if paid_reply:
                if isinstance(last_record, dict):
                    last_record["failure"] = "paid_tutor_invalid_answer"
                cost = last_record.get("cost_usd") if last_record is not None else reply_metadata.get("cost_usd")
                raise PaidTutorInvalidAnswerError(cost) from exc
            if attempt < max_validation_retries:
                attempt_prompt = prompt + f"\nYour previous JSON failed structural validation: {_bounded_validation_error(exc)}. Return the complete Tutor JSON; copy quotes exactly from the transcript."
    raise LLMSchemaError(f"Failed to produce valid Tutor output: {last_error}")


def generate_coaching_summary(
    provider: str,
    model: str,
    prompt: str,
    timeout_sec: float = 30.0,
    openrouter_api_key: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    openrouter_http_referer: str | None = None,
    openrouter_app_title: str | None = None,
    max_validation_retries: int = 1,
    target_duration_sec: float | None = None,
    *,
    rubric: dict[str, Any],
    transcript: str | None = None,
    feedback_language: str = "en",
    practice_language: str = "it",
) -> tuple[CompactFeedback, str]:
    if practice_language not in PRACTICE_LANGUAGES:
        raise LLMSchemaError(f"compact coaching is unavailable for practice language {practice_language}")
    if feedback_language not in UI_LANGUAGES:
        raise LLMSchemaError(f"compact coaching is unavailable for feedback language {feedback_language}")
    attempt_prompt = prompt
    native_context_size = _ollama_retry_context(provider, base_url, prompt, 2048, max_validation_retries)
    last_error: Exception | None = None
    for attempt in range(max_validation_retries + 1):
        raw = _chat_completion(
            provider,
            model,
            attempt_prompt,
            timeout_sec,
            openrouter_api_key,
            base_url=base_url,
            api_key=api_key,
            openrouter_http_referer=openrouter_http_referer,
            openrouter_app_title=openrouter_app_title,
            require_json_object=True,
            extra_payload=_generation_payload(provider, "coaching", target_duration_sec=target_duration_sec,
                                              feedback_language=feedback_language,
                                              practice_language=practice_language),
            native_context_size=native_context_size,
        )
        try:
            payload = extract_json_object(raw)
            coaching = CompactFeedback.from_dict(payload)
            if normalize_provider(provider) == "ollama" and _local_ollama_url(base_url):
                coaching = _validated_local_ollama_compact(
                    coaching, transcript=transcript, feedback_language=feedback_language,
                    practice_language=practice_language, target_duration_sec=target_duration_sec,
                    rubric=rubric)
            else:
                validate_compact_generation(coaching, transcript=transcript,
                                            feedback_language=feedback_language,
                                            practice_language=practice_language,
                                            target_duration_sec=target_duration_sec, rubric=rubric)
            return coaching, raw
        except (SchemaValidationError, LLMClientError) as exc:
            _reject_cloud_reply()
            last_error = exc
            if attempt < max_validation_retries:
                attempt_prompt = (
                    prompt
                    + "\n\nThe previous answer failed output validation."
                    + f"\nError: {_bounded_validation_error(exc)}\nReturn only valid JSON in the requested schema and feedback language."
                )
    raise LLMSchemaError(f"Failed to produce valid coaching output: {last_error}")


def list_ollama_models(timeout_sec: float = 10.0) -> str:
    try:
        return json.dumps(list_models(provider="ollama", timeout_sec=timeout_sec), ensure_ascii=False)
    except RuntimeError as exc:
        return json.dumps({"error": "ollama_tags_failed", "detail": str(exc)})


def list_models(
    *,
    provider: str,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_sec: float = 10.0,
    openrouter_http_referer: str | None = None,
    openrouter_app_title: str | None = None,
) -> dict[str, Any]:
    normalized_provider = normalize_provider(provider)
    if normalized_provider in {"chatgpt", "xai", "groq"}:
        from assessment_runtime.responses_client import models, ResponsesError
        resolved = runtime_base_url(normalized_provider, base_url)
        try:
            payload = models(normalized_provider, api_key or "", timeout_sec)
        except ResponsesError as exc:
            raise LLMClientError(str(exc)) from None
        return payload
    resolved_url = runtime_base_url(normalized_provider, base_url)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif normalized_provider == "openrouter" and os.getenv("OPENROUTER_API_KEY"):
        headers["Authorization"] = f"Bearer {os.getenv('OPENROUTER_API_KEY')}"
    if normalized_provider == "openrouter":
        headers["HTTP-Referer"] = openrouter_http_referer or os.getenv(
            "OPENROUTER_HTTP_REFERER", DEFAULT_OPENROUTER_HTTP_REFERER
        )
        title = openrouter_app_title or os.getenv(
            "OPENROUTER_APP_TITLE", DEFAULT_OPENROUTER_APP_TITLE
        )
        headers["X-OpenRouter-Title"] = title
        headers["X-Title"] = title
    return _get_json(f"{resolved_url}/models", headers, timeout_sec)


def health_check(
    *,
    provider: str,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_sec: float = 10.0,
    openrouter_http_referer: str | None = None,
    openrouter_app_title: str | None = None,
) -> dict[str, Any]:
    normalized_provider = normalize_provider(provider)
    if normalized_provider in {"chatgpt", "xai", "groq"}:
        from assessment_runtime.responses_client import models, ResponsesError
        resolved = runtime_base_url(normalized_provider, base_url)
        try:
            payload = models(normalized_provider, api_key or "", timeout_sec)
        except ResponsesError as exc:
            raise LLMClientError(str(exc)) from None
        return {"provider": normalized_provider, "endpoint": resolved + "/models", "payload": payload}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif normalized_provider == "openrouter" and os.getenv("OPENROUTER_API_KEY"):
        headers["Authorization"] = f"Bearer {os.getenv('OPENROUTER_API_KEY')}"
    if normalized_provider == "openrouter":
        headers["HTTP-Referer"] = openrouter_http_referer or os.getenv(
            "OPENROUTER_HTTP_REFERER", DEFAULT_OPENROUTER_HTTP_REFERER
        )
        title = openrouter_app_title or os.getenv(
            "OPENROUTER_APP_TITLE", DEFAULT_OPENROUTER_APP_TITLE
        )
        headers["X-OpenRouter-Title"] = title
        headers["X-Title"] = title
    if normalized_provider == "ollama":
        endpoint = f"{service_base_url(normalized_provider, base_url)}/api/tags"
    else:
        endpoint = f"{runtime_base_url(normalized_provider, base_url)}/models"
    payload = _get_json(endpoint, headers, timeout_sec)
    return {
        "provider": normalized_provider,
        "endpoint": endpoint,
        "payload": payload,
    }


def test_connection(
    *,
    provider: str,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_sec: float = 10.0,
    openrouter_http_referer: str | None = None,
    openrouter_app_title: str | None = None,
) -> dict[str, Any]:
    normalized_provider = normalize_provider(provider)
    probe_prompt = "Reply with OK."
    probe_payload: dict[str, Any] = {"temperature": 0, "max_tokens": 8}
    if normalized_provider == "ollama":
        # Hosted reasoning models may consume tokens before emitting even "OK".
        probe_payload["max_tokens"] = 256
    if normalized_provider in {"openrouter", "chatgpt", "xai", "groq"}:
        # Probe the same JSON protocol used by cloud Tutor assessments.
        probe_tutor = TutorFeedback(
            scores={name: 3 for name in ("fluency", "cohesion", "accuracy", "range", "overall", "topic_relevance_score")},
            on_topic=True, language_ok=True, errors=[], summary="Connection probe.",
            priorities=[
                {"pattern": "Past forms", "explanation": "Practice past forms.", "practice": ["I went home."]},
                {"pattern": "Agreement", "explanation": "Practice agreement.", "practice": ["We were ready."]},
            ],
            retry_task="Retell a short story.", level_comment="Connection probe only.",
        ).to_dict()
        probe_prompt = "Connection capability probe, not a learner assessment. Return this JSON object exactly: " + json.dumps(probe_tutor)
        probe_payload.update(_generation_payload(normalized_provider, "tutor") or {})
        probe_payload["max_tokens"] = 1024
    try:
        content = _chat_completion(
            normalized_provider,
            model,
            probe_prompt,
            timeout_sec,
            api_key if normalized_provider == "openrouter" else None,
            base_url=base_url,
            api_key=api_key,
            openrouter_http_referer=openrouter_http_referer,
            openrouter_app_title=openrouter_app_title,
            require_json_object=normalized_provider in {"openrouter", "chatgpt", "xai", "groq"},
            extra_payload=probe_payload,
            tutor_request=normalized_provider == "openrouter" and not model.endswith(":free"),
        )
    except (PaidTutorOutputLimitError, TutorOutputLimitError) as exc:
        if normalized_provider != "openrouter" or model.endswith(":free"):
            raise
        # A length-limited, authenticated answer proves this account can reach
        # the selected model. It does not prove structured feedback works.
        return {
            "provider": normalized_provider,
            "base_url": runtime_base_url(normalized_provider, base_url),
            "model": model,
            "ok": True,
            "tested_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "content_preview": "",
            "output_cutoff": True,
        }
    except (PaidTutorRequestError, PaidTutorInvalidAnswerError) as exc:
        # A connection probe has no retained learner take; show its actionable
        # provider failure, not the failed-assessment charge warning.
        cause = exc.__cause__
        if isinstance(cause, LLMClientError):
            raise LLMClientError(str(cause), status=cause.status, not_sent=cause.not_sent) from exc
        if isinstance(exc, PaidTutorInvalidAnswerError):
            raise LLMClientError("Chat completion returned no assistant text") from exc
        raise LLMClientError(f"Request timed out after {timeout_sec:.1f}s") from exc
    if not isinstance(content, str):
        typename = type(content).__name__
        raise LLMClientError(f"Unexpected chat completion content type: expected text, got {typename}")
    if normalized_provider in {"openrouter", "chatgpt", "xai", "groq"}:
        try:
            TutorFeedback.from_dict(extract_json_object(content), "")
        except SchemaValidationError as exc:
            raise LLMSchemaError(f"Provider failed the structured assessment capability probe: {exc}") from exc
    return {
        "provider": normalized_provider,
        "base_url": runtime_base_url(normalized_provider, base_url),
        "model": model,
        "ok": True,
        "tested_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "content_preview": content[:120],
    }
