"""Whether one Tutor completion can cause a per-request charge."""

from urllib.parse import urlsplit

from app_core.runtime_providers import runtime_base_url
from app_core.tutor_capabilities import is_local_tutor_endpoint


def tutor_request_may_bill(provider: str, model: str, base_url: str | None = None) -> bool:
    endpoint = runtime_base_url(provider, base_url)
    if provider == "openrouter":
        return not model.endswith(":free")
    if provider == "chatgpt":
        return False
    if is_local_tutor_endpoint(endpoint):
        return False
    if provider == "ollama" and urlsplit(endpoint).hostname == "ollama.com":
        return False
    return True
