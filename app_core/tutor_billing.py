"""Whether one Tutor completion can cause a per-request charge."""

from urllib.parse import urlsplit
from decimal import Decimal
from typing import Callable, NamedTuple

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


class TutorPriceBound(NamedTuple):
    status: str  # no_charge, verified, unknown
    maximum_usd: Decimal | None


def tutor_price_bound(provider: str, model: str, base_url: str | None, mode: str,
                      managed_quote: Callable[[], Decimal] | None = None) -> TutorPriceBound:
    """Use the billing classifier for every Tutor destination; never invent a price."""
    if not tutor_request_may_bill(provider, model, base_url):
        return TutorPriceBound('no_charge', None)
    if provider == 'openrouter' and mode == 'paid' and managed_quote is not None:
        return TutorPriceBound('verified', managed_quote())
    return TutorPriceBound('unknown', None)
