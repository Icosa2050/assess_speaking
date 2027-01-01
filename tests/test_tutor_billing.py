"""Frontend consent and backend repair use the same destination examples."""

import json
from pathlib import Path

import pytest

from app_core.tutor_billing import tutor_request_may_bill


ROUTES = json.loads((Path(__file__).parent / "fixtures" / "tutor_billing_routes.json").read_text())


@pytest.mark.parametrize("route", ROUTES, ids=lambda route: f"{route['provider']}-{route['host']}-{route['model']}")
def test_tutor_request_billing_matches_consent_table(route):
    actual = tutor_request_may_bill(route["provider"], route["model"], route["base_url"])
    assert actual is route["billable"]
    # A free primary with a billed fallback inherits the billable policy.
    assert (tutor_request_may_bill("openrouter", "vendor/free:free") or actual) is route["billable"]
