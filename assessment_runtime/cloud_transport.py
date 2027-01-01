"""Process-local hook for backend-owned cloud requests; never contains secrets."""
from contextvars import ContextVar

completion = ContextVar('cloud_completion', default=None)
provenance = ContextVar('cloud_provenance', default=None)
before_send = ContextVar('direct_before_send', default=None)
request_dispatched = ContextVar('cloud_request_dispatched', default=None)


def mark_request_dispatched():
    marker = request_dispatched.get()
    if marker is not None:
        marker()
