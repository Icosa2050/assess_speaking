"""Process-local hook for backend-owned cloud requests; never contains secrets."""
from contextlib import contextmanager
from contextvars import ContextVar

completion = ContextVar('cloud_completion', default=None)
provenance = ContextVar('cloud_provenance', default=None)
before_send = ContextVar('direct_before_send', default=None)
request_dispatched = ContextVar('cloud_request_dispatched', default=None)
billable_fallback_authorized = ContextVar('billable_fallback_authorized', default=False)


def mark_request_dispatched():
    marker = request_dispatched.get()
    if marker is not None:
        marker()


@contextmanager
def track_request_dispatched():
    """Track a send locally while notifying any enclosing worker or broker."""
    outer = request_dispatched.get()
    state = {'dispatched': False}

    def mark():
        state['dispatched'] = True
        if outer is not None:
            outer()

    token = request_dispatched.set(mark)
    try:
        yield state
    finally:
        request_dispatched.reset(token)
