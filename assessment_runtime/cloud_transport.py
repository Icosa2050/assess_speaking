"""Process-local hook for backend-owned cloud requests; never contains secrets."""
from contextlib import contextmanager
from contextvars import ContextVar

completion = ContextVar('cloud_completion', default=None)
provenance = ContextVar('cloud_provenance', default=None)
before_send = ContextVar('direct_before_send', default=None)
request_dispatched = ContextVar('cloud_request_dispatched', default=None)


take_dispatch = ContextVar('take_dispatch', default=None)


class DispatchBlocked(RuntimeError):
    not_sent = True


def mark_request_dispatched():
    if guard := take_dispatch.get():
        guard.mark()
    _notify()


def mark_deadline_dispatched():
    # A timeout observes a possible send. It cannot authorize another POST.
    if guard := take_dispatch.get():
        guard.mark(late=True)
    _notify()


def _notify():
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
    except Exception as exc:  # quality: allow[broad-except] observe typed connection failures and re-raise unchanged
        if state['dispatched'] and not isinstance(exc, DispatchBlocked) and (guard := take_dispatch.get()):
            guard.failed(exc)
        raise
    finally:
        request_dispatched.reset(token)
