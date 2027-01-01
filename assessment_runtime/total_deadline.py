"""Bound a blocking provider call from send through the complete response body."""

from __future__ import annotations

from contextvars import copy_context
from threading import Event, Thread
from time import monotonic
from typing import Callable, TypeVar

T = TypeVar("T")


class TotalDeadlineExceeded(TimeoutError):
    pass


def with_total_deadline(call: Callable[[], T], seconds: float) -> T:
    """Return by the deadline even when a server keeps a socket alive with padding.

    The request runs in a daemon thread because socket read timeouts only limit
    time between bytes. After expiry the caller must never retry that request:
    its billing outcome may still be unknown.
    """
    finished = Event()
    outcome: list[tuple[bool, T | BaseException]] = []
    context = copy_context()

    def run() -> None:
        try:
            outcome.append((True, context.run(call)))
        except BaseException as exc:
            outcome.append((False, exc))
        finally:
            finished.set()

    deadline = monotonic() + seconds
    Thread(target=run, daemon=True, name="tutor-provider-deadline").start()
    if not finished.wait(max(0, deadline - monotonic())):
        raise TotalDeadlineExceeded(f"Provider response exceeded {seconds:g} seconds")
    success, value = outcome[0]
    if not success:
        raise value
    return value
