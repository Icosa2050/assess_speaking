"""The saved take's cancel decision and each POST share one cross-process lock."""
from contextlib import contextmanager
from datetime import datetime, UTC

from app_backend.journal import read_json
from app_core.cloud_policy import atomic_json, locked_file
from app_core.tutor_billing import tutor_request_may_bill
from assessment_runtime.cloud_transport import DispatchBlocked


@contextmanager
def receipt(audio, job_id, request_id):
    path = audio.parent / 'feedback.json'
    lock = audio.parent.parent / '.lock'
    if lock.is_symlink() or audio.parent.is_symlink():
        raise OSError('Recording storage unavailable')
    with locked_file(lock):
        link = read_json(path) if not path.is_symlink() else {}
        if not isinstance(link, dict):
            raise OSError('Recording storage unavailable')
        if (link.get('assessment_id'), link.get('request_id'), link.get('take_id')) != (
                job_id, request_id, audio.parent.name):
            raise DispatchBlocked('cancelled')
        yield link, path


class TakeDispatch:
    def __init__(self, audio, job_id, request, runtime=None):
        self.identity = audio, job_id, request['request_id']
        self.request = request
        self.runtime = runtime
        self.prior = None
        self.confirmed_zero = False

    def billable(self):
        if self.runtime:
            dest = self.runtime.last_completion_connection
            return tutor_request_may_bill(dest.provider_kind, dest.default_model, dest.base_url)
        return tutor_request_may_bill(self.request['provider'], self.request['llm_model'],
                                      self.request.get('llm_base_url'))

    def cancel(self):
        with receipt(*self.identity) as (link, path):
            link['cancel_requested'] = True
            atomic_json(path, link)
            return bool(link.get('dispatched_at'))

    def mark(self, *, late=False):
        try:
            with receipt(*self.identity) as (link, path):
                if late and link.get('dispatched_at'):
                    return
                if not late and link.get('cancel_requested') and not link.get('dispatched_at'):
                    raise DispatchBlocked('not_sent')
                if not late and (link.get('cancel_requested') or link.get('outcome')):
                    raise DispatchBlocked('cancelled')
                paid = self.billable()
                now = datetime.now(UTC).isoformat()
                update = dict(link, dispatched_at=link.get('dispatched_at') or now, last_dispatched_at=now,
                              billable_sent=paid or link.get('billable_sent', False))
                try:
                    atomic_json(path, update)
                except OSError:
                    # Directory sync can fail after rename. No POST was authorized.
                    if read_json(path) == update:
                        atomic_json(path, link)
                    raise
                self.prior = (link.get('dispatched_at'), link.get('last_dispatched_at'),
                              link.get('billable_sent', False), self.confirmed_zero)
                if paid:
                    self.confirmed_zero = False
        except DispatchBlocked:
            if not late:
                raise
        except (OSError, ValueError, AttributeError, RecursionError):
            if not late:
                raise DispatchBlocked('storage_error') from None

    def failed(self, exc):
        if not self.prior:
            return
        first, last, paid, zero = self.prior
        self.prior = None
        if getattr(exc, 'not_sent', False):
            self.confirmed_zero = zero
            # A failed connect proves only this POST didn't leave the Mac.
            try:
                with receipt(*self.identity) as (link, path):
                    link.update(dispatched_at=first, last_dispatched_at=last, billable_sent=paid)
                    atomic_json(path, link)
            except (DispatchBlocked, OSError, ValueError, AttributeError, RecursionError):
                pass  # Keep the more conservative record if rollback fails.
        elif self.billable() and (not paid or zero):
            from assessment_runtime.llm_client import PaidTutorFormatError
            status = getattr(exc, 'status', None)
            cost = getattr(exc, 'cost_usd', None)
            refused = isinstance(exc, PaidTutorFormatError) or (status is not None and 400 <= status < 500 and status != 408)
            self.confirmed_zero = cost == 0 or (refused and cost is None)
