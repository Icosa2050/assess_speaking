"""The saved take's cancel decision and each POST share one cross-process lock."""
from contextlib import contextmanager
from datetime import datetime, UTC

from app_backend.journal import read_json
from app_core.cloud_policy import CloudPolicyError, SpendingLimitError, atomic_json, locked_file, money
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
        self.pending_price = None
        self.reservation = None

    def price_for_send(self, ledger, estimate, budget, connection_id):
        # Called after catalog and key-limit I/O, before the POST marker.
        self.pending_price = ledger, estimate, budget, connection_id
        self.reservation = None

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
                if paid and link.get('accepted_max_usd') is None:
                    raise DispatchBlocked('approval_required')
                reservation = None
                if not late and paid:
                    if self.pending_price is None:
                        raise DispatchBlocked('price_unavailable')
                    ledger, estimate, budget, connection_id = self.pending_price
                    try:
                        ceiling = money(link['accepted_max_usd'])
                    except (KeyError, TypeError, CloudPolicyError):
                        raise DispatchBlocked('approval_required') from None
                    if estimate > ceiling:
                        raise DispatchBlocked('price_changed')
                    try:
                        reservation = ledger.reserve_for_send(estimate, budget, connection_id)
                    except CloudPolicyError as exc:
                        if not isinstance(exc, SpendingLimitError):
                            raise DispatchBlocked('price_unavailable') from None
                        raise DispatchBlocked('review_limit') from None
                now = datetime.now(UTC).isoformat()
                update = dict(link, dispatched_at=link.get('dispatched_at') or now, last_dispatched_at=now,
                              billable_sent=paid or link.get('billable_sent', False),
                              reservation_id=reservation[0] if reservation else link.get('reservation_id'))
                try:
                    atomic_json(path, update)
                except OSError:
                    # Directory sync can fail after rename. No POST was authorized.
                    try:
                        if read_json(path) == update:
                            atomic_json(path, link)
                    finally:
                        if reservation:
                            ledger.record_reply(*reservation, 0, source='not_sent')
                    raise
                self.prior = (link.get('dispatched_at'), link.get('last_dispatched_at'),
                              link.get('billable_sent', False), self.confirmed_zero,
                              link.get('reservation_id'), reservation, ledger if reservation else None)
                self.reservation = reservation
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
        first, last, paid, zero, previous_reservation, reservation, ledger = self.prior
        self.prior = None
        if getattr(exc, 'not_sent', False):
            self.confirmed_zero = zero
            self.reservation = None
            # A failed connect proves only this POST didn't leave the Mac.
            try:
                with receipt(*self.identity) as (link, path):
                    link.update(dispatched_at=first, last_dispatched_at=last, billable_sent=paid,
                                reservation_id=previous_reservation)
                    atomic_json(path, link)
            except (DispatchBlocked, OSError, ValueError, AttributeError, RecursionError):
                pass  # Keep the more conservative record if rollback fails.
            finally:
                if reservation:
                    try:
                        ledger.record_reply(*reservation, 0, source='not_sent')
                    except (CloudPolicyError, OSError):
                        pass  # The original send failure stays primary; the ledger retains its unresolved row.
        elif self.billable() and (not paid or zero):
            from assessment_runtime.llm_client import PaidTutorFormatError
            status = getattr(exc, 'status', None)
            cost = getattr(exc, 'cost_usd', None)
            refused = isinstance(exc, PaidTutorFormatError) or (status is not None and 400 <= status < 500 and status != 408)
            self.confirmed_zero = cost == 0 or (refused and cost is None)
