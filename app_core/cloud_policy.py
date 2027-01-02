"""Explicit cloud settings and durable per-request spending reservations."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
import json
import logging
import math
import re
import os
from pathlib import Path
import shutil
import tempfile
import threading
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

_LOCK = threading.RLock()
_FILE_LOCKS: dict[str, threading.RLock] = {}


class CloudPolicyError(RuntimeError):
    pass


class SpendingLimitError(CloudPolicyError):
    action = 'review_limit'


class CloudSettings(BaseModel):
    version: int = 1
    asr_provider: str = 'local'
    asr_connection_id: str = ''
    asr_model: str = 'whisper-large-v3'
    openrouter_modes: dict[str, str] = Field(default_factory=dict)
    fallback_connection_id: str = ''
    paid_fallback_enabled: bool = False
    monthly_budget_usd: float = Field(default=5, gt=0, le=1000, allow_inf_nan=False)
    max_output_tokens: int = Field(default=4096, ge=256, le=8192)

    @model_validator(mode='after')
    def valid_policy(self):
        if self.version != 1 or self.asr_provider not in {'local', 'groq'}:
            raise ValueError('Unsupported cloud settings version or transcription provider.')
        if self.asr_provider == 'groq' and (not self.asr_connection_id or self.asr_model not in {'whisper-large-v3', 'whisper-large-v3-turbo'}):
            raise ValueError('Choose a saved Groq connection and supported transcription model.')
        if any(mode not in {'free', 'paid'} for mode in self.openrouter_modes.values()):
            raise ValueError('Choose free-only or paid OpenRouter access.')
        if self.paid_fallback_enabled and (not self.fallback_connection_id or self.openrouter_modes.get(self.fallback_connection_id) != 'paid'):
            raise ValueError('Paid fallback requires an explicitly selected paid connection.')
        return self


def usable_fallback_id(settings: CloudSettings, primary_id: str = '') -> str:
    """Keep the saved backup, but omit it when it is already handling this request."""
    chosen = settings.fallback_connection_id
    return chosen if settings.paid_fallback_enabled and chosen and chosen != primary_id else ''


def tutor_fallback_possible(provider: str, mode: str = '') -> bool:
    """Whether the first Tutor can reach the authorized backup at all."""
    return (provider == 'openrouter' and mode == 'free') or provider in {'groq', 'chatgpt'}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        if hasattr(os, 'O_DIRECTORY'):
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def locked_file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        thread_lock = _FILE_LOCKS.setdefault(str(path.resolve()), threading.RLock())
    with thread_lock, path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0)
            handle.write(b'\0')
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_settings(root: Path) -> CloudSettings:
    path = root / 'cloud-settings.json'
    return CloudSettings.model_validate_json(path.read_text()) if path.exists() else CloudSettings()


def write_settings(root: Path, settings: CloudSettings) -> None:
    with locked_file(root / 'cloud-settings.lock'):
        atomic_json(root / 'cloud-settings.json', settings.model_dump())


def money(value) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise CloudPolicyError('Provider price or cost is unavailable.') from None
    if not result.is_finite() or result < 0:
        raise CloudPolicyError('Provider price or cost is invalid.')
    return result


class SpendingLedger:
    def __init__(self, root: Path):
        self.path = root / 'cloud-spending.json'
        self.lock = root / 'cloud-spending.lock'

    def _read(self):
        try:
            value = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(value, dict) or type(value.get('version')) is not int or value['version'] != 1:
                raise ValueError
            rows = value['requests']
            if not isinstance(rows, dict):
                raise ValueError
            for key, row in rows.items():
                if (not re.fullmatch(r'[0-9a-f]{32}', key) or not isinstance(row, dict)
                        or row['status'] not in ('pending', 'reported')
                        or not re.fullmatch(r'[0-9]{4}-(0[1-9]|1[0-2])', row['month'])
                        or not isinstance(row['connection_id'], str) or not row['connection_id'].strip()
                        or not math.isfinite(float(money(row['amount'])))):
                    raise ValueError
            return value
        except FileNotFoundError:
            return {'version': 1, 'requests': {}}
        except (ValueError, RecursionError, KeyError, TypeError, CloudPolicyError):
            raise CloudPolicyError('Spending ledger needs recovery before paid requests.') from None

    def restart(self) -> None:
        with locked_file(self.lock):
            try:
                self._read()
            except CloudPolicyError:
                pass  # Only invalid content is repairable. I/O errors must propagate.
            else:
                raise CloudPolicyError('The spending record is readable. Refresh spending before continuing.')

            # A missing ledger counts as empty. Keep the original in place until replacement.
            fd, backup = tempfile.mkstemp(dir=self.path.parent, prefix='cloud-spending.damaged-', suffix='.json')
            try:
                with os.fdopen(fd, 'wb') as destination, self.path.open('rb') as damaged:
                    shutil.copyfileobj(damaged, destination)
                    destination.flush()
                    os.fsync(destination.fileno())
            except OSError:
                os.unlink(backup)
                raise
            atomic_json(self.path, {'version': 1, 'requests': {}})

    def _checked_spending(self, month, budget, amount=None):
        try:
            value = self._read()
            # Unresolved requests remain reserved across month boundaries.
            used = sum((money(row['amount']) for row in value['requests'].values()
                        if row['month'] == month or row['status'] == 'pending'), Decimal(0))
        except (CloudPolicyError, OSError):
            raise SpendingLimitError('Spending ledger needs recovery before paid requests.') from None
        if (used >= money(budget) if amount is None else used + amount > money(budget)):
            raise SpendingLimitError('Monthly app budget exhausted. Review spending before retrying.')
        return value

    def check_budget(self, budget: float) -> None:
        with locked_file(self.lock):
            self._checked_spending(datetime.now(UTC).strftime('%Y-%m'), budget)

    def check_reservation(self, amount: Decimal, budget: float) -> None:
        """Apply the send-time monthly limit without writing a reservation."""
        with locked_file(self.lock):
            self._checked_spending(datetime.now(UTC).strftime('%Y-%m'), budget, money(amount))

    def reserve(self, amount: Decimal, budget: float, connection_id: str) -> str:
        return self.reserve_for_send(amount, budget, connection_id)[0]

    def reserve_for_send(self, amount: Decimal, budget: float, connection_id: str) -> tuple[str, dict]:
        amount = money(amount)
        with locked_file(self.lock):
            month = datetime.now(UTC).strftime('%Y-%m')
            value = self._checked_spending(month, budget, amount)
            request_id = uuid4().hex
            value['requests'][request_id] = {'month': month, 'amount': str(amount), 'status': 'pending', 'connection_id': connection_id}
            try:
                atomic_json(self.path, value)
            except OSError:
                # A failed directory sync can happen after replacement. No send was authorised.
                try:
                    persisted = self._read()
                    if persisted['requests'].get(request_id) == value['requests'][request_id]:
                        del persisted['requests'][request_id]
                        atomic_json(self.path, persisted)
                except (OSError, CloudPolicyError):
                    pass  # Keep the original write error; unresolved rows remain conservative.
                raise
            return request_id, value['requests'][request_id]

    def reconcile(self, request_id: str, cost, *, source: str = 'provider') -> None:
        if cost is not None:
            self._settle(request_id, cost, source)

    def record_reply(self, request_id: str, original: dict, cost, *, source: str = 'provider') -> None:
        try:
            self._settle(request_id, cost, source, original)
        except (CloudPolicyError, OSError):
            logging.getLogger(__name__).warning('Could not update the spending record after a provider reply.')

    def _settle(self, request_id, cost, source, original=None):
        with locked_file(self.lock):
            value = self._read()
            row = value['requests'].get(request_id)
            if row is None and original is not None:
                # The record was replaced during dispatch. Restore only this
                # in-flight reservation, including its initial billing month.
                row = value['requests'][request_id] = original.copy()
            elif cost is None:
                return
            if not row or row['status'] != 'pending':
                raise CloudPolicyError('Choose an unresolved spending reservation.')
            if cost is not None:
                row.update(amount=str(money(cost)), status='reported', reconciliation_source=source,
                           reconciled_at=datetime.now(UTC).isoformat())
            atomic_json(self.path, value)

    def summary(self) -> dict:
        try:
            with locked_file(self.lock):
                rows = self._read()['requests']
        except CloudPolicyError:
            return {'status': 'unreadable'}
        except OSError:
            return {'status': 'unavailable'}
        month = datetime.now(UTC).strftime('%Y-%m')
        return {'status': 'ok', 'month': month, 'spent_usd': float(sum((money(row['amount']) for row in rows.values() if row['month'] == month and row['status'] == 'reported'), Decimal(0))),
                'reserved_usd': float(sum((money(row['amount']) for row in rows.values() if row['status'] == 'pending'), Decimal(0))),
                'unresolved_requests': [key for key, row in rows.items() if row['status'] == 'pending']}
