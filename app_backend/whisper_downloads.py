"""Background Whisper model downloads for the local runtime.

A download can take minutes on first run, far longer than any HTTP client should
wait. The download route starts a job here and returns immediately; the model
status route reports the job's progress until it completes or fails.
"""
from __future__ import annotations

import errno
import logging
import threading
from time import monotonic
from datetime import UTC, datetime
from typing import Any, Callable

from filelock import Timeout as FileLockTimeout

from app_backend.contracts import ErrorCode, ErrorResponse, JobStatus, WhisperModelDownloadState
from assessment_runtime.asr import InsufficientDiskSpaceError
from app_backend.whisper_transfer import ModelIntegrityError

logger = logging.getLogger(__name__)

# Called as download(model_size, progress_callback=callback); raises on failure.
DownloadFunction = Callable[..., Any]

_ACTIVE_STATUSES = frozenset({JobStatus.QUEUED, JobStatus.RUNNING})
_PROGRESS_FIELDS = ("downloaded_bytes", "total_bytes", "completed_files", "total_files")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class WhisperDownloadManager:
    """Runs at most one download per model; a second start joins the active job."""

    def __init__(self, download: DownloadFunction) -> None:
        self._download = download
        self._lock = threading.Lock()
        self._jobs: dict[str, WhisperModelDownloadState] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._activity: dict[str, float] = {}

    def start(self, model_size: str, *, download: DownloadFunction | None = None) -> WhisperModelDownloadState:
        with self._lock:
            current = self._jobs.get(model_size)
            if current is not None and self._threads[model_size].is_alive():
                return self._view(model_size, current)
            now = _now_iso()
            job = WhisperModelDownloadState(status=JobStatus.QUEUED, stage="queued", started_at=now, updated_at=now)
            self._jobs[model_size] = job
            self._activity[model_size] = monotonic()
            thread = threading.Thread(
                target=self._run,
                args=(model_size, job, download or self._download),
                name=f"whisper-download-{model_size}",
                daemon=True,
            )
            self._threads[model_size] = thread
            thread.start()
            return job.model_copy(deep=True)

    def _view(self, model_size, job):
        view = job.model_copy(deep=True)
        if view.status == JobStatus.CANCELLED and self._threads[model_size].is_alive():
            view.status, view.stage = JobStatus.RUNNING, "stopping"
        if view.status in _ACTIVE_STATUSES and monotonic() - self._activity[model_size] >= 10:
            view.stage = "stopping_slow" if view.stage == "stopping" else "stalled"
        return view

    def status(self, model_size: str) -> WhisperModelDownloadState | None:
        with self._lock:
            job = self._jobs.get(model_size)
            return self._view(model_size, job) if job else None

    def cancel(self, model_size: str) -> WhisperModelDownloadState | None:
        with self._lock:
            job = self._jobs.get(model_size)
            if job and job.status in _ACTIVE_STATUSES and job.stage != "stopping":
                job.stage = "stopping"
                self._activity[model_size] = monotonic()
            return self._view(model_size, job) if job else None

    def complete_cached(self, model_size: str) -> WhisperModelDownloadState | None:
        """A finished snapshot is usable even if a hub worker has not returned yet."""
        with self._lock:
            job = self._jobs.get(model_size)
            if job is not None and job.status in _ACTIVE_STATUSES | {JobStatus.FAILED, JobStatus.CANCELLED}:
                job.status = JobStatus.COMPLETED
                job.stage = "ready"
                job.progress = 1.0
                job.error = None
                job.updated_at = _now_iso()
                logger.info("Speech model download ready: %s", model_size)
            return job.model_copy(deep=True) if job is not None else None

    def wait(self, model_size: str, timeout: float | None = None) -> bool:
        """Block until the model's current job thread ends; True when it has ended."""
        with self._lock:
            thread = self._threads.get(model_size)
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def _update(self, model_size, job: WhisperModelDownloadState, **changes: Any) -> None:
        with self._lock:
            if job.status == JobStatus.COMPLETED:
                return
            if job.stage == "stopping" and changes.get("status") != JobStatus.COMPLETED:
                if changes.get("status") != JobStatus.FAILED:
                    raise InterruptedError("Download cancelled")
                changes = dict(status=JobStatus.CANCELLED, stage="cancelled", error=None)
            now = monotonic()
            # Check cancellation above on every chunk, publish at most four
            # progress updates per second between stage transitions.
            if ("status" not in changes and job.stage == changes.get("stage") and job.downloaded_bytes
                    and now - self._activity[model_size] < .25):
                return
            self._activity[model_size] = now
            if "downloaded_bytes" in changes:
                changes["downloaded_bytes"] = max(job.downloaded_bytes, changes["downloaded_bytes"])
            for key, value in changes.items():
                setattr(job, key, value)
            if job.status == JobStatus.COMPLETED:
                job.progress = 1.0
            elif job.total_bytes > 0:
                job.progress = min(max(job.downloaded_bytes / job.total_bytes, job.progress or 0.0), .99)
            job.updated_at = _now_iso()

    def _on_progress(self, model_size, job: WhisperModelDownloadState, event: dict[str, Any]) -> None:
        changes: dict[str, Any] = {}
        stage = str(event.get("stage") or "").strip()
        if stage:
            changes["stage"] = stage
        for field in _PROGRESS_FIELDS:
            value = event.get(field)
            if isinstance(value, (int, float)) and value >= 0:
                changes[field] = int(value)
        if changes:
            self._update(model_size, job, **changes)

    def _run(self, model_size: str, job: WhisperModelDownloadState, download: DownloadFunction) -> None:
        try:
            self._update(model_size, job, status=JobStatus.RUNNING, stage="starting")
            download(model_size, progress_callback=lambda event: self._on_progress(model_size, job, event))
        except Exception as exc:  # quality: allow[broad-except] always finish the job
            code = ErrorCode.RUNTIME
            if isinstance(exc, InsufficientDiskSpaceError) or getattr(exc, "errno", None) == errno.ENOSPC:
                code = ErrorCode.STORAGE
            elif isinstance(exc, FileLockTimeout):
                code = ErrorCode.DOWNLOAD_BUSY
            elif isinstance(exc, ModelIntegrityError):
                code = ErrorCode.MODEL_INTEGRITY
            # A transport exception can include a signed redirect URL.
            detail = str(exc) if download is self._download else "Download failed. Try again."
            self._update(model_size, job, status=JobStatus.FAILED,
                         error=ErrorResponse(code=code, detail=detail or type(exc).__name__))
            if job.status == JobStatus.FAILED:
                logger.warning("Speech model download failed: model=%s error_type=%s", model_size, type(exc).__name__)
            return
        self._update(model_size, job, status=JobStatus.COMPLETED, stage="ready")
