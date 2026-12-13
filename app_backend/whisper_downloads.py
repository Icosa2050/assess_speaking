"""Background Whisper model downloads for the local runtime.

A download can take minutes on first run, far longer than any HTTP client should
wait. The download route starts a job here and returns immediately; the model
status route reports the job's progress until it completes or fails.
"""
from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from typing import Any, Callable

from app_backend.contracts import ErrorCode, ErrorResponse, JobStatus, WhisperModelDownloadState
from assessment_runtime.asr import InsufficientDiskSpaceError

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

    def start(self, model_size: str) -> WhisperModelDownloadState:
        with self._lock:
            current = self._jobs.get(model_size)
            if current is not None and current.status in _ACTIVE_STATUSES:
                return current.model_copy(deep=True)
            now = _now_iso()
            job = WhisperModelDownloadState(status=JobStatus.QUEUED, stage="queued", started_at=now, updated_at=now)
            self._jobs[model_size] = job
            thread = threading.Thread(
                target=self._run,
                args=(model_size, job),
                name=f"whisper-download-{model_size}",
                daemon=True,
            )
            self._threads[model_size] = thread
            thread.start()
            return job.model_copy(deep=True)

    def status(self, model_size: str) -> WhisperModelDownloadState | None:
        with self._lock:
            job = self._jobs.get(model_size)
            return job.model_copy(deep=True) if job is not None else None

    def complete_cached(self, model_size: str) -> WhisperModelDownloadState | None:
        """A finished snapshot is usable even if a hub worker has not returned yet."""
        with self._lock:
            job = self._jobs.get(model_size)
            if job is not None and job.status in _ACTIVE_STATUSES | {JobStatus.FAILED}:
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

    def _update(self, job: WhisperModelDownloadState, **changes: Any) -> None:
        with self._lock:
            if job.status == JobStatus.COMPLETED:
                return
            for key, value in changes.items():
                setattr(job, key, value)
            if job.status == JobStatus.COMPLETED:
                job.progress = 1.0
            elif job.total_bytes > 0:
                job.progress = min(max(job.downloaded_bytes / job.total_bytes, 0.0), 1.0)
            job.updated_at = _now_iso()

    def _on_progress(self, job: WhisperModelDownloadState, event: dict[str, Any]) -> None:
        changes: dict[str, Any] = {}
        stage = str(event.get("stage") or "").strip()
        if stage:
            changes["stage"] = stage
        for field in _PROGRESS_FIELDS:
            value = event.get(field)
            if isinstance(value, (int, float)) and value >= 0:
                changes[field] = int(value)
        if changes:
            self._update(job, **changes)

    def _run(self, model_size: str, job: WhisperModelDownloadState) -> None:
        self._update(job, status=JobStatus.RUNNING, stage="starting")
        logger.info("Speech model download started: %s", model_size)
        try:
            self._download(model_size, progress_callback=lambda event: self._on_progress(job, event))
        except Exception as exc:  # quality: allow[broad-except] any failure must end the job, or the client polls forever
            if job.status == JobStatus.COMPLETED:
                return
            detail = str(exc).strip() or exc.__class__.__name__
            logger.warning("Speech model download failed: model=%s error_type=%s", model_size, exc.__class__.__name__)
            self._update(
                job,
                status=JobStatus.FAILED,
                error=ErrorResponse(code=ErrorCode.STORAGE if isinstance(exc, InsufficientDiskSpaceError) else ErrorCode.RUNTIME, detail=detail),
            )
            return
        self._update(job, status=JobStatus.COMPLETED, stage="ready")
        logger.info("Speech model download completed: %s", model_size)
