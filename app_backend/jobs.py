from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import io
from itertools import islice
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import re
import signal
import tempfile
import threading
import time
from typing import Any, BinaryIO
from uuid import uuid4

from app_backend.take_dispatch import TakeDispatch
from assessment_runtime.cloud_transport import DispatchBlocked, take_dispatch
from app_backend.config import BackendRuntimeConfig, DEFAULT_JOB_METADATA_RETENTION_DAYS
from app_backend.contracts import (
    AssessmentCreateRequest,
    AssessmentCreateResponse,
    AssessmentStatusResponse,
    AssessmentSummary,
    ErrorCode,
    ErrorResponse,
    JobStatus,
    UploadResponse,
)
from assessment_runtime.take_transcript import OutdatedTranscript, SnapshotChanged
from assessment_runtime.runner import AssessmentRunRequest, execute_assessment_run
from assessment_runtime.asr import MissingLocalWhisperModelError
from assessment_runtime.recording_policy import RecordingTooShortError
from app_backend.uploads import COPY_CHUNK_BYTES, MAX_UPLOAD_BYTES, UploadRejected, ensure_copy_space, upload_limits, validate_audio_duration
from app_core.cloud_policy import CloudPolicyError, locked_file, money
from app_core.openrouter_cloud import (FREE_TUTOR_TOTAL_DEADLINE_SEC, PAID_TUTOR_TOTAL_DEADLINE_SEC,
                                       OPENROUTER_PREFLIGHT_TIMEOUT_SEC)
from assess_core.settings import practice_llm_timeout_sec

INCOMPLETE_JOB_STATUSES = {JobStatus.QUEUED.value, JobStatus.RUNNING.value}
TERMINAL_JOB_STATUSES = {JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value}
TERMINAL_JOB_STATUSES_NORMALIZED = {status.lower() for status in TERMINAL_JOB_STATUSES}
QUIET_WARNING_MARGIN_SEC = 30
CLOUD_ASR_RESPONSE_TIMEOUT_SEC = 660
CLOUD_LLM_RESPONSE_TIMEOUT_SEC = (FREE_TUTOR_TOTAL_DEADLINE_SEC + PAID_TUTOR_TOTAL_DEADLINE_SEC
                                  + 4 * OPENROUTER_PREFLIGHT_TIMEOUT_SEC + QUIET_WARNING_MARGIN_SEC)
LOCAL_ASR_TIMEOUT_SEC = 15 * 60
LOCAL_ASR_MAX_TIMEOUT_SEC = 60 * 60


def _local_asr_timeout_sec(duration_sec: float) -> int:
    """Allow up to three times the validated audio length, bounded to one hour."""
    return min(LOCAL_ASR_MAX_TIMEOUT_SEC, max(LOCAL_ASR_TIMEOUT_SEC, math.ceil(3 * duration_sec)))

logger = logging.getLogger(__name__)


class AssessmentBusyError(RuntimeError):
    pass


class AssessmentResumeRunningError(AssessmentBusyError):
    def __init__(self, assessment_id: str, provider: str = "", model: str = "") -> None:
        super().__init__("Feedback for this recording is still running. Open or cancel that analysis before changing connections.")
        self.assessment_id = assessment_id
        self.provider = provider
        self.model = model


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    if isinstance(payload.get("status"), str):
        payload["status"] = payload["status"].strip().lower()
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Status polling runs in another process. Replacing a complete file keeps
    # readers from interpreting a partially written job as a failed one.
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as output:
            temporary = output.name
            json.dump(payload, output, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def _job_file(jobs_dir: Path, assessment_id: str) -> Path:
    return jobs_dir / f"{assessment_id}.json"


def _sanitize_request_metadata(request_payload: dict[str, Any]) -> dict[str, Any]:
    runtime_only = {"llm_api_key", "llm_base_url", "openrouter_http_referer", "openrouter_app_title"}
    return {key: value for key, value in request_payload.items() if key not in runtime_only}


def _request_index_file(jobs_dir: Path, request_id: str) -> Path:
    return jobs_dir / "request-index" / (hashlib.sha256(request_id.encode("utf-8")).hexdigest() + ".json")


def _identity_digest(identity: dict[str, Any]) -> str:
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _joined_lookup_digest(audio_id: str, speaker_id: str, sharing_fingerprint: str) -> str:
    return _identity_digest({"audio_id": audio_id, "speaker_id": speaker_id.strip().lower(),
                             "sharing_fingerprint": sharing_fingerprint})


def request_index_files_for_jobs(jobs_dir: Path, assessment_ids: set[str]) -> list[Path]:
    """Find bounded receipt files belonging to jobs selected for deletion."""
    if not assessment_ids:
        return []
    root = jobs_dir / "request-index"
    found = []
    for path in root.glob("*.json"):
        if path.is_symlink() or not re.fullmatch(r"[0-9a-f]{64}\.json", path.name):
            continue
        if _read_json(path).get("assessment_id") in assessment_ids:
            found.append(path)
    return sorted(found)


def _upload_request_index_file(uploads_dir: Path, request_id: str) -> Path:
    return uploads_dir / "request-index" / (hashlib.sha256(request_id.encode("utf-8")).hexdigest() + ".json")


def _upload_meta_file(uploads_dir: Path, audio_id: str) -> Path:
    return uploads_dir / f"{audio_id}.json"


def _coerce_timestamp(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _job_retention_anchor(payload: dict[str, Any], path: Path) -> datetime | None:
    timestamp = _coerce_timestamp(payload.get("completed_at")) or _coerce_timestamp(payload.get("created_at"))
    if timestamp is not None:
        return timestamp
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    except OSError:
        return None


def recover_incomplete_job_metadata(jobs_dir: Path) -> int:
    recovered = 0
    jobs_dir.mkdir(parents=True, exist_ok=True)
    for job_file in jobs_dir.glob("*.json"):
        payload = _read_json(job_file)
        if payload.get("status") not in INCOMPLETE_JOB_STATUSES:
            continue
        payload["last_phase"] = payload.get("phase") or ""
        payload["status"] = JobStatus.FAILED.value
        payload["phase"] = "failed"
        payload["progress"] = 1.0
        payload["completed_at"] = _now_iso()
        payload["updated_at"] = payload["completed_at"]
        payload["phase_started_at"] = payload["completed_at"]
        payload["error"] = ErrorResponse(
            code=ErrorCode.FEEDBACK_INTERRUPTED if (payload.get("request") or {}).get("use_take_transcript") else ErrorCode.RUNTIME,
            detail="Backend restarted before the assessment finished.",
        ).model_dump()
        _write_json(job_file, payload)
        recovered += 1
    return recovered


def prunable_job_metadata_files(
    jobs_dir: Path,
    *,
    retention_days: int = DEFAULT_JOB_METADATA_RETENTION_DAYS,
    now: datetime | None = None,
) -> list[Path]:
    reference_now = now.astimezone(UTC) if now is not None and now.tzinfo is not None else (now.replace(tzinfo=UTC) if now is not None else datetime.now(UTC))
    cutoff = reference_now - timedelta(days=max(int(retention_days), 0))
    candidates: list[Path] = []
    if not jobs_dir.exists():
        return candidates
    for job_file in jobs_dir.glob("*.json"):
        payload = _read_json(job_file)
        if str(payload.get("status") or "").strip().lower() not in TERMINAL_JOB_STATUSES_NORMALIZED:
            continue
        anchor = _job_retention_anchor(payload, job_file)
        if anchor is not None and anchor <= cutoff:
            candidates.append(job_file)
    return sorted(candidates)


def unreferenced_job_stage_directories(jobs_dir: Path, *, excluding: list[Path] | None = None) -> list[Path]:
    """Select managed caches after metadata pruning, preserving shared resume roots."""
    excluded = set(excluding or [])
    referenced: set[Path] = set()
    for job_file in jobs_dir.glob("*.json"):
        if job_file in excluded:
            continue
        payload = _read_json(job_file)
        if not payload:
            # Unreadable retained metadata is not evidence its cache is unused.
            logger.warning("Keeping checkpoint caches because job metadata %s is unreadable.", job_file)
            return []
        root = Path(payload.get("stage_cache_dir") or (jobs_dir / (job_file.stem + "-stages")))
        referenced.add(root.resolve())
    return sorted(path for path in jobs_dir.glob("asmt_*-stages")
                  if path.is_dir() and not path.is_symlink() and path.resolve() not in referenced)


SHARING_CHANGED = "Sharing destinations changed. Review the current route and try again."


class SharingChangedError(Exception):
    """Stop the worker without treating a consent refusal as a provider failure."""


def _error_code_from_detail(detail: str, *, provider: str = "") -> ErrorCode:
    if detail == ErrorCode.REVIEW_LIMIT.value:
        return ErrorCode.REVIEW_LIMIT
    if SHARING_CHANGED in (detail or ""):
        return ErrorCode.SHARING_CHANGED
    lowered = str(detail or "").lower()
    if "audio" in lowered and any(value in lowered for value in ("decoder", "decode", "conversion", "chunking")):
        return ErrorCode.MEDIA_DECODE_ERROR
    if "whisper" in lowered and ("missing" in lowered or "cache" in lowered or "download" in lowered):
        return ErrorCode.MISSING_WHISPER_MODEL
    if provider.lower().removesuffix("_local") in {"ollama", "lmstudio"}:
        if any(token in lowered for token in ("connection refused", "not reachable", "unreachable", "no route to host", "not running", "failed to connect")):
            return ErrorCode.LOCAL_PROVIDER_NOT_RUNNING
        if any(token in lowered for token in ("command not found", "no such file", "not installed")):
            return ErrorCode.LOCAL_PROVIDER_NOT_INSTALLED
    if any(token in lowered for token in ("missing", "invalid", "unsupported", "enter a model name")):
        return ErrorCode.VALIDATION
    if any(token in lowered for token in ("history.csv schema", "permission denied", "read-only", "storage")):
        return ErrorCode.STORAGE
    return ErrorCode.RUNTIME


def _build_summary(payload: dict[str, Any] | None) -> AssessmentSummary | None:
    if not isinstance(payload, dict):
        return None
    report = payload.get("report") if isinstance(payload.get("report"), dict) else {}
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    coaching = report.get("coaching") if isinstance(report.get("coaching"), dict) else {}
    from assessment_runtime.eligibility import eligibility
    assessable = eligibility(report, payload.get("metrics"))["state"] == "assessable"
    return AssessmentSummary(
        score_overall=scores.get("final") if assessable else None,
        band=str(scores.get("band") or "") if assessable else "",
        next_focus=str(coaching.get("next_focus") or coaching.get("next_step") or ""),
    )


def _update_job_file(
    path: Path,
    *,
    status: str | None = None,
    phase: str | None = None,
    progress: float | None = None,
    error: dict[str, Any] | None = None,
    broker_costs=(),
    **extra: Any,
) -> dict[str, Any]:
    current = _read_json(path)
    changed_phase = phase is not None and phase != current.get("phase")
    changed_status = status is not None and status != current.get("status")
    if changed_phase or changed_status:
        current["updated_at"] = _now_iso()
    if changed_phase:
        if phase in {"done", "failed", "cancelled"} and current.get("phase") not in {"done", "failed", "cancelled"}:
            current["last_phase"] = current.get("phase") or ""
        current["phase_started_at"] = current["updated_at"]
    if status is not None:
        current["status"] = status
    if phase is not None:
        current["phase"] = phase
    if progress is not None:
        current["progress"] = progress
    if error is not None or "error" in extra:
        current["error"] = error
    current.update(extra)
    _write_json(path, current)
    if status in TERMINAL_JOB_STATUSES and (current.get("request") or {}).get("use_take_transcript"):
        from app_backend.takes import feedback_outcome, remember_outcome
        outcome = feedback_outcome(status, current.get("payload"), (error or {}).get("code"))
        if broker_costs:
            # One unknown completion makes the total unknown, even after a later refusal.
            outcome["cost_usd"] = None if None in broker_costs else float(sum(broker_costs))
            if len(broker_costs) > 1:
                outcome["multiple_completions"] = True
        elif current.get("confirmed_zero"):
            outcome["cost_usd"] = 0
        remember_outcome(Path(current["audio_path"]), path.stem, outcome, current["request"]["request_id"])
    return current


def _job_worker(job_file: str, request_payload: dict[str, Any], audio_path: str, credentials=None) -> None:
    path = Path(job_file)
    asr_alarm_supported = hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    previous_alarm_handler = signal.getsignal(signal.SIGALRM) if asr_alarm_supported else None

    def disarm_local_asr_alarm() -> None:
        if asr_alarm_supported:
            signal.setitimer(signal.ITIMER_REAL, 0)

    _update_job_file(
        path,
        status=JobStatus.RUNNING.value,
        phase="analyzing_audio",
        progress=0.0,
        started_at=_now_iso(),
        worker_pid=os.getpid(),
        error=None,
    )

    def _status_callback(phase: str) -> None:
        disarm_local_asr_alarm()
        _update_job_file(
            path,
            status=JobStatus.RUNNING.value,
            phase=phase,
            progress=0.0,
            error=None,
        )

    def current_access_token():
        from assessment_runtime.llm_client import LLMClientError
        try:
            credentials.send("access-token")
        except (EOFError, OSError):
            raise LLMClientError("The account session ended. Reconnect your account.") from None
        if not credentials.poll(60):
            raise LLMClientError("The account check timed out. Retry the assessment.")
        try:
            result = credentials.recv()
        except (EOFError, OSError):
            raise LLMClientError("The account session ended. Reconnect your account.") from None
        if result.get("error") == ErrorCode.TRANSCRIBE_FIRST.value:
            raise OutdatedTranscript()
        if request_payload.get("direct_account") and "token" not in result:
            raise SharingChangedError(SHARING_CHANGED)
        if not request_payload.get("direct_account") and not result.get("token"):
            raise LLMClientError(result.get("error") or "Reconnect your ChatGPT account.")
        return result["token"]

    dispatch = TakeDispatch(Path(audio_path), path.stem, request_payload) if request_payload.get("use_take_transcript") else None
    cloud_records = []
    broker_costs = []
    cloud_transport_dead = False
    last_reply = {}
    def cloud_request(message):
        nonlocal cloud_transport_dead
        nonlocal last_reply
        from assessment_runtime.llm_client import LLMClientError, OllamaContextTooLongError, PaidTutorRequestError
        if cloud_transport_dead:
            raise LLMClientError("Cloud transport stopped. Resume retained work after the provider request finishes.")
        if message.get("operation") == "reject_reply":
            message = {**message, **last_reply}
        message = {**message, "rpc_id": uuid4().hex}
        def lost_reply(detail):
            from app_core.tutor_billing import tutor_request_may_bill
            primary_billed = bool(message.get('operation') == 'completion' and message.get('tutor_request') and
                tutor_request_may_bill(str(message.get('provider') or ''), str(message.get('model') or ''),
                                       request_payload.get('llm_base_url')))
            if primary_billed or (message.get('operation') == 'completion' and message.get('tutor_request') and
                                  request_payload.get('billable_fallback_authorized')):
                # The broker accepted the request but its reply was lost. A paid
                # backup might have run; its destination is unknown to this worker.
                route = {"cost_usd": None, "failure": "llm_unavailable"}
                if primary_billed:
                    route.update(provider=message.get('provider'), model=message.get('model'))
                cloud_records.append(route)
                raise PaidTutorRequestError()
            raise LLMClientError(detail)
        try:
            credentials.send(message)
        except (EOFError, OSError):
            cloud_transport_dead = True
            # A failed pipe send has not handed a complete request to the broker.
            raise LLMClientError("Cloud session ended. Reconnect and resume retained work.", not_sent=True) from None
        # Only a completed handoff can leave a paid fallback in doubt.
        track_cost = dispatch is not None and message.get("operation") == "completion"
        if track_cost:
            broker_costs.append(None)
        if message.get('operation') == 'completion' and message.get('tutor_request'):
            from assessment_runtime.cloud_transport import mark_request_dispatched
            mark_request_dispatched()
        try:
            if not credentials.poll(CLOUD_ASR_RESPONSE_TIMEOUT_SEC if message.get("operation") == "asr" else CLOUD_LLM_RESPONSE_TIMEOUT_SEC):
                cloud_transport_dead = True
                lost_reply("Cloud request timed out. Retained work can be resumed.")
            result = credentials.recv()
        except (EOFError, OSError):
            cloud_transport_dead = True
            lost_reply("Cloud session ended. Reconnect and resume retained work.")
        if result.get("rpc_id") != message["rpc_id"]:
            cloud_transport_dead = True
            lost_reply("Cloud response did not match its stage. Resume retained work.")
        if track_cost and (result.get("not_sent") or result.get("blocked_send")) and not result.get("confirmed_zero"):
            broker_costs.pop()
        elif track_cost:
            reply = result if result.get("error") else result["value"]
            cost = reply.get("cost_usd")
            if cost is not None:
                try:
                    broker_costs[-1] = money(cost)
                except CloudPolicyError:
                    pass  # An invalid amount is unknown, never evidence of zero.
            elif result.get("confirmed_zero") or reply.get("tutor_may_bill") is False:
                broker_costs[-1] = 0
        if result.get("error"):
            if result.get("blocked_send"):
                raise DispatchBlocked(result["blocked_send"])
            if result["error"] == SHARING_CHANGED:
                raise SharingChangedError(SHARING_CHANGED)
            if result["error"] == ErrorCode.REVIEW_LIMIT.value:
                from app_core.cloud_policy import SpendingLimitError
                raise SpendingLimitError(ErrorCode.REVIEW_LIMIT.value)
            if result.get("error_type") == "provider_rejected":
                error = LLMClientError(result["error"], status=result.get("status"),
                                       not_sent=bool(result.get("not_sent")), cost_usd=result.get("cost_usd"))
                error.tutor_may_bill = result.get("tutor_may_bill")
                raise error
            if result.get("error_type") == "paid_tutor_output_limit":
                from assessment_runtime.llm_client import PaidTutorOutputLimitError
                cloud_records.append({key: result.get(key) for key in ("provider", "model", "cost_usd")}
                                     | {"failure": "paid_tutor_output_limit"})
                raise PaidTutorOutputLimitError(result.get("cost_usd"))
            if result.get("error_type") == "paid_tutor_invalid_answer":
                from assessment_runtime.llm_client import PaidTutorInvalidAnswerError
                cloud_records.append({key: result.get(key) for key in ("provider", "model", "cost_usd")}
                                     | {"failure": "paid_tutor_invalid_answer"})
                raise PaidTutorInvalidAnswerError(result.get("cost_usd"))
            if result.get("error_type") == "paid_tutor_request_failed":
                from assessment_runtime.llm_client import PaidTutorRequestError
                cloud_records.append({key: result.get(key) for key in ("provider", "model", "cost_usd")}
                                     | {"failure": "llm_unavailable"})
                raise PaidTutorRequestError(result.get("cost_usd"), redirect_status=result.get("redirect_status"))
            if result.get("error_type") == "paid_tutor_format_unsupported":
                from assessment_runtime.llm_client import PaidTutorFormatError
                cloud_records.append({key: result.get(key) for key in ("provider", "model", "connection_id", "cost_usd", "request_sent")}
                                     | {"failure": "paid_tutor_format_unsupported"})
                raise PaidTutorFormatError(result["error"])
            if result.get("error_type") == "ollama_context_too_long":
                raise OllamaContextTooLongError(status=result.get("status"), cost_usd=result.get("cost_usd"))
            if result.get("error_type") == "free_tutor_output_limit":
                from assessment_runtime.llm_client import TutorOutputLimitError
                raise TutorOutputLimitError(
                    "Tutor feedback was truncated before it was complete. The recording and transcript are saved.")
            error = LLMClientError(result["error"])
            error.tutor_may_bill = result.get("tutor_may_bill")
            raise error
        value = result["value"]
        if message["operation"] == "completion":
            last_reply = {key: value.get(key, "") for key in ("reply_cache_id", "reply_text_sha256")}
            route = {key: value.get(key) for key in ("provider", "model", "route", "cost_usd", "fallback_reason", "reservation_id", "cache_reused", "original_cost_usd")}
            if "tutor_may_bill" in value:
                route["tutor_may_bill"] = value["tutor_may_bill"]
            cloud_records.append(route)
        return value

    from assessment_runtime.cloud_transport import completion, provenance, before_send
    guard_token = before_send.set(current_access_token if request_payload.get("direct_account") else None)
    transport_token = completion.set(cloud_request if request_payload.get("cloud_broker") else None)
    provenance_token = provenance.set(cloud_records)
    # A broker RPC is not the POST. Its transport guard runs in the parent.
    dispatch_token = take_dispatch.set(None if request_payload.get("cloud_broker") else dispatch)
    if asr_alarm_supported:
        # The default signal action kills a worker even if native ASR is stuck
        # in a C extension and Python cannot run a signal handler.
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
    try:
        request_api_key = str(request_payload.get("llm_api_key") or "").strip()
        if request_api_key and not request_payload.get("direct_account") and request_payload.get("provider") not in {"chatgpt", "xai", "groq"}:
            os.environ["LLM_API_KEY"] = request_api_key
            if request_payload.get("provider") == "openrouter":
                os.environ["OPENROUTER_API_KEY"] = request_api_key
            if request_payload.get("provider") == "ollama":
                os.environ["OLLAMA_API_KEY"] = request_api_key
        if request_payload.get("openrouter_http_referer"):
            os.environ["OPENROUTER_HTTP_REFERER"] = str(request_payload["openrouter_http_referer"])
        if request_payload.get("openrouter_app_title"):
            os.environ["OPENROUTER_APP_TITLE"] = str(request_payload["openrouter_app_title"])
        validated_duration_sec = validate_audio_duration(Path(audio_path), input_method=request_payload.get("input_method", "upload"))
        def arm_local_asr_alarm() -> None:
            # Model initialization and any first-use download finish before
            # this callback; only native transcription gets the alarm.
            if asr_alarm_supported:
                signal.setitimer(signal.ITIMER_REAL, _local_asr_timeout_sec(validated_duration_sec))
        if request_payload.get("use_take_transcript"):
            from assessment_runtime.checkpoints import StageCache
            # A report can be found after job cleanup even if its final receipt write failed.
            StageCache(Path(request_payload["stage_cache_dir"])).seed_attempt(
                path.stem.removeprefix("asmt_"), request_payload["recorded_at"])
        result = execute_assessment_run(
            AssessmentRunRequest(
                audio=Path(audio_path),
                cached_only=request_payload.get("cached_only", False),
                use_take_transcript=request_payload.get("use_take_transcript", False),
                take_checks=request_payload.get("take_checks"),
                whisper_model=request_payload.get("asr_model") if request_payload.get("asr_provider") == "groq" else request_payload["whisper"],
                asr_provider="groq" if request_payload.get("asr_provider") == "groq" else None,
                cloud_asr=(lambda: cloud_request({"operation": "asr", "language": request_payload.get("expected_language")})) if request_payload.get("asr_provider") == "groq" else None,
                stage_cache_dir=Path(request_payload["stage_cache_dir"]) if request_payload.get("stage_cache_dir") else None,
                llm_model=request_payload.get("llm_model"),
                provider=request_payload.get("provider"),
                target_cefr=request_payload.get("target_cefr"),
                prompt_id=request_payload.get("prompt_id", ""),
                prompt_text=request_payload.get("prompt_text", ""),
                retry_of_session_id=request_payload.get("retry_of_session_id", ""),
                theme=request_payload["theme"],
                task_family=request_payload["task_family"],
                speaker_id=request_payload["speaker_id"],
                target_duration_sec=float(request_payload["target_duration_sec"]),
                expected_language=request_payload.get("expected_language"),
                language_profile_key=request_payload.get("language_profile_key"),
                feedback_language=request_payload.get("feedback_language"),
                llm_timeout_sec=practice_llm_timeout_sec(),
                llm_base_url=request_payload.get("llm_base_url"),
                llm_connection_id=request_payload.get("llm_connection_id", ""),
                coaching_resume_payload=request_payload.get("coaching_resume_payload"),
                llm_api_key="" if request_payload.get("cloud_broker") or request_payload.get("direct_account") else current_access_token if credentials is not None else (request_payload.get("llm_api_key") or None),
                cloud_broker=bool(request_payload.get("cloud_broker")),
                dry_run=bool(request_payload.get("dry_run", False)),
                log_dir=Path(request_payload["log_dir"]),
                label=request_payload.get("label", ""),
                notes=request_payload.get("notes", ""),
                no_log=False,
                on_local_asr_ready=arm_local_asr_alarm if request_payload.get("asr_provider") != "groq" else None,
                on_local_asr_complete=disarm_local_asr_alarm if request_payload.get("asr_provider") != "groq" else None,
            ),
            status_callback=_status_callback,
        )
        summary = _build_summary(result.saved_payload or result.output)
        _update_job_file(
            path,
            status=JobStatus.COMPLETED.value,
            phase="done",
            progress=1.0,
            completed_at=_now_iso(),
            error=None,
            report_path=str(result.report_path.resolve()) if result.report_path is not None else None,
            payload=result.saved_payload or result.output,
            summary=summary.model_dump() if summary else None,
            broker_costs=broker_costs,
            **({"confirmed_zero": True} if dispatch and dispatch.confirmed_zero else {}),
        )
    except Exception as exc:  # quality: allow[broad-except] worker boundary must persist a failed job
        detail = str(exc)
        if isinstance(exc, DispatchBlocked):
            if str(exc) == "not_sent":
                # The cancelling manager owns terminal status, including during terminate().
                return
            if str(exc) == "cancelled":
                code, detail = ErrorCode.FEEDBACK_INTERRUPTED, "Feedback was interrupted."
            elif str(exc) == "review_limit":
                code, detail = ErrorCode.REVIEW_LIMIT, ErrorCode.REVIEW_LIMIT.value
            elif str(exc) == "price_changed":
                code, detail = ErrorCode.PRICE_CHANGED, ErrorCode.PRICE_CHANGED.value
            elif str(exc) == "approval_required":
                code, detail = ErrorCode.APPROVAL_REQUIRED, ErrorCode.APPROVAL_REQUIRED.value
            elif str(exc) == "price_unavailable":
                code, detail = ErrorCode.PRICE_UNAVAILABLE, ErrorCode.PRICE_UNAVAILABLE.value
            else:
                code, detail = ErrorCode.STORAGE, "Check storage space and try again."
        elif isinstance(exc, OutdatedTranscript):
            code, detail = ErrorCode.TRANSCRIBE_FIRST, "Transcribe this recording before requesting feedback."
        elif isinstance(exc, SnapshotChanged):
            code, detail = ErrorCode.SHARING_CHANGED, SHARING_CHANGED
        elif request_payload.get("use_take_transcript") and isinstance(exc, OSError):
            code, detail = ErrorCode.STORAGE, "Check storage space and try again."
        elif isinstance(exc, MissingLocalWhisperModelError):
            code = ErrorCode.MISSING_WHISPER_MODEL
        elif isinstance(exc, RecordingTooShortError):
            code = ErrorCode.RECORDING_TOO_SHORT
        else:
            code = _error_code_from_detail(detail, provider=str(request_payload.get("provider") or ""))
        retained = request_payload.get("coaching_resume_payload")
        retained_summary = _build_summary(retained) if isinstance(retained, dict) else None
        _update_job_file(
            path,
            status=JobStatus.FAILED.value,
            phase="failed",
            progress=1.0,
            completed_at=_now_iso(),
            error=ErrorResponse(
                code=code,
                detail=detail,
            ).model_dump(),
            broker_costs=broker_costs,
            **({"confirmed_zero": True} if dispatch and dispatch.confirmed_zero else {}),
            **({"payload": retained, "report_path": retained.get("report_path"),
                "summary": retained_summary.model_dump() if retained_summary else None}
               if isinstance(retained, dict) else {}),
        )

    finally:
        if asr_alarm_supported:
            disarm_local_asr_alarm()
            signal.signal(signal.SIGALRM, previous_alarm_handler)
        before_send.reset(guard_token)
        completion.reset(transport_token)
        take_dispatch.reset(dispatch_token)
        provenance.reset(provenance_token)


class AssessmentIdentityConflictError(ValueError):
    pass


class JobManager:
    def __init__(self, config: BackendRuntimeConfig) -> None:
        self._config = config
        self._ctx = multiprocessing.get_context("spawn")
        self._processes: dict[str, multiprocessing.Process] = {}
        self._active_cloud_requests: dict[str, threading.Event] = {}
        self._submit_lock = threading.RLock()
        self._recover_existing_jobs()

    @property
    def uploads_dir(self) -> Path:
        return self._config.app_data.uploads_dir

    def _recover_existing_jobs(self) -> None:
        recover_incomplete_job_metadata(self._config.jobs_dir)

    def register_upload(self, *, data: bytes, filename: str) -> UploadResponse:
        return self.register_upload_stream(source=io.BytesIO(data), filename=filename)

    def has_saved_upload_request(self, request_id: str) -> bool:
        if not request_id or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", request_id):
            return False
        with locked_file(self.uploads_dir / ".upload-requests.lock"):
            return any(saved.get("request_id") == request_id and Path(str(saved.get("stored_path") or "")).is_file()
                       for path in self.uploads_dir.glob("aud_*.json")
                       if (saved := _read_json(path)))

    def lookup_upload_request(self, request_id: str, *, sha256: str, original_name: str) -> str | None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", request_id) or not re.fullmatch(r"[0-9a-f]{64}", sha256) or not original_name:
            return None
        with locked_file(self.uploads_dir / ".upload-requests.lock"):
            index_path = _upload_request_index_file(self.uploads_dir, request_id)
            index = {} if index_path.is_symlink() else _read_json(index_path)
            indexed_id = str(index.get("audio_id") or "") if index.get("request_id") == request_id else ""
            candidates = ([_upload_meta_file(self.uploads_dir, indexed_id)] if re.fullmatch(r"aud_[0-9a-f]{32}", indexed_id)
                          else islice(self.uploads_dir.glob("aud_*.json"), 256))
            for path in candidates:
                saved = _read_json(path)
                if saved.get("request_id") != request_id:
                    continue
                audio_id = str(saved.get("audio_id") or "")
                stored = Path(str(saved.get("stored_path") or ""))
                if (re.fullmatch(r"aud_[0-9a-f]{32}", audio_id) and path.stem == audio_id and
                    saved.get("sha256") == sha256 and saved.get("original_name") == original_name and
                    stored.is_file() and not stored.is_symlink() and stored.parent.resolve() == self.uploads_dir.resolve() and
                    stored.name.startswith(audio_id + ".")):
                    return audio_id
        return None

    def lookup_assessment_request(self, request_id: str, *, audio_id: str, speaker_id: str,
                                  sharing_fingerprint: str) -> dict[str, str | None] | None:
        if (not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", request_id) or
            not re.fullmatch(r"aud_[0-9a-f]{32}", audio_id) or not speaker_id.strip() or
            not re.fullmatch(r"[a-f0-9]{64}", sharing_fingerprint)):
            return None
        index_path = _request_index_file(self._config.jobs_dir, request_id)
        index = {} if index_path.is_symlink() else _read_json(index_path)
        joined_digest = index.get("joined_lookup_sha256")
        joined = (isinstance(joined_digest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", joined_digest)) and
                  bool(re.fullmatch(r"asmt_[0-9a-f]{32}", str(index.get("assessment_id") or ""))))
        indexed_id = str(index.get("assessment_id") or "") if index.get("request_id") == request_id or joined else ""
        candidates = ([_job_file(self._config.jobs_dir, indexed_id)] if re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", indexed_id)
                      else list(islice(self._config.jobs_dir.glob("*.json"), 256)))
        for path in candidates:
            if path.is_symlink():
                continue
            saved = _read_json(path)
            request = saved.get("request")
            if not isinstance(request, dict) or (request.get("request_id") != request_id and not joined):
                continue
            if joined:
                if joined_digest != _joined_lookup_digest(audio_id, speaker_id, sharing_fingerprint):
                    return None
            elif (request.get("audio_id") != audio_id or
                  str(request.get("speaker_id") or "").strip().lower() != speaker_id.strip().lower() or
                  request.get("sharing_fingerprint") != sharing_fingerprint):
                return None
            assessment_id = str(saved.get("assessment_id") or "")
            status = str(saved.get("status") or "")
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", assessment_id) or status not in {s.value for s in JobStatus}:
                return None
            payload = saved.get("payload")
            report = payload.get("report") if isinstance(payload, dict) else None
            report_id = str(report.get("session_id")) if isinstance(report, dict) and report.get("session_id") else None
            return {"assessment_id": assessment_id, "status": status, "report_id": report_id}
        return None

    def register_upload_stream(self, *, source: BinaryIO, filename: str, request_id: str = "", content_type: str = "") -> UploadResponse:
        if request_id and not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", request_id):
            raise UploadRejected("Choose a valid upload request ID.", 400)
        if request_id:
            with locked_file(self.uploads_dir / ".upload-requests.lock"):
                for path in self.uploads_dir.glob("aud_*.json"):
                    saved = _read_json(path)
                    if saved.get("request_id") != request_id:
                        continue
                    saved_audio_id = str(saved.get("audio_id") or "")
                    stored_path = Path(str(saved.get("stored_path") or ""))
                    if (not re.fullmatch(r"aud_[0-9a-f]{32}", saved_audio_id) or path.stem != saved_audio_id or
                        not stored_path.is_file() or stored_path.is_symlink() or
                        stored_path.parent.resolve() != self.uploads_dir.resolve() or
                        not stored_path.name.startswith(saved_audio_id + ".")):
                        continue
                    hasher = hashlib.sha1()
                    total = 0
                    while chunk := source.read(COPY_CHUNK_BYTES):
                        total += len(chunk)
                        if total > MAX_UPLOAD_BYTES:
                            raise UploadRejected("Audio exceeds the available upload limit.")
                        hasher.update(chunk)
                    if hasher.hexdigest() != saved.get("sha1") or filename != saved.get("original_name"):
                        raise UploadRejected("This upload request ID belongs to a different recording.", 409)
                    return UploadResponse(audio_id=saved["audio_id"], stored_path=str(stored_path),
                                          sha1=saved["sha1"], original_name=str(saved.get("original_name") or ""))
                return self._store_upload_stream(source=source, filename=filename, request_id=request_id, content_type=content_type)
        return self._store_upload_stream(source=source, filename=filename, request_id="", content_type=content_type)

    def _store_upload_stream(self, *, source: BinaryIO, filename: str, request_id: str, content_type: str) -> UploadResponse:
        audio_id = f"aud_{uuid4().hex}"
        suffix = Path(filename or "audio.wav").suffix.lower()
        suffix = {".oga": ".ogg", ".weba": ".webm", ".m4b": ".m4a"}.get(suffix, suffix)
        if suffix not in {".wav", ".mp3", ".webm", ".ogg", ".opus", ".m4a", ".mp4", ".aac", ".flac", ".aiff", ".aif"}:
            suffix = {
                "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/vnd.wave": ".wav",
                "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/webm": ".webm", "video/webm": ".webm",
                "audio/ogg": ".ogg", "application/ogg": ".ogg", "audio/opus": ".opus",
                "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/m4a": ".m4a", "video/mp4": ".mp4",
                "audio/aac": ".aac", "audio/x-aac": ".aac", "audio/flac": ".flac", "audio/x-flac": ".flac",
                "audio/aiff": ".aiff", "audio/x-aiff": ".aiff",
            }.get(content_type.split(";", 1)[0].strip().lower(), ".audio")
        stored_path = self.uploads_dir / f"{audio_id}{suffix}"
        stored_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path = _upload_meta_file(self.uploads_dir, audio_id)
        index_path = _upload_request_index_file(self.uploads_dir, request_id) if request_id else None
        hasher = hashlib.sha1()
        sha256_hasher = hashlib.sha256()
        total = 0
        # The multipart spool already exists. Reserve only its durable copy now.
        limit = MAX_UPLOAD_BYTES
        try:
            with stored_path.open("xb") as target:
                while chunk := source.read(COPY_CHUNK_BYTES):
                    total += len(chunk)
                    if total > limit:
                        raise UploadRejected("Audio exceeds the available upload limit.")
                    ensure_copy_space(self.uploads_dir, len(chunk))
                    target.write(chunk)
                    hasher.update(chunk)
                    sha256_hasher.update(chunk)
            digest = hasher.hexdigest()
            _write_json(metadata_path, {"audio_id": audio_id, "stored_path": str(stored_path.resolve()),
                                      "sha1": digest, "sha256": sha256_hasher.hexdigest(),
                                      "original_name": filename, "request_id": request_id,
                                      "created_at": _now_iso()})
            if index_path is not None:
                _write_json(index_path, {"request_id": request_id, "audio_id": audio_id})
        except BaseException:  # quality: allow[broad-except] remove partial files on cancellation too, then re-raise
            stored_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            if index_path is not None:
                index_path.unlink(missing_ok=True)
            raise
        return UploadResponse(
            audio_id=audio_id,
            stored_path=str(stored_path.resolve()),
            sha1=digest,
            original_name=filename,
        )

    def wait_for_finished_workers(self) -> None:
        # Completed metadata may be visible before the spawned process finishes
        # teardown. Give only terminal workers a bounded chance to exit; active
        # analysis is never cancelled or admitted concurrently.
        for assessment_id, process in list(self._processes.items()):
            payload = _read_json(_job_file(self._config.jobs_dir, assessment_id))
            if payload.get("status") in TERMINAL_JOB_STATUSES_NORMALIZED:
                process.join(timeout=1.0)
                self._reconcile_process(assessment_id, payload)

    def _resolve_audio_path(self, audio_id: str) -> Path:
        payload = _read_json(_upload_meta_file(self.uploads_dir, audio_id))
        candidate = Path(str(payload.get("stored_path") or "")).expanduser()
        if not candidate.exists():
            raise FileNotFoundError(f"Uploaded audio {audio_id} is not available anymore.")
        return candidate

    def submit(self, request: AssessmentCreateRequest, *, credential_ref: str = "", cloud_runtime=None,
               llm_connection_id: str = "", direct_key_reader=None, take=None) -> AssessmentCreateResponse:
        # Replaying an accepted job never starts a download or changes its worker policy.
        identity = _sanitize_request_metadata(request.model_dump(exclude={"cached_only"}))

        def receipt_conflict(assessment_id: str, prior: dict[str, Any]) -> None:
            process = self._processes.get(assessment_id)
            if process is not None:
                prior = self._reconcile_process(assessment_id, prior)
            saved = prior.get("request") or {}
            if (request.resume_assessment_id and saved.get("resume_assessment_id") == request.resume_assessment_id and
                    all(saved.get(key) == getattr(request, key) for key in
                        ("audio_id", "speaker_id", "expected_language", "feedback_language")) and
                    prior.get("status") in INCOMPLETE_JOB_STATUSES and process is not None and process.is_alive()):
                raise AssessmentResumeRunningError(assessment_id, saved.get("provider") or "", saved.get("llm_model") or "")
            raise AssessmentIdentityConflictError("This submission ID already belongs to a different request or sharing route.")

        def existing_response() -> AssessmentCreateResponse | None:
            if not request.request_id:
                return None
            index_path = _request_index_file(self._config.jobs_dir, request.request_id)
            index = {} if index_path.is_symlink() else _read_json(index_path)
            if "joined_identity_sha256" in index:
                assessment_id = str(index.get("assessment_id") or "")
                prior = (_read_json(_job_file(self._config.jobs_dir, assessment_id))
                         if re.fullmatch(r"asmt_[0-9a-f]{32}", assessment_id) else {})
                if prior.get("assessment_id") != assessment_id:
                    raise AssessmentIdentityConflictError("The earlier feedback job is no longer available. Approve a new request.")
                if index.get("joined_identity_sha256") != _identity_digest(identity):
                    receipt_conflict(assessment_id, prior)
                return AssessmentCreateResponse(assessment_id=assessment_id, status=JobStatus(prior["status"]))
            for path in self._config.jobs_dir.glob("*.json"):
                prior = _read_json(path)
                saved = prior.get("request", {})
                if saved.get("request_id") != request.request_id:
                    continue
                comparable = {key: saved.get(key) for key in identity}
                if "input_method" not in saved:
                    # Jobs accepted before input_method existed used the upload policy.
                    comparable["input_method"] = "upload"
                if comparable != identity:
                    receipt_conflict(str(prior.get("assessment_id") or ""), prior)
                return AssessmentCreateResponse(assessment_id=prior["assessment_id"], status=JobStatus(prior["status"]))
            return None

        def existing_live_resume() -> AssessmentCreateResponse | None:
            if not request.resume_assessment_id:
                return None
            for assessment_id, process in list(self._processes.items()):
                path = _job_file(self._config.jobs_dir, assessment_id)
                saved = self._reconcile_process(assessment_id, _read_json(path))
                if saved.get("status") not in INCOMPLETE_JOB_STATUSES or not process.is_alive():
                    continue
                prior = saved.get("request") or {}
                if prior.get("resume_assessment_id") != request.resume_assessment_id:
                    continue
                if any(prior.get(key) != getattr(request, key) for key in
                       ("audio_id", "speaker_id", "expected_language", "feedback_language")):
                    continue
                same_input = all(
                    (prior.get(key, "upload") if key == "input_method" else prior.get(key)) == value
                    for key, value in identity.items() if key != "request_id")
                if not same_input:
                    raise AssessmentResumeRunningError(assessment_id, prior.get("provider") or "", prior.get("llm_model") or "")
                if request.request_id and prior.get("request_id") != request.request_id:
                    index_path = _request_index_file(self._config.jobs_dir, request.request_id)
                    index = {} if index_path.is_symlink() else _read_json(index_path)
                    if index and (index.get("joined_identity_sha256") != _identity_digest(identity) or
                                  index.get("assessment_id") != assessment_id):
                        raise AssessmentIdentityConflictError("This submission ID already belongs to a different request or sharing route.")
                    _write_json(index_path, {"assessment_id": assessment_id,
                                             "joined_identity_sha256": _identity_digest(identity),
                                             "joined_lookup_sha256": _joined_lookup_digest(
                                                 request.audio_id, request.speaker_id, request.sharing_fingerprint)})
                return AssessmentCreateResponse(assessment_id=assessment_id, status=JobStatus(saved["status"]))
            return None

        def existing_receipt_or_live_resume() -> AssessmentCreateResponse | None:
            return existing_response() or existing_live_resume()

        deadline: float | None = None
        first_pass = True
        while True:
            with self._submit_lock, locked_file(self._config.jobs_dir / "retention.lock"):
                initial = first_pass
                if initial:
                    if prior := existing_receipt_or_live_resume():
                        return prior
                    self.wait_for_finished_workers()
                    first_pass = False
                if any(active.is_set() for active in self._active_cloud_requests.values()):
                    if deadline is None:
                        deadline = time.monotonic() + 2.0
                    if time.monotonic() >= deadline:
                        raise AssessmentBusyError("A prior provider request is still finishing. Wait for it to finish before retrying.")
                else:
                    # A competing submit may have accepted this request while
                    # the cloud wait released both locks.
                    if not initial and (prior := existing_receipt_or_live_resume()):
                        return prior
                    if any(process.is_alive() for process in list(self._processes.values())):
                        raise AssessmentBusyError("Another attempt is still being analysed. Wait for it to finish or cancel it, then retry.")
                    if upload_limits(self.uploads_dir)["available_bytes"] <= 0:
                        raise OSError("Not enough free disk space to analyse audio. Free some space and retry.")
                    return self._submit(request, credential_ref=credential_ref, cloud_runtime=cloud_runtime,
                                        llm_connection_id=llm_connection_id, direct_key_reader=direct_key_reader, take=take)
            assert deadline is not None
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))

    def _submit(self, request: AssessmentCreateRequest, *, credential_ref: str = "", cloud_runtime=None,
               llm_connection_id: str = "", direct_key_reader=None, take=None) -> AssessmentCreateResponse:
        assessment_id = f"asmt_{uuid4().hex}"
        audio_path = take.audio if take else self._resolve_audio_path(request.audio_id)
        worker_request = {
            **request.model_dump(),
            "log_dir": str(self._config.app_data.reports_dir),
            "llm_connection_id": llm_connection_id,
            "direct_account": direct_key_reader is not None,
        }
        if cloud_runtime is not None and cloud_runtime.primary is not None:
            from app_core.cloud_policy import tutor_fallback_possible, usable_fallback_id
            from app_core.tutor_billing import tutor_request_may_bill
            fallback_id = (usable_fallback_id(cloud_runtime.settings, cloud_runtime.primary.connection_id)
                           if getattr(cloud_runtime.settings, "paid_fallback_enabled", False) else None)
            fallback = cloud_runtime.connections.get(fallback_id) if fallback_id else None
            worker_request["billable_fallback_authorized"] = bool(fallback is not None and
                tutor_fallback_possible(cloud_runtime.primary.provider_kind,
                                        cloud_runtime.settings.openrouter_modes.get(cloud_runtime.primary.connection_id, '')) and
                tutor_request_may_bill(fallback.provider_kind, fallback.default_model, fallback.base_url))
        if take:
            worker_request.update(use_take_transcript=True, take_checks=take.checks, recorded_at=take.recorded_at)
        created_at = _now_iso()
        payload = {
            "assessment_id": assessment_id,
            "status": JobStatus.QUEUED.value,
            "phase": "queued",
            "progress": 0.0,
            "created_at": created_at,
            "updated_at": created_at,
            "phase_started_at": created_at,
            "report_path": None,
            "summary": None,
            "payload": None,
            "error": None,
            "request": _sanitize_request_metadata(worker_request),
            "audio_path": str(audio_path.resolve()),
        }
        job_file = _job_file(self._config.jobs_dir, assessment_id)
        index_file = _request_index_file(self._config.jobs_dir, request.request_id) if request.request_id else None
        cache_root = self._config.jobs_dir / (assessment_id + "-stages")
        if request.resume_assessment_id:
            prior = _read_json(_job_file(self._config.jobs_dir, request.resume_assessment_id))
            if not prior or prior.get("status") not in TERMINAL_JOB_STATUSES_NORMALIZED or prior.get("request", {}).get("audio_id") != request.audio_id:
                raise ValueError("Choose a retained terminal assessment of the same recording to resume.")
            if prior["request"].get("use_take_transcript"):
                raise ValueError("Open the saved recording to request feedback again.")
            if prior["request"].get("cached_only"):
                worker_request["cached_only"] = payload["request"]["cached_only"] = True
            cache_root = Path(prior.get("stage_cache_dir") or (self._config.jobs_dir / (request.resume_assessment_id + "-stages")))
            retained = prior.get("payload") or {}
            retained_report = retained.get("report") if isinstance(retained, dict) else None
            from assessment_runtime.eligibility import eligibility
            if isinstance(retained_report, dict) and \
                    eligibility(retained_report, retained.get("metrics"))["state"] == "assessable" and \
                    retained_report.get("scores", {}).get("final") is not None:
                if not isinstance(retained_report.get("rubric"), dict) or \
                        "coaching_unavailable" not in retained_report.get("warnings", []):
                    raise ValueError("This graded assessment has no resumable coaching; its estimate is preserved.")
                from app_core.cloud_policy import usable_fallback_id
                from app_core.tutor_billing import tutor_request_may_bill
                destinations = [cloud_runtime.primary] if cloud_runtime is not None else []
                if cloud_runtime is not None and cloud_runtime.primary is not None:
                    fallback_id = usable_fallback_id(cloud_runtime.settings, cloud_runtime.primary.connection_id)
                    if fallback_id:
                        destinations.append(cloud_runtime.connections.get(fallback_id))
                if any(item is not None and item.provider_kind == "openrouter" and not item.default_model
                       for item in destinations) or (request.provider == "openrouter" and not request.llm_model):
                    raise ValueError("Choose a Tutor model before resuming this saved result.")
                paid_coaching = any(item is not None and tutor_request_may_bill(
                    item.provider_kind, item.default_model or "", item.base_url) for item in destinations)
                if paid_coaching or (cloud_runtime is None and tutor_request_may_bill(
                    request.provider, request.llm_model or "", request.llm_base_url)):
                    raise ValueError("This older result can't be completed with a paid Tutor. Record a new take to get full feedback.")
                worker_request["coaching_resume_payload"] = retained
            retained_id = (retained.get("report") or {}).get("session_id")
            if retained_id:
                from assessment_runtime.checkpoints import StageCache
                StageCache(cache_root).seed_attempt(retained_id, (retained.get("meta") or {}).get("timestamp"))
        worker_request["stage_cache_dir"] = str(cache_root)
        payload["stage_cache_dir"] = str(cache_root)
        parent = child = None
        if cloud_runtime is not None:
            if cloud_runtime.primary is not None:
                worker_request["llm_connection_id"] = cloud_runtime.primary.connection_id
                worker_request["llm_base_url"] = cloud_runtime.primary.base_url
            cloud_runtime.audio_path = audio_path
            cloud_runtime.cache_root = cache_root
            parent, child = self._ctx.Pipe()
            worker_request["llm_api_key"] = ""
            worker_request["cloud_broker"] = True
            worker_request["asr_provider"] = cloud_runtime.settings.asr_provider
            worker_request["asr_model"] = cloud_runtime.settings.asr_model
        elif direct_key_reader is not None or request.provider == "chatgpt":
            if direct_key_reader is None and not credential_ref:
                raise ValueError("A saved ChatGPT account is required.")
            parent, child = self._ctx.Pipe()
            worker_request["llm_api_key"] = ""
        if cloud_runtime is not None:
            payload["request"].update({
                "cloud_broker": True,
                "asr_provider": worker_request["asr_provider"],
                "asr_model": worker_request["asr_model"],
            })
        args = (str(job_file), worker_request, str(audio_path.resolve()))
        try:
            process = self._ctx.Process(target=_job_worker, args=(*args, child) if child is not None else args)
            _write_json(job_file, payload)
            if index_file is not None:
                _write_json(index_file, {"request_id": request.request_id, "assessment_id": assessment_id})
            if take:
                from app_backend.takes import link_feedback
                link_feedback(audio_path, assessment_id, worker_request, previous=take.previous, accepted_at=created_at,
                              accepted_max_usd=take.accepted_max_usd)
            process.start()
        except BaseException:  # quality: allow[broad-except] discard unaccepted jobs and close IPC on failed spawn, then re-raise
            try:
                job_file.unlink(missing_ok=True)
                if index_file is not None:
                    index_file.unlink(missing_ok=True)
            finally:
                if parent is not None:
                    parent.close()
                    child.close()
            raise
        self._processes[assessment_id] = process
        if take:
            take.launched(process)
        logger.info("Assessment queued: %s", assessment_id)
        if child is not None:
            try:
                child.close()
                if cloud_runtime:
                    active = threading.Event()
                    self._active_cloud_requests[assessment_id] = active
                    guard = TakeDispatch(audio_path, assessment_id, worker_request, cloud_runtime) if take else None
                    service = threading.Thread(target=self._serve_cloud, args=(process, parent, cloud_runtime, active, guard), daemon=True)
                else:
                    service = threading.Thread(target=self._serve_credentials, args=(process, parent, credential_ref, direct_key_reader), daemon=True)
                service.start()
            except BaseException:  # quality: allow[broad-except] an unserved worker must be stopped before retry
                if cloud_runtime:
                    self._active_cloud_requests.pop(assessment_id, None)
                parent.close()
                self._cancel_locked(assessment_id)
                raise
        return AssessmentCreateResponse(assessment_id=assessment_id, status=JobStatus.QUEUED)

    def _serve_cloud(self, process, channel, runtime, active: threading.Event, guard=None):
        runtime.cancelled = lambda: not process.is_alive()
        try:
            while process.is_alive():
                if not channel.poll(0.5):
                    continue
                message = channel.recv()
                with self._submit_lock:
                    if not process.is_alive():
                        break
                    active.set()
                try:
                    token = take_dispatch.set(guard if message.get("operation") == "completion" else None)
                    try:
                        value = runtime.handle(message)
                    finally:
                        take_dispatch.reset(token)
                    if (message.get("operation") == "completion" and message.get("tutor_request") and
                            isinstance(value, dict)):
                        from app_core.tutor_billing import tutor_request_may_bill
                        connection = getattr(runtime, 'last_completion_connection', None)
                        if connection is not None:
                            # The worker's primary snapshot may omit the broker's
                            # actual endpoint or its selected fallback.
                            value = {**value, "tutor_may_bill": tutor_request_may_bill(
                                connection.provider_kind, connection.default_model, connection.base_url)}
                    result = {"value": value, "rpc_id": message.get("rpc_id")}
                except DispatchBlocked as exc:
                    result = {"error": "Feedback stopped.", "blocked_send": str(exc), "rpc_id": message.get("rpc_id"),
                              "confirmed_zero": bool(guard and guard.confirmed_zero)}
                except Exception as exc:  # quality: allow[broad-except] provider boundary returns safe typed application diagnostics
                    from app_core.cloud_policy import CloudPolicyError
                    from app_core.chatgpt_auth import ChatGPTAuthError
                    from assessment_runtime.responses_client import ResponsesError
                    from assessment_runtime.groq_asr import GroqASRError
                    from assessment_runtime.llm_client import (LLMClientError, OllamaContextTooLongError, TutorOutputLimitError, PaidTutorOutputLimitError,
                                                               PaidTutorFormatError, PaidTutorInvalidAnswerError,
                                                               PaidTutorRequestError)
                    from app_core.tutor_billing import tutor_request_may_bill
                    connection = getattr(runtime, 'last_completion_connection', None)
                    billable = bool(message.get('tutor_request') and connection is not None and
                                    tutor_request_may_bill(connection.provider_kind, connection.default_model,
                                                           connection.base_url))
                    dispatched = bool(getattr(runtime, 'last_completion_dispatched', False) and
                                      not getattr(exc, 'not_sent', False))
                    status = getattr(exc, 'status', None)
                    cost = getattr(exc, 'cost_usd', None)
                    redirect_status = status if status is not None and 300 <= status < 400 else None
                    rejected_before_generation = bool(not dispatched or
                        (status is not None and 400 <= status < 500 and status != 408 and not cost))
                    safe = isinstance(exc, (CloudPolicyError, ChatGPTAuthError, ResponsesError, GroqASRError,
                                            OllamaContextTooLongError, PaidTutorOutputLimitError,
                                            PaidTutorFormatError, PaidTutorInvalidAnswerError,
                                            PaidTutorRequestError)) or (message.get('tutor_request') and
                                            isinstance(exc, LLMClientError) and rejected_before_generation and
                                            not cost and (not dispatched or exc.safe_detail)) or (
                                            redirect_status is not None and isinstance(exc, LLMClientError)
                                            and exc.safe_detail)
                    result = {"error": str(exc) if safe else "Cloud request failed. Your recording and completed stages are retained.", "rpc_id": message.get("rpc_id")}
                    if message.get('operation') == 'completion' and message.get('tutor_request') and connection is not None:
                        result.update(provider=connection.provider_kind, model=connection.default_model,
                                      tutor_may_bill=billable)
                    if guard and guard.confirmed_zero:
                        result["confirmed_zero"] = True
                    if isinstance(exc, CloudPolicyError) and getattr(exc, "action", None) == "review_limit":
                        result["error"] = ErrorCode.REVIEW_LIMIT.value
                    if (billable and dispatched and not rejected_before_generation and
                            not isinstance(exc, (PaidTutorOutputLimitError, PaidTutorInvalidAnswerError,
                                                 PaidTutorFormatError, PaidTutorRequestError))):
                        from assessment_runtime.llm_client import PaidTutorRequestError
                        paid_error = PaidTutorRequestError(cost, redirect_status=redirect_status)
                        result["error"] = str(paid_error)
                        result.update(error_type="paid_tutor_request_failed", cost_usd=cost)
                        if redirect_status is not None:
                            result["redirect_status"] = redirect_status
                        if connection is not None:
                            result.update(provider=connection.provider_kind, model=connection.default_model)
                    if (message.get("tutor_request") and rejected_before_generation and not cost):
                        result["error_type"] = "provider_rejected"
                        result["status"] = status
                        result["cost_usd"] = cost
                        result["not_sent"] = not dispatched
                    if isinstance(exc, OllamaContextTooLongError) and not (billable and cost is not None and cost > 0):
                        result.update(error_type="ollama_context_too_long", status=status, cost_usd=cost)
                    if message.get('tutor_request') and not billable and isinstance(exc, TutorOutputLimitError):
                        # Only a free or plan route may use the existing one-time
                        # repair. The error text is fixed here, never a provider body.
                        result.update(error=str(exc), error_type="free_tutor_output_limit")
                    if isinstance(exc, PaidTutorOutputLimitError):
                        result["error_type"] = "paid_tutor_output_limit"
                        result["cost_usd"] = exc.cost_usd
                    if isinstance(exc, PaidTutorInvalidAnswerError):
                        result["error_type"] = "paid_tutor_invalid_answer"
                        result["cost_usd"] = exc.cost_usd
                    if isinstance(exc, PaidTutorRequestError):
                        result["error_type"] = "paid_tutor_request_failed"
                        result["cost_usd"] = exc.cost_usd
                        if exc.status is not None and 300 <= exc.status < 400:
                            result["redirect_status"] = exc.status
                    if isinstance(exc, (PaidTutorOutputLimitError, PaidTutorInvalidAnswerError, PaidTutorRequestError)):
                        connection = runtime.last_completion_connection
                        if connection is not None:
                            result["provider"] = connection.provider_kind
                            result["model"] = connection.default_model
                    if isinstance(exc, PaidTutorFormatError):
                        result["error_type"] = "paid_tutor_format_unsupported"
                        connection = runtime.last_completion_connection
                        if connection is not None:
                            result.update(provider=connection.provider_kind, model=connection.default_model,
                                          connection_id=connection.connection_id, cost_usd=0, request_sent=True)
                finally:
                    active.clear()
                channel.send(result)
        except (EOFError, BrokenPipeError, OSError):
            pass
        finally:
            active.clear()
            try:
                channel.close()
            finally:
                with self._submit_lock:
                    for assessment_id, pending in list(self._active_cloud_requests.items()):
                        if pending is active:
                            self._active_cloud_requests.pop(assessment_id, None)

    @staticmethod
    def _serve_credentials(process, channel, credential_ref, direct_key_reader=None):
        from app_core.cloud_policy import CloudPolicyError
        from app_core.chatgpt_auth import access_token, ChatGPTAuthError
        try:
            while process.is_alive():
                if not channel.poll(0.5):
                    continue
                if channel.recv() != "access-token":
                    break
                try:
                    result = {"token": direct_key_reader() if direct_key_reader else access_token(credential_ref)}
                except OutdatedTranscript:
                    result = {"error": ErrorCode.TRANSCRIBE_FIRST.value}
                except CloudPolicyError:
                    result = {"error": SHARING_CHANGED}
                except ChatGPTAuthError as exc:
                    result = {"error": str(exc)}
                except (ValueError, TypeError, KeyError):
                    result = {"error": "Reconnect your ChatGPT account."}
                channel.send(result)
        except (EOFError, BrokenPipeError, OSError):
            pass  # Worker cancellation closes the pipe; no credentials are logged.
        finally:
            channel.close()

    def has_active_provider(self, provider: str) -> bool:
        with self._submit_lock:
            for assessment_id in set(self._processes) | set(self._active_cloud_requests):
                process = self._processes.get(assessment_id)
                active = self._active_cloud_requests.get(assessment_id)
                busy = (process is not None and process.is_alive()) or (active is not None and active.is_set())
                if busy and _read_json(_job_file(self._config.jobs_dir, assessment_id)).get("request", {}).get("provider") == provider:
                    return True
        return False

    def cancel_provider(self, provider: str) -> None:
        with self._submit_lock:
            busy_assessments = []
            for assessment_id in list(self._processes):
                payload = _read_json(_job_file(self._config.jobs_dir, assessment_id))
                if payload.get("request", {}).get("provider") == provider:
                    try:
                        self.cancel(assessment_id)
                    except AssessmentBusyError:
                        busy_assessments.append(assessment_id)
            if busy_assessments or self.has_active_provider(provider):
                raise AssessmentBusyError("An assessment is still stopping. Try disconnecting again after it stops.")

    def _reconcile_process(self, assessment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        process = self._processes.get(assessment_id)
        if process is None:
            return payload
        if process.is_alive():
            return payload
        process.join(timeout=0.1)
        if payload.get("status") in {JobStatus.QUEUED.value, JobStatus.RUNNING.value}:
            payload["last_phase"] = payload.get("phase") or ""
            payload["status"] = JobStatus.FAILED.value
            payload["phase"] = "failed"
            payload["progress"] = 1.0
            payload["completed_at"] = _now_iso()
            payload["updated_at"] = payload["completed_at"]
            payload["phase_started_at"] = payload["completed_at"]
            timed_out_asr = hasattr(signal, "SIGALRM") and process.exitcode == -signal.SIGALRM and payload.get("last_phase") == "transcribing"
            payload["error"] = ErrorResponse(
                code=ErrorCode.FEEDBACK_INTERRUPTED if (payload.get("request") or {}).get("use_take_transcript") else ErrorCode.RUNTIME,
                detail="Speech recognition took too long. Your audio file is saved. Try again or choose a shorter one."
                if timed_out_asr else f"Assessment worker exited unexpectedly with code {process.exitcode}.",
            ).model_dump()
            _write_json(_job_file(self._config.jobs_dir, assessment_id), payload)
            if (payload.get("request") or {}).get("use_take_transcript"):
                from app_backend.takes import remember_outcome
                remember_outcome(Path(payload["audio_path"]), assessment_id, {"status": "interrupted"}, payload["request"]["request_id"])
        logger.info("Assessment finished: %s status=%s", assessment_id, payload.get("status"))
        self._processes.pop(assessment_id, None)
        return payload

    def peek_take_job(self, assessment_id: str, take_id: str):
        """Read a receipt without reconciling, joining or rewriting worker state."""
        with self._submit_lock:
            job = _read_json(_job_file(self._config.jobs_dir, assessment_id))
            request = job.get("request") or {}
            if not request.get("use_take_transcript") or request.get("audio_id") != take_id:
                return None
            if job.get("status") in INCOMPLETE_JOB_STATUSES:
                process = self._processes.get(assessment_id)
                if not process or not process.is_alive():
                    return None
            return job

    def get_status(self, assessment_id: str) -> AssessmentStatusResponse | None:
        with self._submit_lock:
            return self._get_status_locked(assessment_id)

    def _get_status_locked(self, assessment_id: str) -> AssessmentStatusResponse | None:
        job_file = _job_file(self._config.jobs_dir, assessment_id)
        if not job_file.exists():
            return None
        payload = self._reconcile_process(assessment_id, _read_json(job_file))
        process = self._processes.get(assessment_id)
        worker_seen_at = _now_iso() if process is not None and process.is_alive() and payload.get("status") in INCOMPLETE_JOB_STATUSES else None
        request = payload.get("request") if isinstance(payload.get("request"), dict) else {}
        phase = str(payload.get("phase") or "")
        phase_timeout = None
        if request.get("cloud_broker") and phase == "transcribing" and request.get("asr_provider") == "groq":
            phase_timeout = max(practice_llm_timeout_sec(), CLOUD_ASR_RESPONSE_TIMEOUT_SEC)
        elif phase in {"scoring_rubric", "generating_coaching"}:
            phase_timeout = practice_llm_timeout_sec()
            if request.get("cloud_broker"):
                phase_timeout = max(phase_timeout, CLOUD_LLM_RESPONSE_TIMEOUT_SEC)
            elif request.get("provider") == "openrouter" and not str(request.get("llm_model") or "").endswith(":free"):
                phase_timeout = max(phase_timeout, PAID_TUTOR_TOTAL_DEADLINE_SEC)
        from assessment_runtime.eligibility import annotate_payload
        return AssessmentStatusResponse(
            assessment_id=assessment_id,
            status=JobStatus(str(payload.get("status") or JobStatus.FAILED.value)),
            phase=str(payload.get("phase") or ""),
            progress=float(payload.get("progress") or 0.0),
            created_at=payload.get("created_at") or None,
            updated_at=payload.get("updated_at") or payload.get("created_at") or None,
            phase_started_at=payload.get("phase_started_at") or payload.get("updated_at") or payload.get("created_at") or None,
            last_phase=payload.get("last_phase") or None,
            worker_seen_at=worker_seen_at,
            quiet_warning_after_sec=math.ceil(phase_timeout + QUIET_WARNING_MARGIN_SEC) if phase_timeout is not None else None,
            error=(ErrorResponse(**payload["error"]) if isinstance(payload.get("error"), dict) else None),
            report_path=str(payload.get("report_path") or "") or None,
            summary=_build_summary(payload.get("payload")),
            payload=annotate_payload(payload["payload"]) if isinstance(payload.get("payload"), dict) else None,
        )

    def cancel(self, assessment_id: str) -> AssessmentStatusResponse | None:
        with self._submit_lock:
            return self._cancel_locked(assessment_id)

    def _cancel_locked(self, assessment_id: str) -> AssessmentStatusResponse | None:
        status = self.get_status(assessment_id)
        if status is None:
            return None
        if status.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
            return status
        payload = _read_json(_job_file(self._config.jobs_dir, assessment_id))
        request = payload.get("request") or {}
        if request.get("use_take_transcript"):
            try:
                sent = TakeDispatch(Path(payload["audio_path"]), assessment_id, request).cancel()
            except (DispatchBlocked, OSError, ValueError, AttributeError, RecursionError):
                raise AssessmentBusyError("Could not confirm cancellation. Check the original request.") from None
            if sent:
                return status.model_copy(update={"phase": "already_sent"})
        process = self._processes.get(assessment_id)
        if process is not None and process.is_alive():
            try:
                process.terminate()
            except (ProcessLookupError, OSError):
                pass  # The final liveness check still refuses an unconfirmed stop.
            process.join(timeout=1.0)
            observed = _read_json(_job_file(self._config.jobs_dir, assessment_id))
            if observed.get("status") in TERMINAL_JOB_STATUSES_NORMALIZED:
                return self.get_status(assessment_id)
            if process.is_alive():
                try:
                    process.kill()
                except (ProcessLookupError, OSError):
                    pass
                process.join(timeout=1.0)
            if process.is_alive():
                raise AssessmentBusyError("The assessment is still stopping. Keep this page open and try Cancel again before retrying.")
        payload = _read_json(_job_file(self._config.jobs_dir, assessment_id))
        if str(payload.get("status") or "").strip().lower() in TERMINAL_JOB_STATUSES_NORMALIZED:
            self._processes.pop(assessment_id, None)
            return self.get_status(assessment_id)
        cancelled_at = _now_iso()
        payload.update(
            {
                "last_phase": payload.get("phase") or "",
                "status": JobStatus.CANCELLED.value,
                "phase": "cancelled",
                "progress": 1.0,
                "completed_at": cancelled_at,
                "updated_at": cancelled_at,
                "phase_started_at": cancelled_at,
                "error": ErrorResponse(
                    code=ErrorCode.CANCELLATION,
                    detail="Assessment cancelled by the user.",
                ).model_dump(),
            }
        )
        _write_json(_job_file(self._config.jobs_dir, assessment_id), payload)
        if (payload.get("request") or {}).get("use_take_transcript"):
            from app_backend.takes import remember_outcome
            remember_outcome(Path(payload["audio_path"]), assessment_id, {"status": "cancelled"}, request["request_id"])
        self._processes.pop(assessment_id, None)
        return self.get_status(assessment_id)

    def shutdown(self) -> None:
        for assessment_id, process in list(self._processes.items()):
            if process.is_alive():
                try:
                    os.kill(process.pid, signal.SIGTERM)
                except OSError:
                    logger.warning(
                        "Could not terminate assessment worker %s for %s.",
                        process.pid,
                        assessment_id,
                        exc_info=True,
                    )
                process.join(timeout=0.5)
            self._processes.pop(assessment_id, None)
