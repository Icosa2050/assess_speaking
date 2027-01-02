from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, Field, computed_field

from app_core.state import TutorIntent


class ErrorCode(str, Enum):
    BACKEND_UNAVAILABLE = "backend_unavailable"
    LOCAL_PROVIDER_NOT_INSTALLED = "local_provider_not_installed"
    LOCAL_PROVIDER_NOT_RUNNING = "local_provider_not_running"
    MEDIA_DECODE_ERROR = "media_decode_error"
    RECORDING_TOO_SHORT = "recording_too_short"
    SHARING_CHANGED = "sharing_changed"
    APPROVAL_REQUIRED = "approval_required"
    PRICE_CHANGED = "price_changed"
    PRICE_UNAVAILABLE = "price_unavailable"
    RESUME_RUNNING = "resume_running"
    TRANSCRIBE_FIRST = "transcribe_first"
    FEEDBACK_INTERRUPTED = "feedback_interrupted"
    REVIEW_LIMIT = "review_limit"
    MISSING_WHISPER_MODEL = "missing_whisper_model"
    MODEL_INTEGRITY = "model_integrity"
    DOWNLOAD_BUSY = "download_busy"
    VALIDATION = "validation_error"
    CONFIG = "configuration_error"
    RUNTIME = "runtime_error"
    STORAGE = "storage_error"
    CANCELLATION = "cancellation_error"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CleanupTarget(str, Enum):
    TMP = "tmp"
    JOBS = "jobs"
    LOGS = "logs"
    ALL_SAFE = "all_safe"


class ConnectionSecretState(str, Enum):
    ABSENT = "absent"
    PRESENT = "present"
    MISSING = "missing"


PHASE_2_LOCAL_API_VERSION = "phase2-local-v1"

CANONICAL_PRODUCT_API_ROUTES: tuple[str, ...] = (
    "/v1/health",
    "/v1/diagnostics",
    "/v1/readiness",
    "/v1/runtime",
    "/v1/uploads",
    "/v1/uploads/limits",
    "/v1/uploads/by-request/{request_id}",
    "/v1/assessment-route",
    "/v1/runtime/sharing",
    "/v1/assessments",
    "/v1/assessments/by-request/{request_id}",
    "/v1/assessments/{assessment_id}",
    "/v1/assessments/{assessment_id}/cancel",
    "/v1/assessments/{assessment_id}/resume",
    "/v1/assessments/{assessment_id}/resume-route",
    "/v1/history",
    "/v1/history/{session_id}",
    "/v1/history/{session_id}/audio",
    "/v1/history/{session_id}/resume",
    "/v1/history/{session_id}/resume-route",
    "/v1/history/{session_id}/resume-request/{request_id}",
    "/v1/samples",
)

LOCAL_SUPPORT_API_ROUTES: tuple[str, ...] = (
    "/v1/maintenance/storage",
    "/v1/maintenance/cleanup",
    "/v1/support-bundles",
    "/v1/support-bundles/{bundle_id}",
)

LOCAL_RUNTIME_MANAGEMENT_ROUTES: tuple[str, ...] = (
    "/v1/runtime/ollama-model",
    "/v1/runtime/ollama-model/pull",
    "/v1/runtime/cloud",
    "/v1/runtime/cloud/spending/restart",
    "/v1/runtime/cloud/spending/{request_id}/reconcile",
    "/v1/runtime/cloud/openrouter/sign-in",
    "/v1/runtime/cloud/openrouter/attempts/{attempt_id}",
    "/v1/runtime/cloud/openrouter/attempts/{attempt_id}/open-browser",
    "/v1/runtime/cloud/openrouter/key-settings/open-browser",
    "/v1/runtime/cloud/openrouter/cancel",
    "/v1/runtime/chatgpt/sign-in",
    "/v1/runtime/chatgpt/pending",
    "/v1/runtime/chatgpt/attempts/{attempt_id}",
    "/v1/runtime/chatgpt/attempts/{attempt_id}/cancel",
    "/v1/runtime/chatgpt/attempts/{attempt_id}/open-browser",
    "/v1/runtime/chatgpt/connections/{connection_id}/model",
    "/v1/runtime/chatgpt/connections/{connection_id}",
    "/v1/runtime/settings",
    "/v1/runtime/preferences",
    "/v1/runtime/settings/test-connection",
    "/v1/runtime/settings/retry-key-cleanup",
    "/v1/runtime/settings/connections/{connection_id}/default",
    "/v1/runtime/settings/connections/{connection_id}",
    "/v1/runtime/whisper-models/{model_size}",
    "/v1/runtime/whisper-models/{model_size}/download",
    "/v1/runtime/whisper-models/{model_size}/cancel",
)


class HealthResponse(BaseModel):
    status: str = "ready"
    version: str = "0.1.0"
    app_data_root: str
    uptime_sec: float


class DiagnosticItem(BaseModel):
    key: str
    status: str
    title_key: str
    detail_key: str
    detail_args: dict[str, Any] = Field(default_factory=dict)


class DiagnosticsResponse(BaseModel):
    items: list[DiagnosticItem]


class TutorStatus(BaseModel):
    """First unmet Tutor prerequisite for this saved selection."""

    reason: Literal[
        "ready", "practice_only", "route_disabled", "connection_missing", "credential_missing",
        "access_missing", "model_not_selected", "model_unavailable", "test_failed", "spending_limit",
        "local_service_not_running", "local_service_timeout", "local_service_http_error",
        "local_service_unexpected_answer",
    ]
    action: Literal[
        "review_send", "use_tutor", "keep_practising", "sign_in", "edit_connection",
        "choose_access", "check_again", "test_connection", "review_limit",
    ]
    revision: int = Field(default=0, ge=0)

    @computed_field
    @property
    def can_request(self) -> bool:
        return self.reason == "ready"


class ReadinessCheck(BaseModel):
    """Stable display contract; detail arguments contain no credentials or errors."""

    key: Literal["ai_tutor", "speech_recognition", "media_decoder", "storage"]
    state: Literal["available", "needs_setup", "unavailable"]
    blocking: bool
    reason: Literal[
        "available", "practice_only", "test_failed", "not_configured", "credential_missing", "local_service_unreachable",
        "local_service_not_running", "local_service_timeout", "local_service_http_error",
        "local_service_unexpected_answer", "model_not_selected", "model_not_cached",
        "model_unavailable", "media_decoder_missing", "storage_not_writable", "spending_limit",
    ]
    detail_args: dict[str, str] = Field(default_factory=dict)


class ReadinessResponse(BaseModel):
    """Saved backend prerequisites only; microphone permission stays client-side."""

    tutor: TutorStatus
    tutor_intent: TutorIntent
    checks: list[ReadinessCheck]
    ready: bool


class RuntimeResponse(BaseModel):
    configured: bool
    provider: str = ""
    model: str = ""
    base_url: str = ""
    requires_api_key: bool = False
    has_api_key: bool = False


class RuntimeSettingsConnection(BaseModel):
    connection_id: str
    provider_key: str
    provider_choice: str
    provider_label: str
    label: str
    model: str
    base_url: str
    is_default: bool = False
    is_local: bool = False
    requires_api_key: bool = False
    has_api_key: bool = False
    secret_state: ConnectionSecretState = ConnectionSecretState.ABSENT
    last_test_status: str = ""
    last_tested_at: str = ""
    openrouter_http_referer: str = ""
    openrouter_app_title: str = ""
    provider_metadata: dict[str, Any] = Field(default_factory=dict)


class RuntimeSettingsResponse(BaseModel):
    key_cleanup_pending: bool = False
    tutor_intent: TutorIntent
    tutor_revision: int
    ui_locale: str
    whisper_model: str
    asr_provider: str = "local"
    asr_model: str = ""
    active_connection_id: str = ""
    connections: list[RuntimeSettingsConnection] = Field(default_factory=list)


class RuntimeConnectionDraft(BaseModel):
    connection_id: str = ""
    provider_choice: str = ""
    label: str = ""
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    openrouter_http_referer: str = ""
    openrouter_app_title: str = ""


class RuntimeSettingsSaveRequest(BaseModel):
    expected_revision: int | None = Field(default=None, ge=0, strict=True)
    keep_active: bool = False
    ui_locale: str = ""
    whisper_model: str = ""
    clear_saved_secret: bool = False
    last_test_status: Literal["", "passed", "failed"] | None = None
    last_tested_at: str | None = None
    connection: RuntimeConnectionDraft


class RuntimePreferencesPatchRequest(BaseModel):
    tutor_intent: TutorIntent | None = None
    expected_revision: int | None = Field(default=None, ge=0, strict=True)
    ui_locale: str | None = None

    model_config = {"extra": "forbid"}


class RuntimePreferencesResponse(BaseModel):
    tutor_intent: TutorIntent
    tutor_revision: int
    ui_locale: str
    whisper_model: str


class RuntimeConnectionTestRequest(BaseModel):
    connection: RuntimeConnectionDraft
    discover_only: bool = False


class RuntimeConnectionTestResponse(BaseModel):
    provider: str
    base_url: str
    service_base_url: str = ""
    health_endpoint: str = ""
    discovered_models: list[str] = Field(default_factory=list)
    tested_at: str = ""
    content_preview: str = ""
    output_cutoff: bool = False


class WhisperModelDownloadState(BaseModel):
    """Background download job for one Whisper model; polled through the model status route."""

    status: JobStatus
    stage: str = ""
    downloaded_bytes: int = 0
    total_bytes: int = 0
    completed_files: int = 0
    total_files: int = 0
    progress: float | None = None
    error: ErrorResponse | None = None
    started_at: str | None = None
    updated_at: str | None = None


class OllamaModelPullResponse(BaseModel):
    model: Literal["qwen3.5:4b"] = "qwen3.5:4b"
    destination: str = ""
    download: WhisperModelDownloadState | None = None


class WhisperModelStatusResponse(BaseModel):
    model: str
    repo_id: str
    cached: bool = False
    cached_path: str = ""
    recommended: bool = False
    recommendation_reason: str = ""
    disk_available_bytes: int | None = None
    disk_download_bytes: int = 0
    disk_required_bytes: int = 0
    download: WhisperModelDownloadState | None = None


class LocalApiContractResponse(BaseModel):
    contract_version: Literal["phase2-local-v1"] = PHASE_2_LOCAL_API_VERSION
    session_mode: Literal["local_guest"] = "local_guest"
    auth_mode: Literal["none"] = "none"
    tenancy_mode: Literal["none"] = "none"
    storage_mode: Literal["local_app_data"] = "local_app_data"
    product_routes: list[str] = Field(default_factory=lambda: list(CANONICAL_PRODUCT_API_ROUTES))
    local_support_routes: list[str] = Field(default_factory=lambda: list(LOCAL_SUPPORT_API_ROUTES))
    local_runtime_routes: list[str] = Field(default_factory=lambda: list(LOCAL_RUNTIME_MANAGEMENT_ROUTES))


class ErrorResponse(BaseModel):
    code: ErrorCode
    detail: str


class StorageAreaSummary(BaseModel):
    path: str
    size_bytes: int
    file_count: int


class MaintenanceStorageResponse(BaseModel):
    app_data_root: str
    cache_root: str
    areas: dict[str, StorageAreaSummary]


class MaintenanceCleanupRequest(BaseModel):
    target: CleanupTarget
    dry_run: bool = False


class MaintenanceCleanupResponse(BaseModel):
    target: CleanupTarget
    dry_run: bool
    deleted_file_count: int
    freed_bytes: int
    warnings: list[str] = Field(default_factory=list)


class SupportBundleCreateRequest(BaseModel):
    include_reports: bool = False
    include_recordings: bool = False
    include_uploads: bool = False
    include_runtime_health: bool = False
    client_snapshot: dict[str, Any] = Field(default_factory=dict)
    client_diagnostics: list[dict[str, Any]] = Field(default_factory=list)


class SupportBundleCreateResponse(BaseModel):
    bundle_id: str
    filename: str
    size_bytes: int
    expires_at: datetime


class UploadResponse(BaseModel):
    audio_id: str
    stored_path: str
    sha1: str
    original_name: str = ""


class UploadRequestLookupResponse(BaseModel):
    audio_id: str


class AssessmentRequestLookupResponse(BaseModel):
    assessment_id: str
    status: JobStatus
    report_id: str | None = None


class AssessmentCreateRequest(BaseModel):
    sharing_fingerprint: str = Field(default="", max_length=64, pattern=r"^[a-f0-9]*$")
    request_id: str = Field(default="", max_length=128, pattern=r"^[a-zA-Z0-9_-]*$")
    resume_assessment_id: str = Field(default="", max_length=128, pattern=r"^[a-zA-Z0-9_-]*$")
    audio_id: str
    input_method: Literal["record", "upload"] = "upload"
    whisper: str
    cached_only: bool = False
    provider: str
    llm_model: str
    expected_language: str
    feedback_language: str
    speaker_id: str
    task_family: str
    theme: str
    target_duration_sec: int
    target_cefr: str | None = None
    cloud_feedback_consent: bool = False
    prompt_id: str = Field(default="", max_length=500)
    prompt_text: str = Field(default="", max_length=12000)
    retry_of_session_id: str = Field(default="", max_length=128)
    language_profile_key: str | None = None
    label: str = Field(default="", max_length=500)
    notes: str = Field(default="", max_length=12000)
    llm_base_url: str = ""
    llm_api_key: str = ""
    openrouter_http_referer: str = ""
    openrouter_app_title: str = ""
    dry_run: bool = False


class AssessmentCreateResponse(BaseModel):
    assessment_id: str
    status: JobStatus


class AssessmentSummary(BaseModel):
    score_overall: float | None = None
    band: str = ""
    next_focus: str = ""


class AssessmentStatusResponse(BaseModel):
    assessment_id: str
    status: JobStatus
    phase: str
    progress: float
    created_at: str | None = None
    updated_at: str | None = None
    phase_started_at: str | None = None
    last_phase: str | None = None
    worker_seen_at: str | None = None
    quiet_warning_after_sec: int | None = None
    error: ErrorResponse | None = None
    report_path: str | None = None
    summary: AssessmentSummary | None = None
    payload: dict[str, Any] | None = None


class HistoryRow(BaseModel):
    feedback_mode: str = ""
    eligibility: dict[str, Any] | None = None
    content_validity_pass: Any = None
    timestamp: str = ""
    session_id: str = ""
    speaker_id: str = ""
    learning_language: str = ""
    theme: str = ""
    task_family: str = ""
    overall: Any = ""
    wpm: Any = ""
    report_path: str = ""
    requires_human_review: Any = ""
    duration_pass: Any = ""
    topic_pass: Any = ""
    language_pass: Any = ""
    min_words_pass: Any = ""
    top_priorities: Any = []
    grammar_error_categories: Any = []
    coherence_issue_categories: Any = []
    final_score: Any = ""
    band: Any = ""
    practice: dict[str, Any] | None = None
    duration_sec: float | None = None
    word_count: int | None = None
    elapsed_wpm: float | None = None
    pause_count: int | None = None
    pause_total_sec: float | None = None


class HistoryResponse(BaseModel):
    items: list[HistoryRow]


class HistoryDetailResponse(BaseModel):
    payload: dict[str, Any]


class SampleItem(BaseModel):
    sample_id: str
    language: str
    cefr: str
    title: str
    path: str


class SamplesResponse(BaseModel):
    items: list[SampleItem]


class TakeExercise(BaseModel, extra="forbid", str_max_length=12000):
    sessionId: str
    speakerId: str = Field(min_length=1)
    learningLanguage: str
    learningLanguageLabel: str
    cefrLevel: Literal["B1", "B2", "C1"]
    themeId: str
    themeLabel: str
    taskFamily: str
    durationSec: int = Field(ge=0)
    promptId: str
    promptText: str
    retryOfSessionId: str = ""
    coachingGoal: str = ""
    retryGoalEligible: bool = False
    labelInput: str = ""


class TakeContext(BaseModel, extra="forbid", str_max_length=128):
    setup: TakeExercise
    recordedAt: AwareDatetime
    timeZone: str
    uiLocale: str
    inputMethod: Literal["record", "upload"]
    stopReason: str
    number: int = Field(ge=1)
    parent: str = ""
    baseline: str = ""
    goalLanguage: str = ""
    selfRating: str = ""
