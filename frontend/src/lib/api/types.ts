export type JsonRecord = Record<string, unknown>;

export type ErrorCode =
  | "recording_too_short"
  | "sharing_changed"
  | "resume_running"
  | "review_limit"
  | "approval_required"
  | "price_changed"
  | "price_unavailable"
  | "backend_unavailable"
  | "local_provider_not_installed"
  | "local_provider_not_running"
  | "media_decode_error"
  | "missing_whisper_model"
  | "validation_error"
  | "configuration_error"
  | "runtime_error"
  | "storage_error"
  | "busy"
  | "completed"
  | "stale_request"
  | "download_busy"
  | "model_integrity"
  | "cancellation_error";

export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export type CleanupTarget = "tmp" | "jobs" | "logs" | "all_safe";
export type ConnectionSecretState = "absent" | "present" | "missing";

export type FrozenApiRoute =
  | "/v1/takes" | `/v1/takes/${string}`
  | `/v1/journal/${string}`
  | "/v1/uploads/limits"
  | `/v1/uploads/by-request/${string}`
  | "/v1/health"
  | "/v1/diagnostics"
  | "/v1/readiness"
  | "/v1/readiness?feedback_mode=openrouter"
  | "/v1/readiness?feedback_mode=chatgpt_handoff"
  | "/v1/runtime"
  | "/v1/runtime/settings"
  | "/v1/runtime/preferences"
  | "/v1/runtime/settings/test-connection"
  | "/v1/runtime/settings/retry-key-cleanup"
  | `/v1/runtime/settings/connections/${string}`
  | `/v1/runtime/settings/connections/${string}/default`
  | `/v1/runtime/whisper-models/${string}`
  | `/v1/runtime/whisper-models/${string}/download`
  | `/v1/runtime/whisper-models/${string}/cancel`
  | "/v1/runtime/ollama-model"
  | "/v1/runtime/ollama-model/pull"
  | "/v1/maintenance/storage"
  | "/v1/maintenance/cleanup"
  | "/v1/support-bundles"
  | `/v1/support-bundles/${string}`
  | "/v1/uploads"
  | "/v1/assessment-route"
  | "/v1/runtime/sharing"
  | "/v1/assessments"
  | `/v1/assessments/by-request/${string}`
  | `/v1/assessments/${string}`
  | `/v1/assessments/${string}/cancel`
  | `/v1/assessments/${string}/resume`
  | `/v1/assessments/${string}/resume-route`
  | "/v1/history"
  | `/v1/history/${string}`
  | `/v1/history/${string}/resume`
  | "/v1/samples";

export interface HealthResponse {
  status: string;
  version: string;
  app_data_root: string;
  uptime_sec: number;
}

export interface DiagnosticItem {
  key: string;
  status: string;
  title_key: string;
  detail_key: string;
  detail_args: JsonRecord;
}

export interface DiagnosticsResponse {
  items: DiagnosticItem[];
}

export interface ReadinessCheck {
  key: "ai_tutor" | "speech_recognition" | "media_decoder" | "storage";
  state: "available" | "needs_setup" | "unavailable";
  blocking: boolean;
  reason: "available" | "spending_limit" | "practice_only" | "test_failed" | "not_configured" | "credential_missing" | "local_service_unreachable" |
    "local_service_not_running" | "local_service_timeout" | "local_service_http_error" |
    "local_service_unexpected_answer" | "model_not_selected" | "model_not_cached" |
    "model_unavailable" | "media_decoder_missing" | "storage_not_writable";
  detail_args: Record<string, string>;
}

export type TutorIntent = "unset" | "local" | "tutor";
export type FeedbackMode = "openrouter" | "chatgpt_handoff";
export interface TutorStatus {
  revision: number;
  can_request: boolean;
  reason: "ready" | "practice_only" | "route_disabled" | "connection_missing" | "credential_missing" |
    "access_missing" | "model_not_selected" | "model_unavailable" | "test_failed" | "spending_limit" |
    "local_service_not_running" | "local_service_timeout" | "local_service_http_error" | "local_service_unexpected_answer";
  action: "review_send" | "use_tutor" | "keep_practising" | "sign_in" | "edit_connection" |
    "choose_access" | "check_again" | "test_connection" | "review_limit";
}

export interface ReadinessResponse {
  tutor?: TutorStatus;
  tutor_intent?: TutorIntent;
  checks: ReadinessCheck[];
  ready: boolean;
}

export interface RuntimeResponse {
  configured: boolean;
  provider: string;
  model: string;
  base_url: string;
  requires_api_key: boolean;
  has_api_key: boolean;
}

export interface RuntimeSettingsConnection {
  connection_id: string;
  provider_key: string;
  provider_choice: string;
  provider_label: string;
  label: string;
  model: string;
  base_url: string;
  is_default: boolean;
  is_local: boolean;
  requires_api_key: boolean;
  has_api_key: boolean;
  secret_state: ConnectionSecretState;
  last_test_status: string;
  last_tested_at: string;
  openrouter_http_referer: string;
  openrouter_app_title: string;
  provider_metadata: JsonRecord;
}

export interface RuntimeSettingsResponse {
  tutor_intent?: TutorIntent;
  tutor_revision?: number;
  key_cleanup_pending?: boolean;
  asr_provider?: string;
  asr_model?: string;
  ui_locale: string;
  whisper_model: string;
  active_connection_id: string;
  connections: RuntimeSettingsConnection[];
}

export interface RuntimeCloudSettingsResponse {
  settings: {
    asr_provider: string;
    asr_connection_id: string;
  };
}

export interface RuntimeConnectionDraft {
  connection_id?: string;
  provider_choice: string;
  label: string;
  model: string;
  base_url: string;
  api_key?: string;
  openrouter_http_referer?: string;
  openrouter_app_title?: string;
}

export interface RuntimeSettingsSaveRequest {
  expected_revision?: number;
  keep_active?: boolean;
  ui_locale: string;
  whisper_model: string;
  clear_saved_secret?: boolean;
  last_test_status?: "" | "passed" | "failed";
  last_tested_at?: string;
  connection: RuntimeConnectionDraft;
}

export interface RuntimePreferencesPatchRequest {
  tutor_intent?: TutorIntent;
  expected_revision?: number;
  ui_locale?: string;
}

export interface RuntimePreferencesResponse {
  tutor_intent?: TutorIntent;
  tutor_revision?: number;
  ui_locale: string;
  whisper_model: string;
}

export interface RuntimeConnectionTestRequest {
  connection: RuntimeConnectionDraft;
  discover_only?: boolean;
}

export interface RuntimeConnectionTestResponse {
  provider: string;
  base_url: string;
  service_base_url: string;
  health_endpoint: string;
  discovered_models: string[];
  tested_at: string;
  content_preview: string;
  output_cutoff?: boolean;
}

export interface WhisperModelDownloadState {
  status: JobStatus;
  stage: string;
  downloaded_bytes: number;
  total_bytes: number;
  completed_files: number;
  total_files: number;
  progress: number | null;
  error: ErrorResponse | null;
  started_at: string | null;
  updated_at: string | null;
}

export interface OllamaModelPullResponse {
  model: "qwen3.5:4b";
  destination: string;
  download: WhisperModelDownloadState | null;
}

export interface WhisperModelStatusResponse {
  model: string;
  repo_id: string;
  cached: boolean;
  cached_path: string;
  recommended: boolean;
  recommendation_reason: string;
  disk_available_bytes?: number | null;
  disk_download_bytes?: number;
  disk_required_bytes?: number;
  /** Background download job; absent until a download has been started in this backend session. */
  download?: WhisperModelDownloadState | null;
}

export interface ErrorResponse {
  code: ErrorCode;
  detail: string;
  assessment_id?: string;
  provider?: string;
  model?: string;
}

export interface StorageAreaSummary {
  path: string;
  size_bytes: number;
  file_count: number;
}

export interface MaintenanceStorageResponse {
  app_data_root: string;
  cache_root: string;
  areas: Record<string, StorageAreaSummary>;
}

export interface MaintenanceCleanupRequest {
  target: CleanupTarget;
  dry_run?: boolean;
}

export interface MaintenanceCleanupResponse {
  target: CleanupTarget;
  dry_run: boolean;
  deleted_file_count: number;
  freed_bytes: number;
  warnings: string[];
}

export interface SupportBundleCreateRequest {
  include_reports?: boolean;
  include_recordings?: boolean;
  include_uploads?: boolean;
  include_runtime_health?: boolean;
  client_snapshot?: JsonRecord;
  client_diagnostics?: JsonRecord[];
}

export interface SupportBundleCreateResponse {
  bundle_id: string;
  filename: string;
  size_bytes: number;
  expires_at: string;
}

export interface UploadResponse {
  audio_id: string;
  stored_path: string;
  sha1: string;
  original_name: string;
}

export interface UploadRequestLookupResponse {
  audio_id: string;
}

export interface AssessmentRequestLookupResponse {
  assessment_id: string;
  status: JobStatus;
  report_id: string | null;
}

export interface AssessmentCreateRequest {
  sharing_fingerprint?: string;
  request_id?: string;
  resume_assessment_id?: string;
  audio_id: string;
  input_method?: "record" | "upload";
  whisper: string;
  provider: string;
  llm_model: string;
  expected_language: string;
  feedback_language: string;
  speaker_id: string;
  task_family: string;
  theme: string;
  target_duration_sec: number;
  target_cefr?: string | null;
  cloud_feedback_consent?: boolean;
  prompt_id?: string;
  prompt_text?: string;
  retry_of_session_id?: string;
  language_profile_key?: string | null;
  label?: string;
  notes?: string;
  llm_base_url?: string;
  llm_api_key?: string;
  openrouter_http_referer?: string;
  openrouter_app_title?: string;
  dry_run?: boolean;
}

export interface AssessmentCreateResponse {
  assessment_id: string;
  status: JobStatus;
}

export interface AssessmentSummary {
  score_overall?: number | null;
  band?: string;
  next_focus?: string;
}

export interface AssessmentStatusResponse {
  assessment_id: string;
  status: JobStatus;
  phase: string;
  progress: number;
  created_at?: string | null;
  updated_at?: string | null;
  phase_started_at?: string | null;
  last_phase?: string | null;
  worker_seen_at?: string | null;
  quiet_warning_after_sec?: number | null;
  error?: ErrorResponse | null;
  report_path?: string | null;
  summary?: AssessmentSummary | null;
  payload?: JsonRecord | null;
}

export interface PracticeContext {
  version: number;
  goal: string | null;
  prompt_id: string;
  prompt_text: string;
  retry_of_session_id: string;
  target_duration_sec: number;
  scoring_version: string;
  scoring_mode?: string;
  analysis_signature?: string;
  provider: string;
  model: string;
  asr_provider: string;
  whisper_model: string;
  dry_run: boolean;
}

export interface HistoryRow {
  feedback_mode?: string;
  eligibility?: { version: number; state: "insufficient_speech" | "content_unverified" | "invalid_content" | "assessable"; reasons: string[]; metrics_reliable: boolean; task_complete: boolean | null };
  content_validity_pass?: boolean | null;
  practice?: PracticeContext | null;
  duration_sec?: number | null;
  word_count?: number | null;
  elapsed_wpm?: number | null;
  pause_count?: number | null;
  pause_total_sec?: number | null;
  timestamp: string;
  session_id: string;
  speaker_id: string;
  learning_language: string;
  theme: string;
  task_family: string;
  overall: number | null;
  wpm: number | null;
  report_path: string;
  requires_human_review: boolean;
  duration_pass: boolean;
  topic_pass: boolean;
  language_pass: boolean;
  min_words_pass: boolean;
  top_priorities: string[];
  grammar_error_categories: string[];
  coherence_issue_categories: string[];
  final_score: number | null;
  band: string;
}

export interface HistoryResponse {
  items: HistoryRow[];
}

export interface HistoryDetailResponse {
  payload: JsonRecord;
}

export interface SampleItem {
  sample_id: string;
  language: string;
  cefr: string;
  title: string;
  path: string;
}

export interface SamplesResponse {
  items: SampleItem[];
}

export interface SharingDestination {
  provider: string; model: string; connection_id: string; host: string; local: boolean; mode: string;
}
export type SharingRoute = {
  reason?: "online_unavailable";
  tutor?: { action: TutorStatus["action"]; reason?: TutorStatus["reason"] };
  version: 1; fingerprint: string; fallback: SharingDestination | null;
} & (
  | { available: true; audio: SharingDestination; analysis: SharingDestination }
  | { available: false; audio: SharingDestination | null; analysis: SharingDestination | null }
);
export interface SharingSelection { provider: string; llm_model: string; llm_base_url?: string; whisper: string; }
