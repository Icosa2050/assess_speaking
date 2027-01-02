import { audioRoute } from "@/lib/setup/transcriptionChoice";
import { INTERNAL_V5 } from "@/lib/navigation";
import { buildApiUrl, desktopSessionHeaders } from "@/lib/runtime/environment";
import { assertAssessmentAgeBeforeMutation, type ReadAssessmentMode } from "@/lib/setup/assessmentAgePolicy";

import type {
  AssessmentCreateRequest,
  SharingRoute, SharingSelection,
  AssessmentCreateResponse,
  AssessmentRequestLookupResponse,
  UploadRequestLookupResponse,
  AssessmentStatusResponse,
  DiagnosticsResponse,
  FeedbackMode,
  ReadinessResponse,
  ErrorCode,
  ErrorResponse,
  FrozenApiRoute,
  HealthResponse,
  HistoryDetailResponse,
  HistoryResponse,
  JsonRecord,
  MaintenanceCleanupRequest,
  MaintenanceCleanupResponse,
  MaintenanceStorageResponse,
  RuntimeConnectionTestRequest,
  RuntimeConnectionTestResponse,
  RuntimeResponse,
  RuntimeSettingsSaveRequest,
  RuntimePreferencesPatchRequest,
  RuntimePreferencesResponse,
  RuntimeSettingsResponse,
  SamplesResponse,
  SupportBundleCreateRequest,
  SupportBundleCreateResponse,
  UploadResponse,
  WhisperModelStatusResponse,
  OllamaModelPullResponse,
} from "./types";

type ClientOptions = {
  baseUrl?: string;
  signal?: AbortSignal;
  timeoutMs?: number;
};

type JsonRequestOptions = ClientOptions & {
  headers?: HeadersInit;
};

const DEFAULT_TIMEOUT_MS = 10_000;
const LONG_RUNNING_TIMEOUT_MS = 30_000;
const UPLOAD_TIMEOUT_MS = 180_000;
// Only a learner action may download the model, including for drafts from older builds.
const assessmentBody = (body: object) => JSON.stringify(INTERNAL_V5 ? { ...body, cached_only: true } : body);
const pathSegment = (value: string): string => encodeURIComponent(value);

const isErrorCode = (value: string): value is ErrorCode =>
  [
    "backend_unavailable",
    "sharing_changed",
    "resume_running",
    "approval_required",
    "price_changed",
    "price_unavailable",
    "recording_too_short",
    "local_provider_not_installed",
    "local_provider_not_running",
    "media_decode_error",
    "missing_whisper_model",
    "validation_error",
    "configuration_error",
    "runtime_error",
    "storage_error",
    "busy",
    "completed",
    "stale_request",
    "download_busy",
    "model_integrity",
    "cancellation_error",
  ].includes(value);

const mergeSignals = (signal: AbortSignal | undefined, timeoutMs: number): AbortSignal => {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);

  controller.signal.addEventListener(
    "abort",
    () => {
      window.clearTimeout(timeoutId);
    },
    { once: true },
  );

  if (signal) {
    if (signal.aborted) {
      controller.abort();
    } else {
      signal.addEventListener("abort", () => controller.abort(), { once: true });
    }
  }

  return controller.signal;
};

const parseErrorResponse = async (response: Response): Promise<ErrorResponse> => {
  let fallbackDetail = `${response.status} ${response.statusText}`.trim();
  let code: ErrorCode = response.status >= 500 ? "runtime_error" : "validation_error";

  try {
    const payload = (await response.json()) as { code?: unknown; detail?: unknown; error?: unknown; message?: unknown };
    const nested = payload?.detail && typeof payload.detail === "object" ? payload.detail
      : payload?.error && typeof payload.error === "object" ? payload.error : payload;
    const error = nested as { code?: unknown; detail?: unknown; message?: unknown; assessment_id?: unknown; provider?: unknown; model?: unknown } | null;
    const detail = typeof error?.detail === "string" ? error.detail
      : typeof error?.message === "string" ? error.message
      : typeof payload?.error === "string" ? payload.error : "";
    if (detail.trim()) fallbackDetail = detail;
    if (typeof error?.code === "string" && isErrorCode(error.code)) {
      code = error.code;
    }
    if (code === "resume_running" && typeof error?.assessment_id === "string") {
      return { code, detail: fallbackDetail, assessment_id: error.assessment_id,
        provider: typeof error.provider === "string" ? error.provider : undefined,
        model: typeof error.model === "string" ? error.model : undefined };
    }
  } catch {
    // Keep the HTTP status fallback.
  }

  return {
    code,
    detail: fallbackDetail,
  };
};

export class ApiClientError extends Error {
  readonly code: ErrorCode;
  readonly detail: string;
  readonly responseStatus: number;
  readonly assessmentId?: string;
  readonly resumeProvider?: string;
  readonly resumeModel?: string;

  constructor(responseStatus: number, error: ErrorResponse) {
    super(error.detail);
    this.name = "ApiClientError";
    this.code = error.code;
    this.detail = error.detail;
    this.responseStatus = responseStatus;
    this.assessmentId = error.assessment_id;
    this.resumeProvider = error.provider;
    this.resumeModel = error.model;
  }
}

const assessmentJson = <T>(route: FrozenApiRoute, init: RequestInit, options: JsonRequestOptions) =>
  requestJson<T>(route, init, INTERNAL_V5
    ? { ...options, headers: { ...options.headers, "X-Vostavo-Audio-Route": audioRoute() } }
    : options);

const requestJson = async <TResponse>(
  route: FrozenApiRoute,
  init: RequestInit,
  options: JsonRequestOptions = {},
): Promise<TResponse> => {
  const signal = mergeSignals(options.signal, options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
  const response = await fetch(buildApiUrl(route, options.baseUrl), {
    ...init,
    headers: {
      Accept: "application/json",
      ...desktopSessionHeaders(options.baseUrl),
      ...options.headers,
    },
    signal,
  });

  if (!response.ok) {
    throw new ApiClientError(response.status, await parseErrorResponse(response));
  }

  return (await response.json()) as TResponse;
};

const requestBlob = async (
  route: FrozenApiRoute,
  init: RequestInit,
  options: ClientOptions = {},
): Promise<Blob> => {
  const signal = mergeSignals(options.signal, options.timeoutMs ?? LONG_RUNNING_TIMEOUT_MS);
  const response = await fetch(buildApiUrl(route, options.baseUrl), {
    ...init,
    headers: { ...desktopSessionHeaders(options.baseUrl), ...init.headers },
    signal,
  });

  if (!response.ok) {
    throw new ApiClientError(response.status, await parseErrorResponse(response));
  }

  return response.blob();
};

export type TakeSharedText = {
  transcript: string; language: string; feedback_language: string; target_cefr: string;
  theme: string; target_duration_sec: number; recent_errors: string[];
};
export type TakeApprovalPreview = {
  status: "approval_required"; route: SharingRoute; fingerprint: string; shared_text: TakeSharedText;
  quote: { max_usd: string | null; recipient: string; status: "verified" | "no_charge" };
};
export type TakePriceUnavailable = {
  status: "price_unavailable"; route: SharingRoute; fingerprint: string; shared_text: TakeSharedText;
  reason: "connect_openrouter" | "review_limit" | "price_unavailable" | "choose_tutor";
};
export type TakePreview = (
  | { status: "running"; assessment_id: string; accepted_at?: string | null; checkedAt?: number; cancel_requested?: boolean }
  | { status: "completed"; report_id: string }
  | { status: "transcribe_first" | "too_short" | "no_speech" | "too_few_words" | "wrong_language" }
  | { status: "blocked"; route: SharingRoute }
  | TakeApprovalPreview
  | TakePriceUnavailable
  | { status: "ready" | "failed" | "interrupted" | "cancelled"; route: SharingRoute; fingerprint: string; error?: string }
  | { status: "storage_error"; error: "storage_error" }
) & { request_id?: string; earlier_unknown?: boolean; can_retry?: boolean; cost_usd?: number | null;
  may_have_charged?: boolean; dispatched_at?: string | null; last_dispatched_at?: string | null;
  earlier?: { status?: "failed" | "cancelled" | "interrupted"; error?: string } };

export type TakeTranscript = {
  started_at?: string;
  status: "idle" | "transcribing" | "stopping" | "cancelled" | "failed" | "model" | "load" | "storage" | "ready" | "no_speech";
  text?: string;
  uncertain?: boolean;
};

export interface RetainedTake {
  id: string;
  duration: number;
  localDate?: string;
  unavailable?: boolean;
  context?: { setup: import("@/lib/state/sessionDraft").SessionDraft; stopReason: string; recordedAt: string };
}

const takeHeaders = { "X-Vostavo-Client": "desktop" };
export const createApiClient = (baseUrl?: string) => ({
  previewTake: (id: string) => requestJson<TakePreview>(`/v1/takes/${pathSegment(id)}/feedback`, {},
    { baseUrl, headers: takeHeaders, timeoutMs: 150_000 }),
  approveTake: async (id: string, preview: TakeApprovalPreview, requestId: string) => {
    await assertAssessmentAgeBeforeMutation(async () => preview.route);
    return requestJson<{ request_id: string; expires_in_sec: number }>(`/v1/takes/${pathSegment(id)}/feedback/approve`, {
      method: "POST", body: JSON.stringify({ request_id: requestId, fingerprint: preview.fingerprint,
        accepted_max_usd: preview.quote.max_usd }),
    }, { baseUrl, headers: { ...takeHeaders, "Content-Type": "application/json" }, timeoutMs: 150_000 });
  },
  analyseTake: async (id: string, preview: TakePreview, mode: ReadAssessmentMode, requestId: string) => {
    if (!("fingerprint" in preview)) return;
    await assertAssessmentAgeBeforeMutation(async () => preview.route, mode);
    if (mode() === "chatgpt_handoff") return;
    return requestJson<AssessmentCreateResponse>(`/v1/takes/${pathSegment(id)}/feedback`, {
      method: "POST", body: JSON.stringify({ request_id: requestId, fingerprint: preview.fingerprint }),
    }, { baseUrl, headers: { ...takeHeaders, "Content-Type": "application/json", "X-Vostavo-Audio-Route": "local" },
      timeoutMs: 150_000 });
  },
  takeTranscript: (id: string, action?: "start" | "cancel") =>
    requestJson<TakeTranscript>(`/v1/takes/${pathSegment(id)}/transcript${action === "cancel" ? "/cancel" : ""}`,
      { method: action ? "POST" : "GET" },
      { baseUrl, headers: { ...takeHeaders, "X-Vostavo-Audio-Route": audioRoute() } }),
  takes: () => requestJson<RetainedTake[]>("/v1/takes", {}, { baseUrl, headers: takeHeaders }),
  verifiedTake: (id: string) => requestJson<RetainedTake>(`/v1/takes/${pathSegment(id)}`, {}, { baseUrl, headers: takeHeaders }),
  takeAudio: (id: string) => requestBlob(`/v1/takes/${pathSegment(id)}/audio`, { headers: takeHeaders }, { baseUrl }),
  deleteTake: (id: string) => requestJson(`/v1/takes/${pathSegment(id)}`, { method: "DELETE" }, { baseUrl, headers: takeHeaders }),
  saveTake(id: string, context: string, file: File) {
    const body = new FormData();
    body.append("context", context);
    body.append("file", file);
    return requestJson<RetainedTake>(`/v1/takes/${pathSegment(id)}`, { method: "PUT", body },
      { baseUrl, headers: takeHeaders, timeoutMs: UPLOAD_TIMEOUT_MS });
  },
  getUploadByRequest: (requestId: string, take: { sha256: string; originalName: string }, options?: ClientOptions) =>
    requestJson<UploadRequestLookupResponse>(`/v1/uploads/by-request/${pathSegment(requestId)}?${new URLSearchParams({ sha256: take.sha256, original_name: take.originalName })}`, { method: "GET" }, { ...options, baseUrl }),
  getAssessmentByRequest: (requestId: string, identity: { audioId: string; speakerId: string; sharingFingerprint: string }, options?: ClientOptions) =>
    requestJson<AssessmentRequestLookupResponse>(`/v1/assessments/by-request/${pathSegment(requestId)}?${new URLSearchParams({ audio_id: identity.audioId, speaker_id: identity.speakerId, sharing_fingerprint: identity.sharingFingerprint })}`, { method: "GET" }, { ...options, baseUrl }),
  getHistoryResumeByRequest: (sessionId: string, requestId: string, sharingFingerprint: string, options?: ClientOptions) =>
    requestJson<AssessmentRequestLookupResponse>(`/v1/history/${pathSegment(sessionId)}/resume-request/${pathSegment(requestId)}?${new URLSearchParams({ sharing_fingerprint: sharingFingerprint })}`, { method: "GET" }, { ...options, baseUrl }),
  getUploadLimits: (options?: ClientOptions) =>
    requestJson<{ max_bytes: number; available_bytes: number }>(
      "/v1/uploads/limits", { method: "GET" }, { ...options, baseUrl },
    ),
  getHealth: (options?: ClientOptions) =>
    requestJson<HealthResponse>("/v1/health", { method: "GET" }, { ...options, baseUrl }),

  getDiagnostics: (options?: ClientOptions) =>
    requestJson<DiagnosticsResponse>("/v1/diagnostics", { method: "GET" }, { ...options, baseUrl }),
  getReadiness: (options?: ClientOptions, feedbackMode?: FeedbackMode) =>
    requestJson<ReadinessResponse>(
      feedbackMode === undefined ? "/v1/readiness" : `/v1/readiness?feedback_mode=${feedbackMode}`,
      { method: "GET" },
      { ...options, baseUrl },
    ),

  getRuntime: (options?: ClientOptions) =>
    requestJson<RuntimeResponse>("/v1/runtime", { method: "GET" }, { ...options, baseUrl }),

  getRuntimeSettings: (options?: ClientOptions) =>
    requestJson<RuntimeSettingsResponse>(
      "/v1/runtime/settings",
      { method: "GET" },
      { ...options, baseUrl },
    ),

  putRuntimeSettings: (
    request: RuntimeSettingsSaveRequest,
    options?: ClientOptions,
  ) =>
    requestJson<RuntimeSettingsResponse>(
      "/v1/runtime/settings",
      {
        method: "PUT",
        body: JSON.stringify(request),
      },
      {
        ...options,
        baseUrl,
        timeoutMs: options?.timeoutMs ?? LONG_RUNNING_TIMEOUT_MS,
        headers: {
          "Content-Type": "application/json",
        },
      },
    ),

  patchRuntimePreferences: (request: RuntimePreferencesPatchRequest, options?: ClientOptions) =>
    requestJson<RuntimePreferencesResponse>(
      "/v1/runtime/preferences",
      { method: "PATCH", body: JSON.stringify(request) },
      { ...options, baseUrl, headers: { "Content-Type": "application/json" } },
    ),

  postRuntimeSettingsTestConnection: (
    request: RuntimeConnectionTestRequest,
    options?: ClientOptions,
  ) =>
    requestJson<RuntimeConnectionTestResponse>(
      "/v1/runtime/settings/test-connection",
      {
        method: "POST",
        body: JSON.stringify(request),
      },
      {
        ...options,
        baseUrl,
        timeoutMs: options?.timeoutMs ?? (["chatgpt", "xai", "groq", "openrouter"].includes(request.connection.provider_choice) ? 150_000 : LONG_RUNNING_TIMEOUT_MS),
        headers: {
          "Content-Type": "application/json",
        },
      },
    ),

  retryKeyCleanup: (options?: ClientOptions) =>
    requestJson<RuntimeSettingsResponse>(
      "/v1/runtime/settings/retry-key-cleanup", { method: "POST" }, { ...options, baseUrl },
    ),

  postRuntimeSettingsSetDefault: (connectionId: string, options?: ClientOptions) =>
    requestJson<RuntimeSettingsResponse>(
      `/v1/runtime/settings/connections/${pathSegment(connectionId)}/default`,
      { method: "POST" },
      { ...options, baseUrl, timeoutMs: options?.timeoutMs ?? LONG_RUNNING_TIMEOUT_MS },
    ),

  deleteRuntimeSettingsConnection: (connectionId: string, options?: ClientOptions) =>
    requestJson<RuntimeSettingsResponse>(
      `/v1/runtime/settings/connections/${pathSegment(connectionId)}`,
      { method: "DELETE" },
      { ...options, baseUrl, timeoutMs: options?.timeoutMs ?? LONG_RUNNING_TIMEOUT_MS },
    ),

  getWhisperModelStatus: (modelSize: string, options?: ClientOptions) =>
    requestJson<WhisperModelStatusResponse>(
      `/v1/runtime/whisper-models/${pathSegment(modelSize)}`,
      { method: "GET" },
      { ...options, baseUrl },
    ),

  postWhisperModelDownload: (modelSize: string, options?: ClientOptions) =>
    requestJson<WhisperModelStatusResponse>(
      `/v1/runtime/whisper-models/${pathSegment(modelSize)}/download`,
      { method: "POST" },
      // Returns as soon as the backend has started (or joined) the background job;
      // progress is polled through getWhisperModelStatus.
      { ...options, baseUrl },
    ),

  controlWhisperDownload: (model: string, action: "download" | "cancel") =>
    requestJson<WhisperModelStatusResponse>(
      `/v1/runtime/whisper-models/${pathSegment(model)}/${action === "download" ? "download?cancellable=true" : "cancel"}`,
      { method: "POST" }, { baseUrl },
    ),

  getOllamaModelPullStatus: (options?: ClientOptions) =>
    requestJson<OllamaModelPullResponse>("/v1/runtime/ollama-model", { method: "GET" }, { ...options, baseUrl }),

  postOllamaModelPull: (options?: ClientOptions) =>
    requestJson<OllamaModelPullResponse>("/v1/runtime/ollama-model/pull", { method: "POST" }, { ...options, baseUrl }),

  uploadAudio: (file: File, options?: ClientOptions & { filename?: string; requestId?: string; onProgress?: (percent: number) => void }) => {
    const formData = new FormData();
    formData.append("file", file, options?.filename || file.name || "audio.wav");

    if (options?.onProgress) {
      return new Promise<UploadResponse>((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        const abort = () => xhr.abort();
        const cleanup = () => options.signal?.removeEventListener("abort", abort);
        xhr.open("POST", buildApiUrl("/v1/uploads", baseUrl));
        xhr.timeout = options.timeoutMs ?? UPLOAD_TIMEOUT_MS;
        xhr.setRequestHeader("Accept", "application/json");
        if (options.requestId) xhr.setRequestHeader("X-Upload-Request-Id", options.requestId);
        Object.entries(desktopSessionHeaders(baseUrl)).forEach(([key, value]) => xhr.setRequestHeader(key, value));
        xhr.upload.onprogress = (event) => {
          if (event.lengthComputable) options.onProgress?.(Math.round(event.loaded / event.total * 100));
        };
        xhr.onload = async () => {
          cleanup();
          try {
            if (xhr.status < 200 || xhr.status >= 300) {
              reject(new ApiClientError(xhr.status, await parseErrorResponse(new Response(xhr.responseText, { status: xhr.status, statusText: xhr.statusText }))));
              return;
            }
            resolve(JSON.parse(xhr.responseText) as UploadResponse);
          }
          catch { reject(new DOMException("The upload response could not be read.", "NetworkError")); }
        };
        xhr.onerror = () => { cleanup(); reject(new DOMException("Upload connection lost.", "NetworkError")); };
        xhr.ontimeout = () => { cleanup(); reject(new DOMException("Upload timed out.", "TimeoutError")); };
        xhr.onabort = () => { cleanup(); reject(new DOMException("Upload cancelled", "AbortError")); };
        if (options.signal?.aborted) { reject(new DOMException("Upload cancelled", "AbortError")); return; }
        options.signal?.addEventListener("abort", abort, { once: true });
        xhr.send(formData);
      });
    }

    return requestJson<UploadResponse>(
      "/v1/uploads",
      {
        method: "POST",
        body: formData,
      },
      {
        ...options,
        baseUrl,
        headers: options?.requestId ? { "X-Upload-Request-Id": options.requestId } : undefined,
        timeoutMs: options?.timeoutMs ?? UPLOAD_TIMEOUT_MS,
      },
    );
  },

  createAssessment: async (request: AssessmentCreateRequest, { getFeedbackMode, ...options }: ClientOptions & { getFeedbackMode?: ReadAssessmentMode } = {}) => {
    await assertAssessmentAgeBeforeMutation(() => assessmentJson<SharingRoute>("/v1/assessment-route", {
      method: "POST", body: JSON.stringify({ provider: request.provider, llm_model: request.llm_model,
        llm_base_url: request.llm_base_url, whisper: request.whisper }),
    }, { baseUrl, headers: { "Content-Type": "application/json" } }), getFeedbackMode);
    return assessmentJson<AssessmentCreateResponse>(
      "/v1/assessments",
      {
        method: "POST",
        body: assessmentBody(request),
      },
      {
        ...options,
        baseUrl,
        headers: {
          "Content-Type": "application/json",
        },
      },
    );
  },

  getAssessmentStatus: (assessmentId: string, options?: ClientOptions) =>
    requestJson<AssessmentStatusResponse>(
      `/v1/assessments/${pathSegment(assessmentId)}`,
      { method: "GET" },
      { ...options, baseUrl },
    ),

  getSharingRoute: (selection?: SharingSelection): Promise<SharingRoute> => assessmentJson<SharingRoute>(
    selection ? "/v1/assessment-route" : "/v1/runtime/sharing", { method: selection ? "POST" : "GET", ...(selection ? {body: JSON.stringify(selection)} : {}) }, {baseUrl, headers: {"Content-Type": "application/json"}},
  ),
  getResumeSharingRoute: (sessionId: string): Promise<SharingRoute> => assessmentJson<SharingRoute>(`/v1/history/${pathSegment(sessionId)}/resume-route`, {method: "GET"}, {baseUrl}),

  resumeHistory: async (id: string, requestId: string, sharingFingerprint: string, cloudFeedbackConsent = false, getFeedbackMode?: ReadAssessmentMode): Promise<AssessmentCreateResponse> => {
    await assertAssessmentAgeBeforeMutation(() => assessmentJson<SharingRoute>(`/v1/history/${pathSegment(id)}/resume-route`, { method: "GET" }, { baseUrl }), getFeedbackMode);
    return assessmentJson<AssessmentCreateResponse>(
    `/v1/history/${pathSegment(id)}/resume`, {method: "POST", body: assessmentBody({request_id: requestId, sharing_fingerprint: sharingFingerprint, cloud_feedback_consent: cloudFeedbackConsent})},
    {baseUrl, headers: {"Content-Type": "application/json"}},
    );
  },
  resumeAssessment: async (id: string, requestId: string, sharingFingerprint: string, cloudFeedbackConsent = false, getFeedbackMode?: ReadAssessmentMode): Promise<AssessmentCreateResponse> => {
    await assertAssessmentAgeBeforeMutation(() => assessmentJson<SharingRoute>(`/v1/assessments/${pathSegment(id)}/resume-route`, { method: "GET" }, { baseUrl }), getFeedbackMode);
    return assessmentJson<AssessmentCreateResponse>(
    `/v1/assessments/${pathSegment(id)}/resume`, {method: "POST", body: assessmentBody({request_id: requestId, sharing_fingerprint: sharingFingerprint, cloud_feedback_consent: cloudFeedbackConsent})},
    {baseUrl, headers: {"Content-Type": "application/json"}},
    );
  },
  cancelAssessment: (assessmentId: string, options?: ClientOptions) =>
    requestJson<AssessmentStatusResponse>(
      `/v1/assessments/${pathSegment(assessmentId)}/cancel`,
      { method: "POST" },
      { ...options, baseUrl },
    ),

  getHistory: (options?: ClientOptions) =>
    requestJson<HistoryResponse>("/v1/history", { method: "GET" }, { ...options, baseUrl }),

  getHistoryDetail: (sessionId: string, options?: ClientOptions) =>
    requestJson<HistoryDetailResponse>(
      `/v1/history/${pathSegment(sessionId)}`,
      { method: "GET" },
      { ...options, baseUrl },
    ),

  getSamples: (options?: ClientOptions) =>
    requestJson<SamplesResponse>("/v1/samples", { method: "GET" }, { ...options, baseUrl }),

  getMaintenanceStorage: (options?: ClientOptions) =>
    requestJson<MaintenanceStorageResponse>(
      "/v1/maintenance/storage",
      { method: "GET" },
      { ...options, baseUrl },
    ),

  postMaintenanceCleanup: (request: MaintenanceCleanupRequest, options?: ClientOptions) =>
    requestJson<MaintenanceCleanupResponse>(
      "/v1/maintenance/cleanup",
      {
        method: "POST",
        body: JSON.stringify(request),
      },
      {
        ...options,
        baseUrl,
        timeoutMs: options?.timeoutMs ?? LONG_RUNNING_TIMEOUT_MS,
        headers: {
          "Content-Type": "application/json",
        },
      },
    ),

  createSupportBundle: (request: SupportBundleCreateRequest, options?: ClientOptions) =>
    requestJson<SupportBundleCreateResponse>(
      "/v1/support-bundles",
      {
        method: "POST",
        body: JSON.stringify(request),
      },
      {
        ...options,
        baseUrl,
        timeoutMs: options?.timeoutMs ?? LONG_RUNNING_TIMEOUT_MS,
        headers: {
          "Content-Type": "application/json",
        },
      },
    ),

  downloadSupportBundle: (bundleId: string, options?: ClientOptions) =>
    requestBlob(
      `/v1/support-bundles/${pathSegment(bundleId)}`,
      { method: "GET" },
      {
        ...options,
        baseUrl,
        timeoutMs: options?.timeoutMs ?? LONG_RUNNING_TIMEOUT_MS,
      },
    ),
});

export type ApiClient = ReturnType<typeof createApiClient>;

export const apiClient = createApiClient();

export const toHistoryPayload = (response: HistoryDetailResponse): JsonRecord => response.payload;
