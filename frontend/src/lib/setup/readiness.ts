import type { ReadinessCheck, ReadinessResponse, SharingRoute, TutorStatus } from "@/lib/api/types";
import type { MicrophoneStatus } from "./microphone";

export const otherAccountNotice = (connected: string, active: string) =>
  connected.trim() === active.trim() ? "tutor_access.other_active_same_label" : "tutor_access.other_active";

export type SetupReadinessStatus = "loading" | "ready" | "setup" | "unavailable";
export type SetupReadinessKey = ReadinessCheck["key"] | "microphone" | "sample_check";

export type SetupReadinessRow = {
  actionKey: string;
  backendReady?: boolean;
  blocking?: boolean;
  detailKey: string;
  disabled: boolean;
  key: SetupReadinessKey;
  rescueKey?: string;
  address?: string;
  model?: string;
  localProvider?: "ollama" | "lmstudio";
  reason?: ReadinessCheck["reason"];
  status: SetupReadinessStatus;
  titleKey: string;
};

export type SetupReadinessInput = {
  readiness?: ReadinessResponse & { tutorRefresh?: "loading" | "unavailable" };
  readinessError?: boolean;
  readinessPending?: boolean;
  speechDownloadActive?: boolean;
  microphoneStatus?: MicrophoneStatus;
  microphoneSetupPassed?: boolean;
};

export const readinessRowDetail = (
  row: SetupReadinessRow,
  translate: (key: string, vars?: Record<string, string | number>) => string,
): string => translate(row.detailKey, {
  address: row.address || translate("first_run.configured_address"),
  model: row.model || translate("first_run.selected_model"),
});

// Both entry screens send the learner to the same part of Setup. Older
// backends supply only the checklist reason.
export function tutorRepair(rows: SetupReadinessRow[], tutor?: ReadinessResponse["tutor"]) {
  // A recording prerequisite needs the full checklist before Tutor repair.
  if (rows.some(row => row.key !== "ai_tutor" && row.blocking && row.status !== "ready")) return;
  const row = rows.find(item => item.key === "ai_tutor");
  if (!row?.blocking || row.status !== "setup" || row.localProvider) return;
  return tutorRepairTarget(tutor, row.reason);
}

// Older sharing summaries can have the repair action alone.
const tutorReason = (tutor: SharingRoute["tutor"]) =>
  tutor?.reason ?? (tutor?.action === "review_limit" ? "spending_limit" : undefined);

export function tutorRepairTarget(tutor: SharingRoute["tutor"],
  reason: TutorStatus["reason"] | ReadinessCheck["reason"] | undefined = tutorReason(tutor)) {
  const cloud = "/runtime-setup#runtime-setup-cloud";
  const editor = "/runtime-setup#runtime-setup-connection";
  if (reason === "spending_limit") return { to: cloud, label: "tutor_access.review_limit" };
  if (tutor?.action === "choose_access") return { to: cloud, label: "tutor_access.setup_feedback" };
  if (reason === "test_failed") return { to: editor, label: "runtime_setup.test_connection" };
  if (reason === "credential_missing" && tutor) return tutor.action === "sign_in"
    ? { to: "/runtime-setup", label: "tutor_access.setup_feedback" }
    : { to: editor, label: "tutor_access.manual_key_action" };
  if (tutor?.action === "edit_connection") return { to: editor, label: "tutor_access.check_setup" };
}

export type SetupReadinessActionTarget =
  | { kind: "route"; value: "/session-setup" }
  | { kind: "section"; value: "runtime-setup-connection" | "runtime-setup-whisper" | "runtime-setup-microphone" }
  | { kind: "refresh" };

const backendKeys: ReadinessCheck["key"][] = [
  "speech_recognition", "ai_tutor", "media_decoder", "storage",
];

export const isCoreSetupReadinessKey = (key: SetupReadinessKey): boolean => key !== "sample_check";
export const isBlockingSetupReadinessRow = (row: SetupReadinessRow): boolean => row.blocking !== false;
export const canContinueWithCheck = (status: SetupReadinessStatus): boolean => status === "ready";

// The recording page performs its own microphone test. Backend prerequisites
// must already be available before entering it.
export const canEnterSpeak = (rows: SetupReadinessRow[]): boolean =>
  backendKeys.every((key) => rows.some((row) => row.key === key && row.backendReady === true &&
    (!row.blocking || canContinueWithCheck(row.status))));

export const canRecord = (rows: SetupReadinessRow[]): boolean =>
  canEnterSpeak(rows) && rows.some((row) => row.key === "microphone" && canContinueWithCheck(row.status));

export const resolveSetupReadinessAction = (key: SetupReadinessKey): SetupReadinessActionTarget => {
  if (key === "speech_recognition") return { kind: "section", value: "runtime-setup-whisper" };
  if (key === "ai_tutor") return { kind: "section", value: "runtime-setup-connection" };
  if (key === "microphone") return { kind: "section", value: "runtime-setup-microphone" };
  if (key === "media_decoder" || key === "storage") return { kind: "refresh" };
  return { kind: "route", value: "/session-setup" };
};

const reasonCopy: Record<ReadinessCheck["reason"], { detail: string; rescue?: string }> = {
  available: { detail: "" },
  practice_only: { detail: "runtime_setup.setup_guide_ai_practice_only" },
  spending_limit: { detail: "tutor_access.limit_blocked", rescue: "tutor_access.review_limit" },
  test_failed: { detail: "settings.status_test_failed", rescue: "runtime_setup.test_connection" },
  not_configured: { detail: "first_run.readiness_not_configured", rescue: "first_run.readiness_configure" },
  credential_missing: { detail: "first_run.readiness_credential_missing", rescue: "first_run.readiness_add_credential" },
  local_service_unreachable: { detail: "first_run.readiness_service_unreachable", rescue: "first_run.readiness_start_service" },
  local_service_not_running: { detail: "first_run.readiness_service_unreachable" },
  local_service_timeout: { detail: "first_run.readiness_service_unreachable" },
  local_service_http_error: { detail: "first_run.readiness_service_unreachable" },
  local_service_unexpected_answer: { detail: "first_run.readiness_service_unreachable" },
  model_not_selected: { detail: "first_run.readiness_model_not_selected", rescue: "first_run.readiness_select_model" },
  model_not_cached: { detail: "first_run.readiness_model_not_cached", rescue: "first_run.readiness_download_model" },
  model_unavailable: { detail: "first_run.readiness_model_unavailable", rescue: "first_run.readiness_select_model" },
  media_decoder_missing: { detail: "first_run.readiness_media_missing", rescue: "first_run.readiness_install_media" },
  storage_not_writable: { detail: "first_run.readiness_storage_unwritable", rescue: "first_run.readiness_fix_storage" },
};

export function tutorDetailKey(tutor: SharingRoute["tutor"]) {
  const reason = tutorReason(tutor);
  if (reason === "access_missing") return "tutor_access.missing_choice";
  if (reason === "credential_missing" && tutor?.action === "sign_in") return "tutor_access.missing_key";
  if (reason && reason !== "ready" && reason !== "connection_missing" && reason !== "route_disabled")
    return reasonCopy[reason]?.detail;
}

const rowMeta: Record<ReadinessCheck["key"], { title: string; ready: string; action: string }> = {
  speech_recognition: {
    title: "runtime_setup.setup_guide_speech_title",
    ready: "runtime_setup.setup_guide_speech_ready",
    action: "runtime_setup.setup_guide_download_model",
  },
  ai_tutor: {
    title: "runtime_setup.setup_guide_ai_title",
    ready: "runtime_setup.setup_guide_ai_ready",
    action: "runtime_setup.setup_guide_connect_ai",
  },
  media_decoder: {
    title: "first_run.readiness_media_title",
    ready: "first_run.readiness_media_ready",
    action: "first_run.check_readiness",
  },
  storage: {
    title: "first_run.readiness_storage_title",
    ready: "first_run.readiness_storage_ready",
    action: "first_run.check_readiness",
  },
};

export const buildSetupReadinessRows = ({
  readiness,
  readinessError = false,
  readinessPending = false,
  speechDownloadActive = false,
  microphoneStatus = "unknown",
  microphoneSetupPassed = false,
}: SetupReadinessInput): SetupReadinessRow[] => {
  const checks = new Map(readiness?.checks.map((check) => [check.key, check]));
  const backendReady = readiness?.ready === true && readiness.checks.every((check) =>
    !check.blocking || check.state === "available");
  const backendRows: SetupReadinessRow[] = backendKeys.map((key) => {
    const check = checks.get(key);
    const meta = rowMeta[key];
    const cloudSpeech = key === "speech_recognition" && check?.detail_args.provider === "groq";
    const downloadingSpeech = key === "speech_recognition" && !cloudSpeech && speechDownloadActive;
    const tutorRefresh = key === "ai_tutor" ? readiness?.tutorRefresh : undefined;
    const status: SetupReadinessStatus = tutorRefresh ?? (downloadingSpeech ? "setup" : !readiness && readinessPending ? "loading"
      : !readiness && readinessError ? "unavailable"
        : check?.state === "available" ? "ready" : "setup");
    const copy = check ? reasonCopy[check.reason] : undefined;
    const tutor = key === "ai_tutor" ? readiness?.tutor : undefined;
    const localProvider = key === "ai_tutor" && check?.reason !== "test_failed" && check?.detail_args.connection_scope === "local" && ["ollama", "lmstudio"].includes(check?.detail_args.provider || "")
      ? check?.detail_args.provider as "ollama" | "lmstudio" : undefined;
    const localFailure = localProvider && check?.reason.startsWith("local_service_");
    const localModelIssue = localProvider && (check?.reason === "model_not_selected" || check?.reason === "model_unavailable");
    const practiceOnly = key === "ai_tutor" && check?.detail_args.provider === "chatgpt_handoff";
    return {
      key, status,
      address: localProvider ? check?.detail_args.address : undefined,
      model: localProvider ? check?.detail_args.model : undefined,
      localProvider, reason: check?.reason,
      backendReady: downloadingSpeech ? false : backendReady, blocking: tutorRefresh ? false : check?.blocking ?? true,
      titleKey: meta.title,
      detailKey: downloadingSpeech ? "runtime_setup.whisper_downloading" : practiceOnly ? "runtime_setup.setup_guide_ai_practice_only" : status === "ready" ? cloudSpeech ? "first_run.cloud_speech_ready" : meta.ready : status === "loading"
        ? "runtime_setup.setup_guide_loading" : status === "unavailable"
          ? "first_run.readiness_backend_unavailable" : localFailure
            ? `first_run.readiness_${localProvider}_${check?.reason === "local_service_unreachable" ? "not_running" : check?.reason.replace("local_service_", "")}`
            : localModelIssue ? `first_run.readiness_${localProvider}_${check?.reason}`
            : cloudSpeech ? "first_run.cloud_speech_missing" : tutorDetailKey(tutor) || copy?.detail || "first_run.readiness_not_configured",
      rescueKey: downloadingSpeech ? undefined : status === "setup" ? (localFailure || localModelIssue) ? undefined : cloudSpeech
        ? "first_run.rescue_cloud_speech" : copy?.rescue || "first_run.readiness_configure"
        : status === "unavailable" ? "first_run.readiness_retry_backend" : undefined,
      actionKey: tutorRefresh === "unavailable" ? "first_run.check_readiness"
        : check?.reason === "spending_limit" ? "tutor_access.review_limit" : cloudSpeech ? status === "ready"
        ? "first_run.readiness_manage_cloud_speech" : "first_run.readiness_configure_cloud_speech" : meta.action,
      disabled: status === "loading" || downloadingSpeech,
    };
  });
  const microphoneReadiness: SetupReadinessStatus = microphoneSetupPassed && microphoneStatus === "ready"
    ? "ready" : ["unknown", "needs_review", "ready"].includes(microphoneStatus) ? "setup" : "unavailable";
  const microphoneRow: SetupReadinessRow = {
    key: "microphone", status: microphoneReadiness,
    titleKey: "runtime_setup.setup_guide_microphone_title",
    detailKey: microphoneReadiness === "ready" ? "runtime_setup.setup_guide_microphone_ready" : "runtime_setup.setup_guide_microphone_setup",
    rescueKey: microphoneReadiness === "unavailable" ? "first_run.rescue_microphone" : undefined,
    actionKey: "runtime_setup.setup_guide_check_microphone", disabled: false,
  };
  const requiredRows = [...backendRows, microphoneRow];
  const sampleReady = canRecord(requiredRows);
  const sampleLoading = !readiness && readinessPending;
  return [...requiredRows, {
    key: "sample_check", status: sampleLoading ? "loading" : sampleReady ? "ready" : "setup",
    titleKey: "runtime_setup.setup_guide_sample_title",
    detailKey: sampleLoading ? "runtime_setup.setup_guide_loading"
      : sampleReady ? checks.get("ai_tutor")?.detail_args.provider === "chatgpt_handoff"
        ? "runtime_setup.setup_guide_sample_practice_only" : "runtime_setup.setup_guide_sample_ready"
        : "runtime_setup.setup_guide_sample_blocked",
    actionKey: "runtime_setup.setup_guide_run_sample", disabled: !sampleReady,
  }];
};
