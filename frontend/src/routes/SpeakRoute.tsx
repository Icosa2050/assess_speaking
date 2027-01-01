import { TranscriptionChoice } from "@/components/task/TranscriptionChoice";
import { useHideMenu, useTakeGuard } from "@/lib/setup/useTakeGuard";
import { CloudConsentDetails, rememberedCloudConsent, rememberCloudConsent, requiresCloudConsent, requiresFreshTutorConsent, tutorMayBillFromReceipt, useSharingRoute, SharingSummary } from "@/lib/setup/sharing";
import { useEffect, useMemo, useRef, useState } from "react";
import { forgetInlineCheck } from "@/lib/setup/microphoneCheck";
import { INTERNAL_V5 } from "@/lib/navigation";
import { TaskMicrophone, useMicCue, type MicStep } from "@/components/speak/TaskMicrophone";
import { Link, Navigate, useLocation, useNavigationType, useNavigate } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { AssessmentStatusPanel } from "@/components/speak/AssessmentStatusPanel";
import { SaveTake, type PendingTake } from "@/components/speak/SavedTake";
import { RecorderPanel } from "@/components/speak/RecorderPanel";
import { SpeakStatusRail, type SpeakConfidencePhase } from "@/components/speak/SpeakStatusRail";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { Field } from "@/components/ui/Field";
import { apiClient, ApiClientError } from "@/lib/api/client";
import { assessmentErrorDetail } from "@/lib/api/assessmentError";
import { readDesktopRuntimeBridge, type DraftSubmission } from "@/lib/runtime/desktopBridge";
import type {
  AssessmentCreateRequest,
  AssessmentStatusResponse,
  ErrorResponse,
  RuntimeResponse,
  RuntimeSettingsConnection,
  RuntimeSettingsResponse,
} from "@/lib/api/types";
import { createTranslator } from "@/lib/i18n";
import { MIN_REVIEW_SECONDS, isReviewableTake } from "@/lib/recordingPolicy";
import { capturedAudioSeconds } from "@/lib/setup/audioCapture";
import { readAgeBand } from "@/lib/setup/ageGate";
import { AssessmentAgeError, assessmentFeedbackRestriction } from "@/lib/setup/assessmentAgePolicy";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { DraftStoreError, draftStoreErrorKey, normalizeTakeMime, sameDraftAttempt, withTakeExtension } from "@/lib/state/draftStore";
import { sha256File } from "@/lib/state/sha256Stream";
import { clearPendingSubmission, digestText, pendingSubmissionKey, readPendingSubmission, writePendingSubmission, type PendingSubmission } from "@/lib/state/pendingSubmission";
import { hasFirstTakeMilestone, recordFirstTakeMilestone } from "@/lib/history/firstTakeMilestone";
import { StatusBanner } from "@/components/ui/StatusBanner";
import { safeSubmissionBody } from "@/lib/setup/submissionReceipt";
import { LocalProviderRecovery } from "@/components/setup/LocalProviderRecovery";
import { pollingIntervals, queryKeys } from "@/lib/query/queryClient";
import { buildSetupReadinessRows, canEnterSpeak, isBlockingSetupReadinessRow, readinessRowDetail } from "@/lib/setup/readiness";
import { useReadiness } from "@/lib/setup/useReadiness";
import { LOCAL_WHISPER_MODEL } from "@/lib/setup/useWhisperModelDownload";
import {
  selectAssessmentLifecycleState,
  selectCanSubmitAssessment,
  useAppStore, useAssessmentMode,
} from "@/lib/state/appStore";
import {
  hasSetupDraft,
  hasRecordingAttachment,
  type RecordingInputMethod,
} from "@/lib/state/sessionDraft";


const isIndeterminateAssessmentResponse = (error: unknown): boolean =>
  error instanceof TypeError ||
  (error instanceof DOMException && ["AbortError", "NetworkError", "TimeoutError"].includes(error.name));

const emptyReceipt = (uploadRequestId: string): DraftSubmission => ({ uploadRequestId, audioId: "",
  assessmentRequestId: "", assessmentId: "", requestFingerprint: "", frozenRequestBody: "", lastConfirmedPhase: "none" });
const isAbsentRequest = (error: unknown): boolean => error instanceof ApiClientError && error.responseStatus === 404;
class TakeChangedDuringSubmit extends Error {}

const cardStyle = {
  display: "grid",
  gap: "0.875rem",
  padding: "1.25rem",
  border: "1px solid var(--color-border-decorative)",
  borderRadius: "8px",
  backgroundColor: "var(--color-surface)",
  boxShadow: "0 18px 40px var(--color-shadow-ambient)",
} as const;

const phaseMessage = (
  translate: ReturnType<typeof createTranslator>,
  phase: string,
  lifecycleState: string,
): string => {
  if (!phase) {
    return "";
  }

  const translated = translate(`speak.job_phase_${phase}`);
  const resolvedPhase = translated.startsWith("[") ? phase.replaceAll("_", " ") : translated;
  if (lifecycleState === "failed" || lifecycleState === "cancelled") {
    return ["failed", "cancelled", "done"].includes(phase) ? "" : translate("speak.wait_stopped_phase", { phase: resolvedPhase });
  }
  return translate("speak.job_phase", { phase: resolvedPhase });
};

const selectRuntimeSettingsConnection = (
  settings: RuntimeSettingsResponse | undefined,
): RuntimeSettingsConnection | null => {
  if (!settings) {
    return null;
  }
  const connections = settings.connections ?? [];
  return (
    connections.find((connection) => connection.connection_id === settings.active_connection_id) ??
    connections.find((connection) => connection.is_default) ??
    null
  );
};

const buildStatusMessage = ({
  hasAttachment,
  hasMissingAttachment,
  lifecycleState,
  provider,
  requiresApiKey,
  manualHandoff,
  model,
  errorMessage,
  paidTutorCancelled,
  jobPhase,
  translate,
}: {
  errorMessage: string;
  paidTutorCancelled?: boolean;
  jobPhase: string;
  hasAttachment: boolean;
  hasMissingAttachment: boolean;
  lifecycleState: string;
  model: string;
  provider: string;
  requiresApiKey: boolean;
  manualHandoff: boolean;
  translate: ReturnType<typeof createTranslator>;
}): string => {
  if (lifecycleState === "queued") {
    if (manualHandoff) return translate("speak.job_status_queued");
    return translate("speak.job_status_queued_provider", { provider, model });
  }

  if (lifecycleState === "running") {
    if (manualHandoff) return translate("speak.job_status_running");
    return translate(
      requiresApiKey ? "speak.job_status_running_remote_provider" : "speak.job_status_running_local_provider",
      { provider, model },
    );
  }

  if (lifecycleState === "failed" && errorMessage) {
    return translate("speak.assessment_error", { detail: errorMessage });
  }

  if (lifecycleState === "cancelled") {
    if (["queued", "analyzing_audio", "transcribing", "upload"].includes(jobPhase)) {
      return translate("speak.job_status_cancelled");
    }
    return translate(paidTutorCancelled === undefined ? "speak.job_status_cancelled_unknown"
      : paidTutorCancelled ? "speak.job_status_cancelled_paid" : "speak.job_status_cancelled");
  }

  if (hasMissingAttachment) {
    return translate("speak.status_missing_file");
  }

  if (hasAttachment) {
    return translate("speak.status_ready");
  }

  return translate("speak.status_idle");
};

const toReviewState = (
  response: AssessmentStatusResponse,
): {
  band: string;
  payload: Record<string, unknown>;
  reportId: string;
  scoreOverall: number | null;
  summary: string;
  transcript: string;
} => {
  const payload = (response.payload ?? {}) as Record<string, unknown>;
  const report = (payload.report ?? {}) as Record<string, unknown>;
  const transcriptPayload = (report.transcript ?? {}) as Record<string, unknown>;
  const summaryPayload = (report.coaching ?? {}) as Record<string, unknown>;

  return {
    band: response.summary?.band ?? String(report.band ?? ""),
    payload,
    reportId: typeof report.session_id === "string" && report.session_id
      ? report.session_id : response.report_path ?? response.assessment_id,
    scoreOverall: response.summary?.score_overall ?? null,
    summary: String(response.summary?.next_focus ?? summaryPayload.coach_summary ?? ""),
    transcript: String(transcriptPayload.text ?? report.transcript ?? ""),
  };
};

class LocalizedFlowError extends Error {
  constructor(readonly key: string) { super(key); }
}

const flowErrorText = (error: unknown, translate: ReturnType<typeof createTranslator>, phase: "upload" | "assessment" = "assessment", provider = ""): string => {
  if (error instanceof DraftStoreError) return translate(draftStoreErrorKey(error.kind));
  if (error instanceof LocalizedFlowError) return translate(error.key);
  if (error instanceof ApiClientError) return error.code === "sharing_changed"
    ? translate("sharing.changed") : assessmentErrorDetail(error, translate, provider);
  if (error instanceof DOMException) {
    if (error.name === "AbortError") return translate(phase === "upload" ? "speak.upload_cancelled" : "speak.request_timeout_error");
    if (error.name === "NetworkError") return translate(phase === "upload" ? "speak.upload_connection_lost" : "speak.network_error");
    if (error.name === "TimeoutError") return translate(phase === "upload" ? "speak.upload_timeout" : "speak.request_timeout_error");
  }
  if (error instanceof TypeError) return translate(phase === "upload" ? "speak.upload_connection_lost" : "speak.network_error");
  return translate("speak.unexpected_error");
};

export const SpeakRoute = () => {
  const queryClient = useQueryClient();
  const practiceOnlyPreference = useAppStore(state => state.preferences.feedbackMode === "chatgpt_handoff");
  const navigate = useNavigate();
  const setMicrophoneStatus = useAppStore(state => state.setMicrophoneStatus);
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const draft = useAppStore((state) => state.draft);
  const retryRestorePending = useAppStore((state) => state.retryRestorePending);
  const confirmRetryRestore = useAppStore((state) => state.confirmRetryRestore);
  const discardRetryRestore = useAppStore((state) => state.discardRetryRestore);
  const recording = useAppStore((state) => state.recording);
  const review = useAppStore((state) => state.review);
  const updateDraft = useAppStore((state) => state.updateDraft);
  const setCurrentPage = useAppStore((state) => state.setCurrentPage);
  const updateRecording = useAppStore((state) => state.updateRecording);
  const updateRecordingInputs = useAppStore((state) => state.updateRecordingInputs);
  const setRecordingError = useAppStore((state) => state.setRecordingError);
  const setRecordingAssessing = useAppStore((state) => state.setRecordingAssessing);
  const setRecordingJob = useAppStore((state) => state.setRecordingJob);
  const clearRecording = useAppStore((state) => state.clearRecording);
  const updateReview = useAppStore((state) => state.updateReview);
  const draftRecovery = useDraftRecovery();

  const translate = useMemo(() => createTranslator(locale), [locale]);
  const lifecycleState = useAppStore(selectAssessmentLifecycleState);
  const assessmentLocksTake = lifecycleState === "queued" || lifecycleState === "running" || lifecycleState === "uncertain";
  const canSubmitAssessment = useAppStore(selectCanSubmitAssessment);
  const retryBriefHeadingRef = useRef<HTMLHeadingElement>(null);
  const focusedRetryBriefRef = useRef<string | null>(null);
  const microphoneSetupPassed = useAppStore(state => state.microphoneSetupPassed);
  const microphoneDeviceId = useAppStore(state => state.microphoneDeviceId);
  const microphoneVoiceProcessing = useAppStore(state => state.microphoneVoiceProcessing);

  const runtimeQuery = useQuery({
    queryKey: queryKeys.runtime,
    queryFn: () => apiClient.getRuntime(),
  });

  const runtimeSettingsQuery = useQuery({
    queryKey: ["runtime", "settings"],
    queryFn: () => apiClient.getRuntimeSettings(),
  });
  const activeRuntimeConnection = useMemo(
    () => selectRuntimeSettingsConnection(runtimeSettingsQuery.data),
    [runtimeSettingsQuery.data],
  );
  const [captureFeedbackMode, setCaptureFeedbackMode] = useState<"chatgpt_handoff" | "openrouter" | null>(null);
  const currentFeedbackMode = practiceOnlyPreference ? "chatgpt_handoff" : "openrouter";
  // Keep the readiness route fixed until the captured file has been attached.
  const chatgptHandoff = (captureFeedbackMode ?? currentFeedbackMode) === "chatgpt_handoff";
  const getFeedbackMode = useAssessmentMode(chatgptHandoff);
  const readinessQuery = useReadiness(chatgptHandoff ? "chatgpt_handoff" : "openrouter");
  const speakingChecks = buildSetupReadinessRows({
    readiness: readinessQuery.data,
    readinessError: readinessQuery.isError && !readinessQuery.data,
    readinessPending: readinessQuery.isPending,
  });
  const speakingChecksPending = !readinessQuery.data && readinessQuery.isPending;

  const effectiveWhisperModel = LOCAL_WHISPER_MODEL;

  useEffect(() => {
    setCurrentPage("speak");
  }, [setCurrentPage]);

  const [selectedMode, setSelectedMode] = useState<RecordingInputMethod>(recording.inputMethod || "record");
  const [pendingTake, setPendingTake] = useState<PendingTake>();
  const [attachedFile, setAttachedFile] = useState<File | null>(null);
  // Opening the file picker from a check does not convert the existing recording into an upload.
  const choosingReplacement = INTERNAL_V5 && attachedFile && recording.inputMethod === "record" && selectedMode === "upload";
  const inputMode = choosingReplacement ? "record" : selectedMode;
  const [recordedDurationSec, setRecordedDurationSec] = useState<number | null>(null);
  const [durationChecking, setDurationChecking] = useState(false);
  const [firstTakeJustRecorded, setFirstTakeJustRecorded] = useState(false);
  const [previewUrl, setPreviewUrl] = useState("");
  const [recordingActive, setRecordingActive] = useState(false);
  const [previewPlaying, setPreviewPlaying] = useState(false);
  const handoffWaitingForPlayback = lifecycleState === "completed" && previewPlaying;
  const [localSaveState, setLocalSaveState] = useState<"none" | "saving" | "saved" | "failed">(draftRecovery.recoveredFile ? "saved" : "none");
  const [localSaveUncertain, setLocalSaveUncertain] = useState(false);
  const [receiptSaveFailed, setReceiptSaveFailed] = useState(false);
  const [localSaveProgress, setLocalSaveProgress] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [uploadStartedAt, setUploadStartedAt] = useState<number | null>(null);
  const [uploadUpdatedAt, setUploadUpdatedAt] = useState<number | null>(null);
  const [uploadUnconfirmed, setUploadUnconfirmed] = useState(false);
  const [cancelError, setCancelError] = useState("");
  const [retryError, setRetryError] = useState("");
  const [cloudConsentPending, setCloudConsentPending] = useState(false);
  const cloudConsentResumeId = useRef<string | undefined>(undefined);
  const cloudConsentFingerprint = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (!cloudConsentPending) return;
    const consent = document.querySelector<HTMLElement>('[data-testid="speak-cloud-tutor-consent"]');
    consent?.scrollIntoView?.({ block: "nearest" });
    consent?.focus();
  }, [cloudConsentPending]);
  const [retryResponseUnknown, setRetryResponseUnknown] = useState(false);
  const [pollError, setPollError] = useState("");
  const uploadController = useRef<AbortController | null>(null);
  const submittingRef = useRef(false);
  const retryingRef = useRef(false);
  const submission = useRef<{ signature: string; requestId: string } | null>(null);
  const savedUpload = useRef<{ file: File; audioId: string } | null>(null);
  const uploadIdentity = useRef<{ file: File; requestId: string } | null>(null);
  const pendingKeyRef = useRef<string | null>(null);
  const previewUrlRef = useRef("");
  const selectionIdRef = useRef(0);
  const saveInFlight = useRef(false);
  const activeMatches = sameDraftAttempt(draftRecovery.active, draft);
  const readinessBlocked = !canEnterSpeak(speakingChecks);
  const busy = !!pendingTake || recordingActive || localSaveState === "saving" || isSubmitting ||
    uploadProgress !== null || lifecycleState === "queued" || lifecycleState === "running";
  const held = Boolean(attachedFile || draftRecovery.recoveredFile);
  const holdsTake = busy || held;
  const ownsTake = holdsTake || hasRecordingAttachment(recording);
  const stage = useRef<HTMLDivElement>(null);
  useHideMenu(INTERNAL_V5 && cloudConsentPending, "approval");
  useTakeGuard(busy, held && lifecycleState !== "completed");
  const { state } = useLocation();
  const navigationType = useNavigationType();
  const [micStep, setMicStep] = useState<MicStep>(() =>
    INTERNAL_V5 && navigationType === "PUSH" && state?.startTask && !ownsTake && !draftRecovery.active?.take
      ? Date.now() - state.startTask < 2000 ? "check" : "interrupted" : null);
  const [count, setCount] = useState(0);
  const [recorderKey, setRecorderKey] = useState(0);
  const automatic = micStep && typeof micStep === "object" ? micStep : undefined;
  const exitMicrophone = (action: "cancel" | "file") => {
    // Unmounting the preparing recorder stops its tracks, timers and late permission replies.
    if (automatic) setRecorderKey(key => key + 1);
    setMicStep(null);
    setCount(0);
    setRecordingActive(false);
    setCaptureFeedbackMode(null);
    if (action === "file") setSelectedMode("upload");
    else if (!attachedFile) navigate(-1);
  };
  const cue = useMicCue(automatic ? count ? "countdown" : "preparing" : undefined);
  const guardTarget = !hasSetupDraft(draft) ? "/session-setup"
    : !INTERNAL_V5 && readinessBlocked && !ownsTake ? "/runtime-setup" : null;
  const blockedReadinessCheck = speakingChecks.find((row) =>
    row.key !== "microphone" && row.key !== "sample_check" && isBlockingSetupReadinessRow(row) && row.status !== "ready");
  const recoveryNavigationDisabled = recordingActive || saveInFlight.current || localSaveState === "saving" ||
    isSubmitting || uploadProgress !== null || (ownsTake && localSaveState === "none");
  const navigateFromRecovery = (target: string) => {
    if (recoveryNavigationDisabled) return;
    if (draftRecovery.supported && attachedFile && localSaveState === "failed") {
      void Promise.resolve(confirmLocalDraft(translate("draft.save_failed"))).then((confirmed) => {
        if (confirmed && !saveInFlight.current) navigate(target);
      });
      return;
    }
    navigate(target);
  };

  const clearAttachment = () => {
    selectionIdRef.current += 1;
    draftRecovery.clearError();
    savedUpload.current = null;
    uploadIdentity.current = null;
    pendingKeyRef.current = null;
    setUploadUnconfirmed(false);
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = "";
    }
    setPreviewUrl("");
    setAttachedFile(null);
    setRecordedDurationSec(null);
    setDurationChecking(false);
    setFirstTakeJustRecorded(false);
    setLocalSaveState("none");
    setLocalSaveUncertain(false);
    setReceiptSaveFailed(false);
    clearRecording({ preserveInputs: true });
  };

  useEffect(() => {
    const file = draftRecovery.recoveredFile;
    if (!file || !activeMatches) return;
    const url = URL.createObjectURL(file);
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = url;
    setPreviewUrl(url);
    setAttachedFile(file);
    const receipt = draftRecovery.active?.submission;
    if (receipt) {
      uploadIdentity.current = { file, requestId: receipt.uploadRequestId };
      if (receipt.audioId) savedUpload.current = { file, audioId: receipt.audioId };
      if (receipt.assessmentRequestId && receipt.frozenRequestBody) {
        const frozen = JSON.parse(receipt.frozenRequestBody) as Record<string, unknown>;
        const { request_id: _requestId, ...safe } = frozen;
        submission.current = { signature: JSON.stringify(safe), requestId: receipt.assessmentRequestId };
      }
      setUploadUnconfirmed(!receipt.audioId);
      setRetryResponseUnknown(Boolean(receipt.assessmentRequestId && !receipt.assessmentId));
      if (receipt.assessmentRequestId && !receipt.assessmentId) setRetryError(translate("speak.job_status_unknown"));
    }
    setSelectedMode(draftRecovery.active?.take?.inputMethod || "record");
    setRecordedDurationSec(draftRecovery.active?.take?.durationSec ?? null);
    setLocalSaveState("saved");
    setLocalSaveUncertain(false);
    updateRecording({ status: isReviewableTake(draftRecovery.active?.take?.durationSec ?? 0) ? "ready" : "idle", ...(["queued", "running", "uncertain", "failed", "cancelled"].includes(lifecycleState) ? {} : { assessmentState: "idle" }), audioPath: url,
      durationSec: draftRecovery.active?.take?.durationSec ?? 0,
      inputDigest: `${file.name}:${file.size}:${file.lastModified}`,
      inputMethod: draftRecovery.active?.take?.inputMethod || "record", error: "" });
    draftRecovery.clearRecoveredFile();
  }, [draftRecovery.recoveredFile, activeMatches]);

  useEffect(() => {
    if (activeMatches && draftRecovery.active?.take && !draftRecovery.recoveredFile && !attachedFile) {
      void draftRecovery.reloadActiveTake();
    }
  }, [draftRecovery.active?.draftId, activeMatches]);

  const confirmReplace = (switchingMode = false) => {
    if (assessmentLocksTake || handoffWaitingForPlayback || saveInFlight.current) return false;
    if (choosingReplacement && switchingMode) return true;
    if ((!draftRecovery.supported && !choosingReplacement) || (!attachedFile && !draftRecovery.active?.take)) return true;
    const message = activeMatches && draftRecovery.active?.take
      ? "draft.replace_confirm"
      : inputMode === "record" ? "draft.replace_unsaved_recording_confirm"
      : attachedFile && normalizeTakeMime(attachedFile.type, attachedFile.name) === "audio/x-caf"
        ? "draft.replace_unsaved_caf_confirm" : "draft.replace_unsaved_confirm";
    return confirmLocalDraft(translate(message));
  };
  const prepareRecording = async () => {
    if (assessmentLocksTake || handoffWaitingForPlayback || saveInFlight.current) return false;
    // A failed setup recreation after Remove leaves no native manifest. Create
    // it before capture so the native store accepts the real recording end time.
    if (draftRecovery.supported && !activeMatches) {
      try { await draftRecovery.saveSetup(draft); }
      catch { setLocalSaveState("failed"); }
    }
    return true;
  };
  const confirmRemove = () => !assessmentLocksTake && !handoffWaitingForPlayback && !saveInFlight.current && (localSaveState !== "saved" || !draftRecovery.active?.take ||
    confirmLocalDraft(translate("draft.discard_saved_confirm", {
      learner: draftRecovery.active.setup.speakerId,
      task: draftRecovery.active.setup.themeLabel || draftRecovery.active.setup.promptText,
      size: `${(draftRecovery.active.take.size / 1024 / 1024).toFixed(1)} MiB`,
    })));

  const handleRemove = async (): Promise<boolean> => {
    if (assessmentLocksTake || handoffWaitingForPlayback || saveInFlight.current) return false;
    try {
      if (draftRecovery.active?.take && activeMatches && localSaveState === "saved") {
        await draftRecovery.discardActive();
        clearAttachment();
        await draftRecovery.saveSetup(draft).catch(() => undefined);
        return true;
      }
      clearAttachment();
      if (draftRecovery.active?.take && activeMatches && localSaveState !== "saved") {
        await draftRecovery.reloadActiveTake();
      }
      return true;
    } catch { setLocalSaveState("failed"); return false; }
  };

  useEffect(
    () => () => {
      selectionIdRef.current += 1;
      uploadController.current?.abort();
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    },
    [],
  );

  useEffect(() => {
    const capturing = INTERNAL_V5 && ((pendingTake && !pendingTake.copied) || (recordingActive && !automatic));
    const unsavedTake = Boolean(attachedFile && localSaveState !== "saved" &&
      savedUpload.current?.file !== attachedFile && !recording.job.assessmentId);
    const closeMessage = capturing ? translate("draft.close_unsaved_confirm") : unsavedTake && attachedFile
      ? translate(normalizeTakeMime(attachedFile.type, attachedFile.name) === "audio/x-caf"
        ? "draft.close_unsaved_caf_confirm" : "draft.close_unsaved_confirm") : null;
    void readDesktopRuntimeBridge().setUnsavedTake?.(closeMessage)
      .catch(() => undefined);
    if (!closeMessage) return;
    const beforeUnload = (event: BeforeUnloadEvent) => { event.preventDefault(); event.returnValue = ""; };
    const blockLink = (event: MouseEvent) => {
      const target = event.target;
      const link = target instanceof Element ? target.closest<HTMLAnchorElement>("a[href]:not([download])") : null;
      if (!link) return;
      event.preventDefault();
      if (capturing || localSaveState === "saving") return;
      const destination = link.getAttribute("href");
      void Promise.resolve(confirmLocalDraft(closeMessage)).then(confirmed => {
        if (!confirmed || !destination) return;
        if (destination.startsWith("/")) navigate(destination);
        else window.location.assign(link.href);
      });
    };
    window.addEventListener("beforeunload", beforeUnload);
    document.addEventListener("click", blockLink, true);
    return () => {
      window.removeEventListener("beforeunload", beforeUnload);
      document.removeEventListener("click", blockLink, true);
      void readDesktopRuntimeBridge().setUnsavedTake?.(null).catch(() => undefined);
    };
  }, [attachedFile, localSaveState, recording.job.assessmentId, navigate, translate, recordingActive, automatic, pendingTake]);

  const handleInputModeChange = (nextMode: RecordingInputMethod) => {
    if (nextMode === selectedMode || assessmentLocksTake || handoffWaitingForPlayback || saveInFlight.current) return;
    if (!draftRecovery.active?.take && !choosingReplacement) clearAttachment();
    setSelectedMode(nextMode);
  };
  const saveSelectedTake = async (file: File, durationSec: number, method: "record" | "upload") => {
    if (!draftRecovery.supported || assessmentLocksTake || handoffWaitingForPlayback || saveInFlight.current ||
        durationSec <= 0 || (method === "record" && !isReviewableTake(durationSec))) return;
    saveInFlight.current = true;
    setLocalSaveState("saving");
    setLocalSaveUncertain(false);
    try {
      if (!activeMatches) await draftRecovery.saveSetup(draft);
      await draftRecovery.saveTake(draft, file, durationSec, method, setLocalSaveProgress);
      setLocalSaveState("saved");
    } catch (error) {
      setLocalSaveState("failed");
      setLocalSaveUncertain(error instanceof DraftStoreError && error.kind === "uncertain");
    }
    finally { saveInFlight.current = false; }
  };
  const saveRecordedTake = (file: File, durationSec: number) => saveSelectedTake(file, durationSec, "record");

  function finishCapture(take: PendingTake) {
    // SaveTake replaces the recorder before its final idle notification can run.
    setRecordingActive(false);
    setPendingTake({ ...take, file: withTakeExtension(take.file) });
  }

  const handleFileSelected = async (file: File | null, durationSec?: number, stopReason = "") => {
    if (!file || assessmentLocksTake || handoffWaitingForPlayback || saveInFlight.current) return;
    if (file.size > 100 * 1024 * 1024 || file.size === 0) {
      setRecordingError(translate("speak.upload_size_error"));
      return;
    }
    if (INTERNAL_V5 && !draftRecovery.active?.take) {
      const now = new Date();
      const offset = -now.getTimezoneOffset();
      const two = (n: number) => String(Math.abs(n)).padStart(2, "0");
      const recordedAt = new Date(now.getTime() + offset * 60000).toISOString().slice(0, -1) +
        (offset < 0 ? "-" : "+") + two(Math.trunc(offset / 60)) + ":" + two(offset % 60);
      finishCapture({ file, id: activeMatches ? draftRecovery.active!.draftId : crypto.randomUUID().replaceAll("-", ""),
        context: JSON.stringify({ setup: draft, recordedAt, timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone,
          inputMethod: selectedMode, stopReason, uiLocale: locale, number: draft.retryOfSessionId ? 2 : 1,
          parent: draft.retryOfSessionId, goalLanguage: locale }) });
      return;
    }
    clearAttachment();
    const selectionId = selectionIdRef.current;
    draftRecovery.clearError();

    const unsupportedCaf = normalizeTakeMime(file.type, file.name) === "audio/x-caf";
    const nextPreviewUrl = unsupportedCaf ? "" : URL.createObjectURL(file);
    previewUrlRef.current = nextPreviewUrl;
    setPreviewUrl(nextPreviewUrl);
    setAttachedFile(file);
    setRecordedDurationSec(null);
    setDurationChecking(durationSec === undefined);
    if (selectedMode === "record" && durationSec !== undefined && isReviewableTake(durationSec) && !hasFirstTakeMilestone()) {
      recordFirstTakeMilestone();
      setFirstTakeJustRecorded(hasFirstTakeMilestone());
    }
    updateRecording({
      status: "idle",
      assessmentState: "idle",
      audioPath: nextPreviewUrl,
      durationSec: 0,
      inputDigest: `${file.name}:${file.size}:${file.lastModified}`,
      inputMethod: selectedMode,
      error: "",
      job: {
        assessmentId: "",
        status: "",
        phase: "",
        progress: 0,
        error: "",
        reportPath: "",
      },
    });
    const measuredDuration = durationSec ?? await capturedAudioSeconds(file, true);
    if (selectionId !== selectionIdRef.current) return;
    setDurationChecking(false);
    setRecordedDurationSec(measuredDuration ?? null);
    updateRecording({ durationSec: measuredDuration ?? 0,
      status: normalizeTakeMime(file.type, file.name) !== "audio/x-caf" &&
        isReviewableTake(measuredDuration ?? 0) ? "ready" : "idle" });
    if (selectedMode === "record" && draftRecovery.supported && measuredDuration !== undefined && isReviewableTake(measuredDuration)) {
      await saveRecordedTake(file, measuredDuration);
    }
    if (selectedMode === "upload" && draftRecovery.supported && !unsupportedCaf) {
      if (measuredDuration && measuredDuration > 0) await saveSelectedTake(file, measuredDuration, "upload");
      else setLocalSaveState("failed");
    }
  };

  const keepSelectedFile = async () => {
    if (!attachedFile || normalizeTakeMime(attachedFile.type, attachedFile.name) === "audio/x-caf" ||
        !draftRecovery.supported || inputMode !== "upload" || assessmentLocksTake || handoffWaitingForPlayback ||
        saveInFlight.current || durationChecking) return;
    const file = attachedFile;
    const selectionId = selectionIdRef.current;
    if (recordedDurationSec === null) setDurationChecking(true);
    try {
      const duration = recordedDurationSec ?? await capturedAudioSeconds(file, true);
      if (selectionId !== selectionIdRef.current) return;
      setDurationChecking(false);
      if (!duration) throw new Error("Could not decode duration");
      await saveSelectedTake(file, duration, "upload");
      if (selectionId !== selectionIdRef.current) return;
      setRecordedDurationSec(duration);
      updateRecording({ durationSec: duration, status: isReviewableTake(duration) ? "ready" : "idle" });
    } catch { if (selectionId === selectionIdRef.current) setLocalSaveState("failed"); }
    finally { if (selectionId === selectionIdRef.current) setDurationChecking(false); }
  };

  const sharingSelection = { provider: chatgptHandoff ? "chatgpt_handoff" : runtimeQuery.data?.provider || "",
    llm_model: chatgptHandoff ? "" : runtimeQuery.data?.model || "",
    llm_base_url: chatgptHandoff ? "" : runtimeQuery.data?.base_url || "", whisper: effectiveWhisperModel };
  const sharingQuery = useSharingRoute(sharingSelection, chatgptHandoff || Boolean(runtimeQuery.data?.configured));
  const assessmentStatusQuery = useQuery({
    queryKey: queryKeys.assessment(recording.job.assessmentId || "pending"),
    queryFn: ({ signal }) => apiClient.getAssessmentStatus(recording.job.assessmentId, { signal }),
    enabled:
      Boolean(recording.job.assessmentId) &&
      (lifecycleState === "queued" || lifecycleState === "running"),
    refetchInterval:
      lifecycleState === "queued" || lifecycleState === "running"
        ? pollingIntervals.assessmentMs
        : false,
  });

  useEffect(() => {
    if (!assessmentStatusQuery.data) {
      return;
    }

    const nextStatus = assessmentStatusQuery.data;
    setPollError("");
    if (nextStatus.status === "completed" || nextStatus.status === "failed" || nextStatus.status === "cancelled") {
      setCancelError("");
    }
    setRecordingJob({
      assessmentId: nextStatus.assessment_id,
      status: nextStatus.status,
      phase: nextStatus.status === "failed" || nextStatus.status === "cancelled" ? nextStatus.last_phase || nextStatus.phase : nextStatus.phase,
      progress: nextStatus.progress,
      error: assessmentErrorDetail(nextStatus.error, translate, runtimeQuery.data?.provider),
      reportPath: nextStatus.report_path ?? "",
    });

    if (nextStatus.status === "completed" && nextStatus.payload) {
      updateReview(toReviewState(nextStatus));
    }
  }, [assessmentStatusQuery.data, navigate, setRecordingJob, updateReview, translate]);

  useEffect(() => {
    if (assessmentStatusQuery.error) {
      setPollError(flowErrorText(assessmentStatusQuery.error, translate, "assessment", runtimeQuery.data?.provider));
    } else if (!assessmentStatusQuery.error) {
      setPollError("");
    }
  }, [assessmentStatusQuery.error, translate]);

  useEffect(() => {
    if (lifecycleState === "completed" && review.reportId && pendingKeyRef.current && !draftRecovery.active?.take) {
      clearPendingSubmission(pendingKeyRef.current);
      pendingKeyRef.current = null;
    }
    if (lifecycleState === "completed" && review.reportId && !previewPlaying) {
      navigate("/review");
    }
  }, [lifecycleState, navigate, previewPlaying, review.reportId, draftRecovery.active?.take]);

  useEffect(() => {
    const focusKey = `${draft.sessionId}:${draft.retryOfSessionId}`;
    if (draft.retryOfSessionId && draft.retryGoalEligible && !retryRestorePending &&
        !runtimeQuery.isPending && !runtimeSettingsQuery.isPending && !speakingChecksPending &&
        !guardTarget && lifecycleState !== "completed" &&
        focusedRetryBriefRef.current !== focusKey && retryBriefHeadingRef.current) {
      retryBriefHeadingRef.current.focus();
      focusedRetryBriefRef.current = focusKey;
    }
  }, [draft.sessionId, draft.retryOfSessionId, draft.retryGoalEligible, retryRestorePending,
    runtimeQuery.isPending, runtimeSettingsQuery.isPending, speakingChecksPending, guardTarget, lifecycleState]);

  if (pendingTake) return <SaveTake take={pendingTake} onCopied={() => setPendingTake({ ...pendingTake, copied: true })} release={async () => {
    if (draftRecovery.active?.draftId === pendingTake.id) await draftRecovery.discardActive(pendingTake.id);
    clearRecording({ preserveInputs: true });
  }} />;

  if (lifecycleState === "completed" && !previewPlaying) {
    return <Card as="section" role="status" data-testid="speak-completed-no-report">
        <h2>{translate("review.status_done")}</h2>
        {review.reportId ? <p>{translate("journey.loading")}</p> : <Link to="/history">{translate("review.view_history")}</Link>}
      </Card>;
  }

  if (retryRestorePending) {
    return <Card as="section" data-testid="speak-retry-resume" style={{ display: "grid", gap: "var(--space-3)" }}>
      <h2>{translate("retry.resume_title")}</h2>
      <p>{translate("retry.resume_context", { speaker: draft.speakerId, task: draft.themeLabel || draft.promptText })}</p>
      <div style={{ display: "flex", gap: "var(--space-2)", flexWrap: "wrap" }}>
        <Button variant="primary" onClick={confirmRetryRestore}>{translate("retry.resume_action")}</Button>
        <Button onClick={() => { discardRetryRestore(); navigate("/session-setup"); }}>{translate("retry.discard_action")}</Button>
      </div>
    </Card>;
  }

  // Keep the take and its controls mounted while readiness reloads for a different route.
  if (!guardTarget && typeof micStep === "string") {
    return <><TaskMicrophone initial={micStep} onReady={setMicStep} onExit={exitMicrophone} /><TranscriptionChoice compact /></>;
  }
  if (!INTERNAL_V5 && (runtimeQuery.isPending || runtimeSettingsQuery.isPending || (speakingChecksPending && !holdsTake))) {
    return draft.retryOfSessionId ? <Card as="section" role="status" data-testid="speak-retry-runtime-check">
      <h2>{translate("retry.brief_title")}</h2>
      {draft.retryGoalEligible && <p>{draft.coachingGoal.trim()
        ? translate("retry.goal_value", { goal: draft.coachingGoal.trim() })
        : translate("retry.no_goal")}</p>}
      <p>{translate("retry.runtime_check")}</p>
    </Card> : <p role="status">{translate("journey.loading")}</p>;
  }
  if (guardTarget) {
    return <Navigate replace to={guardTarget} state={guardTarget === "/runtime-setup" ? { returnTo: "/speak" } : undefined} />;
  }

  const runtime = runtimeQuery.data as RuntimeResponse | undefined;
  const isOpenRouterRuntime = String(runtime?.provider || "").trim().toLowerCase() === "openrouter";
  const storeHasAttachment = hasRecordingAttachment(recording);
  const assessmentOwnsAttachment =
    lifecycleState === "queued" || lifecycleState === "running";
  const hasAttachment = assessmentOwnsAttachment ? storeHasAttachment : Boolean(attachedFile);
  const shortRecording = recordedDurationSec !== null && !isReviewableTake(recordedDurationSec);
  const selectedCaf = attachedFile !== null && normalizeTakeMime(attachedFile.type, attachedFile.name) === "audio/x-caf";
  const canSubmitLiveAttachment = !handoffWaitingForPlayback && !readinessBlocked && !recordingActive && !draftRecovery.retryParentCheckPending &&
    canSubmitAssessment && Boolean(attachedFile) && !selectedCaf &&
    localSaveState !== "saving" && !localSaveUncertain && isReviewableTake(recordedDurationSec ?? 0) && Boolean(sharingQuery.data?.available);
  const statusMessage = cancelError ? translate("speak.wait_cancel_failed", { detail: cancelError })
    : retryError ? translate(retryResponseUnknown && !recording.job.assessmentId ? "draft.submit_uncertain"
      : retryResponseUnknown ? "speak.wait_retry_unconfirmed" : "speak.wait_retry_not_ready", { detail: retryError })
    : pollError ? translate("speak.wait_status_failed", { detail: pollError })
    : selectedCaf ? translate("draft.format_caf_error")
    : durationChecking ? translate("speak.upload_duration_checking")
    : attachedFile && recordedDurationSec === null ? translate("speak.upload_duration_unknown")
    : attachedFile && draftRecovery.supported && lifecycleState === "idle" && !isSubmitting && localSaveState === "saving" ? translate("draft.save_progress", { percent: localSaveProgress })
    : shortRecording ? translate("speak.recording_too_short")
    : attachedFile && draftRecovery.supported && lifecycleState === "idle" && !isSubmitting && localSaveState === "saved" ? translate("draft.saved_on_mac")
    : buildStatusMessage({
    errorMessage: recording.error || recording.job.error,
    hasAttachment,
    hasMissingAttachment: storeHasAttachment && !attachedFile && !assessmentOwnsAttachment,
    lifecycleState,
    model: runtime?.model || "-",
    provider: runtime?.provider || "-",
    requiresApiKey: Boolean(runtime?.requires_api_key),
    manualHandoff: chatgptHandoff,
    paidTutorCancelled: recording.job.tutorMayBill,
    jobPhase: recording.job.phase,
    translate,
  });
  const sessionSummary = translate("speak.session_summary", {
    language: draft.learningLanguageLabel || "-",
    cefr: draft.cefrLevel || "-",
    duration: `${draft.durationSec} s`,
    speaker: draft.speakerId || "-",
  });
  const runtimeDetail = chatgptHandoff ? translate("chatgpt.runtime_detail", { whisper: effectiveWhisperModel }) : translate("speak.runtime_detail", {
    provider: runtime?.provider || "-",
    model: runtime?.model || "-",
    whisper: effectiveWhisperModel,
  });
  // The recorder's status line is the one place that describes the take
  // (missing, ready, saved, too short). The assessment panel only speaks up
  // once an upload or assessment is running, stopped, or failed.
  const takeStatusOnly = lifecycleState === "idle" && !isSubmitting && uploadProgress === null &&
    !cancelError && !retryError && !pollError;
  const submitDisabledHelp = draftRecovery.retryParentCheckPending ? translate("draft.history_error")
    : readinessBlocked && !speakingChecksPending ? translate("first_run.readiness_changed_body") : null;
  const confidencePhase: SpeakConfidencePhase =
    lifecycleState === "failed" || lifecycleState === "cancelled"
      ? "failed"
      : lifecycleState === "queued" || lifecycleState === "running"
        ? "assess"
        : hasAttachment && isReviewableTake(recordedDurationSec ?? 0)
          ? "submit"
          : "record";
  const handoffHint =
    takeStatusOnly
      ? ""
      : lifecycleState === "cancelled"
      ? translate("speak.handoff_cancelled")
      : lifecycleState === "failed"
        ? translate("speak.handoff_failed")
        : lifecycleState === "queued" || lifecycleState === "running"
          ? translate("speak.handoff_assessing")
          : isSubmitting
            ? translate("speak.handoff_submitting")
            : "";

  const uploaded = Boolean(savedUpload.current || recording.job.assessmentId);
  const mediaMessage = recording.job.assessmentId
    ? translate("speak.wait_media_retained")
    : savedUpload.current
      ? translate(isSubmitting ? "speak.wait_media_uploaded" : "speak.wait_media_uploaded_ready")
      : uploadUnconfirmed
        ? translate("speak.wait_media_upload_unconfirmed")
      : attachedFile
        ? translate("speak.wait_media_selected")
        : "";

  const handleSubmit = async (resumeAssessmentId?: string, consentConfirmed = false) => {
    const blockForAge = (currentAge: ReturnType<typeof readAgeBand>, route: typeof sharingQuery.data) => {
      const restriction = assessmentFeedbackRestriction(currentAge, route, getFeedbackMode());
      if (!restriction) return false;
      setRecordingError(translate(restriction));
      if (restriction === "age_gate.blocked" || restriction === "age_gate.required") navigate("/runtime-setup", { state: { returnTo: "/speak" } });
      return true;
    };
    if (blockForAge(readAgeBand(), sharingQuery.data)) return;
    if (consentConfirmed && cloudConsentFingerprint.current !== sharingQuery.data?.fingerprint) {
      setCloudConsentPending(false);
      setRecordingError(translate("sharing.changed"));
      return;
    }
    if (handoffWaitingForPlayback || draftRecovery.retryParentCheckPending || readinessBlocked || recordingActive || localSaveUncertain || saveInFlight.current || submittingRef.current || !attachedFile || selectedCaf || !isReviewableTake(recordedDurationSec ?? 0) || !sharingQuery.data?.available) {
      return;
    }
    const cloudFeedback = requiresCloudConsent(sharingQuery.data);
    const rememberedConsent = rememberedCloudConsent(sharingQuery.data);
    if (cloudFeedback && !consentConfirmed && !rememberedConsent) {
      cloudConsentResumeId.current = resumeAssessmentId;
      cloudConsentFingerprint.current = sharingQuery.data.fingerprint;
      setCloudConsentPending(true);
      return;
    }
    cloudConsentResumeId.current = undefined;
    cloudConsentFingerprint.current = undefined;
    setCloudConsentPending(false);
    const submittedSelectionId = selectionIdRef.current;

    let uploadAttempted = false;
    let uploadPhaseStarted = false;
    let assessmentRequestAttempted = false;
    let receipt = activeMatches ? draftRecovery.active?.submission ?? null : null;
    const hadReceipt = Boolean(receipt?.uploadRequestId);
    let receiptDraft = activeMatches ? draftRecovery.active : null;
    let pendingKey: string | null = null;
    let pending: PendingSubmission | null = null;
    let hadPending = false;
    let pendingDigest = "";
    const persistPending = () => {
      if (!pendingKey || !pending) return;
      try { writePendingSubmission(pendingKey, pending); }
      catch { throw new LocalizedFlowError("speak.submission_identity_error"); }
    };
    const commitReceipt = async (status: NonNullable<typeof receiptDraft>["status"], next: DraftSubmission) => {
      if (!draftRecovery.supported) return;
      try {
        if (!receiptDraft || !sameDraftAttempt(receiptDraft, draft)) throw new DraftStoreError("conflict", "The submitting draft changed; resume it before retrying.");
        // A saved take can be resumed. Never POST without its durable request ID.
        // Retrying this submission will retry the same receipt and request ID.
        const saved = await draftRecovery.markSubmission(receiptDraft, status, next);
        if (saved.draftId !== receiptDraft.draftId || !sameDraftAttempt(saved, draft)) {
          throw new DraftStoreError("conflict", "The submitting draft changed; resume it before retrying.");
        }
        receiptDraft = saved;
        setReceiptSaveFailed(false);
        if (pendingKey && (!pending?.assessmentRequestId || next.assessmentRequestId === pending.assessmentRequestId)) {
          clearPendingSubmission(pendingKey);
          pendingKey = null;
          pending = null;
          pendingKeyRef.current = null;
        }
      } catch (error) {
        setReceiptSaveFailed(true);
        throw error;
      }
    };
    const adoptPendingUpload = async (stored: PendingSubmission) => {
      if (!receiptDraft?.take) return;
      if (receiptDraft.submission?.uploadRequestId && receiptDraft.submission.uploadRequestId !== stored.uploadRequestId) {
        throw new DraftStoreError("conflict", "The recovered upload does not match the saved take.");
      }
      if (receiptDraft.status === "take_ready") {
        await commitReceipt("upload_uncertain", emptyReceipt(stored.uploadRequestId));
      }
      if (receiptDraft.status === "upload_uncertain") {
        await commitReceipt("uploaded", { ...emptyReceipt(stored.uploadRequestId),
          audioId: stored.audioId, lastConfirmedPhase: "upload" });
      }
      receipt = receiptDraft.submission;
      if (!receipt || receipt.uploadRequestId !== stored.uploadRequestId || receipt.audioId !== stored.audioId) {
        throw new DraftStoreError("conflict", "The recovered upload does not match the saved take.");
      }
    };
    const restoreFoundJob = async (found: Awaited<ReturnType<typeof apiClient.getAssessmentByRequest>>) => {
      const failedStatus = found.status === "failed"
        ? await apiClient.getAssessmentStatus(found.assessment_id).catch(() => null) : null;
      setRecordingJob({ assessmentId: found.assessment_id, status: found.status,
        phase: failedStatus?.last_phase || failedStatus?.phase || found.status,
        progress: ["completed", "failed", "cancelled"].includes(found.status) ? 1 : 0,
        error: found.status === "failed"
          ? assessmentErrorDetail(failedStatus?.error ?? { code: "unknown_error" }, translate, runtimeQuery.data?.provider) : "",
        reportPath: failedStatus?.report_path ?? "",
        tutorMayBill: tutorMayBillFromReceipt(receiptDraft?.submission?.frozenRequestBody || "") });
    };
    const priorTerminalJob = recording.job.assessmentId && (recording.job.status === "failed" || recording.job.status === "cancelled")
      ? recording.job : null;
    try {
      submittingRef.current = true;
      setCancelError("");
      setRetryError("");
      setRetryResponseUnknown(false);
      setPollError("");
      setIsSubmitting(true);
      if (draftRecovery.supported && receiptDraft?.status === "take_ready" &&
          receiptDraft.setup.labelInput !== recording.labelInput) {
        receiptDraft = await draftRecovery.saveSetup({ ...draft, labelInput: recording.labelInput });
        receipt = receiptDraft?.submission ?? null;
      }
      const refreshed = await sharingQuery.refetch();
      const submissionAge = readAgeBand();
      if (blockForAge(submissionAge, refreshed.data)) return;
      if (!refreshed.data?.available || refreshed.data.fingerprint !== sharingQuery.data?.fingerprint) {
        setRecordingError(translate("sharing.changed"));
        await Promise.all([runtimeQuery.refetch(), runtimeSettingsQuery.refetch()]); return;
      }
      const retryFoundTerminalJob = async (found: Awaited<ReturnType<typeof apiClient.getAssessmentByRequest>>) => {
        if (found.status !== "failed" && found.status !== "cancelled") return false;
        const latest = await sharingQuery.refetch();
        if (selectionIdRef.current !== submittedSelectionId) throw new TakeChangedDuringSubmit();
        if (!latest.data?.available || latest.data.fingerprint !== refreshed.data?.fingerprint) {
          throw new LocalizedFlowError("sharing.changed");
        }
        resumeAssessmentId = found.assessment_id;
        return true;
      };
      updateRecording(priorTerminalJob ? { error: "" } : { error: "", assessmentState: "idle" });
      if (draftRecovery.supported && (!activeMatches || localSaveState !== "saved")) {
        saveInFlight.current = true;
        setLocalSaveState("saving");
        try {
          if (!activeMatches) await draftRecovery.saveSetup(draft);
          const duration = recordedDurationSec ?? await capturedAudioSeconds(attachedFile, inputMode === "upload");
          if (!duration) throw new Error("Could not decode duration");
          if (!isReviewableTake(duration)) {
            setRecordedDurationSec(duration);
            updateRecording({ durationSec: duration, status: "idle" });
            setLocalSaveState("none");
            return;
          }
          const saved = await draftRecovery.saveTake(draft, attachedFile, duration, inputMode === "upload" ? "upload" : "record", setLocalSaveProgress);
          receipt = saved.submission;
          receiptDraft = saved;
          setLocalSaveState("saved");
        } catch (error) {
          setLocalSaveState("failed");
          receipt = null;
          receiptDraft = null;
          // An uncertain write may have published a resumable take. Stop before
          // a receipt-less POST until the store can reconcile it.
          if (error instanceof DraftStoreError && error.kind === "uncertain") throw error;
        } finally { saveInFlight.current = false; }
      }
      // A partial receipt may hold only the upload ID. Keep the pending
      // assessment identity until its request ID is durable in the draft.
      if (!receipt?.assessmentRequestId) {
        pendingDigest = receiptDraft?.take?.sha256 || await sha256File(attachedFile);
        pendingKey = pendingSubmissionKey(pendingDigest, attachedFile.name, draft.speakerId, sharingQuery.data.fingerprint,
          JSON.stringify([draft.learningLanguage, draft.cefrLevel, draft.durationSec, draft.taskFamily, draft.themeLabel, draft.promptText]));
        const existingPending = readPendingSubmission(pendingKey);
        hadPending = Boolean(existingPending);
        if (existingPending || !receiptDraft?.take) {
          pending = existingPending ?? { uploadRequestId: crypto.randomUUID(), audioId: "",
            assessmentRequestId: "", signatureDigest: "", storedAt: Date.now() };
          persistPending();
          pendingKeyRef.current = pendingKey;
          uploadIdentity.current = { file: attachedFile, requestId: pending.uploadRequestId };
        } else { pendingKey = null; }
        if (pending) {
          if (pending.assessmentRequestId && pending.audioId) {
            try {
              const found = await apiClient.getAssessmentByRequest(pending.assessmentRequestId, {
                audioId: pending.audioId, speakerId: draft.speakerId, sharingFingerprint: sharingQuery.data.fingerprint,
              });
              if (await retryFoundTerminalJob(found)) {
                // This explicit retry needs a new request ID. The old request
                // is terminal, while its uploaded audio remains reusable.
                pending = { ...pending, assessmentRequestId: "", signatureDigest: "" };
                persistPending();
              } else {
                if (receiptDraft?.take) {
                  const resolved = pending;
                  await adoptPendingUpload(resolved);
                  const adoptedReceipt = receiptDraft.submission;
                  if (adoptedReceipt?.assessmentRequestId && adoptedReceipt.assessmentRequestId !== resolved.assessmentRequestId) {
                    throw new DraftStoreError("conflict", "The recovered assessment does not match the saved take.");
                  }
                  if (receiptDraft.status === "uploaded") {
                    receipt = { ...adoptedReceipt!, assessmentRequestId: resolved.assessmentRequestId,
                      assessmentId: found.assessment_id, requestFingerprint: sharingQuery.data.fingerprint,
                      // The pending record holds only opaque IDs. This identity
                      // body supports reconciliation; it must never be replayed.
                      frozenRequestBody: JSON.stringify({ request_id: resolved.assessmentRequestId,
                        audio_id: resolved.audioId, sharing_fingerprint: sharingQuery.data.fingerprint }),
                      lastConfirmedPhase: "upload" };
                    await commitReceipt("assessment_uncertain", receipt);
                  }
                  if (receiptDraft.status === "assessment_uncertain") {
                    receipt = { ...receiptDraft.submission!, assessmentId: found.assessment_id,
                      lastConfirmedPhase: found.status === "failed" || found.status === "cancelled" ? found.status : "assessment" };
                    await commitReceipt("assessing", receipt);
                  }
                }
                await restoreFoundJob(found);
                if (found.status === "completed") {
                  const full = await apiClient.getAssessmentStatus(found.assessment_id);
                  const reviewState = full.payload ? toReviewState(full) : null;
                  if (reviewState) updateReview(reviewState);
                  if (receiptDraft?.take && reviewState && found.report_id === reviewState.reportId) {
                    await draftRecovery.discardActive();
                  }
                  if (pendingKey && (!receiptDraft?.take || (reviewState && found.report_id === reviewState.reportId))) {
                    clearPendingSubmission(pendingKey);
                  }
                }
                return;
              }
            } catch (error) { if (!isAbsentRequest(error)) throw error; }
          }
          if (pending.audioId) {
            const stored = pending;
            savedUpload.current = { file: attachedFile, audioId: stored.audioId };
            if (receiptDraft?.take) {
              await adoptPendingUpload(stored);
            }
          } else if (receiptDraft?.take) {
            if (receipt?.uploadRequestId && receipt.uploadRequestId !== pending.uploadRequestId) {
              throw new DraftStoreError("conflict", "The recovered upload does not match the saved take.");
            }
            if (receiptDraft.status === "take_ready") {
              receipt = emptyReceipt(pending.uploadRequestId);
              await commitReceipt("upload_uncertain", receipt);
              receipt = receiptDraft.submission;
            }
          }
        }
      }
      if (receipt?.assessmentRequestId) {
        try {
          const found = await apiClient.getAssessmentByRequest(receipt.assessmentRequestId, {
            audioId: receipt.audioId, speakerId: receiptDraft?.setup.speakerId || draft.speakerId,
            sharingFingerprint: receipt.requestFingerprint,
          });
          if (await retryFoundTerminalJob(found)) {
            receipt = { ...receipt, assessmentId: found.assessment_id,
              lastConfirmedPhase: found.status === "failed" ? "failed" : "cancelled" };
            await commitReceipt("assessing", receipt);
          } else {
            await restoreFoundJob(found);
            if (found.status === "completed") {
              const full = await apiClient.getAssessmentStatus(found.assessment_id);
              if (full.payload) updateReview(toReviewState(full));
            }
            return;
          }
        } catch (error) {
          if (!isAbsentRequest(error)) throw error;
        }
      }
      if (savedUpload.current?.file !== attachedFile) {
        const replayingUpload = hadReceipt || hadPending || Boolean(uploadUnconfirmed && uploadIdentity.current?.file === attachedFile);
        if (receipt?.audioId) savedUpload.current = { file: attachedFile, audioId: receipt.audioId };
        else if (receipt?.uploadRequestId) {
          try {
            if (!receiptDraft?.take) throw new Error("The saved take is unavailable for upload reconciliation.");
            const found = await apiClient.getUploadByRequest(receipt.uploadRequestId, {
              sha256: receiptDraft.take.sha256, originalName: receiptDraft.take.originalFilename,
            });
            receipt = { ...receipt, audioId: found.audio_id, lastConfirmedPhase: "upload" };
            await commitReceipt("uploaded", receipt);
            savedUpload.current = { file: attachedFile, audioId: found.audio_id };
          } catch (error) { if (!isAbsentRequest(error)) throw error; }
        } else if (hadPending && pending?.uploadRequestId) {
          try {
            const found = await apiClient.getUploadByRequest(pending.uploadRequestId, {
              sha256: pendingDigest, originalName: attachedFile.name,
            });
            pending = { ...pending, audioId: found.audio_id };
            persistPending();
            savedUpload.current = { file: attachedFile, audioId: found.audio_id };
          } catch (error) { if (!isAbsentRequest(error)) throw error; }
        }
        if (savedUpload.current?.file !== attachedFile) {
        if (uploadIdentity.current?.file !== attachedFile) uploadIdentity.current = { file: attachedFile, requestId: receipt?.uploadRequestId || crypto.randomUUID() };
        const controller = new AbortController();
        uploadController.current = controller;
        const startedAt = Date.now();
        setUploadStartedAt(startedAt);
        setUploadUpdatedAt(startedAt);
        setUploadProgress(0);
        uploadPhaseStarted = true;
        const limits = await apiClient.getUploadLimits({ signal: controller.signal });
        if (attachedFile.size > limits.max_bytes) {
          throw new LocalizedFlowError("speak.upload_size_error");
        }
        if (!replayingUpload && attachedFile.size > limits.available_bytes) {
          throw new LocalizedFlowError("speak.upload_disk_error");
        }
        if (receiptDraft) {
          receipt ??= emptyReceipt(uploadIdentity.current.requestId);
          await commitReceipt("upload_uncertain", receipt);
        }
        uploadAttempted = true;
        const upload = await apiClient.uploadAudio(attachedFile, { signal: controller.signal,
          requestId: uploadIdentity.current.requestId,
          onProgress: (percent) => { setUploadProgress(percent); setUploadUpdatedAt(Date.now()); } });
        if (pending) {
          pending = { ...pending, audioId: upload.audio_id };
          persistPending();
        }
        if (draftRecovery.supported && receipt) {
          receipt = { ...receipt, audioId: upload.audio_id, lastConfirmedPhase: "upload" };
          await commitReceipt("uploaded", receipt);
        }
        savedUpload.current = { file: attachedFile, audioId: upload.audio_id };
        uploadAttempted = false;
        uploadPhaseStarted = false;
        setUploadUnconfirmed(false);
        uploadController.current = null;
        setUploadProgress(null);
        }
      }
      const openrouterHttpReferer = String(
        activeRuntimeConnection?.openrouter_http_referer || "",
      ).trim();
      const openrouterAppTitle = String(
        activeRuntimeConnection?.openrouter_app_title || "",
      ).trim();
      const retryAssessmentId = resumeAssessmentId || (recording.job.assessmentId && ["failed", "cancelled"].includes(recording.job.status) ? recording.job.assessmentId : "") ||
        (["failed", "cancelled"].includes(receipt?.lastConfirmedPhase || "") ? receipt?.assessmentId : "");
      const request = {
        sharing_fingerprint: sharingQuery.data.fingerprint,
        ...(retryAssessmentId ? { resume_assessment_id: retryAssessmentId } : {}),
        audio_id: savedUpload.current.audioId,
        input_method: recording.inputMethod === "record" ? "record" : "upload",
        whisper: effectiveWhisperModel,
        provider: chatgptHandoff ? "chatgpt_handoff" : runtime?.provider || "",
        llm_model: chatgptHandoff ? "" : runtime?.model || "",
        expected_language: draft.learningLanguage,
        feedback_language: locale,
        speaker_id: draft.speakerId,
        task_family: draft.taskFamily,
        theme: draft.themeLabel,
        target_duration_sec: draft.durationSec,
        target_cefr: draft.cefrLevel,
        cloud_feedback_consent: cloudFeedback,
        prompt_id: draft.promptId,
        prompt_text: draft.promptText,
        retry_of_session_id: draft.retryOfSessionId,
        label: recording.labelInput || undefined,
        notes: recording.notesInput || undefined,
        llm_base_url: chatgptHandoff ? undefined : runtime?.base_url || undefined,
        ...(isOpenRouterRuntime && !chatgptHandoff
          ? {
              openrouter_http_referer: openrouterHttpReferer || undefined,
              openrouter_app_title: openrouterAppTitle || undefined,
            }
          : {}),
      };
      const terminalRetry = receipt?.lastConfirmedPhase === "failed" || receipt?.lastConfirmedPhase === "cancelled";
      const replayingFrozen = Boolean(receipt?.assessmentRequestId && !terminalRetry && submissionAge === "18_plus");
      let bodyFields: Record<string, unknown> = request;
      if (replayingFrozen && receipt) {
        const frozen = JSON.parse(receipt.frozenRequestBody) as Record<string, unknown>;
        if (!frozen.speaker_id) {
          throw new LocalizedFlowError("speak.job_status_unknown");
        }
        if (frozen.audio_id !== savedUpload.current.audioId || frozen.request_id !== receipt.assessmentRequestId) {
          throw new LocalizedFlowError("sharing.changed");
        }
        const runtimeFields = Object.fromEntries(Object.entries(request).filter(([key]) =>
          ["llm_base_url", "llm_api_key", "openrouter_http_referer", "openrouter_app_title"].includes(key)));
        bodyFields = { ...frozen, ...runtimeFields, cloud_feedback_consent: cloudFeedback };
      }
      const safeRequest = safeSubmissionBody(bodyFields);
      const { request_id: _frozenRequestId, ...safeWithoutId } = safeRequest;
      const signature = JSON.stringify(safeWithoutId);
      if (replayingFrozen && receipt) {
        submission.current = { signature, requestId: receipt.assessmentRequestId };
      } else if (pending?.assessmentRequestId && pending.signatureDigest === digestText(signature) && !terminalRetry) {
        submission.current = { signature, requestId: pending.assessmentRequestId };
      } else if (submission.current?.signature !== signature || terminalRetry) {
        submission.current = { signature, requestId: crypto.randomUUID() };
      }
      const body = { ...bodyFields, request_id: submission.current.requestId } as unknown as AssessmentCreateRequest;
      if (draftRecovery.supported && receipt) {
        receipt = { ...receipt, assessmentRequestId: submission.current.requestId,
          assessmentId: terminalRetry ? "" : receipt.assessmentId,
          requestFingerprint: replayingFrozen ? receipt.requestFingerprint : sharingQuery.data.fingerprint,
          frozenRequestBody: replayingFrozen ? receipt.frozenRequestBody
            : JSON.stringify({ ...safeRequest, request_id: submission.current.requestId }),
          lastConfirmedPhase: terminalRetry ? "upload" : receipt.lastConfirmedPhase };
        await commitReceipt("assessment_uncertain", receipt);
      }
      if (pending) {
        pending = { ...pending, audioId: savedUpload.current.audioId,
          assessmentRequestId: submission.current.requestId, signatureDigest: digestText(signature) };
        persistPending();
      }
      // Saving the take and receipt may have yielded while the learner changed age.
      if (blockForAge(readAgeBand(), refreshed.data)) return;
      if (selectionIdRef.current !== submittedSelectionId) return;
      assessmentRequestAttempted = true;
      const created = await apiClient.createAssessment(body, { getFeedbackMode });
      if (draftRecovery.supported && receipt) {
        receipt = { ...receipt, assessmentId: created.assessment_id, lastConfirmedPhase: "assessment" };
        await commitReceipt("assessing", receipt);
      }
      setRecordingAssessing({
        assessmentId: created.assessment_id,
        tutorMayBill: requiresFreshTutorConsent(sharingQuery.data),
        status: created.status,
        phase: created.status,
        progress: 0,
        error: "",
        reportPath: "",
      });
    } catch (error) {
      if (error instanceof TakeChangedDuringSubmit) return;
      if (error instanceof AssessmentAgeError) {
        setRecordingError(translate(error.messageKey));
        return;
      }
      if (uploadAttempted && (error instanceof TypeError ||
          (error instanceof DOMException && (error.name === "NetworkError" || error.name === "TimeoutError")))) {
        setUploadUnconfirmed(true);
      }
      if (error instanceof ApiClientError && error.code === "sharing_changed") {
        if (assessmentRequestAttempted && draftRecovery.supported && receipt) {
          try {
            await apiClient.getAssessmentByRequest(receipt.assessmentRequestId, {
              audioId: receipt.audioId, speakerId: receiptDraft?.setup.speakerId || draft.speakerId,
              sharingFingerprint: receipt.requestFingerprint,
            });
            setRetryResponseUnknown(true);
            setRetryError(translate("speak.job_status_unknown"));
            return;
          } catch (lookupError) {
            if (!isAbsentRequest(lookupError)) {
              setRetryResponseUnknown(true);
              setRetryError(flowErrorText(lookupError, translate, "assessment", runtimeQuery.data?.provider));
              return;
            }
          }
          try {
            const rejected = { ...receipt, assessmentRequestId: "", assessmentId: "",
              requestFingerprint: "", frozenRequestBody: "", lastConfirmedPhase: "upload" as const };
            await commitReceipt("uploaded", rejected);
            receipt = rejected;
            submission.current = null;
          } catch (receiptError) {
            setRecordingError(flowErrorText(receiptError, translate, "assessment", runtimeQuery.data?.provider));
            return;
          }
        }
        await Promise.all([runtimeQuery.refetch(), runtimeSettingsQuery.refetch(), sharingQuery.refetch()]);
      }
      if (error instanceof ApiClientError && error.responseStatus === 409 && recording.job.assessmentId &&
          (recording.job.status === "failed" || recording.job.status === "cancelled")) {
        if (priorTerminalJob) setRecordingJob(priorTerminalJob);
        setRetryError(assessmentErrorDetail(error, translate, runtimeQuery.data?.provider));
        return;
      }
      if (error instanceof ApiClientError && error.responseStatus === 404) savedUpload.current = null;
      if (assessmentRequestAttempted && isIndeterminateAssessmentResponse(error)) {
        if (priorTerminalJob) setRecordingJob(priorTerminalJob);
        else updateRecording({ assessmentState: "uncertain" });
        setRetryResponseUnknown(true);
        setRetryError(flowErrorText(error, translate, "assessment", runtimeQuery.data?.provider));
        return;
      }
      setRecordingError(flowErrorText(error, translate, uploadPhaseStarted ? "upload" : "assessment", runtimeQuery.data?.provider));
    } finally {
      submittingRef.current = false;
      setIsSubmitting(false);
      setUploadProgress(null);
      uploadController.current = null;
    }
  };

  const handleRetry = async () => {
    if (recordingActive || saveInFlight.current || retryingRef.current || submittingRef.current || !attachedFile || !recording.job.assessmentId ||
        (lifecycleState !== "failed" && lifecycleState !== "cancelled")) return;
    retryingRef.current = true;
    setCancelError("");
    try {
      await handleSubmit(recording.job.assessmentId || undefined);
    } finally {
      retryingRef.current = false;
    }
  };

  const handleCancel = async () => {
    if (uploadController.current) {
      uploadController.current.abort();
      return;
    }
    if (!recording.job.assessmentId) {
      return;
    }

    try {
      setCancelError("");
      const response = await apiClient.cancelAssessment(recording.job.assessmentId);
      await queryClient.cancelQueries({ queryKey: queryKeys.assessment(response.assessment_id) });
      queryClient.setQueryData(queryKeys.assessment(response.assessment_id), response);
      setPollError("");
      setRecordingJob({
        assessmentId: response.assessment_id,
        status: response.status,
        phase: response.status === "failed" || response.status === "cancelled" ? response.last_phase || response.phase : response.phase,
        progress: response.progress,
        error: response.status === "failed" ? assessmentErrorDetail(response.error, translate, runtimeQuery.data?.provider)
          : response.status === "cancelled" ? translate("speak.job_status_cancelled") : "",
        reportPath: response.report_path ?? "",
      });
    } catch (error) {
      setCancelError(flowErrorText(error, translate, "assessment", runtimeQuery.data?.provider));
    }
  };

  return (
    <>
    {automatic && <section className="reading">
      <div ref={cue} className="accentPanel micCue" data-timed={count > 0 || undefined}>
        <h2 role="status" aria-live="polite" aria-atomic="true" data-testid={count ? "mic.countdown" : "mic.preparing"}>
          {count ? translate(automatic.remembered ? "task.starting" : "task.countdown", { count }) : translate("speak.recording_warming")}
        </h2>
        <Button data-testid="mic.cancel" onClick={() => exitMicrophone("cancel")}>{translate("common.cancel")}</Button>
      </div>
      <p lang={draft.learningLanguage}>{draft.promptText}</p>
    </section>}
    {INTERNAL_V5 && <div ref={stage} className="liveTask" />}
    <div style={{ display: automatic ? "none" : "grid", gap: "1rem", paddingBottom: "5rem" }}>
      {receiptSaveFailed && attachedFile && localSaveState === "saved" ? (
        <StatusBanner title={translate("draft.receipt_failed")} tone="warning">
          <Button onClick={draftRecovery.manageDrafts}>{translate("draft.manage_saved")}</Button>
        </StatusBanner>
      ) : null}
      {draftRecovery.supported && draftRecovery.error && !receiptSaveFailed && (localSaveUncertain || !(attachedFile && localSaveState === "failed")) ? (
        <StatusBanner title={translate(draftStoreErrorKey(draftRecovery.error.kind))} tone="warning">
          {draftRecovery.error.kind !== "uncertain" ? <p>{translate("draft.save_failed")}</p> : null}
          <Button onClick={draftRecovery.manageDrafts}>{translate("draft.manage_saved")}</Button>
        </StatusBanner>
      ) : null}
      {readinessBlocked && !speakingChecksPending && ownsTake ? (
        <div data-testid="speak.readiness_changed">
          <StatusBanner title={translate("first_run.readiness_changed_title")} tone="warning">
            <p>{blockedReadinessCheck ? readinessRowDetail(blockedReadinessCheck, translate) : translate("first_run.readiness_backend_unavailable")}</p>
            {!blockedReadinessCheck?.localProvider ? <p>{translate(blockedReadinessCheck?.rescueKey ?? "first_run.readiness_retry_backend")}</p> : null}
            <p>{translate("first_run.readiness_changed_body")}</p>
            <Button onClick={() => void readinessQuery.refetch()}>{translate("first_run.check_readiness")}</Button>
            {blockedReadinessCheck ? <LocalProviderRecovery row={blockedReadinessCheck} translate={translate}
              onNavigateToSetup={navigateFromRecovery} navigationDisabled={recoveryNavigationDisabled} /> : null}
          </StatusBanner>
        </div>
      ) : null}
      <div
        style={{
          display: "grid",
          gap: "1rem",
          gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 22rem), 1fr))",
          alignItems: "start",
        }}
        data-testid="speak.workspace"
      >
        <div style={{ display: "grid", gap: "1rem", minWidth: 0 }} data-testid="speak.prompt_column">
          <section style={cardStyle}>
            <h2
              style={{
                margin: 0,
                fontSize: "1.45rem",
                color: "var(--color-text)",
              }}
            >
              {translate("speak.prompt_title")}
            </h2>
            <p
              style={{
                margin: 0,
                color: "var(--color-text-muted)",
                fontWeight: 600,
              }}
            >
              {draft.themeLabel || translate("speak.prompt_title")}
            </p>
            <p
              style={{
                margin: 0,
                color: "var(--color-text-muted)",
                fontWeight: 600,
              }}
              data-testid="speak.session_summary"
              data-semantic-id="speak.session_summary"
            >
              {sessionSummary}
            </p>
            <blockquote
              style={{
                margin: 0,
                padding: "1rem",
                borderLeft: "4px solid var(--color-selected-border)",
                borderRadius: "0 8px 8px 0",
                backgroundColor: "var(--color-surface-subtle)",
                color: "var(--color-text)",
                fontSize: "1.05rem",
                lineHeight: 1.55,
                fontWeight: 600,
              }}
            >
              {draft.promptText || translate("speak.prompt_placeholder")}
            </blockquote>
          </section>
          {draft.retryOfSessionId && draft.retryGoalEligible && (
            <Card as="section" data-testid="speak-retry-brief" style={{ display: "grid", gap: "var(--space-3)" }}>
              <h2 ref={retryBriefHeadingRef} tabIndex={-1} style={{ margin: 0, fontSize: "var(--font-size-title)" }}>{translate("retry.brief_title")}</h2>
              <p style={{ margin: 0 }}>{translate("retry.brief_context", { task: draft.themeLabel || draft.promptText })}</p>
              <p style={{ margin: 0 }} data-testid="speak-retry-goal-text">
                {draft.coachingGoal.trim()
                  ? translate("retry.goal_value", { goal: draft.coachingGoal.trim() })
                  : translate("retry.no_goal")}
              </p>
              <Field label={translate("retry.goal_label")} value={draft.coachingGoal} maxLength={12000}
                disabled={recordingActive || isSubmitting || assessmentLocksTake || handoffWaitingForPlayback}
                onChange={event => {
                  if (handoffWaitingForPlayback) return;
                  const coachingGoal = event.target.value;
                  updateDraft({ coachingGoal });
                  if (draftRecovery.supported) void draftRecovery.saveSetup({ ...draft, coachingGoal }).catch(() => undefined);
                }}
                hint={translate("retry.brief_hint")} data-testid="speak-retry-goal" />
              <Button variant="quiet" disabled={recordingActive || isSubmitting || assessmentLocksTake || handoffWaitingForPlayback}
                onClick={() => {
                  if (handoffWaitingForPlayback) return;
                  updateDraft({ coachingGoal: "" });
                  if (draftRecovery.supported) void draftRecovery.saveSetup({ ...draft, coachingGoal: "" }).catch(() => undefined);
                }}>
                {translate("retry.clear_goal")}
              </Button>
            </Card>
          )}
          <SharingSummary route={sharingQuery.data} locale={locale}
            jobError={assessmentStatusQuery.data?.error?.code} />
        </div>
        <div style={{ display: "grid", gap: "1rem", minWidth: 0 }} data-testid="speak.recorder_column">
          <fieldset disabled={isSubmitting || localSaveState === "saving" || assessmentLocksTake} style={{ border: 0, padding: 0, margin: 0, minWidth: 0 }}>
          <RecorderPanel key={recorderKey} task={INTERNAL_V5 ? {
              onDiscard: () => { if (!attachedFile) navigate("/", { replace: true }); },
              stage, language: draft.learningLanguage, prompt: draft.promptText, number: draft.retryOfSessionId ? 2 : 1,
              goal: draft.retryGoalEligible ? draft.coachingGoal : "",
            } : undefined}
            onMicrophoneStatusChange={setMicrophoneStatus}
            onRecordingActiveChange={(active) => {
              setRecordingActive(active);
              setCaptureFeedbackMode(active ? (captureFeedbackMode ?? currentFeedbackMode) : null);
            }}
            takeChangesDisabled={handoffWaitingForPlayback}
            automatic={automatic} onCountdown={setCount}
            onAutomatic={result => {
              if (result === "recheck" || result === "problem") forgetInlineCheck();
              if (result) { setRecordingActive(false); setCaptureFeedbackMode(null); }
              setCount(0); setMicStep(result);
            }}
            microphoneSetupPassed={microphoneSetupPassed || Boolean(automatic) || (INTERNAL_V5 && recordingActive)}
            microphoneDeviceId={microphoneDeviceId}
            microphoneVoiceProcessing={microphoneVoiceProcessing}
            onSetupMicrophone={() => INTERNAL_V5 ? setMicStep("check") : navigate("/runtime-setup#runtime-setup-microphone")}
            canRemove={Boolean(attachedFile)}
            goalSeconds={draft.durationSec > 0 ? draft.durationSec : undefined}
          takeSeconds={inputMode === "record" && attachedFile ? recordedDurationSec : null}
            hint={translate("speak.recording_hint", { minimum: MIN_REVIEW_SECONDS })}
            downloadName={attachedFile?.name}
            inputMode={selectedMode}
            onFileSelected={handleFileSelected}
            onCopyOnly={INTERNAL_V5 && !draftRecovery.active?.take ? file => finishCapture({
              id: activeMatches ? draftRecovery.active!.draftId : "", file, context: null,
            }) : undefined}
            onBeforeReplace={confirmReplace}
            onPrepareRecording={draftRecovery.supported ? prepareRecording : undefined}
            onBeforeRemove={confirmRemove}
            onInputModeChange={handleInputModeChange}
            onRemove={() => { void handleRemove(); }}
            previewUrl={previewUrl}
            onPlaybackChange={setPreviewPlaying}
            preferStatusMessage={draftRecovery.supported && localSaveState === "saved" && lifecycleState === "idle" && !isSubmitting}
            showReadyCheckpoint={false}
            statusMessage={statusMessage}
            statusTone={
              cancelError || retryError || pollError || lifecycleState === "failed"
                ? "error"
                : lifecycleState === "cancelled"
                  ? "warning"
                  : localSaveState === "failed" ? "warning"
                  : shortRecording ? "warning"
                  : localSaveState === "saved" || (!draftRecovery.supported && hasAttachment)
                    ? "success"
                    : "info"
            }
            translate={translate}
          />
          {attachedFile && (selectedCaf || (draftRecovery.supported && localSaveState === "failed")) ?
            <p role="note" data-testid="speak.local_recovery_notice">{translate(selectedCaf
              ? "draft.format_caf_error" : "draft.recovery_unavailable_notice")}</p> : null}
          {draftRecovery.browserOnly && attachedFile ? <p role="note">{translate("draft.browser_unsupported")}</p> : null}
          {draftRecovery.supported && inputMode === "upload" && attachedFile && !selectedCaf && localSaveState === "failed" && !localSaveUncertain ? (
            <Button disabled={handoffWaitingForPlayback || durationChecking} onClick={() => void keepSelectedFile()}>{translate("draft.retry_save_action")}</Button>
          ) : null}
          {draftRecovery.supported && inputMode === "record" && attachedFile && localSaveState === "failed" && recordedDurationSec !== null ? (
            <Button disabled={handoffWaitingForPlayback} onClick={() => void saveRecordedTake(attachedFile, recordedDurationSec)}>{translate("draft.retry_save_action")}</Button>
          ) : null}
          </fieldset>
          {lifecycleState === "completed" && review.reportId && previewPlaying ? (
            <StatusBanner title={translate("speak.result_ready_title")} tone="success">
              {translate("speak.result_ready_after_playback")}
              <Button type="button" data-testid="speak.view_result" onClick={() => navigate("/review")}>
                {translate("speak.view_result")}
              </Button>
            </StatusBanner>
          ) : null}
          {firstTakeJustRecorded && recordedDurationSec !== null && inputMode === "record" ? (
            <div data-testid="speak.first_take_milestone">
              <StatusBanner title={translate("first_run.milestone_title")} tone="success">
                {translate("first_run.milestone_body")}
              </StatusBanner>
            </div>
          ) : null}
          {cloudConsentPending && (
            <Card as="section" data-testid="speak-cloud-tutor-consent" tabIndex={-1}
              aria-labelledby="speak-cloud-tutor-consent-title" style={{
              display: "grid", gap: "0.75rem", position: "fixed", zIndex: 20,
              right: "max(1rem, calc((100vw - 1200px) / 2))", bottom: "1rem",
              width: "min(34rem, calc(100vw - 2rem))", maxHeight: "calc(100vh - 2rem)", overflowY: "auto",
              boxShadow: "0 18px 40px var(--color-shadow-ambient)",
            }}>
              <h2 id="speak-cloud-tutor-consent-title" style={{ margin: 0 }}>{translate("tutor.consent_title")}</h2>
              <CloudConsentDetails route={sharingQuery.data} locale={locale} />
              <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
                <Button size="large" variant="primary" onClick={() => {
                  const route = sharingQuery.data;
                  if (!route?.available) return;
                  if (route.fingerprint === cloudConsentFingerprint.current) rememberCloudConsent(route);
                  void handleSubmit(cloudConsentResumeId.current, true);
                }}>{translate("tutor.consent_confirm")}</Button>
                <Button onClick={() => { cloudConsentResumeId.current = undefined; cloudConsentFingerprint.current = undefined; setCloudConsentPending(false); }}>{translate("tutor.consent_cancel")}</Button>
              </div>
            </Card>
          )}
          <AssessmentStatusPanel
            assessmentStatus={lifecycleState === "queued" || lifecycleState === "running" ? assessmentStatusQuery.data : undefined}
            contextDisabled={isSubmitting || localSaveState === "saving"}
            pollFailed={Boolean(pollError)}
            uploadStartedAt={uploadStartedAt}
            uploadUpdatedAt={uploadUpdatedAt}
            uploading={uploadProgress !== null}
            uploaded={uploaded}
            canRetry={!readinessBlocked && Boolean(recording.job.assessmentId) && Boolean(attachedFile) && !shortRecording && Boolean(sharingQuery.data?.available) && (lifecycleState === "failed" || lifecycleState === "cancelled")}
            retryDisabled={recordingActive || localSaveState === "saving" || isSubmitting}
            mediaMessage={mediaMessage}
            canCancel={uploadProgress !== null || lifecycleState === "queued" || lifecycleState === "running"}
            handoffHint={handoffHint}
            labelValue={recording.labelInput}
            lifecycleState={lifecycleState}
            notesValue={recording.notesInput}
            onCancel={handleCancel}
            onRetry={handleRetry}
            onLabelChange={(value) => {
              if (submittingRef.current || saveInFlight.current) return;
              updateRecordingInputs(value, recording.notesInput);
              updateDraft({ labelInput: value });
              if (draftRecovery.supported &&
                  (draftRecovery.active?.status === "setup" || draftRecovery.active?.status === "take_ready")) {
                void draftRecovery.saveSetup({ ...draft, labelInput: value }).catch(() => undefined);
              }
            }}
            onNotesChange={(value) => {
              if (submittingRef.current || saveInFlight.current) return;
              updateRecordingInputs(recording.labelInput, value);
            }}
            onSubmit={() => void handleSubmit()}
            phaseMessage={phaseMessage(translate, recording.job.phase, lifecycleState)}
            runtimeDetail={runtimeDetail}
            statusMessage={uploadProgress !== null ? translate("speak.upload_progress", { percent: uploadProgress }) : isSubmitting ? translate("speak.assessing")
              : takeStatusOnly ? "" : statusMessage}
            submitDisabled={!canSubmitLiveAttachment || isSubmitting}
            submitDisabledHelp={submitDisabledHelp}
            submitDescribedBy="speak-recording-status"
            translate={translate}
            warningMessage={
              !chatgptHandoff && runtime?.requires_api_key && !runtime.has_api_key
                ? translate(runtime.provider === "chatgpt" || runtime.provider === "xai" || runtime.provider === "groq" ? "chatgpt.missing_access" : "speak.openrouter_missing_key")
                : null
            }
          />
        </div>
      </div>
      <SpeakStatusRail phase={confidencePhase} translate={translate} />
    </div>
    {INTERNAL_V5 && (automatic || recordingActive) && <TranscriptionChoice compact />}
    </>
  );
};
