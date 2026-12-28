import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { CloudSettingsPanel, cloudRequest } from "@/components/setup/CloudSettingsPanel";
import { PrimaryTutorConnection } from "@/components/setup/PrimaryTutorConnection";
import { LocalTutorAppHelp } from "@/components/setup/LocalTutorAppHelp";
import { LOCAL_TUTOR_ENABLED, isLocalTutorConnection } from "@/lib/setup/tutorCapabilities";
import { RuntimeConnectionForm } from "@/components/setup/RuntimeConnectionForm";
import { ConnectionStatusPanel } from "@/components/setup/ConnectionStatusPanel";
import { MicrophoneTestPanel, useMicrophoneTest } from "@/components/setup/MicrophoneTestPanel";
import { SetupReadinessPanel } from "@/components/setup/SetupReadinessPanel";
import { WhisperDiskSpace, WhisperDownloadProgress } from "@/components/setup/WhisperDownloadProgress";
import { FirstRunPreview } from "@/components/setup/FirstRunPreview";
import { Button } from "@/components/ui/Button";
import { Card, Disclosure } from "@/components/ui/Card";
import { StatusBanner } from "@/components/ui/StatusBanner";
import { apiClient, ApiClientError } from "@/lib/api/client";
import type {
  ConnectionSecretState,
  DiagnosticItem,
  ReadinessResponse,
  RuntimeConnectionDraft,
  RuntimeSettingsConnection,
  RuntimeSettingsResponse,
  RuntimeSettingsSaveRequest,
} from "@/lib/api/types";
import { createTranslator, semanticAttributes, SEMANTIC_IDS } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { applyModeWhenIdle } from "@/lib/setup/useTakeGuard";
import { useTutorChoice, refreshTutor } from "@/lib/setup/useTutorStatus";
import { defaultModelForProvider, describeConnectionError } from "@/lib/setup/localTutor";
import { mayUseAccountRoutes, readAgeBand } from "@/lib/setup/ageGate";
import { decideSetupContinue } from "@/lib/setup/continuePolicy";
import { HAS_GATED_FREE_TUTOR, PRIMARY_TUTOR_ROUTE } from "@/lib/setup/primaryTutorRoute";
import { modelProviderName } from "@/lib/setup/sharing";
import {
  buildSetupReadinessRows,
  canEnterSpeak,
  canRecord,
  canContinueWithCheck,
  isBlockingSetupReadinessRow,
  otherAccountNotice,
  resolveSetupReadinessAction,
  type SetupReadinessKey,
} from "@/lib/setup/readiness";
import { useReadiness } from "@/lib/setup/useReadiness";
import { displayWhisperCachePath, LOCAL_WHISPER_MODEL, useWhisperModelDownload } from "@/lib/setup/useWhisperModelDownload";
import { useAppStore } from "@/lib/state/appStore";
import styles from "./SetupRoute.module.css";

const cardStyle = {
  display: "grid",
  gridTemplateColumns: "minmax(0, 1fr)",
  gap: "0.875rem",
  minWidth: 0,
  maxWidth: "100%",
  overflowWrap: "anywhere",
  padding: "1.25rem",
  border: "1px solid var(--color-border-decorative)",
  borderRadius: "8px",
  backgroundColor: "var(--color-surface)",
  boxShadow: "0 18px 40px var(--color-shadow-ambient)",
} as const;

const actionButtonStyle = {
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  minHeight: "44px",
  padding: "0.75rem 1rem",
  borderRadius: "8px",
  border: "1px solid var(--color-border-control)",
  backgroundColor: "var(--color-surface)",
  color: "var(--color-text)",
  fontWeight: 600,
  font: "inherit",
} as const;

const inputStyle = {
  width: "100%",
  minWidth: 0,
  minHeight: "44px",
  borderRadius: "8px",
  border: "1px solid var(--color-border-control)",
  padding: "0.7rem 0.8rem",
  font: "inherit",
  color: "var(--color-text)",
  backgroundColor: "var(--color-surface)",
} as const;

const findDiagnostic = (items: DiagnosticItem[], key: string): DiagnosticItem | undefined =>
  items.find((item) => item.key === key);

const renderDiagnosticText = (
  item: DiagnosticItem | undefined,
  translate: ReturnType<typeof createTranslator>,
): string | null => {
  if (!item) {
    return null;
  }

  return translate(item.detail_key, item.detail_args as Record<string, string | number>);
};

const buildDefaultDraft = (
  translate: ReturnType<typeof createTranslator>,
): RuntimeConnectionDraft => ({
  provider_choice: "openrouter",
  label: translate("runtime_setup.provider_options.openrouter.label"),
  model: defaultModelForProvider("openrouter"),
  base_url: PRIMARY_TUTOR_ROUTE.baseUrl,
  api_key: "",
  openrouter_http_referer: "",
  openrouter_app_title: "",
});

const buildDraftFromConnection = (
  connection: RuntimeSettingsConnection | null,
  translate: ReturnType<typeof createTranslator>,
): RuntimeConnectionDraft =>
  connection
    ? {
        connection_id: connection.connection_id,
        provider_choice: connection.provider_choice,
        label: connection.label,
        model: connection.model,
        base_url: connection.base_url,
        api_key: "",
        openrouter_http_referer: connection.openrouter_http_referer,
        openrouter_app_title: connection.openrouter_app_title,
      }
    : buildDefaultDraft(translate);

/** Bind a test to one connection and its working configuration; the label does not matter. */
const connectionTestKey = (connection: RuntimeConnectionDraft): string =>
  JSON.stringify([
    connection.connection_id,
    connection.provider_choice,
    connection.model,
    connection.base_url,
    connection.api_key,
    connection.openrouter_http_referer,
    connection.openrouter_app_title,
  ]);

const errorDetail = (caught: unknown): string =>
  caught instanceof ApiClientError && caught.code === "validation_error"
    ? caught.detail
    : caught instanceof Error
      ? caught.message
      : String(caught);

export const SetupRoute = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const { hash } = location;
  const navigation = location.state as { returnTo?: string; connectionId?: string; settingsFrom?: string; from?: string } | null;
  const returningToSpeak = navigation?.returnTo === "/speak";
  const returningToSettings = navigation?.returnTo === "/settings";
  const returningToReview = navigation?.returnTo === "/review";
  const requestedConnectionId = navigation?.connectionId || (returningToSettings ? "__new__" : null);
  const [otherWaysOpen, setOtherWaysOpen] = useState(Boolean(hash) || returningToSettings);
  const ageBand = readAgeBand();
  const [ageMessage, setAgeMessage] = useState("");
  const [connectRequest, setConnectRequest] = useState(0);
  const [primaryConnecting, setPrimaryConnecting] = useState(false);
  const [showFeedbackChoice, setShowFeedbackChoice] = useState(false);
  const [pendingOtherWaysTarget, setPendingOtherWaysTarget] = useState<string | null>(null);
  useEffect(() => { if (hash || returningToSettings) setOtherWaysOpen(true); }, [hash, returningToSettings]);
  useEffect(() => {
    if (hash === "#runtime-setup-microphone" || hash === "#runtime-setup-cloud" || hash === "#runtime-setup-connection") {
      const section = document.getElementById(hash.slice(1));
      section?.scrollIntoView?.({ block: "start" });
      if (hash === "#runtime-setup-cloud") section?.focus();
    }
  }, [hash, location.key, otherWaysOpen]);
  const queryClient = useQueryClient();
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const draft = useAppStore((state) => state.draft);
  const setActiveConnectionId = useAppStore((state) => state.setActiveConnectionId);
  const setCurrentPage = useAppStore((state) => state.setCurrentPage);
  const setSetupComplete = useAppStore((state) => state.setSetupComplete);
  const setFeedbackMode = useAppStore((state) => state.setFeedbackMode);
  const feedbackMode = useAppStore((state) => state.preferences.feedbackMode);
  const setupComplete = useAppStore((state) => state.preferences.setupComplete);

  const translate = createTranslator(locale);
  const microphoneTest = useMicrophoneTest();

  const selectedWhisperModel = LOCAL_WHISPER_MODEL;
  const [detectedModelMessage, setDetectedModelMessage] = useState("");
  const [detectedModels, setDetectedModels] = useState<string[]>([]);
  const [detectedModelsProvider, setDetectedModelsProvider] = useState("");
  const [passiveDetectedModels, setPassiveDetectedModels] = useState(false);
  const [formStatus, setFormStatus] = useState<
    "idle" | "testing" | "test-succeeded" | "test-failed" | "saving" | "save-failed" | "saved" | "saved-untested"
  >("idle");
  const [formStatusMessage, setFormStatusMessage] = useState("");
  const [isBusy, setIsBusy] = useState(false);
  const [detectedModelTone, setDetectedModelTone] = useState<"info" | "error">("info");
  // The most recent connection test: which draft it covered and whether it passed.
  const [lastTest, setLastTest] = useState<{ key: string; passed: boolean; testedAt: string } | null>(null);
  const [cloudOptionsOpen, setCloudOptionsOpen] = useState(hash === "#runtime-setup-cloud");
  const [cloudPanelOpened, setCloudPanelOpened] = useState(hash === "#runtime-setup-cloud");
  const focusedNavigationKey = useRef<string | null>(null);

  const runtimeQuery = useQuery({
    queryKey: queryKeys.runtime,
    queryFn: () => apiClient.getRuntime(),
  });

  const diagnosticsQuery = useQuery({
    queryKey: queryKeys.diagnostics,
    queryFn: () => apiClient.getDiagnostics(),
  });

  const runtimeSettingsQuery = useQuery({
    queryKey: ["runtime", "settings"],
    queryFn: () => apiClient.getRuntimeSettings(),
  });

  const runtime = runtimeQuery.data;
  const runtimeSettings = runtimeSettingsQuery.data;
  const choice = useTutorChoice(runtimeSettings?.tutor_revision);
  const practise = () => choice.choose("local", { onSuccess: () => navigate("/session-setup") });
  const activeConnection = useMemo(() => {
    if (!runtimeSettings) {
      return null;
    }
    return (
      runtimeSettings.connections.find(
        (connection) => connection.connection_id === runtimeSettings.active_connection_id,
      ) ??
      runtimeSettings.connections.find((connection) => connection.is_default) ??
      null
    );
  }, [runtimeSettings]);
  const [secondaryId, setSecondaryId] = useState("");
  const secondary = activeConnection && secondaryId !== activeConnection.connection_id &&
    runtimeSettings?.connections.find(c => c.connection_id === secondaryId);
  const selectAccount = useMutation({
    mutationFn: (id: string) => apiClient.postRuntimeSettingsSetDefault(id),
    onSuccess: async result => {
      setActiveConnectionId(result.active_connection_id);
      await refreshTutor(queryClient);
      setSecondaryId("");
    },
  });
  const cloudSettingsQuery = useQuery({
    queryKey: ["runtime", "cloud"],
    queryFn: () => cloudRequest<{ settings: { openrouter_modes: Record<string, string>; paid_fallback_enabled: boolean } }>(),
    enabled: mayUseAccountRoutes(ageBand) && (!returningToSettings || (activeConnection?.provider_choice === "openrouter" &&
      (!requestedConnectionId || requestedConnectionId === activeConnection.connection_id))),
  });
  const primaryConnected = HAS_GATED_FREE_TUTOR && activeConnection?.provider_choice === PRIMARY_TUTOR_ROUTE.providerChoice &&
    activeConnection.has_api_key && activeConnection.secret_state === "present" &&
    activeConnection.model === PRIMARY_TUTOR_ROUTE.model &&
    cloudSettingsQuery.data?.settings.openrouter_modes[activeConnection.connection_id] === "free";
  const localTutorAsr = activeConnection?.model === "google/gemini-4-hydrogen" ||
    activeConnection?.model === "google/gemini-3.8-flash" ||
    activeConnection?.model === "anthropic/claude-sonnet-5.5" ||
    activeConnection?.provider_choice === "openrouter" && activeConnection.model.endsWith(":free");
  const whisperDownload = useWhisperModelDownload(selectedWhisperModel, {
    enabled: feedbackMode === "chatgpt_handoff" || runtimeSettings?.asr_provider !== "groq" || localTutorAsr,
  });
  const whisperStatusQuery = whisperDownload.statusQuery;
  const autoWhisperStarted = useRef(false);

  useEffect(() => {
    setCurrentPage("runtime_setup");
  }, [setCurrentPage]);

  const diagnosticsItems = diagnosticsQuery.data?.items ?? [];
  const whisperItem = findDiagnostic(diagnosticsItems, "whisper");
  const readinessQuery = useReadiness();
  const checkTutor = feedbackMode === "chatgpt_handoff" && mayUseAccountRoutes(ageBand);
  const tutorReadinessQuery = useReadiness("openrouter", checkTutor);
  const [connectionDraft, setConnectionDraft] = useState<RuntimeConnectionDraft | null>(null);
  // Refreshing after a choice conflict must not reset a different, unsaved form.
  const [draftOwner, setDraftOwner] = useState<{ page: string; account: RuntimeSettingsConnection | null }>();
  const unsavedConnection = draftOwner?.page === location.key;
  const selectedEditingConnection = requestedConnectionId && requestedConnectionId !== "__new__"
    ? runtimeSettings?.connections.find((connection) => connection.connection_id === requestedConnectionId) ?? null
    : requestedConnectionId === "__new__" ? null : activeConnection;
  const editingConnection = unsavedConnection ? draftOwner.account :
    !LOCAL_TUTOR_ENABLED && isLocalTutorConnection(selectedEditingConnection) ? null : selectedEditingConnection;
  const setUnsavedConnection = useCallback((dirty: boolean) => {
    setDraftOwner(dirty ? { page: location.key, account: editingConnection } : undefined);
  }, [location.key, editingConnection]);
  const missingRequestedConnection = Boolean(requestedConnectionId && requestedConnectionId !== "__new__" && runtimeSettings && !editingConnection);
  useEffect(() => {
    if (!otherWaysOpen || missingRequestedConnection || focusedNavigationKey.current === location.key) return;
    const modelRequested = hash === "#runtime-setup-model";
    if (!modelRequested && hash !== "#runtime-setup-connection" && !(returningToSettings && !hash)) return;
    if (requestedConnectionId && !runtimeSettings) return;
    const target = modelRequested
      ? document.querySelector<HTMLElement>('[data-testid="runtime_connection.model"]')
      : document.getElementById(returningToSettings ? "runtime-setup-connection-heading" : "runtime-setup-connection");
    if (!target) return;
    focusedNavigationKey.current = location.key;
    target.focus();
    target.scrollIntoView?.({ block: modelRequested ? "center" : "start" });
  }, [returningToSettings, requestedConnectionId, hash, runtimeSettings, missingRequestedConnection, location.key, otherWaysOpen]);
  const returnToSettings = (focusConnectionId?: string, saveNotice?: "session-only", connectionNotice?: string,
    saveVerified?: boolean, savedSecondary = false) => navigate("/settings", {
    state: { from: navigation?.settingsFrom, focusConnectionId, fromSetup: true, saveNotice, connectionNotice, saveVerified, savedSecondary },
  });
  const whisperMessageFromDiagnostics =
    renderDiagnosticText(whisperItem, translate) ?? translate("runtime_setup.cache_missing");
  const whisperDownloadView = whisperDownload.view;
  const whisperStatusMessage =
    whisperDownloadView.phase === "failed"
      ? translate(whisperDownloadView.errorCode === "storage_error" ? "runtime_setup.whisper_disk_space_error" : "runtime_setup.whisper_download_failed")
      : whisperDownloadView.phase === "ready"
        ? translate("runtime_setup.whisper_ready", {
            path: displayWhisperCachePath(whisperStatusQuery.data?.cached_path || selectedWhisperModel),
          })
        : whisperDownload.isBusy
          ? translate("runtime_setup.whisper_downloading")
        : whisperStatusQuery.data?.cached
          ? translate("runtime_setup.cache_ready", { path: displayWhisperCachePath(whisperStatusQuery.data.cached_path) })
          : whisperMessageFromDiagnostics;
  const readinessRows = buildSetupReadinessRows({
    readiness: readinessQuery.data,
    readinessError: readinessQuery.isError && !readinessQuery.data,
    readinessPending: readinessQuery.isPending,
    speechDownloadActive: whisperDownload.isBusy,
    microphoneStatus: microphoneTest.status,
    microphoneSetupPassed: microphoneTest.passed,
  });

  const readinessSpeechProvider = readinessQuery.data?.checks.find((check) => check.key === "speech_recognition")?.detail_args.provider;
  const cloudAsr = feedbackMode !== "chatgpt_handoff" && !localTutorAsr && (readinessSpeechProvider
    ? readinessSpeechProvider === "groq"
    : runtimeSettings?.asr_provider === "groq");
  useEffect(() => {
    const status = whisperStatusQuery.data;
    if (!runtimeSettings || !readinessQuery.data || cloudAsr || autoWhisperStarted.current || !status ||
        status.cached || status.download || whisperDownload.view.phase !== "idle") return;
    autoWhisperStarted.current = true;
    void whisperDownload.start();
  }, [runtimeSettings, readinessQuery.data, cloudAsr, whisperStatusQuery.data, whisperDownload.start, whisperDownload.view.phase]);
  const cloudDisclosureOpen = cloudAsr || hash === "#runtime-setup-cloud" || cloudOptionsOpen;
  useEffect(() => {
    if (cloudDisclosureOpen) setCloudPanelOpened(true);
  }, [cloudDisclosureOpen]);
  const recommendedLocalPath = LOCAL_TUTOR_ENABLED && !cloudAsr &&
    ["ollama", "ollama_local"].includes(activeConnection?.provider_choice ?? runtime?.provider ?? "");
  const canPullRecommendedModel = LOCAL_TUTOR_ENABLED && Boolean(activeConnection && connectionDraft &&
    editingConnection?.connection_id === activeConnection.connection_id &&
    connectionDraft.connection_id === activeConnection.connection_id &&
    ["ollama", "ollama_local"].includes(activeConnection.provider_choice) &&
    connectionDraft.provider_choice === activeConnection.provider_choice &&
    connectionDraft.base_url.trim().replace(/\/+$/, "") === activeConnection.base_url.trim().replace(/\/+$/, "") &&
    connectionDraft.model === activeConnection.model);
  const requiredRows = readinessRows.filter((row) => row.key !== "sample_check");
  const setupReady = canRecord(requiredRows);
  const setupCanContinue = canEnterSpeak(requiredRows);
  const aiTutorReady = readinessRows.some((row) => row.key === "ai_tutor" && row.status === "ready");
  const tutorRecheckFailed = readinessQuery.data?.tutorRefresh === "unavailable";
  const retryTutor = tutorRecheckFailed && feedbackMode !== "chatgpt_handoff" && ageBand === "18_plus";
  const tutorAvailable = (checks: typeof readinessQuery.data) =>
    checks?.checks.some((check) => check.key === "ai_tutor" && check.state === "available") ?? false;
  const getContinueDecision = (target: string, connectIfNeeded = false) => decideSetupContinue({
    ageBand,
    savedFeedbackMode: feedbackMode,
    activeConnectionIsLocal: isLocalTutorConnection(activeConnection),
    cloudSettingsPending: cloudSettingsQuery.isPending,
    savedTutorReady: tutorAvailable(readinessQuery.data),
    savedTutorPending: readinessQuery.tutorPending,
    normalTutorReady: tutorAvailable(tutorReadinessQuery.data),
    normalTutorPending: tutorReadinessQuery.tutorPending,
    hasGatedFreeTutor: HAS_GATED_FREE_TUTOR,
    primaryConnected: Boolean(primaryConnected),
    connectIfNeeded,
    target,
  });
  const primaryContinueDecision = getContinueDecision("/session-setup", true);
  const returnCheck = requiredRows.find((row) => row.key !== "microphone" && isBlockingSetupReadinessRow(row) && !canContinueWithCheck(row.status));
  useEffect(() => {
    if (!showFeedbackChoice || primaryContinueDecision.action !== "choose_feedback") return;
    const choice = document.getElementById("tutor-access-feedback-choice");
    choice?.scrollIntoView?.({block:"start", behavior:"smooth"});
    choice?.focus();
  }, [showFeedbackChoice, primaryContinueDecision.action]);

  const initialDraft = buildDraftFromConnection(editingConnection, translate);
  const formResetToken = JSON.stringify({
    connectionId: editingConnection?.connection_id || requestedConnectionId || "",
    label: editingConnection?.label || "",
    model: editingConnection?.model || "",
    baseUrl: editingConnection?.base_url || "",
    secretState: editingConnection?.secret_state || "absent",
    lastTestedAt: editingConnection?.last_tested_at || "",
  });
  const initialSecretState = (editingConnection?.secret_state || "absent") as ConnectionSecretState;

  const handleInvalidateRuntime = () => Promise.all([
    refreshTutor(queryClient),
    queryClient.invalidateQueries({ queryKey: ["ollama-setup-probe"] }),
  ]);

  const handleOllamaReady = (models: string[], afterLaunch: boolean) => {
    setDetectedModels(models);
    setDetectedModelsProvider("ollama_local");
    setPassiveDetectedModels(true);
    if (afterLaunch) {
      setFormStatus("idle");
      setFormStatusMessage("");
    }
  };

  const handleDetectLocalModels = async (connection: RuntimeConnectionDraft) => {
    setIsBusy(true);
    setDetectedModelTone("info");
    setDetectedModelMessage(translate("runtime_setup.detecting_local_models"));
    try {
      const response = await apiClient.postRuntimeSettingsTestConnection({
        discover_only: true,
        connection: {
          ...connection,
          model: "",
        },
      });
      setDetectedModels(response.discovered_models);
      setDetectedModelsProvider(connection.provider_choice);
      setPassiveDetectedModels(false);
      if (response.discovered_models.length > 0) {
        setDetectedModelMessage(
          translate("runtime_setup.detected_local_models_message", {
            count: response.discovered_models.length,
            endpoint: response.health_endpoint,
          }),
        );
      } else {
        setDetectedModelMessage(
          translate("runtime_setup.detected_local_models_empty", {
            endpoint: response.health_endpoint,
          }),
        );
      }
    } catch (caught) {
      const detail = errorDetail(caught);
      setDetectedModels([]);
      setDetectedModelsProvider("");
      setDetectedModelTone("error");
      setDetectedModelMessage(
        describeConnectionError({ detail, providerChoice: connection.provider_choice, translate }) ??
          translate("runtime_setup.detected_local_models_failed"),
      );
    } finally {
      setIsBusy(false);
    }
  };

  const handleProviderChange = () => {
    setDetectedModels([]);
    setDetectedModelsProvider("");
    setPassiveDetectedModels(false);
    setDetectedModelMessage("");
    setDetectedModelTone("info");
    setFormStatus("idle");
    setFormStatusMessage("");
  };

  useEffect(handleProviderChange, [requestedConnectionId]);

  const scrollToSetupSection = (id: string) => {
    document.getElementById(id)?.scrollIntoView?.({
      block: "start",
      behavior: "smooth",
    });
  };
  useEffect(() => {
    if (!otherWaysOpen || !pendingOtherWaysTarget) return;
    document.getElementById(pendingOtherWaysTarget)?.scrollIntoView?.({ block: "start", behavior: "smooth" });
    setPendingOtherWaysTarget(null);
  }, [otherWaysOpen, pendingOtherWaysTarget]);

  const revealOtherWaysSection = (id: string) => {
    setOtherWaysOpen(true);
    setPendingOtherWaysTarget(id);
  };

  const continueToPractice = (target: string, connectIfNeeded = false) => {
    if (choice.pending) return;
    const decision = getContinueDecision(target, connectIfNeeded);
    if (decision.action === "age_required") {
      setAgeMessage(translate("age_gate.required"));
      scrollToSetupSection("primary-setup-path");
      return;
    }
    if (decision.action === "wait") return;
    if (decision.action === "choose_feedback") {
      setShowFeedbackChoice(true);
      return;
    }
    if (decision.action === "other_ways") {
      setAgeMessage(translate("primary_setup.no_gated_model"));
      setOtherWaysOpen(true);
      return;
    }
    if (decision.signIn) {
      setConnectRequest((value) => value + 1);
      return;
    }
    if (decision.feedbackMode === "chatgpt_handoff") setSetupComplete(true);
    if (decision.route) navigate(decision.route);
  };

  const handleSetupReadinessAction = (key: SetupReadinessKey) => {
    if (key === "microphone") {
      scrollToSetupSection("runtime-setup-microphone");
      if (microphoneTest.phase === "idle") void microphoneTest.start();
      return;
    }
    if (key === "ai_tutor" && tutorRecheckFailed) { void readinessQuery.refetch(); return; }
    if (key === "ai_tutor" && readinessQuery.data?.checks.some(check => check.key === key && check.reason === "spending_limit")) {
      setCloudOptionsOpen(true);
      setCloudPanelOpened(true);
      revealOtherWaysSection("runtime-setup-cloud");
      return;
    }
    if (key === "speech_recognition" && cloudAsr) { revealOtherWaysSection("runtime-setup-cloud"); return; }
    if (key === "speech_recognition" && !whisperDownload.isBusy && !whisperStatusQuery.data?.cached) {
      void whisperDownload.start();
    }
    const target = resolveSetupReadinessAction(key);
    if (target.kind === "refresh") { void readinessQuery.refetch(); return; }
    if (target.kind === "section") {
      if (target.value === "runtime-setup-connection") revealOtherWaysSection(target.value);
      else scrollToSetupSection(target.value);
      return;
    }
    continueToPractice(target.value);
  };

  const handleTestConnection = async (connection: RuntimeConnectionDraft) => {
    setIsBusy(true);
    setFormStatus("testing");
    setFormStatusMessage(translate("runtime_setup.testing_connection"));
    try {
      const response = await apiClient.postRuntimeSettingsTestConnection({ connection });
      setDetectedModels(response.discovered_models);
      setDetectedModelsProvider(connection.provider_choice);
      setPassiveDetectedModels(false);
      // With an empty model the service tests its first listed model, which is also
      // the one the form fills in; record that model so the following save matches.
      const testedModel = connection.model || response.discovered_models[0] || "";
      setLastTest({ key: connectionTestKey({ ...connection, model: testedModel }), passed: true, testedAt: response.tested_at || new Date().toISOString() });
      await queryClient.invalidateQueries({ queryKey: queryKeys.readiness });
      setFormStatus("test-succeeded");
      setFormStatusMessage(
        translate("runtime_setup.test_message", {
          endpoint: response.health_endpoint,
          base_url: response.base_url,
          model: connection.model || response.discovered_models[0] || "-",
          preview: response.content_preview || "-",
        }),
      );
    } catch (caught) {
      const detail = errorDetail(caught);
      setLastTest({ key: connectionTestKey(connection), passed: false, testedAt: new Date().toISOString() });
      setFormStatus("test-failed");
      await queryClient.invalidateQueries({ queryKey: queryKeys.readiness });
      setFormStatusMessage(
        describeConnectionError({
          detail,
          providerChoice: connection.provider_choice,
          model: connection.model,
          translate,
        }) ?? (caught instanceof ApiClientError
          ? translate("runtime_setup.test_error", { detail })
          : translate("runtime_setup.test_error_generic")),
      );
    } finally {
      setIsBusy(false);
    }
  };

  const handleSave = async ({
    clearSavedSecret,
    draft: connection,
  }: {
    clearSavedSecret: boolean;
    draft: RuntimeConnectionDraft;
  }) => {
    setIsBusy(true);
    setFormStatus("saving");
    setFormStatusMessage(translate("runtime_setup.save_connection"));
    // Keep a saved test result only while the fields used for that test stay unchanged.
    const unchangedConnection = Boolean(
      editingConnection &&
      connection.connection_id === editingConnection.connection_id &&
      connection.provider_choice === editingConnection.provider_choice &&
      connection.model === editingConnection.model &&
      connection.base_url === editingConnection.base_url &&
      (connection.openrouter_http_referer ?? "") === (editingConnection.openrouter_http_referer ?? "") &&
      (connection.openrouter_app_title ?? "") === (editingConnection.openrouter_app_title ?? "") &&
      !connection.api_key &&
      !clearSavedSecret,
    );
    // A save counts as working setup when this draft passed a test, or readiness
    // confirms an unchanged active connection with prior passing evidence.
    // Temporary until setupComplete is removed. A previous success only
    // qualifies this save for a fresh check, even if a refresh failed.
    const needsRefresh = readinessQuery.data?.tutorRefresh !== undefined;
    const priorRevision = queryClient.getQueryData<ReadinessResponse>(queryKeys.readiness)?.tutor?.revision;
    const unchangedWorkingConnection = Boolean(
      unchangedConnection && feedbackMode !== "chatgpt_handoff" && (aiTutorReady || needsRefresh) &&
      (setupComplete || editingConnection?.last_test_status === "passed") &&
      editingConnection?.last_test_status !== "failed" &&
      editingConnection?.connection_id === activeConnection?.connection_id,
    );
    // A test that used the saved key no longer counts once that key is being removed.
    const credentialRemoved = clearSavedSecret && !connection.api_key;
    const matchingTest = !credentialRemoved && lastTest?.key === connectionTestKey(connection) ? lastTest : null;
    const working = !credentialRemoved &&
      // A test of this exact draft decides; a failed test beats the readiness fallback,
      // which only checks that a cloud key exists, not that it works.
      (matchingTest ? matchingTest.passed : unchangedWorkingConnection);
    const testMetadata: Pick<RuntimeSettingsSaveRequest, "last_test_status" | "last_tested_at"> = matchingTest
      ? { last_test_status: matchingTest.passed ? "passed" : "failed", last_tested_at: matchingTest.testedAt }
      : unchangedConnection ? {} : { last_test_status: "", last_tested_at: "" };
    try {
      const response = await apiClient.putRuntimeSettings({
        ui_locale: locale,
        whisper_model: selectedWhisperModel,
        clear_saved_secret: clearSavedSecret,
        ...(activeConnection && connection.connection_id && connection.connection_id !== activeConnection.connection_id ? { keep_active: true } : {}),
        ...testMetadata,
        connection,
      });
      setDraftOwner(undefined);
      // Keep a failed test of this saved configuration authoritative on later
      // saves, even when cloud readiness only confirms that a key exists.
      if (!(unchangedConnection && matchingTest && !matchingTest.passed)) setLastTest(null);
      const savedConnectionId = connection.connection_id || response.active_connection_id;
      const activeAfterSave = response.active_connection_id;
      setActiveConnectionId(activeAfterSave);
      const saved = response.connections.find(c => c.connection_id === savedConnectionId);
      const sessionOnly = saved?.provider_metadata.persistent === false;
      const needsFreshCheck = needsRefresh && unchangedWorkingConnection && !matchingTest;
      const before = queryClient.getQueryState(queryKeys.readiness)?.dataUpdateCount ?? 0;
      await handleInvalidateRuntime();
      const needsManagedCheck = connection.provider_choice === "openrouter" && saved?.has_api_key &&
        saved.provider_metadata.auth === "openrouter-pkce";
      const savedIsActive = savedConnectionId === activeAfterSave;
      const savedSecondary = !savedIsActive && saved?.provider_key === "chatgpt" && saved.has_api_key &&
        response.connections.some(c => c.connection_id === activeAfterSave);
      if (savedSecondary) setSecondaryId(savedConnectionId);
      const [cloudCheck, readinessCheck] = await Promise.allSettled([
        needsManagedCheck || (needsFreshCheck && connection.provider_choice === "openrouter")
          ? cloudRequest<{settings:{openrouter_modes:Record<string,string>}}>() : Promise.resolve(null),
        needsFreshCheck ? undefined : apiClient.getReadiness(undefined, "openrouter"),
      ]);
      const refreshed = queryClient.getQueryState<ReadinessResponse>(queryKeys.readiness);
      const checkFailed = cloudCheck.status === "rejected" || savedIsActive && readinessCheck.status === "rejected";
      const currentCloud = cloudCheck.status === "fulfilled" ? cloudCheck.value : null;
      const needsAccessChoice = connection.provider_choice === "openrouter" && saved?.has_api_key &&
        saved.provider_metadata.auth === "openrouter-pkce" &&
        !checkFailed &&
        !currentCloud?.settings.openrouter_modes[savedConnectionId];
      const readiness = needsFreshCheck ? refreshed?.data : readinessCheck.status === "fulfilled" ? readinessCheck.value : undefined;
      const activeTutorReady = Boolean(readiness?.checks.some(check => check.key === "ai_tutor" && check.state === "available"));
      const tutorReadyAfterSave = !savedIsActive || activeTutorReady;
      const current = queryClient.getQueryState<RuntimeSettingsResponse>(["runtime", "settings"]);
      const revision = response.tutor_revision;
      const active = current?.data?.connections.find(c => c.connection_id === savedConnectionId);
      // A label change advances the revision without changing what was tested.
      const renamed = saved?.label !== editingConnection?.label && runtimeSettings?.tutor_revision !== undefined &&
        revision === runtimeSettings.tutor_revision + 1;
      const sameAccess = connection.provider_choice !== "openrouter" || (cloudSettingsQuery.data && currentCloud &&
        cloudSettingsQuery.data.settings.openrouter_modes[savedConnectionId] === currentCloud.settings.openrouter_modes[savedConnectionId]);
      const confirmed = !needsFreshCheck || Boolean(savedIsActive && sameAccess && current?.status === "success" &&
        priorRevision !== undefined && priorRevision === runtimeSettings?.tutor_revision &&
        (revision === runtimeSettings?.tutor_revision || renamed) && active && saved &&
        active.provider_choice === connection.provider_choice && active.base_url === connection.base_url &&
        active.model === connection.model && active.has_api_key === editingConnection?.has_api_key &&
        active.secret_state === editingConnection.secret_state && active.last_test_status !== "failed" &&
        refreshed?.status === "success" && refreshed.fetchStatus === "idle" && refreshed.dataUpdateCount > before && !refreshed.isInvalidated &&
        current.fetchStatus === "idle" && current.data?.active_connection_id === savedConnectionId &&
        current.data.tutor_revision === revision &&
        refreshed.data?.tutor?.revision === revision && refreshed.data?.tutor?.can_request !== false);
      const verifiedWorking = working && !checkFailed && tutorReadyAfterSave && !needsAccessChoice && confirmed;
      setSetupComplete((savedIsActive ? verifiedWorking : activeTutorReady) && response.connections.length > 0);
      setFormStatus(verifiedWorking ? "saved" : "saved-untested");
      const saveMessage = checkFailed ? "runtime_setup.save_readiness_unavailable"
        : needsAccessChoice ? "tutor_access.save_missing"
        : !verifiedWorking ? "runtime_setup.save_untested"
        : sessionOnly ? "settings.session_only_saved_notice"
        : savedSecondary ? null : "runtime_setup.save_success";
      setFormStatusMessage(saveMessage ? translate(saveMessage) : "");
      if (needsAccessChoice) { setOtherWaysOpen(true); setCloudOptionsOpen(true); setCloudPanelOpened(true); setPendingOtherWaysTarget("runtime-setup-cloud"); }
      if (returningToSettings && !needsAccessChoice) returnToSettings(savedConnectionId, sessionOnly ? "session-only" : undefined,
        checkFailed ? translate("runtime_setup.save_readiness_unavailable")
            : verifiedWorking ? undefined : translate("runtime_setup.save_untested"), savedIsActive ? verifiedWorking : undefined, savedSecondary);
    } catch (caught) {
      const detail = caught instanceof Error ? caught.message : String(caught);
      setFormStatus("save-failed");
      setFormStatusMessage(caught instanceof ApiClientError && caught.code === "storage_error"
        ? translate(editingConnection?.has_api_key ? "settings.key_change_failed" : "settings.key_save_failed")
        : translate("runtime_setup.save_error", { detail }));
    } finally {
      setIsBusy(false);
    }
  };

  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: "minmax(0, 1fr)",
        gap: "1rem",
        minWidth: 0,
        maxWidth: "100%",
      }}
      {...semanticAttributes(SEMANTIC_IDS.runtimeSetup.screen)}
    >
      {choice.message && <p role="alert">{translate(choice.message)}</p>}
      {secondary && activeConnection ? <div>
        <p role="status">{translate(otherAccountNotice(secondary.label, activeConnection.label), {
          connected: secondary.label, active: activeConnection.label,
        })}</p>
        {selectAccount.isError && <p role="alert">{translate("tutor_access.choice_failed")}</p>}
        <Button type="button" disabled={selectAccount.isPending || choice.pending}
          onClick={() => selectAccount.mutate(secondary.connection_id)}>{translate("tutor_access.use_account")}</Button>
      </div> : checkTutor && activeConnection && activeConnection.last_test_status !== "failed" &&
        (activeConnection.has_api_key || !activeConnection.requires_api_key) &&
        (tutorReadinessQuery.data?.tutor?.can_request ?? tutorAvailable(tutorReadinessQuery.data)) ? <div>
        <p>{translate("tutor_access.practice_still_on")}</p>
        <Button type="button" disabled={choice.pending} onClick={() =>
          choice.choose("tutor", { onSuccess: () => { if (returningToSettings) returnToSettings(activeConnection.connection_id); } })}>
          {translate("settings.feedback_mode_use_tutor")}</Button>
      </div> : null}
      {!returningToSettings ? <Card as="section" className={styles.primaryPath} id="primary-setup-path" data-testid="primary_setup.path">
        <p className={styles.eyebrow}>{translate("primary_setup.language_note")}</p>
        <h2>{translate("primary_setup.title")}</h2>
        <p>{translate(HAS_GATED_FREE_TUTOR ? "primary_setup.body" : "primary_setup.practice_body")}</p>
        {mayUseAccountRoutes(ageBand) && HAS_GATED_FREE_TUTOR ? <p>{translate("primary_setup.sharing", { recipient: modelProviderName(PRIMARY_TUTOR_ROUTE.model) })}</p> : null}
        {ageMessage ? <p role="alert" className={styles.ageNote}>{ageMessage}</p> : null}
        <Button size="large" variant="primary" disabled={choice.pending || primaryConnecting || primaryContinueDecision.action === "wait"}
          onClick={() => retryTutor ? void readinessQuery.refetch() : continueToPractice("/session-setup", true)}
          data-testid="primary_setup.continue">{translate(retryTutor ? "first_run.check_again" : "primary_setup.continue")}</Button>
        {feedbackMode !== "chatgpt_handoff" && (aiTutorReady || retryTutor) ? <Button type="button" disabled={choice.pending} onClick={practise}>{translate("tutor_access.practice_only")}</Button> : null}
        {showFeedbackChoice && !retryTutor && primaryContinueDecision.action === "choose_feedback" ? <section id="tutor-access-feedback-choice" tabIndex={-1} aria-label={translate("tutor_access.choice_title")}>
          <h3>{translate("tutor_access.choice_title")}</h3>
          <p>{translate("tutor_access.choice_body")}</p>
          <Button type="button" onClick={() => { setOtherWaysOpen(true); setCloudOptionsOpen(true); setCloudPanelOpened(true); setPendingOtherWaysTarget("runtime-setup-cloud"); }}>
            {translate("tutor_access.setup_feedback")}</Button>
          <Button type="button" disabled={choice.pending} onClick={practise}>
            {translate("tutor_access.practice_only")}</Button>
        </section> : null}
        {returningToReview ? <Button type="button" onClick={() => { void queryClient.invalidateQueries({queryKey:["runtime","resume-sharing"]}); navigate("/review"); }}>
          {translate("tutor_access.return_review")}</Button> : null}
        {mayUseAccountRoutes(ageBand) && HAS_GATED_FREE_TUTOR ? <PrimaryTutorConnection locale={locale} startSignal={connectRequest}
          onWorkingChange={setPrimaryConnecting}
          onConnected={(id) => { setActiveConnectionId(id); setSetupComplete(false); }} /> : null}
        {whisperDownload.isBusy || whisperDownloadView.phase === "failed" || whisperStatusQuery.isError ? <div className={styles.primaryDownload}>
          <p role={whisperDownloadView.phase === "failed" || whisperStatusQuery.isError ? "alert" : "status"}>
            {whisperStatusQuery.isError ? translate("primary_setup.speech_status_failed") : whisperStatusMessage}
          </p>
          <WhisperDownloadProgress view={whisperDownloadView} translate={translate} locale={locale} />
          {whisperDownloadView.phase === "failed" ? <Button onClick={() => void whisperDownload.start()}>
            {translate("runtime_setup.whisper_download_retry")}</Button> : null}
          {whisperStatusQuery.isError ? <Button onClick={() => void whisperStatusQuery.refetch()}>
            {translate("primary_setup.retry_speech_check")}</Button> : null}
        </div> : null}
      </Card> : null}
      <details className={styles.otherWays} open={otherWaysOpen} onToggle={(event) => setOtherWaysOpen(event.currentTarget.open)}>
        <summary>{translate("primary_setup.other_ways")}</summary>
      {mayUseAccountRoutes(ageBand) && !returningToSettings ? <p className={styles.accountNote}>{translate("primary_setup.chatgpt_paid_note")}</p> : null}
      {mayUseAccountRoutes(ageBand) ? <div id="runtime-setup-cloud" tabIndex={-1}>
        {returningToReview && feedbackMode !== "chatgpt_handoff" && aiTutorReady ? <p role="status">{translate("tutor_access.ready")}</p> : null}
        <Disclosure title={translate("first_run.other_routes")} open={cloudDisclosureOpen} onToggle={(event) => {
          setCloudOptionsOpen(event.currentTarget.open);
          if (event.currentTarget.open) setCloudPanelOpened(true);
        }}>
          <p>{translate("first_run.other_routes_body")}</p>
          {cloudAsr && runtimeSettingsQuery.isError && !runtimeSettings ? (
            <StatusBanner title={translate("first_run.cloud_settings_unavailable")} tone="warning">
              <Button onClick={() => void runtimeSettingsQuery.refetch()}>{translate("first_run.retry_saved_settings")}</Button>
            </StatusBanner>
          ) : null}
          {(cloudDisclosureOpen || cloudPanelOpened) ? <CloudSettingsPanel locale={locale} connections={runtimeSettings?.connections ?? []}
            secondaryId={secondary ? secondary.connection_id : undefined} choicePending={choice.pending} tutorRevision={runtimeSettings?.tutor_revision}
            onPracticeOnly={() => choice.choose("local", { onSuccess: () => {
              if (returningToSettings) returnToSettings(activeConnection?.connection_id);
              else navigate(returningToSpeak ? "/speak" : returningToReview ? "/review" : "/session-setup");
            } })}
            nextStep={returningToReview ? "review" : "practice"}
            onNextStep={() => {
              if (returningToReview) {
                void queryClient.invalidateQueries({queryKey:["runtime","resume-sharing"]});
                navigate("/review");
              } else navigate("/session-setup");
            }}
            onSignedIn={(id, becameActive) => {
              setSecondaryId(becameActive === false ? id : "");
              setOtherWaysOpen(true); setCloudOptionsOpen(true); setCloudPanelOpened(true);
            }}
            onAccessSaved={(id, ready) => {
              setActiveConnectionId(id); applyModeWhenIdle(setFeedbackMode, "openrouter"); setSetupComplete(ready); setShowFeedbackChoice(false);
            }}
            onAccessReady={(id) => {
              if (returningToSettings) {
                const connection = runtimeSettings?.connections.find(item => item.connection_id === id);
                returnToSettings(id, connection?.provider_metadata.persistent === false ? "session-only" : undefined);
              }
            }} /> : null}
        </Disclosure>
      </div> : null}

      <div id="runtime-setup-connection" tabIndex={-1}>
        {returningToSettings ? <h2 id="runtime-setup-connection-heading" tabIndex={-1}>{translate(editingConnection ? "settings.edit_provider" : "settings.setup_provider")}</h2> : null}
        {missingRequestedConnection ? <p role="alert">{translate("settings.connection_missing")}</p> : null}
        {requestedConnectionId && runtimeSettingsQuery.isError ? <>
          <p role="alert">{translate("tutor_access.connection_load_failed")}</p>
          <Button type="button" disabled={runtimeSettingsQuery.isFetching}
            onClick={() => void runtimeSettingsQuery.refetch()}>{translate("first_run.check_again")}</Button>
        </> : null}
        {formStatus === "test-failed" ? (
          <StatusBanner title={translate("first_run.connection_retry_title")} tone="warning">
            {translate("first_run.connection_retry_body")}
          </StatusBanner>
        ) : null}
        {(mayUseAccountRoutes(ageBand) || LOCAL_TUTOR_ENABLED) && (!requestedConnectionId || (runtimeSettings && !missingRequestedConnection)) ? <RuntimeConnectionForm
          onAccountConnected={(id, notice, becameActive) => {
            setSecondaryId(becameActive === false ? id : "");
            if (becameActive === false) return;
            if (notice) setFormStatusMessage(notice);
            if (!id) {
              void (async () => {
                await handleInvalidateRuntime();
                if (returningToSettings) returnToSettings(undefined, undefined, notice);
              })();
              return;
            }
            setActiveConnectionId(id);
            if (!returningToSettings) { void runtimeSettingsQuery.refetch(); return; }
            void (async () => {
              try {
                const connected = await apiClient.getRuntimeSettings();
                setActiveConnectionId(connected.active_connection_id);
                setSetupComplete(connected.connections.length > 0);
                await handleInvalidateRuntime();
                const sessionOnly = connected.connections.find(c => c.connection_id === id)?.provider_metadata.persistent === false;
                returnToSettings(id, sessionOnly ? "session-only" : undefined);
              } catch (caught) {
                const detail = caught instanceof Error ? caught.message : String(caught);
                setFormStatus("save-failed");
                setFormStatusMessage(translate("runtime_setup.save_error", { detail }));
              }
            })();
          }}
          detectedModelMessage={detectedModelMessage}
          detectedModelTone={detectedModelTone}
          detectedModels={detectedModels}
          detectedModelsProvider={detectedModelsProvider}
          autoSelectDetectedModel={!passiveDetectedModels || Boolean(runtimeSettings && !editingConnection)}
          initialDraft={initialDraft}
          initialSecretState={initialSecretState}
          initialSecretPersistent={editingConnection?.provider_metadata.persistent !== false}
          isBusy={isBusy}
          locale={locale}
          backLabel={returningToSettings ? translate("settings.cancel") : undefined}
          onBack={() => returningToSettings ? returnToSettings(editingConnection?.connection_id) : navigate("/")}
          onDetectLocalModels={(connection) => {
            void handleDetectLocalModels(connection);
          }}
          onProviderChange={handleProviderChange}
          onDraftChange={setConnectionDraft}
          onDirtyChange={setUnsavedConnection}
          onSave={(payload) => {
            void handleSave(payload);
          }}
          onTest={(connection) => {
            void handleTestConnection(connection);
          }}
          resetToken={formResetToken}
          status={formStatus}
          statusMessage={formStatusMessage}
          variant={returningToSettings ? "settings" : "runtime-setup"}
          accountRoutesAllowed={mayUseAccountRoutes(ageBand)}
        /> : null}
        {returningToSettings && (mayUseAccountRoutes(ageBand) || LOCAL_TUTOR_ENABLED) &&
          (missingRequestedConnection || runtimeSettingsQuery.isError) ? <Button onClick={() => returnToSettings()}>{translate("settings.cancel")}</Button> : null}
      </div>

      <details style={cardStyle}>
        <summary
          style={{
            cursor: "pointer",
            fontWeight: 700,
            color: "var(--color-text)",
          }}
        >
          {translate("runtime_setup.connection_diagnostics")}
        </summary>
        <ConnectionStatusPanel
          activeConnection={activeConnection}
          busy={isBusy}
          discardFrom={unsavedConnection && editingConnection?.connection_id !== activeConnection?.connection_id
            ? editingConnection?.label || connectionDraft?.label || translate("settings.setup_provider") : undefined}
          diagnostics={diagnosticsItems}
          runtime={runtime}
          tutorReady={aiTutorReady}
        />
      </details>
      </details>
      {returningToSpeak ? <StatusBanner title={translate(setupCanContinue ? "first_run.continue_to_speak_title" : "first_run.speak_return_title")} tone={setupCanContinue ? "success" : "warning"}>
        {returnCheck ? translate("first_run.speak_return_body", { check: translate(returnCheck.titleKey) }) : translate("first_run.speak_return_ready_body")}
        {setupCanContinue ? <Button onClick={() => continueToPractice("/speak")}>{translate("first_run.return_to_speak")}</Button> : null}
      </StatusBanner> : null}
      <Card as="section" className={styles.path} data-testid="runtime_setup.local_path">
        <p className={styles.eyebrow}>{translate(recommendedLocalPath ? "first_run.local_path_eyebrow" : "first_run.current_path_eyebrow")}</p>
        <h2>{translate(recommendedLocalPath ? "first_run.local_path_title" : "first_run.current_path_title")}</h2>
        <p>{translate(recommendedLocalPath ? "first_run.local_path_body" : "first_run.current_path_body")}</p>
        {recommendedLocalPath ? <ol>
          <li>{translate("first_run.prerequisite_mac")}</li>
          <li>
            {translate("first_run.prerequisite_download")}
            <LocalTutorAppHelp translate={translate} canPull={canPullRecommendedModel} pullAddress={activeConnection?.base_url ?? ""}
              connectionDraft={connectionDraft ?? initialDraft} onOllamaReady={handleOllamaReady} />
          </li>
          <li>{translate("first_run.prerequisite_microphone")}</li>
        </ol> : null}
        {!recommendedLocalPath && canPullRecommendedModel ? (
          <LocalTutorAppHelp translate={translate} canPull pullAddress={activeConnection?.base_url ?? ""}
            connectionDraft={connectionDraft ?? initialDraft} onOllamaReady={handleOllamaReady} />
        ) : null}
        <div className={styles.pathActions}>
          <Button variant="secondary" onClick={() => void handleInvalidateRuntime()}>
            {translate("first_run.check_again")}
          </Button>
          {setupCanContinue && ageBand === "18_plus" ? <Button onClick={() => continueToPractice("/session-setup")}>{translate("first_run.choose_task")}</Button> : null}
        </div>
        <p role="status" className={styles.checkStatus}>
          {translate(setupReady ? "first_run.checks_ready" : setupCanContinue ? "first_run.continue_to_speak_body" : requiredRows.some((row) => isBlockingSetupReadinessRow(row) && row.status === "loading") ? "first_run.checks_loading" : "first_run.checks_next")}
        </p>
      </Card>

      <SetupReadinessPanel
        rows={readinessRows}
        translate={translate}
        onAction={handleSetupReadinessAction}
      />

      <FirstRunPreview locale={locale} />

      <MicrophoneTestPanel test={microphoneTest} translate={translate} />

      {!cloudAsr && <section
        id="runtime-setup-whisper"
        style={cardStyle}
      >
        <h2
          style={{
            margin: 0,
            fontSize: "1.2rem",
            color: "var(--color-text)",
          }}
        >
          {translate("runtime_setup.section_whisper")}
        </h2>
        <p style={{ margin: 0, lineHeight: 1.6, color: "var(--color-text-muted)" }}>
          {translate("runtime_setup.whisper_guidance")}
        </p>
        <p style={{ margin: 0 }}>{translate("runtime_setup.whisper_model")}: {LOCAL_WHISPER_MODEL}</p>
        <p
          role={whisperDownloadView.phase === "failed" ? "alert" : undefined}
          style={{
            margin: 0,
            lineHeight: 1.55,
            color:
              whisperDownloadView.phase === "failed"
                ? "var(--color-error)"
                : whisperStatusQuery.data?.cached && !whisperDownload.isBusy
                  ? "var(--color-success)"
                  : "var(--color-warning)",
          }}
          {...semanticAttributes(SEMANTIC_IDS.runtimeSetup.whisperStatus, {
            cached: Boolean(whisperStatusQuery.data?.cached) && !whisperDownload.isBusy,
            model: selectedWhisperModel,
          })}
        >
          {whisperStatusMessage}
        </p>
        <WhisperDiskSpace status={whisperStatusQuery.data} translate={translate} locale={locale} />
        <button
          type="button"
          disabled={isBusy || whisperDownload.isBusy || Boolean(whisperStatusQuery.data?.cached)}
          onClick={() => {
            void whisperDownload.start();
          }}
          style={{ ...actionButtonStyle, width: "fit-content" }}
          {...semanticAttributes(SEMANTIC_IDS.runtimeSetup.downloadModel)}
        >
          {whisperDownloadView.phase === "failed"
            ? translate("runtime_setup.whisper_download_retry")
            : translate("runtime_setup.download_model")}
        </button>
      </section>}

    </div>
  );
};
