import { useEffect, useMemo, useRef, useState } from "react";
import { ChatGPTConnection } from "./ChatGPTConnection";

import type { ConnectionSecretState, RuntimeConnectionDraft } from "@/lib/api/types";
import { createTranslator, semanticAttributes, SEMANTIC_IDS } from "@/lib/i18n";
import { defaultModelForProvider, RECOMMENDED_LOCAL_TUTOR_MODEL } from "@/lib/setup/localTutor";
import { TUTOR_CLOUD_MODELS } from "@/lib/setup/primaryTutorRoute";
import { LOCAL_TUTOR_ENABLED, isLocalTutorConnection } from "@/lib/setup/tutorCapabilities";
import { tutorDestinationMayBill } from "@/lib/setup/sharing";
import type { UiLocale } from "@/lib/state/sessionDraft";

type RuntimeConnectionFormState =
  | "idle"
  | "editing"
  | "testing"
  | "test-succeeded"
  | "test-failed"
  | "saving"
  | "default-failed"
  | "delete-failed"
  | "save-failed"
  | "saved"
  | "saved-untested";

type RuntimeConnectionFormVariant = "runtime-setup" | "settings";

const PROVIDER_CHOICES = [
  "ollama_local",
  "ollama_cloud",
  "lmstudio_local",
  "openrouter",
  "chatgpt",
  "xai",
  "groq",
  "openai_compatible",
] as const;

const PROVIDER_DEFAULT_BASE_URLS: Record<(typeof PROVIDER_CHOICES)[number], string> = {
  ollama_local: "http://localhost:11434",
  ollama_cloud: "https://ollama.com/api",
  lmstudio_local: "http://localhost:1234/v1",
  openrouter: "https://openrouter.ai/api/v1",
  chatgpt: "https://api.openai.com/v1",
  xai: "https://api.x.ai/v1",
  groq: "https://api.groq.com/openai/v1",
  openai_compatible: "",
};

const GROQ_FEEDBACK_MODELS = [
  { id: "openai/gpt-oss-120b", label: "GPT-OSS 120B", hint: "recommended" },
  { id: "openai/gpt-oss-20b", label: "GPT-OSS 20B", hint: "fast" },
  { id: "qwen/qwen3.8-27b", label: "Qwen 3.8 27B", hint: "preview" },
] as const;

const DEFAULT_OPENROUTER_HTTP_REFERER = "http://localhost:8503";
const DEFAULT_OPENROUTER_APP_TITLE = "Vostavo";

const providerDefaultBaseUrl = (providerChoice: string): string =>
  PROVIDER_DEFAULT_BASE_URLS[providerChoice as keyof typeof PROVIDER_DEFAULT_BASE_URLS] ?? "";

const normalizeBaseUrlForComparison = (value: string): string =>
  String(value || "").trim().replace(/\/+$/, "");

const isValidOpenRouterHttpReferer = (value: string): boolean => {
  const candidate = String(value || "").trim();
  if (!candidate) {
    return true;
  }
  try {
    const parsed = new URL(candidate);
    return (parsed.protocol === "http:" || parsed.protocol === "https:") && Boolean(parsed.hostname);
  } catch {
    return false;
  }
};

const LOCAL_PROVIDER_CHOICES = new Set<string>(["ollama_local", "lmstudio_local"]);
const sectionStyle = {
  display: "grid",
  gridTemplateColumns: "minmax(0, 1fr)",
  gap: "0.875rem",
  minWidth: 0,
  maxWidth: "100%",
  overflowWrap: "anywhere",
  padding: "1rem",
  border: "1px solid var(--color-border-decorative)",
  borderRadius: "8px",
  backgroundColor: "var(--color-surface)",
} as const;

const fieldStyle = {
  display: "grid",
  gridTemplateColumns: "minmax(0, 1fr)",
  gap: "0.35rem",
  minWidth: 0,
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

const normalizeDraft = (draft: RuntimeConnectionDraft): RuntimeConnectionDraft => ({
  connection_id: String(draft.connection_id || "").trim(),
  provider_choice: String(draft.provider_choice || "").trim(),
  label: String(draft.label || "").trim(),
  model: String(draft.model || "").trim(),
  base_url: String(draft.base_url || "").trim(),
  api_key: String(draft.api_key || ""),
  openrouter_http_referer: String(draft.openrouter_http_referer || "").trim(),
  openrouter_app_title: String(draft.openrouter_app_title || "").trim(),
});

const providerLabel = (
  translate: ReturnType<typeof createTranslator>,
  providerChoice: string,
): string => translate(`runtime_setup.provider_options.${providerChoice}.label`, { value: providerChoice });

const providerHint = (
  translate: ReturnType<typeof createTranslator>,
  providerChoice: string,
): string => translate(`runtime_setup.provider_options.${providerChoice}.hint`, {
  value: providerChoice,
  model: RECOMMENDED_LOCAL_TUTOR_MODEL,
});

const isErrorState = (state: RuntimeConnectionFormState): boolean =>
  state === "test-failed" || state === "save-failed" || state === "default-failed" || state === "delete-failed";

const formStateColor = (state: RuntimeConnectionFormState): string => {
  if (state === "saved" || state === "test-succeeded") {
    return "var(--color-success)";
  }
  if (isErrorState(state)) {
    return "var(--color-error)";
  }
  if (state === "testing" || state === "saving" || state === "editing" || state === "saved-untested") {
    return "var(--color-warning)";
  }
  return "var(--color-text-muted)";
};

type RuntimeConnectionFormProps = {
  accountRoutesAllowed?: boolean;
  autoSelectDetectedModel?: boolean;
  detectedModelMessage?: string;
  detectedModelTone?: "info" | "error";
  detectedModels?: string[];
  detectedModelsProvider?: string;
  initialDraft: RuntimeConnectionDraft;
  initialSecretState: ConnectionSecretState;
  initialSecretPersistent?: boolean;
  isBusy?: boolean;
  locale: UiLocale;
  onBack?: () => void;
  backLabel?: string;
  onAccountConnected?: (id: string, notice?: string, becameActive?: boolean) => void;
  onDetectLocalModels?: (draft: RuntimeConnectionDraft) => void;
  onProviderChange?: (providerChoice: string) => void;
  onDraftChange?: (draft: RuntimeConnectionDraft) => void;
  onDirtyChange?: (dirty: boolean) => void;
  onSave: (payload: { clearSavedSecret: boolean; draft: RuntimeConnectionDraft }) => void;
  onTest: (draft: RuntimeConnectionDraft) => void;
  resetToken?: string;
  status?: RuntimeConnectionFormState;
  statusMessage?: string;
  variant?: RuntimeConnectionFormVariant;
};

export const RuntimeConnectionForm = ({
  accountRoutesAllowed = true,
  autoSelectDetectedModel = true,
  detectedModelMessage = "",
  detectedModelTone = "info",
  detectedModels = [],
  detectedModelsProvider = "",
  initialDraft,
  initialSecretState,
  initialSecretPersistent = true,
  isBusy = false,
  locale,
  onBack,
  backLabel,
  onAccountConnected,
  onDetectLocalModels,
  onProviderChange,
  onDraftChange,
  onDirtyChange,
  onSave,
  onTest,
  resetToken = "",
  status = "idle",
  statusMessage = "",
  variant = "runtime-setup",
}: RuntimeConnectionFormProps) => {
  const translate = createTranslator(locale);
  const initialDraftSeed = useMemo(() => JSON.stringify(normalizeDraft(initialDraft)), [initialDraft]);

  const [draft, setDraft] = useState<RuntimeConnectionDraft>(() => normalizeDraft(initialDraft));
  const [clearStage, setClearStage] = useState<"idle" | "confirming" | "undo">("idle");
  const [localValidationMessage, setLocalValidationMessage] = useState("");
  const [modelMissing, setModelMissing] = useState(false);
  const modelInputRef = useRef<HTMLInputElement>(null);
  const openRouterModelRef = useRef<HTMLSelectElement>(null);
  const [customOpenRouterModel, setCustomOpenRouterModel] = useState(() =>
    initialDraft.provider_choice === "openrouter" && Boolean(initialDraft.model) &&
    !TUTOR_CLOUD_MODELS.some((model) => model.id === initialDraft.model));
  // True once the learner edits or picks a model; only an untouched default may be replaced.
  const modelEditedRef = useRef(false);
  const [replaceSecret, setReplaceSecret] = useState(false);
  const [showAdvancedProviders, setShowAdvancedProviders] = useState(false);
  const previousAccountRoutesAllowed = useRef(accountRoutesAllowed);
  const forcedLocalDraft = useRef<RuntimeConnectionDraft | null>(null);

  useEffect(() => {
    setDraft(normalizeDraft(initialDraft));
    setClearStage("idle");
    setLocalValidationMessage("");
    setModelMissing(false);
    setCustomOpenRouterModel(initialDraft.provider_choice === "openrouter" && Boolean(initialDraft.model) &&
      !TUTOR_CLOUD_MODELS.some((model) => model.id === initialDraft.model));
    setReplaceSecret(false);
    setShowAdvancedProviders(false);
    modelEditedRef.current = false;
  }, [initialDraftSeed, initialSecretState, resetToken]);

  // Replacing a key can leave both the saved fields and secret state unchanged.
  useEffect(() => {
    if (status !== "saved" && status !== "saved-untested") return;
    setDraft(current => current.api_key ? { ...current, api_key: "" } : current);
    setClearStage("idle");
    setReplaceSecret(false);
  }, [status]);

  useEffect(() => {
    if (accountRoutesAllowed && !previousAccountRoutesAllowed.current) {
      if (forcedLocalDraft.current && JSON.stringify(normalizeDraft(draft)) === JSON.stringify(forcedLocalDraft.current)) {
        setDraft(normalizeDraft(initialDraft));
      }
      forcedLocalDraft.current = null;
    }
    previousAccountRoutesAllowed.current = accountRoutesAllowed;
    if (LOCAL_TUTOR_ENABLED && !accountRoutesAllowed && !LOCAL_PROVIDER_CHOICES.has(draft.provider_choice)) {
      setDraft((current) => {
        const local = normalizeDraft({ ...current, connection_id: "", provider_choice: "ollama_local",
          label: providerLabel(translate, "ollama_local"), model: RECOMMENDED_LOCAL_TUTOR_MODEL,
          base_url: providerDefaultBaseUrl("ollama_local"), api_key: "" });
        forcedLocalDraft.current = local;
        return local;
      });
      setClearStage("idle");
      setReplaceSecret(false);
    }
  }, [accountRoutesAllowed, draft.provider_choice, initialDraftSeed, translate]);

  const normalizedInitialDraft = useMemo(
    () => normalizeDraft(initialDraft),
    [initialDraftSeed],
  );
  const normalizedDraft = useMemo(() => normalizeDraft(draft), [draft]);

  useEffect(() => {
    onDraftChange?.(normalizedDraft);
  }, [normalizedDraft, onDraftChange]);

  const draftRef = useRef(normalizedDraft);
  draftRef.current = normalizedDraft;

  // Runs for each new detection result only, never because the learner typed a model.
  useEffect(() => {
    // The first listed model is the one a connection test uses when Model is empty.
    const detectedModel = String(detectedModels[0] || "").trim();
    const current = draftRef.current;
    if (!autoSelectDetectedModel) return;
    if (detectedModelsProvider && current.provider_choice !== detectedModelsProvider) return;
    // Replace the untouched recommended default when this Mac has other models only.
    const replaceDefault =
      !modelEditedRef.current &&
      current.provider_choice === "ollama_local" &&
      current.model === RECOMMENDED_LOCAL_TUTOR_MODEL &&
      !detectedModels.includes(current.model);
    if (!detectedModel || (current.model && !replaceDefault)) {
      return;
    }
    setModelMissing(false);
    setLocalValidationMessage("");
    setDraft((current) => ({
      ...current,
      model: detectedModel,
    }));
  }, [autoSelectDetectedModel, detectedModels, detectedModelsProvider]);

  const unsaved = JSON.stringify(normalizedDraft) !== JSON.stringify(normalizedInitialDraft) || clearStage === "undo";
  useEffect(() => onDirtyChange?.(unsaved), [onDirtyChange, unsaved]);
  const isDirty = unsaved || clearStage === "confirming";

  const effectiveState: RuntimeConnectionFormState =
    localValidationMessage
      ? "save-failed"
      : status === "testing" || status === "saving" || isErrorState(status)
      ? status
      : isDirty
        ? "editing"
        : status;
  const displayedStatusMessage = localValidationMessage || statusMessage;

  const providerChoice = !LOCAL_TUTOR_ENABLED && LOCAL_PROVIDER_CHOICES.has(normalizedDraft.provider_choice)
    ? "openrouter" : normalizedDraft.provider_choice || "openrouter";
  const openRouterCustomModel = customOpenRouterModel || (providerChoice === "openrouter" &&
    Boolean(normalizedDraft.model) && !TUTOR_CLOUD_MODELS.some((model) => model.id === normalizedDraft.model));
  const copyRoot = variant === "settings" ? "settings" : "runtime_setup";
  const providerFieldLabel =
    variant === "settings"
      ? translate("settings.provider")
      : translate("runtime_setup.provider_label");
  const modelSelectEnabled = LOCAL_PROVIDER_CHOICES.has(providerChoice);
  const selectedProviderIsAdvanced = providerChoice !== (LOCAL_TUTOR_ENABLED ? "ollama_local" : "openrouter");
  const advancedProvidersVisible =
    variant === "settings" || showAdvancedProviders || selectedProviderIsAdvanced;
  const availableChoices = LOCAL_TUTOR_ENABLED ? PROVIDER_CHOICES : PROVIDER_CHOICES.filter((choice) => !LOCAL_PROVIDER_CHOICES.has(choice));
  const providerChoices = !accountRoutesAllowed
    ? availableChoices.filter((option) => LOCAL_PROVIDER_CHOICES.has(option))
    : variant === "runtime-setup" && !advancedProvidersVisible
      ? availableChoices.filter((option) => option === (LOCAL_TUTOR_ENABLED ? "ollama_local" : "openrouter"))
      : availableChoices;
  const providerCanUseApiKey = !LOCAL_PROVIDER_CHOICES.has(providerChoice);
  const visibleSecretState = normalizedDraft.connection_id &&
    normalizedDraft.connection_id === normalizedInitialDraft.connection_id &&
    normalizedDraft.provider_choice === normalizedInitialDraft.provider_choice
      ? initialSecretState : "absent";
  const savedSecretPresent = visibleSecretState === "present";
  const showApiKeyField =
    variant === "settings" ||
    visibleSecretState === "missing" ||
    (providerCanUseApiKey && (!savedSecretPresent || replaceSecret));
  const visibleDetectedModels = detectedModelsProvider && providerChoice !== detectedModelsProvider ? [] : detectedModels;
  const selectedDetectedModel = visibleDetectedModels.includes(normalizedDraft.model) ? normalizedDraft.model : "";
  const secretStateValue =
    clearStage === "confirming"
      ? "confirming-clear"
      : clearStage === "undo"
        ? "cleared-undoable"
        : visibleSecretState;

  const updateDraft = (updates: Partial<RuntimeConnectionDraft>) => {
    if (updates.api_key?.trim()) setClearStage("idle");
    if ("model" in updates) modelEditedRef.current = true;
    setLocalValidationMessage("");
    setModelMissing(false);
    setDraft((current) => ({
      ...current,
      ...updates,
    }));
  };

  const validateDraft = (candidate: RuntimeConnectionDraft, { requireModel = false } = {}): boolean => {
    setModelMissing(false);
    if (!LOCAL_TUTOR_ENABLED && isLocalTutorConnection(candidate)) {
      setLocalValidationMessage(translate("runtime_setup.local_endpoint_unavailable"));
      return false;
    }
    if (candidate.provider_choice === "groq" && !GROQ_FEEDBACK_MODELS.some((model) => model.id === candidate.model)) {
      setLocalValidationMessage(translate("runtime_setup.groq_models.choose"));
      return false;
    }
    if (
      String(candidate.provider_choice || "").trim() === "openrouter" &&
      !isValidOpenRouterHttpReferer(candidate.openrouter_http_referer || "")
    ) {
      setLocalValidationMessage(translate(`${copyRoot}.openrouter_http_referer_invalid`));
      return false;
    }
    if (requireModel && !String(candidate.model || "").trim()) {
      setModelMissing(true);
      setLocalValidationMessage(translate("runtime_setup.model_required"));
      if (candidate.provider_choice === "openrouter" && !openRouterCustomModel) openRouterModelRef.current?.focus();
      else modelInputRef.current?.focus();
      return false;
    }
    setLocalValidationMessage("");
    return true;
  };

  const handleProviderChange = (nextProviderChoice: string) => {
    const providerChanged = nextProviderChoice !== providerChoice;
    setDraft((current) => {
      const previousProviderChoice = current.provider_choice || "ollama_local";
      const currentProviderChanged = nextProviderChoice !== previousProviderChoice;
      const previousLabel = providerLabel(translate, previousProviderChoice);
      const nextLabel = providerLabel(translate, nextProviderChoice);
      const keepAutoLabel = !current.label || current.label === previousLabel;
      const currentBaseUrl = String(current.base_url || "").trim();
      const nextProviderCanUseApiKey = !LOCAL_PROVIDER_CHOICES.has(nextProviderChoice);
      const keepAutoBaseUrl =
        !currentBaseUrl ||
        normalizeBaseUrlForComparison(currentBaseUrl) ===
          normalizeBaseUrlForComparison(providerDefaultBaseUrl(previousProviderChoice));

      const nextDefaultModel = defaultModelForProvider(nextProviderChoice);
      return {
        ...current,
        provider_choice: nextProviderChoice,
        label: keepAutoLabel ? nextLabel : current.label,
        model: currentProviderChanged ? nextDefaultModel : current.model,
        base_url: (nextProviderChoice === "groq" || nextProviderChoice === "xai" || nextProviderChoice === "chatgpt" || (currentProviderChanged && LOCAL_PROVIDER_CHOICES.has(nextProviderChoice)) || keepAutoBaseUrl) ? providerDefaultBaseUrl(nextProviderChoice) : current.base_url,
        api_key:
          currentProviderChanged || (variant === "runtime-setup" && !nextProviderCanUseApiKey) ? "" : current.api_key,
      };
    });
    if (providerChanged) {
      // The new provider starts from its own default model, which detection may replace.
      modelEditedRef.current = false;
      onProviderChange?.(nextProviderChoice);
    }
    setLocalValidationMessage("");
    setModelMissing(false);
    setCustomOpenRouterModel(false);
    setClearStage("idle");
    setReplaceSecret(false);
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
      {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.form, { state: effectiveState })}
    >
      <section style={sectionStyle}>
        {variant === "runtime-setup" ? (
          <>
            <h2 style={{ margin: 0, fontSize: "1.2rem", color: "var(--color-text)" }}>
              {translate("runtime_setup.section_provider")}
            </h2>
            <p style={{ margin: 0, lineHeight: 1.6, color: "var(--color-text-muted)" }}>
              {translate("tutor.setup_intro")}
            </p>
          </>
        ) : null}

        <label style={fieldStyle}>
          <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>{providerFieldLabel}</span>
          <select
            value={providerChoice}
            onChange={(event) => handleProviderChange(event.target.value)}
            style={inputStyle}
            {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.provider)}
          >
            {providerChoices.map((option) => (
              <option
                key={option}
                value={option}
              >
                {providerLabel(translate, option)}
              </option>
            ))}
          </select>
        </label>

        <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-text-muted)" }}>
          {providerHint(translate, providerChoice)}
        </p>

        {accountRoutesAllowed && variant === "runtime-setup" && !selectedProviderIsAdvanced ? (
          <button
            type="button"
            onClick={() => setShowAdvancedProviders((current) => !current)}
            style={{ ...actionButtonStyle, width: "fit-content" }}
            {...semanticAttributes(SEMANTIC_IDS.runtimeSetup.advancedProvidersToggle)}
          >
            {translate(
              showAdvancedProviders ? "runtime_setup.hide_advanced" : "runtime_setup.show_advanced",
            )}
          </button>
        ) : null}

        {providerChoice === "groq" ? <a href="https://console.groq.com/keys" target="_blank" rel="noopener noreferrer">{translate("runtime_setup.groq_console")}</a> : null}

        {providerChoice === "xai" ? <a href="https://console.x.ai" target="_blank" rel="noopener noreferrer">{translate("chatgpt.xai_console")}</a> : null}

        {providerChoice === "ollama_cloud" ? (
          <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-text-muted)" }}>
            {translate("runtime_setup.ollama_cloud_note")}
          </p>
        ) : null}

        {providerChoice === "openai_compatible" ? (
          <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-text-muted)" }}>
            {translate("runtime_setup.openai_compatible_note")}
          </p>
        ) : null}
      </section>

      {providerChoice === "chatgpt" ? (
        <><p role="note">{translate("primary_setup.chatgpt_paid_note")}</p><ChatGPTConnection connectionId={normalizedInitialDraft.provider_choice === "chatgpt" ? normalizedInitialDraft.connection_id : ""}
          locale={locale} onConnected={onAccountConnected} onTest={onTest}
          onSave={(draft) => onSave({ draft, clearSavedSecret: false })}
          testMessage={displayedStatusMessage} busy={isBusy} /></>
      ) : <>
      <section style={sectionStyle}>
        {variant === "runtime-setup" ? (
          <h2 style={{ margin: 0, fontSize: "1.2rem", color: "var(--color-text)" }}>
            {translate("runtime_setup.section_connection")}
          </h2>
        ) : null}

        <label style={fieldStyle}>
          <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
            {translate(`${copyRoot}.connection_label`)}
          </span>
          <input
            value={normalizedDraft.label}
            onChange={(event) => updateDraft({ label: event.target.value })}
            style={inputStyle}
            type="text"
            {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.connectionLabel)}
          />
        </label>

        <label style={fieldStyle}>
          <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
            {translate(`${copyRoot}.model`)}
          </span>
          {providerChoice === "groq" ? (
            <select
              value={normalizedDraft.model}
              onChange={(event) => updateDraft({ model: event.target.value })}
              style={inputStyle}
              {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.model)}
            >
              {!GROQ_FEEDBACK_MODELS.some((model) => model.id === normalizedDraft.model) ? (
                <option value={normalizedDraft.model} disabled>{translate("runtime_setup.groq_models.choose")}</option>
              ) : null}
              {GROQ_FEEDBACK_MODELS.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.label} — {translate(`runtime_setup.groq_models.${model.hint}`)}
                </option>
              ))}
            </select>
          ) : providerChoice === "openrouter" ? (
            <>
              <select value={openRouterCustomModel ? "__custom__" : normalizedDraft.model}
                onChange={(event) => {
                  const custom = event.target.value === "__custom__";
                  setCustomOpenRouterModel(custom);
                  updateDraft({ model: custom && openRouterCustomModel ? normalizedDraft.model : custom ? "" : event.target.value });
                }}
                ref={openRouterModelRef}
                aria-invalid={modelMissing || undefined}
                aria-describedby={modelMissing ? "runtime-connection-model-error" : undefined}
                style={{ ...inputStyle, ...(modelMissing ? { borderColor: "var(--color-error)" } : {}) }}
                {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.model)}>
                <option value="">{translate("tutor.choose_model")}</option>
                {TUTOR_CLOUD_MODELS.map((model) => <option key={model.id} value={model.id}>{model.label}</option>)}
                <option value="__custom__">{translate("tutor.custom_model")}</option>
              </select>
              {openRouterCustomModel && <input value={normalizedDraft.model}
                onChange={(event) => { setCustomOpenRouterModel(true); updateDraft({ model: event.target.value }); }}
                ref={modelInputRef} aria-label={translate("tutor.custom_model")}
                aria-invalid={modelMissing || undefined}
                aria-describedby={modelMissing ? "runtime-connection-model-error" : undefined}
                style={{ ...inputStyle, ...(modelMissing ? { borderColor: "var(--color-error)" } : {}) }}
                type="text" data-testid="runtime_connection.custom_model" />}
            </>
          ) : (
            <input
              value={normalizedDraft.model}
              onChange={(event) => updateDraft({ model: event.target.value })}
              ref={modelInputRef}
              aria-invalid={modelMissing || undefined}
              aria-describedby={modelMissing ? "runtime-connection-model-error" : undefined}
              style={{ ...inputStyle, ...(modelMissing ? { borderColor: "var(--color-error)" } : {}) }}
              type="text"
              {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.model)}
            />
          )}
        </label>

        {modelMissing ? (
          <p
            id="runtime-connection-model-error"
            style={{ margin: 0, lineHeight: 1.55, color: "var(--color-error)", fontWeight: 600 }}
          >
            {translate("runtime_setup.model_required")}
          </p>
        ) : null}

        {providerChoice !== "groq" && visibleDetectedModels.length > 0 ? (
          <label style={fieldStyle}>
            <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
              {translate("runtime_setup.detected_local_models_label")}
            </span>
            <select
              value={selectedDetectedModel}
              onChange={(event) => updateDraft({ model: event.target.value })}
              style={inputStyle}
            >
              {selectedDetectedModel ? null : (
                <option value="">{translate("runtime_setup.detected_local_models_help")}</option>
              )}
              {visibleDetectedModels.map((item) => (
                <option
                  key={item}
                  value={item}
                >
                  {item}
                </option>
              ))}
            </select>
          </label>
        ) : null}

        {providerChoice === "groq" ? (
          <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-text-muted)" }}>{translate("runtime_setup.groq_models.help")}</p>
        ) : null}

        {providerChoice !== "groq" && detectedModelMessage ? (
          <p
            role={detectedModelTone === "error" ? "alert" : "status"}
            style={{
              margin: 0,
              lineHeight: 1.55,
              color: detectedModelTone === "error" ? "var(--color-error)" : "var(--color-text-muted)",
              fontWeight: detectedModelTone === "error" ? 600 : undefined,
            }}
            data-tone={detectedModelTone}
            data-testid="runtime_connection.detected_models_status"
          >
            {detectedModelMessage}
          </p>
        ) : null}

        <label style={fieldStyle}>
          <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
            {translate(`${copyRoot}.base_url`)}
          </span>
          <input
            value={normalizedDraft.base_url}
            readOnly={providerChoice === "xai" || providerChoice === "groq"}
            onChange={(event) => updateDraft({ base_url: event.target.value })}
            placeholder={translate("runtime_setup.base_url_placeholder")}
            style={inputStyle}
            type="text"
            {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.baseUrl)}
          />
        </label>

        {onDetectLocalModels && modelSelectEnabled ? (
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onDetectLocalModels(normalizedDraft)}
            style={actionButtonStyle}
            {...semanticAttributes(SEMANTIC_IDS.runtimeSetup.detectLocalModels)}
          >
            {translate("runtime_setup.detect_local_models")}
          </button>
        ) : null}

        {showApiKeyField ? (
          <label style={fieldStyle}>
            <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
              {translate(`${copyRoot}.api_key`)}
            </span>
            <input
              value={normalizedDraft.api_key}
              disabled={isBusy}
              onChange={(event) => updateDraft({ api_key: event.target.value })}
              style={inputStyle}
              type="password"
              {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.apiKey)}
            />
          </label>
        ) : null}

        {providerChoice === "openrouter" ? (
          <>
            <label style={fieldStyle}>
              <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
                {translate(`${copyRoot}.openrouter_http_referer`)}
              </span>
              <input
                value={normalizedDraft.openrouter_http_referer || ""}
                onChange={(event) => updateDraft({ openrouter_http_referer: event.target.value })}
                placeholder={translate(`${copyRoot}.openrouter_http_referer_placeholder`, {
                  value: DEFAULT_OPENROUTER_HTTP_REFERER,
                })}
                style={inputStyle}
                type="url"
                aria-invalid={Boolean(localValidationMessage) || undefined}
                {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.openrouterHttpReferer)}
              />
            </label>

            <label style={fieldStyle}>
              <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
                {translate(`${copyRoot}.openrouter_app_title`)}
              </span>
              <input
                value={normalizedDraft.openrouter_app_title || ""}
                onChange={(event) => updateDraft({ openrouter_app_title: event.target.value })}
                placeholder={translate(`${copyRoot}.openrouter_app_title_placeholder`, {
                  value: DEFAULT_OPENROUTER_APP_TITLE,
                })}
                style={inputStyle}
                type="text"
                {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.openrouterAppTitle)}
              />
            </label>
          </>
        ) : null}

        <div
          style={{ display: "grid", gap: "0.5rem" }}
          {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.secretState, { secretState: secretStateValue })}
        >
          {clearStage === "confirming" ? (
            <>
              <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-warning)" }}>
                {translate(`${copyRoot}.clear_saved_key_confirm`)}
              </p>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem" }}>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => setClearStage("undo")}
                  style={actionButtonStyle}
                  {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.clearSavedKeyConfirm)}
                >
                  {translate(`${copyRoot}.clear_saved_key_confirm_button`)}
                </button>
                <button
                  type="button"
                  onClick={() => setClearStage("idle")}
                  style={actionButtonStyle}
                  {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.clearSavedKeyCancel)}
                >
                  {translate(`${copyRoot}.clear_saved_key_cancel`)}
                </button>
              </div>
            </>
          ) : clearStage === "undo" ? (
            <>
              <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-warning)" }}>
                {translate(`${copyRoot}.secret_clear_pending`)}
              </p>
              <button
                type="button"
                disabled={isBusy}
                onClick={() => setClearStage("idle")}
                style={{ ...actionButtonStyle, width: "fit-content" }}
                {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.clearSavedKeyUndo)}
              >
                {translate(`${copyRoot}.clear_saved_key_undo`)}
              </button>
            </>
          ) : visibleSecretState === "present" ? (
            <>
              <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-text-muted)" }}>
                {translate(initialSecretPersistent ? `${copyRoot}.secret_saved_state` : "settings.secret_session_only_state")}
              </p>
              {variant === "runtime-setup" && providerCanUseApiKey && !replaceSecret ? (
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => setReplaceSecret(true)}
                  style={{ ...actionButtonStyle, width: "fit-content" }}
                  {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.replaceSavedKey)}
                >
                  {translate("runtime_setup.replace_saved_key")}
                </button>
              ) : showApiKeyField ? (
                <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-text-muted)" }}>
                  {translate(`${copyRoot}.secret_keep_blank_hint`)}
                </p>
              ) : null}
            </>
          ) : visibleSecretState === "missing" ? (
            <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-warning)" }}>
              {translate(`${copyRoot}.secret_missing_state`)}
            </p>
          ) : null}

          {(visibleSecretState === "present" || visibleSecretState === "missing") && clearStage === "idle" ? (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => setClearStage("confirming")}
              style={{ ...actionButtonStyle, width: "fit-content" }}
              {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.clearSavedKey)}
            >
              {translate(`${copyRoot}.clear_saved_key`)}
            </button>
          ) : null}
        </div>
      </section>

      <section style={sectionStyle}>
        {variant === "runtime-setup" ? (
          <>
            <h2 style={{ margin: 0, fontSize: "1.2rem", color: "var(--color-text)" }}>
              {translate("runtime_setup.section_actions")}
            </h2>
            <p style={{ margin: 0, lineHeight: 1.6, color: "var(--color-text-muted)" }}>
              {translate("runtime_setup.actions_body")}
            </p>
          </>
        ) : null}

        {normalizedDraft.model && tutorDestinationMayBill({
          provider: providerChoice === "ollama_cloud" || providerChoice === "ollama_local" ? "ollama"
            : providerChoice === "lmstudio_local" ? "lmstudio" : providerChoice,
          model: normalizedDraft.model, connection_id: normalizedDraft.connection_id || "",
          host: (() => { try { return new URL(normalizedDraft.base_url).hostname.toLowerCase(); } catch { return ""; } })(),
          local: isLocalTutorConnection(normalizedDraft), mode: "",
        }) ? (
          <p style={{ margin: 0, lineHeight: 1.55, color: "var(--color-text-muted)" }}>
            {translate("tutor.test_connection_may_charge")}
          </p>
        ) : null}

        {displayedStatusMessage ? (
          <p
            id="runtime-connection-form-status"
            role={isErrorState(effectiveState) ? "alert" : "status"}
            style={{
              margin: 0,
              lineHeight: 1.55,
              color: formStateColor(effectiveState),
              fontWeight: isErrorState(effectiveState) || effectiveState === "saved-untested" ? 600 : undefined,
            }}
            {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.formStatus, { state: effectiveState })}
          >
            {displayedStatusMessage}
          </p>
        ) : null}

        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem" }}>
          <button
            type="button"
            disabled={isBusy}
            onClick={() => {
              if (validateDraft(normalizedDraft)) {
                onTest(normalizedDraft);
              }
            }}
            style={actionButtonStyle}
            {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.testConnection)}
          >
            {translate(`${copyRoot}.test_connection`)}
          </button>
          <button
            type="button"
            disabled={isBusy}
            onClick={() => {
              if (validateDraft(normalizedDraft, { requireModel: true })) {
                onSave({
                  draft: normalizedDraft,
                  clearSavedSecret: clearStage === "undo" && !normalizedDraft.api_key?.trim(),
                });
              }
            }}
            style={actionButtonStyle}
            {...semanticAttributes(SEMANTIC_IDS.runtimeConnection.saveConnection)}
          >
            {translate(copyRoot === "settings" ? "settings.save" : "runtime_setup.save_connection")}
          </button>
          {onBack ? (
            <button
              type="button"
              disabled={isBusy}
              onClick={onBack}
              style={actionButtonStyle}
              {...semanticAttributes(SEMANTIC_IDS.runtimeSetup.backHome)}
            >
              {backLabel ?? translate("runtime_setup.back_home")}
            </button>
          ) : null}
        </div>
      </section>
      </>}
    </div>
  );
};
