import { useEffect, useMemo, useRef, useState } from "react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";

import { PracticeBriefCard } from "@/components/setup/PracticeBriefCard";
import { FirstRunPreview } from "@/components/setup/FirstRunPreview";
import { LocalProviderRecovery } from "@/components/setup/LocalProviderRecovery";
import { StatusBanner } from "@/components/ui/StatusBanner";
import { ThemeForm, type SessionSetupStep } from "@/components/setup/ThemeForm";
import { apiClient } from "@/lib/api/client";
import type { HistoryRow } from "@/lib/api/types";
import { createTranslator } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { buildSetupReadinessRows, canEnterSpeak, canRecord, isCoreSetupReadinessKey, readinessRowDetail, tutorRepair } from "@/lib/setup/readiness";
import { useReadiness } from "@/lib/setup/useReadiness";
import { initialPracticeLanguage, rememberPracticeLanguage } from "@/lib/setup/practiceLanguagePreference";
import {
  buildPracticeBrief,
  draftThemeLabel,
  draftThemeTitle,
  promptTooLong,
  languageCodes,
  languageLabel,
  type ThemeEntry,
  themeEntryId,
  themeLibraryRepository,
  themesForLanguageAndLevel,
  type ThemeLibrary,
} from "@/lib/setup/sessionSetupContent";
import { useAppStore } from "@/lib/state/appStore";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { normalizedLearner, sameDraftAttempt, type DraftStoreError } from "@/lib/state/draftStore";
import { buildSessionDraft, type CefrLevel, type DurationOption, type TaskFamily } from "@/lib/state/sessionDraft";

const pageStyle = {
  display: "grid",
  gap: "1rem",
  gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 22rem), 1fr))",
  alignItems: "start",
} as const;

const RECOMMENDED_CEFR: CefrLevel = "B1";
const RECOMMENDED_DURATION: DurationOption = 90;
const HISTORY_RECOMMENDATION_MAX_AGE_MS = 60 * 24 * 60 * 60 * 1000;

type RecommendedSetupSource = "generic" | "history_exact" | "history_language";

type RecommendedSetup = {
  languageCode: string;
  source: RecommendedSetupSource;
  theme: ThemeEntry | null;
};

const resolveTaskFamilyLabel = (
  translate: ReturnType<typeof createTranslator>,
  taskFamily: TaskFamily,
): string => {
  const translated = translate(`task_family.${taskFamily}`);
  return translated.startsWith("[") ? taskFamily.replaceAll("_", " ") : translated;
};

const normalizeSpeakerId = (value: string): string => value.trim().toLowerCase();

const isRecentHistoryRow = (row: HistoryRow): boolean => {
  const timestamp = new Date(row.timestamp).getTime();
  if (!Number.isFinite(timestamp)) {
    return false;
  }

  return Date.now() - timestamp <= HISTORY_RECOMMENDATION_MAX_AGE_MS;
};

const resolveHistoryRecommendation = ({
  availableLanguages,
  historyRows,
  library,
  speakerId,
}: {
  availableLanguages: string[];
  historyRows: HistoryRow[];
  library: ThemeLibrary;
  speakerId: string;
}): RecommendedSetup | null => {
  const normalizedSpeakerId = normalizeSpeakerId(speakerId);
  if (!normalizedSpeakerId) {
    return null;
  }

  const recentRows = historyRows
    .filter((row) => normalizeSpeakerId(row.speaker_id) === normalizedSpeakerId)
    .filter(isRecentHistoryRow)
    .sort((left, right) => new Date(right.timestamp).getTime() - new Date(left.timestamp).getTime());

  for (const row of recentRows) {
    const languageCode = String(row.learning_language || "").trim().toLowerCase();
    if (!languageCode || !availableLanguages.includes(languageCode)) {
      continue;
    }

    const b1Themes = themesForLanguageAndLevel(library, languageCode, RECOMMENDED_CEFR);
    if (b1Themes.length === 0) {
      continue;
    }

    const exactTheme = b1Themes.find((theme) => theme.title === row.theme);
    return {
      languageCode,
      source: exactTheme ? "history_exact" : "history_language",
      theme: exactTheme ?? b1Themes[0],
    };
  }

  return null;
};

export const SessionSetupRoute = () => {
  const retryRestorePending = useAppStore(state => state.retryRestorePending);
  return retryRestorePending ? <Navigate replace to="/speak" /> : <SessionSetupContent />;
};

const SessionSetupContent = () => {
  const navigate = useNavigate();
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const microphoneStatus = useAppStore((state) => state.microphoneStatus);
  const updateRecording = useAppStore((state) => state.updateRecording);
  const microphoneSetupPassed = useAppStore((state) => state.microphoneSetupPassed);
  const draft = useAppStore((state) => state.draft);
  const draftRecovery = useDraftRecovery();
  const clearRecording = useAppStore(state => state.clearRecording);
  const updateDraft = useAppStore((state) => state.updateDraft);
  const applySetup = useAppStore((state) => state.applySetup);
  const setCurrentPage = useAppStore((state) => state.setCurrentPage);
  const setReturnTo = useAppStore((state) => state.setReturnTo);

  const translate = createTranslator(locale);

  const [library, setLibrary] = useState<ThemeLibrary>(() => themeLibraryRepository.load());
  const speakerId = draft.speakerId;
  // Empty until the learner names the language they practise; never guessed from the interface language.
  const [selectedLanguage, setSelectedLanguage] = useState(() =>
    initialPracticeLanguage(languageCodes(library), draft.learningLanguage),
  );
  const [selectedCefr, setSelectedCefr] = useState<CefrLevel>(draft.cefrLevel);
  const [selectedThemeMode, setSelectedThemeMode] = useState<"library" | "custom">("library");
  const [selectedThemeTitle, setSelectedThemeTitle] = useState("");
  const [customTheme, setCustomTheme] = useState("");
  const [saveCustomThemeForReuse, setSaveCustomThemeForReuse] = useState(false);
  const [selectedDuration, setSelectedDuration] = useState<DurationOption>(draft.durationSec);
  const [setupStep, setSetupStep] = useState<SessionSetupStep>(() =>
    draft.themeLabel ? "practice" : "learner",
  );
  const [advancedTopicOpen, setAdvancedTopicOpen] = useState(false);
  const [errors, setErrors] = useState<string[]>([]);
  const selectionEditedRef = useRef(false);
  const draftThemeHydratedRef = useRef(false);

  const readinessQuery = useReadiness();

  const historyQuery = useQuery({
    queryKey: queryKeys.history,
    queryFn: () => apiClient.getHistory(),
  });

  useEffect(() => {
    setCurrentPage("setup");
  }, [setCurrentPage]);

  const availableLanguages = useMemo(() => languageCodes(library), [library]);
  const availableThemes = useMemo(
    () => themesForLanguageAndLevel(library, selectedLanguage, selectedCefr),
    [library, selectedLanguage, selectedCefr],
  );

  useEffect(() => {
    if (selectedLanguage && !availableLanguages.includes(selectedLanguage)) {
      setSelectedLanguage("");
    }
  }, [availableLanguages, selectedLanguage]);

  useEffect(() => {
    if (draftThemeHydratedRef.current) {
      return;
    }
    draftThemeHydratedRef.current = true;

    const title = draftThemeTitle(draft);
    const themeMatch = availableThemes.find((theme) => theme.title === title);
    if (!draft.themeLabel || !availableLanguages.includes(draft.learningLanguage)) {
      setSelectedThemeTitle(availableThemes[0]?.title ?? "");
      return;
    }

    if (themeMatch) {
      setSelectedThemeMode("library");
      setSelectedThemeTitle(themeMatch.title);
      setAdvancedTopicOpen(false);
      return;
    }

    setSelectedThemeMode("custom");
    setCustomTheme(title);
    setAdvancedTopicOpen(true);
  }, [availableLanguages, availableThemes, draft]);

  useEffect(() => {
    if (
      selectedThemeMode === "library" &&
      selectedThemeTitle &&
      availableThemes.some((theme) => theme.title === selectedThemeTitle)
    ) {
      return;
    }
    if (selectedThemeMode === "library") {
      setSelectedThemeTitle(availableThemes[0]?.title ?? "");
    }
  }, [availableThemes, selectedThemeMode, selectedThemeTitle]);

  const selectedThemeEntry = useMemo(
    () => availableThemes.find((theme) => theme.title === selectedThemeTitle),
    [availableThemes, selectedThemeTitle],
  );

  const resolvedThemeLabel =
    selectedThemeMode === "custom" ? customTheme.trim() : selectedThemeEntry?.title ?? "";
  const resolvedTaskFamily =
    selectedThemeMode === "custom"
      ? (draft.taskFamily ?? ("free_monologue" as TaskFamily))
      : (selectedThemeEntry?.task_family ?? draft.taskFamily ?? ("free_monologue" as TaskFamily));
  const selectedLanguageLabel = languageLabel(library, selectedLanguage);
  const taskFamilyLabel = resolveTaskFamilyLabel(translate, resolvedTaskFamily);

  const brief = resolvedThemeLabel
    ? buildPracticeBrief({
        taskFamily: resolvedTaskFamily,
        theme: resolvedThemeLabel,
        targetDurationSec: selectedDuration,
        languageCode: selectedLanguage,
      })
    : {
        prompt: "",
        successFocus: [],
      };

  const tooLong = promptTooLong(brief.prompt);
  const requiredChecks = buildSetupReadinessRows({
    readiness: readinessQuery.data,
    readinessError: readinessQuery.isError && !readinessQuery.data,
    readinessPending: readinessQuery.isPending,
    microphoneStatus, microphoneSetupPassed,
  }).filter((row) => isCoreSetupReadinessKey(row.key));
  const readyToRecord = canRecord(requiredChecks);
  const canContinueToSpeak = canEnterSpeak(requiredChecks);
  const blockedTutor = requiredChecks.find((row) => row.key === "ai_tutor" && row.blocking && row.status === "setup");
  const repair = tutorRepair(requiredChecks, readinessQuery.tutor);
  const setupTarget = repair?.to ?? "/runtime-setup";
  const primaryActionLabel = canContinueToSpeak
    ? translate(readyToRecord ? "setup.start_speaking" : "setup.continue_with_upload")
    : translate("setup.save_and_setup_device");
  const runtimeCalloutTitle = translate(readyToRecord
    ? "setup.runtime_ready_title"
    : canContinueToSpeak ? "setup.upload_without_microphone_title" : "setup.runtime_setup_needed_title");
  const runtimeCalloutBody = blockedTutor?.localProvider ? readinessRowDetail(blockedTutor, translate) : translate(readyToRecord
    ? "setup.runtime_ready_body"
    : canContinueToSpeak ? microphoneStatus === "ready" || microphoneStatus === "needs_review"
      ? "setup.upload_without_microphone_test_body" : "setup.upload_without_microphone_body" : "setup.runtime_setup_needed_body");
  const navigateToProviderSetup = async (target: string) => {
    if (selectionEditedRef.current && !await confirmLocalDraft(translate("setup.leave_brief_confirm"))) return;
    navigate(target);
  };

  const historyRecommendation = useMemo(
    () =>
      resolveHistoryRecommendation({
        availableLanguages,
        historyRows: historyQuery.data?.items ?? [],
        library,
        speakerId,
      }),
    [availableLanguages, historyQuery.data?.items, library, speakerId],
  );

  const resolveRecommendedSetup = (): RecommendedSetup | null => {
    // Recent history may suggest the language only while the learner has not chosen one,
    // and may refine the topic when it matches the chosen language.
    if (historyRecommendation && (!selectedLanguage || historyRecommendation.languageCode === selectedLanguage)) {
      return historyRecommendation;
    }
    if (!selectedLanguage) {
      return null;
    }

    const recommendedThemes = themesForLanguageAndLevel(library, selectedLanguage, RECOMMENDED_CEFR);
    return {
      languageCode: selectedLanguage,
      source: "generic",
      theme: recommendedThemes[0] ?? null,
    };
  };

  const recommendationPreview = resolveRecommendedSetup();
  const recommendationHint = !recommendationPreview
    ? translate("setup.recommendation_hint_choose_language")
    : translate(`setup.recommendation_hint_${
        recommendationPreview.source === "history_exact"
          ? "exact"
          : recommendationPreview.source === "history_language" ? "language" : "generic"
      }`, {
        duration: RECOMMENDED_DURATION,
        language: languageLabel(library, recommendationPreview.languageCode),
      });

  const handleRecommendedStart = () => {
    const recommended = resolveRecommendedSetup();
    const nextErrors: string[] = [];
    if (!speakerId.trim()) {
      nextErrors.push(translate("setup.error_speaker_id"));
    }
    if (!recommended) {
      nextErrors.push(translate("setup.error_practice_language"));
    } else if (!recommended.theme) {
      nextErrors.push(translate("setup.error_theme"));
    }
    setErrors(nextErrors);
    if (nextErrors.length > 0 || !recommended?.theme) {
      return;
    }

    selectionEditedRef.current = true;
    setSelectedLanguage(recommended.languageCode);
    setSelectedCefr(RECOMMENDED_CEFR);
    setSelectedThemeMode("library");
    setSelectedThemeTitle(recommended.theme.title);
    setCustomTheme("");
    setSaveCustomThemeForReuse(false);
    setSelectedDuration(RECOMMENDED_DURATION);
    setAdvancedTopicOpen(false);
    setSetupStep("practice");
  };

  const handleAdvancedTopicOpenChange = (open: boolean) => {
    selectionEditedRef.current = true;
    setAdvancedTopicOpen(open);
    setSelectedThemeMode(open ? "custom" : "library");
  };

  const handleSubmit = async () => {
    const nextErrors: string[] = [];
    if (!speakerId.trim()) {
      nextErrors.push(translate("setup.error_speaker_id"));
    }
    if (!selectedLanguage) {
      nextErrors.push(translate("setup.error_practice_language"));
    } else if (!resolvedThemeLabel) {
      nextErrors.push(translate("setup.error_theme"));
    }
    setErrors(nextErrors);
    if (nextErrors.length > 0 || tooLong) {
      return;
    }

    if (selectedThemeMode === "custom" && saveCustomThemeForReuse) {
      const nextLibrary = themeLibraryRepository.addCustomTheme({
        languageCode: selectedLanguage,
        languageLabel: selectedLanguageLabel,
        title: resolvedThemeLabel,
        level: selectedCefr,
        taskFamily: resolvedTaskFamily,
      });
      setLibrary(nextLibrary);
    }

    const themeId = themeEntryId({ title: resolvedThemeLabel, level: selectedCefr });
    let nextSetup = buildSessionDraft({
      sessionId: draft.sessionId,
      speakerId: speakerId.trim(),
      learningLanguage: selectedLanguage,
      learningLanguageLabel: selectedLanguageLabel,
      cefrLevel: selectedCefr,
      themeId,
      themeLabel: draftThemeLabel(resolvedThemeLabel),
      taskFamily: resolvedTaskFamily,
      durationSec: selectedDuration,
      promptId: `${themeId}-${selectedCefr.toLowerCase()}`,
      promptText: brief.prompt,
      retryOfSessionId: draft.retryOfSessionId,
      coachingGoal: draft.coachingGoal,
      retryGoalEligible: draft.retryGoalEligible,
      labelInput: draft.labelInput,
    });
    const taskChanged = normalizedLearner(nextSetup.speakerId) !== normalizedLearner(draft.speakerId) ||
      (["learningLanguage", "cefrLevel", "themeId", "promptId", "promptText", "taskFamily", "durationSec"] as const)
        .some(key => nextSetup[key] !== draft[key]);
    if (taskChanged) {
      nextSetup = buildSessionDraft({ ...nextSetup, retryOfSessionId: "", coachingGoal: "", retryGoalEligible: false, labelInput: "" });
    }
    const existing = draftRecovery.findLearner(nextSetup.speakerId);
    const replacement = existing && (!sameDraftAttempt(existing, nextSetup) ||
      existing.setup.themeLabel !== nextSetup.themeLabel ||
      existing.setup.learningLanguageLabel !== nextSetup.learningLanguageLabel);
    if (replacement && !await confirmLocalDraft(translate("draft.replace_setup_detail", {
      learner: existing.setup.speakerId,
      task: existing.setup.themeLabel || existing.setup.promptText,
      size: existing.take ? `${(existing.take.size / 1024 / 1024).toFixed(1)} MiB` : "0 MiB",
    }))) return;
    try {
      if (replacement) await draftRecovery.replaceSetup(nextSetup, existing);
      else await draftRecovery.saveSetup(nextSetup);
    } catch (error) {
      setErrors([translate((error as DraftStoreError).kind === "limit" ? "draft.limit_error" : "draft.storage_error")]);
      return;
    }
    applySetup(nextSetup);
    rememberPracticeLanguage(nextSetup.learningLanguage);

    if (canContinueToSpeak) {
      if (!readyToRecord) updateRecording({ inputMethod: "upload" });
      navigate("/speak");
      return;
    }

    setReturnTo("setup");
    navigate(setupTarget);
  };

  if (availableLanguages.length === 0) {
    return (
      <section
        style={{
          display: "grid",
          gap: "0.75rem",
          padding: "1.25rem",
          borderRadius: "8px",
          border: "1px solid var(--color-error-border)",
          backgroundColor: "var(--color-error-bg)",
        }}
      >
        <h2
          style={{
            margin: 0,
            color: "var(--color-text)",
          }}
        >
          {translate("setup.title")}
        </h2>
        <p
          style={{
            margin: 0,
            color: "var(--color-error)",
          }}
        >
          {translate("setup.no_languages")}
        </p>
      </section>
    );
  }

  return (
    <div style={pageStyle} data-testid="setup.layout" data-semantic-id="setup.layout">
      <div style={{ gridColumn: "1 / -1" }}>
        <StatusBanner
          title={translate(readyToRecord ? "first_run.ready_for_task" : canContinueToSpeak ? "first_run.continue_to_speak_title" : "first_run.task_setup_title")}
          tone={readyToRecord ? "success" : "info"}
          action={!canContinueToSpeak ? <Link to={setupTarget} onClick={(event) => {
            event.preventDefault();
            void navigateToProviderSetup(setupTarget);
          }}>{translate(repair?.label ?? "first_run.open_local_setup")}</Link> : undefined}
        >
          {repair && blockedTutor ? readinessRowDetail(blockedTutor, translate) : translate(readyToRecord ? "first_run.ready_for_task_body" : canContinueToSpeak ? "first_run.continue_to_speak_body" : "first_run.task_setup_body")}
        </StatusBanner>
      </div>
      {draftRecovery.supported && (draftRecovery.hasStoredEntries || draftRecovery.error) && (
        <button type="button" onClick={draftRecovery.manageDrafts}>{translate("draft.manage_saved")}</button>
      )}
      <ThemeForm
        availableLanguages={availableLanguages}
        availableThemes={availableThemes.map((theme) => ({ title: theme.title }))}
        customTheme={customTheme}
        promptTooLong={tooLong}
        customThemeEnabled={advancedTopicOpen}
        customThemeSaveEnabled={selectedThemeMode === "custom" && Boolean(customTheme.trim())}
        errors={errors}
        languageLabelFor={(languageCode) => languageLabel(library, languageCode)}
        advancedTopicOpen={advancedTopicOpen}
        onAdvancedTopicOpenChange={handleAdvancedTopicOpenChange}
        onCustomThemeChange={(value) => {
          selectionEditedRef.current = true;
          setSelectedThemeMode("custom");
          setCustomTheme(value);
          if (errors.length > 0) {
            setErrors([]);
          }
        }}
        onRecommendedStart={handleRecommendedStart}
        recommendationHint={recommendationHint}
        onSaveCustomThemeForReuseChange={(value) => {
          selectionEditedRef.current = true;
          setSaveCustomThemeForReuse(value);
        }}
        onSelectedCefrChange={(value) => {
          selectionEditedRef.current = true;
          setSelectedCefr(value);
          setErrors([]);
        }}
        onSelectedDurationChange={(value) => {
          selectionEditedRef.current = true;
          setSelectedDuration(value);
        }}
        onSelectedLanguageChange={(value) => {
          selectionEditedRef.current = true;
          setSelectedLanguage(value);
          setErrors([]);
        }}
        onSelectedThemeModeChange={(value) => {
          selectionEditedRef.current = true;
          setSelectedThemeMode(value);
          setErrors([]);
        }}
        onSelectedThemeTitleChange={(value) => {
          selectionEditedRef.current = true;
          setSelectedThemeTitle(value);
          setErrors([]);
        }}
        onSetupStepChange={setSetupStep}
        onSpeakerIdChange={async (value) => {
          if (draftRecovery.active && normalizedLearner(value) !== draftRecovery.active.speakerId) {
            if (!await confirmLocalDraft(translate("draft.learner_switch_confirm", { learner: draftRecovery.active.setup.speakerId }))) return;
            draftRecovery.leaveActive();
            clearRecording();
          }
          updateDraft({ speakerId: value });
          if (errors.length > 0) {
            setErrors([]);
          }
        }}
        onSubmit={handleSubmit}
        primaryActionLabel={primaryActionLabel}
        saveCustomThemeForReuse={saveCustomThemeForReuse}
        selectedCefr={selectedCefr}
        selectedDuration={selectedDuration}
        selectedLanguage={selectedLanguage}
        setupStep={setupStep}
        selectedThemeMode={selectedThemeMode}
        selectedThemeTitle={selectedThemeTitle}
        speakerId={speakerId}
        translate={translate}
      />
      <PracticeBriefCard
        customThemeSaveHelp={translate("setup.custom_theme_save_help", {
          language: selectedLanguageLabel,
          level: selectedCefr,
          task_family: taskFamilyLabel,
        })}
        promptText={brief.prompt}
        resolvedThemeLabel={resolvedThemeLabel}
        runtimeCalloutBody={runtimeCalloutBody}
        runtimeCalloutTitle={runtimeCalloutTitle}
        runtimeRecovery={blockedTutor ? <LocalProviderRecovery row={blockedTutor} translate={translate}
          onNavigateToSetup={(target) => void navigateToProviderSetup(target)} /> : undefined}
        selectionDetails={[
          {
            label: translate("setup.speaker_id"),
            value: speakerId.trim() || "-",
          },
          {
            label: translate("setup.learning_language"),
            value: selectedLanguage ? selectedLanguageLabel : "-",
          },
          {
            label: translate("setup.cefr"),
            value: selectedCefr,
          },
          {
            label: translate("setup.theme"),
            value: resolvedThemeLabel || "-",
          },
          {
            label: translate("setup.duration"),
            value: `${selectedDuration} s`,
          },
          {
            label: translate("history.task_family_name"),
            value: taskFamilyLabel,
          },
        ]}
        shouldShowRuntimeCallout={setupStep === "practice"}
        shouldShowCustomThemeSaveHelp={selectedThemeMode === "custom"}
        successFocus={brief.successFocus}
        translate={translate}
      />
      <div style={{ gridColumn: "1 / -1" }}><FirstRunPreview locale={locale} /></div>
    </div>
  );
};
