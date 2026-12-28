import { useEffect, type MouseEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";

import { Icon, type IconName } from "@/components/ui/Icon";
import { ProgressRing } from "@/components/ui/ProgressRing";
import { FirstRunPreview } from "@/components/setup/FirstRunPreview";
import { LocalProviderRecovery } from "@/components/setup/LocalProviderRecovery";
import { apiClient } from "@/lib/api/client";
import { createTranslator, semanticAttributes, SEMANTIC_IDS } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { buildSetupReadinessRows, canRecord, isBlockingSetupReadinessRow, readinessRowDetail, tutorRepair } from "@/lib/setup/readiness";
import { LOCAL_WHISPER_MODEL, useWhisperModelDownload } from "@/lib/setup/useWhisperModelDownload";
import { useReadiness } from "@/lib/setup/useReadiness";
import { useAppStore } from "@/lib/state/appStore";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { hasReviewState, hasSetupDraft } from "@/lib/state/sessionDraft";

import styles from "./HomeRoute.module.css";

type DiagnosticsCardState = "checks" | "loading" | "ready" | "setup" | "unavailable";

const isActionableDiagnosticStatus = (status: string): boolean => {
  const normalizedStatus = status.trim().toLowerCase();
  return normalizedStatus !== "ok" && normalizedStatus !== "info";
};

const formatList = (locale: string, items: string[]): string => {
  try {
    return new Intl.ListFormat(locale, { style: "long", type: "conjunction" }).format(items);
  } catch {
    return items.join(", ");
  }
};

const diagnosticsIcon = (state: DiagnosticsCardState): IconName => {
  if (state === "ready") {
    return "check";
  }
  if (state === "checks" || state === "unavailable") {
    return "warning";
  }
  return "settings";
};

export const practiceReadinessPercent = (ready: number, required: number): number =>
  required === 0 ? 100 : Math.round(100 * ready / required);

export const HomeRoute = () => {
  const navigate = useNavigate();
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const draft = useAppStore((state) => state.draft);
  const microphoneStatus = useAppStore(state => state.microphoneStatus);
  const microphoneSetupPassed = useAppStore(state => state.microphoneSetupPassed);
  const review = useAppStore((state) => state.review);
  const feedbackMode = useAppStore((state) => state.preferences.feedbackMode);
  const beginNewSession = useAppStore((state) => state.beginNewSession);
  const draftRecovery = useDraftRecovery();
  const setCurrentPage = useAppStore((state) => state.setCurrentPage);

  const translate = createTranslator(locale);

  const runtimeQuery = useQuery({
    queryKey: queryKeys.runtime,
    queryFn: () => apiClient.getRuntime(),
  });

  const diagnosticsQuery = useQuery({
    queryKey: queryKeys.diagnostics,
    queryFn: () => apiClient.getDiagnostics(),
  });

  const historyQuery = useQuery({
    queryKey: queryKeys.history,
    queryFn: () => apiClient.getHistory(),
  });

  const readinessQuery = useReadiness();
  const whisperDownload = useWhisperModelDownload(LOCAL_WHISPER_MODEL);

  useEffect(() => {
    setCurrentPage("home");
  }, [setCurrentPage]);

  // A saved connection that has not passed its readiness check keeps Home in setup mode,
  // unless a stored review can be resumed: Review opens without a working tutor.
  const aiTutorCheck = readinessQuery.data?.checks.find((check) => check.key === "ai_tutor");
  const runtimeConfigured = hasReviewState(review) || feedbackMode === "chatgpt_handoff" ||
    aiTutorCheck?.blocking === false || (readinessQuery.tutor?.can_request ??
      (Boolean(runtimeQuery.data?.configured) && (!aiTutorCheck || aiTutorCheck.state === "available")));
  const diagnosticsItems = diagnosticsQuery.data?.items ?? [];
  const actionableDiagnostics = diagnosticsItems.filter((item) =>
    isActionableDiagnosticStatus(item.status),
  );
  const practiceChecks = buildSetupReadinessRows({
    readiness: readinessQuery.data,
    readinessError: readinessQuery.isError && !readinessQuery.data,
    readinessPending: readinessQuery.isPending,
    speechDownloadActive: whisperDownload.isBusy,
    microphoneStatus, microphoneSetupPassed,
  }).filter(row => row.key !== "sample_check");
  const repair = tutorRepair(practiceChecks, readinessQuery.tutor);
  const requiredPracticeChecks = practiceChecks.filter(isBlockingSetupReadinessRow);
  const readyChecks = requiredPracticeChecks.filter(row => row.status === "ready").length;
  // "unavailable" covers a denied, missing or failed microphone: it still blocks recording.
  const missingChecks = requiredPracticeChecks.filter(row => row.status === "setup" || row.status === "unavailable");
  const missingCheckNames = formatList(locale, missingChecks.map(row => translate(row.titleKey)));
  const allChecksReady = requiredPracticeChecks.length === 0 || canRecord(practiceChecks);
  const readinessUnavailable = readinessQuery.isError && !readinessQuery.data;
  const diagnosticsCardState: DiagnosticsCardState = (() => {
    if (readinessQuery.isPending || diagnosticsQuery.isPending) return "loading";
    if (readinessUnavailable || (diagnosticsQuery.isError && !diagnosticsQuery.data)) return "unavailable";
    if (missingChecks.length > 0 || !allChecksReady) return "setup";
    if (actionableDiagnostics.length > 0) return "checks";
    return "ready";
  })();
  const diagnosticsTitle = (() => {
    switch (diagnosticsCardState) {
      case "loading":
      case "unavailable":
        return translate("home.diagnostics_title");
      case "setup":
        if (missingChecks.length === 1) return translate("home.missing_one_title");
        if (missingChecks.length > 1) return translate("home.missing_many_title", { count: missingChecks.length });
        return translate("home.diagnostics_next_step_title");
      case "checks":
        return translate("home.notices_title");
      case "ready":
        return translate("home.diagnostics_ready_title");
    }
  })();
  const diagnosticsBody = (() => {
    switch (diagnosticsCardState) {
      case "loading":
        return <p className={styles.cardBody}>{translate("home.diagnostics_loading")}</p>;
      case "unavailable":
        return <p className={styles.cardBody}>{translate("home.diagnostics_unavailable_body")}</p>;
      case "setup":
        return missingChecks.length > 0 ? (
          <ul className={styles.missingList} data-testid="home.missing_checks">
            {missingChecks.map(row => (
              <li key={row.key} className={styles.missingItem}>
                <strong>{translate(row.titleKey)}</strong>
                <span>{row.status === "unavailable" && row.rescueKey
                  ? translate(row.rescueKey) : readinessRowDetail(row, translate)}</span>
                <LocalProviderRecovery row={row} translate={translate} />
              </li>
            ))}
          </ul>
        ) : <p className={styles.cardBody}>{translate("first_run.home_next")}</p>;
      case "checks": {
        const flagged = actionableDiagnostics.map(item => item.title_key ? translate(item.title_key) : "").filter(Boolean);
        return (
          <p className={styles.cardBody}>
            {flagged.length > 0
              ? translate("home.notices_body", { items: formatList(locale, flagged) })
              : translate("home.diagnostics_body")}
          </p>
        );
      }
      case "ready":
        return <p className={styles.cardBody}>{translate("home.diagnostics_ready_body")}</p>;
    }
  })();
  const practiceReadinessScore = practiceReadinessPercent(readyChecks, requiredPracticeChecks.length);
  const practiceReadinessLabel = readinessQuery.isPending ? translate("home.checks_loading")
    : readinessUnavailable ? translate("home.checks_unavailable")
      : missingChecks.length > 0 ? translate("home.checks_missing", { checks: missingCheckNames })
        : translate("home.checks_all_ready");
  const resumeDisabled = !hasSetupDraft(draft);
  const hasPracticeAttempt = hasReviewState(review) || (historyQuery.data?.items.length ?? 0) > 0;
  // Example cards are for newcomers only; wait for history so returning learners never see them flash.
  const showExamples = !hasPracticeAttempt && !historyQuery.isPending;

  const handleStartNew = async (event: MouseEvent<HTMLButtonElement>) => {
    if (draftRecovery.active?.take && !await confirmLocalDraft(translate("draft.start_new_confirm"), event.currentTarget)) return;
    draftRecovery.leaveActive();
    beginNewSession();
    navigate("/session-setup");
  };

  const handleResume = () => {
    navigate(hasReviewState(review) ? "/review" : "/speak");
  };

  const rehearsalAction = (
    <Link
      to="/rehearsal"
      className={`${styles.action} ${styles.secondaryAction}`}
      {...semanticAttributes(SEMANTIC_IDS.home.openRehearsal)}
    >
      <Icon name="microphone" />
      {translate("rehearsal.title")}
    </Link>
  );

  return (
    <div className={styles.homeGrid}>
      {!runtimeConfigured ? (
        <section className={`${styles.card} ${styles.primaryPracticeCard}`}>
          <div className={styles.practiceIntro}>
            <div className={styles.titleBlock}>
              <span className={styles.eyebrow}>
                <Icon name="target" />
                {translate("home.practice_meter_label")}
              </span>
              <h2 className={styles.primaryTitle}>{translate("first_run.local_path_title")}</h2>
              <p className={styles.cardBody}>{translate(hasPracticeAttempt ? "home.setup_intro_returning" : "first_run.home_intro")}</p>
            </div>
            <ProgressRing
              className={styles.readinessMeter}
              label={translate("home.practice_meter_label")}
              showStatus
              status={practiceReadinessLabel}
              value={practiceReadinessScore}
              valueLabel={`${readyChecks}/${requiredPracticeChecks.length}`}
            />
          </div>
          <div className={styles.actionRow}>
            <button
              type="button"
              onClick={() => navigate(repair?.to ?? "/runtime-setup")}
              className={`${styles.action} ${styles.primaryAction}`}
              {...semanticAttributes(SEMANTIC_IDS.home.runtimeSetupButton)}
            >
              <Icon name="settings" />
              {translate(repair?.label ?? "first_run.open_local_setup")}
            </button>
            {rehearsalAction}
            {draftRecovery.supported && (draftRecovery.hasStoredEntries || draftRecovery.error) && (
              <button type="button" onClick={draftRecovery.manageDrafts} className={`${styles.action} ${styles.secondaryAction}`}>
                {translate("draft.manage_saved")}
              </button>
            )}
          </div>
        </section>
      ) : (
        <section className={`${styles.card} ${styles.primaryPracticeCard}`}>
          <div className={styles.practiceIntro}>
            <div className={styles.titleBlock}>
              <span className={styles.eyebrow}>
                <Icon name="microphone" />
                {translate("home.practice_meter_label")}
              </span>
              <h2 className={styles.primaryTitle}>{translate("home.primary_title")}</h2>
              <p className={styles.cardBody}>{translate("home.primary_body")}</p>
            </div>
            <ProgressRing
              className={styles.readinessMeter}
              label={translate("home.practice_meter_label")}
              showStatus
              status={practiceReadinessLabel}
              value={practiceReadinessScore}
              valueLabel={`${readyChecks}/${requiredPracticeChecks.length}`}
            />
          </div>
          <div className={`${styles.actionRow} ${styles.primaryActionRow}`}>
            <button
              type="button"
              onClick={handleStartNew}
              className={`${styles.action} ${styles.primaryAction}`}
              {...semanticAttributes(SEMANTIC_IDS.home.startNew)}
            >
              <Icon name="play" />
              {translate("home.start_new")}
            </button>
            <button
              type="button"
              onClick={handleResume}
              disabled={resumeDisabled}
              aria-describedby={resumeDisabled ? "home-resume-reason" : undefined}
              className={`${styles.action} ${styles.secondaryAction} ${resumeDisabled ? styles.disabledAction : ""}`}
              {...semanticAttributes(SEMANTIC_IDS.home.resume)}
            >
              <Icon name="arrow-right" />
              {translate("home.resume")}
            </button>
            {rehearsalAction}
          </div>
          {resumeDisabled ? (
            <p id="home-resume-reason" className={styles.actionHint} data-testid="home.resume_reason">
              {translate("home.resume_unavailable")}
            </p>
          ) : null}
        </section>
      )}

      {showExamples ? <FirstRunPreview locale={locale} /> : null}

      <section
        className={`${styles.card} ${styles.supportCard}`}
        aria-live="polite"
      >
        <div className={styles.supportHeader}>
          <span className={styles.statusIcon}>
            <Icon name={diagnosticsIcon(diagnosticsCardState)} />
          </span>
          <h2 className={styles.supportTitle}>{diagnosticsTitle}</h2>
        </div>
        {diagnosticsBody}
        {runtimeConfigured ? (
          <div className={styles.actionRow}>
            {draftRecovery.supported && (draftRecovery.hasStoredEntries || draftRecovery.error) && (
              <button type="button" onClick={draftRecovery.manageDrafts} className={`${styles.action} ${styles.secondaryAction}`}>
                {translate("draft.manage_saved")}
              </button>
            )}
            <button
              type="button"
              onClick={() => navigate(repair?.to ?? "/runtime-setup")}
              className={`${styles.action} ${styles.secondaryAction}`}
              {...semanticAttributes(SEMANTIC_IDS.home.setupGuideButton)}
            >
              <Icon name="settings" />
              {translate(missingChecks.length === 1 && missingChecks[0].key === "microphone"
                ? "home.microphone_setup_button" : repair?.label ?? "home.runtime_setup_button")}
            </button>
          </div>
        ) : null}
      </section>
    </div>
  );
};
