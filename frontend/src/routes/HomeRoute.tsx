import { useEffect } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";

import { Icon, type IconName } from "@/components/ui/Icon";
import { ProgressRing } from "@/components/ui/ProgressRing";
import { FirstRunPreview } from "@/components/setup/FirstRunPreview";
import { apiClient } from "@/lib/api/client";
import { createTranslator, semanticAttributes, SEMANTIC_IDS } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { buildSetupReadinessRows, canRecord, isBlockingSetupReadinessRow } from "@/lib/setup/readiness";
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

const diagnosticsCopy = (
  state: DiagnosticsCardState,
  itemCount: number,
  translate: ReturnType<typeof createTranslator>,
): { body: string; title: string } => {
  switch (state) {
    case "loading":
      return {
        title: translate("home.diagnostics_title"),
        body: translate("home.diagnostics_loading"),
      };
    case "setup":
      return {
        title: translate("home.diagnostics_next_step_title"),
        body: translate("first_run.home_next"),
      };
    case "ready":
      return {
        title: translate("home.diagnostics_ready_title"),
        body: translate("home.diagnostics_ready_body"),
      };
    case "unavailable":
      return {
        title: translate("home.diagnostics_title"),
        body: translate("home.diagnostics_unavailable_body"),
      };
    case "checks":
      return {
        title: translate("home.diagnostics_issues_title"),
        body: translate("home.diagnostics_issues_body", { count: itemCount }),
      };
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

  const readinessQuery = useReadiness();

  useEffect(() => {
    setCurrentPage("home");
  }, [setCurrentPage]);

  // A saved connection that has not passed its readiness check keeps Home in setup mode,
  // unless a stored review can be resumed: Review opens without a working tutor.
  const aiTutorCheck = readinessQuery.data?.checks.find((check) => check.key === "ai_tutor");
  const runtimeConfigured = Boolean(runtimeQuery.data?.configured) &&
    (!aiTutorCheck || aiTutorCheck.blocking === false || aiTutorCheck.state === "available" || hasReviewState(review));
  const diagnosticsItems = diagnosticsQuery.data?.items ?? [];
  const actionableDiagnostics = diagnosticsItems.filter((item) =>
    isActionableDiagnosticStatus(item.status),
  );
  const practiceChecks = buildSetupReadinessRows({
    readiness: readinessQuery.data,
    readinessError: readinessQuery.isError && !readinessQuery.data,
    readinessPending: readinessQuery.isPending,
    microphoneStatus, microphoneSetupPassed,
  }).filter(row => row.key !== "sample_check");
  const requiredPracticeChecks = practiceChecks.filter(isBlockingSetupReadinessRow);
  const readyChecks = requiredPracticeChecks.filter(row => row.status === "ready").length;
  const allChecksReady = requiredPracticeChecks.length === 0 || canRecord(practiceChecks);
  const diagnosticsCardState: DiagnosticsCardState = (() => {
    if (readinessQuery.isPending || diagnosticsQuery.isPending) return "loading";
    if ((readinessQuery.isError && !readinessQuery.data) || (diagnosticsQuery.isError && !diagnosticsQuery.data)) return "unavailable";
    if (actionableDiagnostics.length > 0) return "checks";
    return allChecksReady ? "ready" : "setup";
  })();
  const diagnosticsMessage = diagnosticsCopy(diagnosticsCardState, actionableDiagnostics.length, translate);
  const practiceReadinessScore = practiceReadinessPercent(readyChecks, requiredPracticeChecks.length);
  const practiceReadinessLabel = translate("home.practice_checks", { ready: readyChecks, total: requiredPracticeChecks.length });
  const resumeDisabled = !hasSetupDraft(draft);

  const handleStartNew = async () => {
    if (draftRecovery.active?.take && !await confirmLocalDraft(translate("draft.start_new_confirm"))) return;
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
              <p className={styles.cardBody}>{translate("first_run.home_intro")}</p>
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
              onClick={() => navigate("/runtime-setup")}
              className={`${styles.action} ${styles.primaryAction}`}
              {...semanticAttributes(SEMANTIC_IDS.home.runtimeSetupButton)}
            >
              <Icon name="settings" />
              {translate("first_run.open_local_setup")}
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
              className={`${styles.action} ${styles.secondaryAction} ${resumeDisabled ? styles.disabledAction : ""}`}
              {...semanticAttributes(SEMANTIC_IDS.home.resume)}
            >
              <Icon name="arrow-right" />
              {translate("home.resume")}
            </button>
            {rehearsalAction}
          </div>
        </section>
      )}

      <FirstRunPreview locale={locale} />

      <section
        className={`${styles.card} ${styles.supportCard}`}
        aria-live="polite"
      >
        <div className={styles.supportHeader}>
          <span className={styles.statusIcon}>
            <Icon name={diagnosticsIcon(diagnosticsCardState)} />
          </span>
          <h2 className={styles.supportTitle}>{diagnosticsMessage.title}</h2>
        </div>
        <p className={styles.cardBody}>{diagnosticsMessage.body}</p>
        <div className={styles.actionRow}>
          {draftRecovery.supported && (draftRecovery.hasStoredEntries || draftRecovery.error) && (
            <button type="button" onClick={draftRecovery.manageDrafts} className={`${styles.action} ${styles.secondaryAction}`}>
              {translate("draft.manage_saved")}
            </button>
          )}
          <button
            type="button"
            onClick={() => navigate("/runtime-setup")}
            className={`${styles.action} ${styles.secondaryAction}`}
            {...semanticAttributes(SEMANTIC_IDS.home.setupGuideButton)}
          >
            <Icon name="guide" />
            {translate("home.diagnostics_open_setup_guide")}
          </button>
        </div>
      </section>
    </div>
  );
};
