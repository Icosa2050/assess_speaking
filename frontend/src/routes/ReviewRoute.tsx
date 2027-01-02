import { useSharingKey } from "@/lib/setup/transcriptionChoice";
import { CloudConsentDetails, rememberedCloudConsent, rememberCloudConsent, requiresCloudConsent, requiresFreshTutorConsent, SharingSummary } from "@/lib/setup/sharing";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { ReviewSummary, reviewEligibilityState, selectReviewSummary, visibleCoachingText } from "@/components/review/ReviewSummary";
import { ReviewResult } from "@/components/review/ReviewResult";
import { CompactFixList } from "@/components/review/CompactFixList";
import { WarningsPanel } from "@/components/review/WarningsPanel";
import { Icon } from "@/components/ui/Icon";
import { Button } from "@/components/ui/Button";
import { Field } from "@/components/ui/Field";
import { ApiClientError, apiClient } from "@/lib/api/client";
import { assessmentErrorDetail, assessmentRequestError } from "@/lib/api/assessmentError";
import { createTranslator } from "@/lib/i18n";
import { readAgeBand } from "@/lib/setup/ageGate";
import { AssessmentAgeError, assessmentFeedbackRestriction } from "@/lib/setup/assessmentAgePolicy";
import { followUpBrief } from "@/lib/retryBrief";
import { pollingIntervals, queryKeys } from "@/lib/query/queryClient";
import { useAppStore, useAssessmentMode } from "@/lib/state/appStore";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { buildSessionDraft, hasReviewState } from "@/lib/state/sessionDraft";
import { formatRecoveryAllowed } from "@/lib/setup/formatRecovery";
import { findAcceptedHistoryResume, runningResumeJob, uncertainResumeResponse } from "@/lib/setup/resumeRecovery";

import styles from "./ReviewRoute.module.css";

const cardStyle = {
  display: "grid",
  gap: "0.875rem",
  padding: "1.25rem",
  border: "1px solid var(--color-border-decorative)",
  borderRadius: "8px",
  backgroundColor: "var(--color-surface)",
  boxShadow: "0 18px 40px var(--color-shadow-ambient)",
} as const;

const primaryButtonStyle = {
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  gap: "0.45rem",
  minHeight: "44px",
  padding: "0.75rem 1rem",
  borderRadius: "8px",
  border: "1px solid var(--color-selected-border)",
  backgroundColor: "var(--color-selected)",
  color: "var(--color-text)",
  fontWeight: 600,
  font: "inherit",
  cursor: "pointer",
} as const;

const nextStepCardStyle = {
  ...cardStyle,
  border: "1px solid var(--color-selected-border)",
  backgroundColor: "var(--color-surface-subtle)",
} as const;

const focusChipGroupStyle = {
  display: "grid",
  gap: "0.55rem",
} as const;

const focusChipStyle = {
  display: "flex",
  alignItems: "center",
  gap: "0.5rem",
  width: "fit-content",
  maxWidth: "100%",
  padding: "0.6rem 0.75rem",
  border: "1px solid var(--color-selected-border)",
  borderRadius: "8px",
  backgroundColor: "var(--color-selected)",
  color: "var(--color-text)",
  fontWeight: 650,
  lineHeight: 1.45,
  textWrap: "pretty",
} as const;

const buildStoredReviewState = (payload: Record<string, unknown>, fallbackReportId: string) => {
  const summary = selectReviewSummary({
    band: "",
    payload,
    reportId: fallbackReportId,
    scoreOverall: null,
    summary: "",
    transcript: "",
  });

  return {
    band: summary.band,
    payload,
    reportId: summary.reportId || fallbackReportId,
    scoreOverall: summary.scoreOverall,
    summary: summary.coachSummary,
    transcript: summary.transcript,
  };
};

const GuardCard = ({
  body,
  buttonLabel,
  onClick,
  testId,
  title,
}: {
  body: string;
  buttonLabel: string;
  onClick: () => void;
  testId: string;
  title: string;
}) => (
  <section
    style={cardStyle}
    data-testid={testId}
    data-semantic-id={testId}
  >
    <h2
      style={{
        margin: 0,
        fontSize: "1.5rem",
        color: "var(--color-text)",
      }}
    >
      {title}
    </h2>
    <p
      style={{
        margin: 0,
        lineHeight: 1.6,
        color: "var(--color-text-muted)",
      }}
    >
      {body}
    </p>
    <button
      type="button"
      onClick={onClick}
      style={primaryButtonStyle}
      data-testid="review-guard-cta"
      data-semantic-id="review-guard-cta"
    >
      {buttonLabel}
    </button>
  </section>
);

const temporaryStatusError = (error: unknown) => error instanceof ApiClientError && error.responseStatus >= 500;

export const ReviewRoute = () => {
  const draftRecovery = useDraftRecovery();
  const [resumeError, setResumeError] = useState("");
  const [runningResumeId, setRunningResumeId] = useState("");
  const [runningResumeRoute, setRunningResumeRoute] = useState("");
  const [missingAssessment, setMissingAssessment] = useState(false);
  const [resuming, setResuming] = useState(false);
  const resumeInFlight = useRef(false);
  const [resumeConsentPending, setResumeConsentPending] = useState(false);
  const resumeConsentFingerprint = useRef<string | undefined>(undefined);
  const resumeSubmission = useRef<{sessionId: string; requestId: string; fingerprint: string; uncertain: boolean} | null>(null);
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const feedbackMode = useAppStore((state) => state.preferences.feedbackMode);
  const getFeedbackMode = useAssessmentMode(feedbackMode === "chatgpt_handoff");
  const recording = useAppStore((state) => state.recording);
  const review = useAppStore((state) => state.review);
  const draft = useAppStore((state) => state.draft);
  const retainedReport = (review.payload.report || {}) as Record<string, unknown>;
  const retainedInput = (retainedReport.input || {}) as Record<string, unknown>;
  const handoffReport = retainedInput.provider === "chatgpt_handoff";
  const warnings = Array.isArray(retainedReport.warnings) ? retainedReport.warnings : [];
  const formatUnsupported = warnings.includes("paid_tutor_format_unsupported");
  const interruptedAnalysis = warnings.some(warning =>
    ["coaching_unavailable", "llm_unavailable", "llm_context_too_long", "llm_invalid_schema", "paid_tutor_output_limit", "paid_tutor_invalid_answer", "paid_tutor_format_unsupported"].includes(String(warning)));
  const eligibilityState = reviewEligibilityState(review.payload);
  // An unavailable rubric can itself make content unverified. Keep recovery for
  // that interruption, while excluding deliberate skips and invalid speech.
  const intentionallySkipped = warnings.some(warning => String(warning).startsWith("llm_skipped_")) ||
    ["insufficient_speech", "invalid_content"].includes(eligibilityState) ||
    (eligibilityState === "content_unverified" && !interruptedAnalysis);
  const savedScore = (retainedReport.scores as Record<string, unknown> | undefined)?.final;
  const hasProtectedEstimate = eligibilityState === "assessable" && typeof savedScore === "number";
  const canResumeGradedCoaching = Boolean(retainedReport.rubric) && warnings.includes("coaching_unavailable");
  const resumeCandidate = !intentionallySkipped && (!retainedReport.rubric || interruptedAnalysis) &&
    (!hasProtectedEstimate || canResumeGradedCoaching);
  const resumeSessionId = String(retainedReport.session_id || review.reportId);
  const sharingQuery = useQuery({ queryKey: useSharingKey("resume-sharing", resumeSessionId), queryFn: () => apiClient.getResumeSharingRoute(resumeSessionId), enabled: Boolean(resumeSessionId) && resumeCandidate, retry: false });
  const formatRecoveryReady = !formatUnsupported || formatRecoveryAllowed(retainedReport, sharingQuery.data);
  const olderPaidCoaching = canResumeGradedCoaching && requiresFreshTutorConsent(sharingQuery.data);
  const unfinishedAnalysis = resumeCandidate && formatRecoveryReady && !olderPaidCoaching;
  const clearAttempt = useAppStore((state) => state.clearAttempt);
  const setCurrentPage = useAppStore((state) => state.setCurrentPage);
  const setRecordingError = useAppStore((state) => state.setRecordingError);
  const setRecordingAssessing = useAppStore(state => state.setRecordingAssessing);
  const setRecordingJob = useAppStore((state) => state.setRecordingJob);
  const setReturnTo = useAppStore((state) => state.setReturnTo);
  const updateReview = useAppStore((state) => state.updateReview);
  const applySetup = useAppStore((state) => state.applySetup);

  const translate = createTranslator(locale);
  const hasReview = hasReviewState(review);
  useEffect(() => {
    if (review.reportId) {
      void queryClient.invalidateQueries({ queryKey: queryKeys.history });
    }
  }, [queryClient, review.reportId]);
  const assessmentId = recording.job.assessmentId;
  const hasRunningJob = Boolean(assessmentId) && ["queued", "running"].includes(recording.job.status);
  const shouldPoll = Boolean(assessmentId) && (!hasReview || hasRunningJob);
  const isStillAssessing = !hasReview && recording.status === "assessing" && Boolean(assessmentId);

  const assessmentQuery = useQuery({
    queryKey: queryKeys.assessment(assessmentId || "review"),
    queryFn: () => apiClient.getAssessmentStatus(assessmentId),
    enabled: shouldPoll,
    refetchInterval: query => isStillAssessing || hasRunningJob || temporaryStatusError(query.state.error)
      ? pollingIntervals.assessmentMs : false,
  });
  const retryingPoll = shouldPoll && temporaryStatusError(assessmentQuery.error);

  useEffect(() => {
    setCurrentPage("review");
  }, [setCurrentPage]);

  useEffect(() => {
    if (!assessmentQuery.data) {
      return;
    }

    const response = assessmentQuery.data;
    setRecordingJob({
      assessmentId: response.assessment_id,
      error: assessmentErrorDetail(response.error, createTranslator(locale), sharingQuery.data?.analysis?.provider),
      phase: response.phase,
      progress: response.progress,
      reportPath: response.report_path ?? "",
      status: response.status,
    });

    if (response.payload) {
      updateReview(buildStoredReviewState(response.payload, response.report_path ?? response.assessment_id));
      if (response.status === "completed") {
        void queryClient.invalidateQueries({ queryKey: queryKeys.history });
      }
    }
    if (response.status === "failed" && response.error) {
      setResumeError(assessmentErrorDetail(response.error, createTranslator(locale), sharingQuery.data?.analysis?.provider));
    }
  }, [assessmentQuery.data, locale, queryClient, setRecordingJob, sharingQuery.data?.analysis?.provider, updateReview]);

  useEffect(() => {
    const error = assessmentQuery.error;
    if (!shouldPoll || !(error instanceof ApiClientError) || temporaryStatusError(error)) return;
    const missing = error.responseStatus === 404;
    const message = missing ? createTranslator(locale)("review.assessment_missing")
      : assessmentRequestError(error, createTranslator(locale), sharingQuery.data?.analysis?.provider);
    setMissingAssessment(missing);
    if (hasReview) setResumeError(message);
    setRecordingError(message);
  }, [assessmentQuery.error, hasReview, shouldPoll, locale, setRecordingError, sharingQuery.data?.analysis?.provider]);

  const summary = useMemo(() => selectReviewSummary(review), [review]);
  const missingTutorFeedback = handoffReport || (interruptedAnalysis && !summary.hasAiCoaching && !intentionallySkipped);
  const [chosenGoal, setChosenGoal] = useState("");
  useEffect(() => setChosenGoal(summary.legacyFullText?.nextFocus ? "" : summary.nextFocus.slice(0, 12000)),
    [summary.reportId, summary.nextFocus, summary.legacyFullText?.nextFocus]);
  const goalOptions = [...new Set([...(summary.legacyFullText?.nextFocus ? [] : [summary.nextFocus]), ...summary.priorities]
    .map(value => value.trim()).filter(Boolean))];
  const followUp = followUpBrief(summary, draft);
  const safeCoachSummary = visibleCoachingText(summary.compactReport?.summary, summary.coachSummary);
  const safeCoachNextStep = visibleCoachingText(summary.compactReport?.nextStep, summary.nextFocus);
  const coachTakeaway = safeCoachSummary || (summary.warnings.includes("coaching_unavailable") && summary.scoreOverall !== null
    ? translate("review.coaching_unavailable_completed") : summary.compactReport
      ? translate("review.compact_unavailable_summary") : translate("review.coach_takeaway_placeholder"));
  const showCoachTakeaway = !summary.compactReport?.summaryFiltered || Boolean(safeCoachSummary);

  const handleResume = (consentConfirmed = false) => {
    const route = sharingQuery.data;
    if (!route?.available || resuming || resumeInFlight.current) return;
    const cloudFeedback = requiresCloudConsent(route);
    const ageRestriction = assessmentFeedbackRestriction(readAgeBand(), route, getFeedbackMode());
    const ageError = ageRestriction ? translate(ageRestriction) : "";
    if (ageError) {
      setResumeConsentPending(false);
      setResumeError(ageError);
      return;
    }
    const rememberedConsent = rememberedCloudConsent(route);
    const earlier = resumeSubmission.current;
    if (!consentConfirmed && earlier?.sessionId === resumeSessionId && earlier.uncertain &&
        earlier.fingerprint !== route.fingerprint) {
      resumeInFlight.current = true;
      setResuming(true);
      let submitAfterLookup = false;
      void (async () => {
        const found = await findAcceptedHistoryResume(earlier.sessionId, earlier.requestId, earlier.fingerprint);
        resumeSubmission.current = null;
        if (found) {
          setRecordingAssessing({assessmentId: found.assessment_id, status: "running", phase: "running",
            progress: 0, error: "", reportPath: ""});
        } else if (cloudFeedback && !rememberedConsent) {
          resumeConsentFingerprint.current = route.fingerprint;
          setResumeConsentPending(true);
          setResumeError("");
        } else {
          submitAfterLookup = true;
        }
      })().catch(error => setResumeError(assessmentRequestError(error, translate, route.analysis.provider)))
        .finally(() => {
          resumeInFlight.current = false; setResuming(false);
          if (submitAfterLookup) handleResume();
        });
      return;
    }
    const uncertainSameRequest = !consentConfirmed && resumeSubmission.current?.sessionId === resumeSessionId &&
      resumeSubmission.current.fingerprint === route.fingerprint && resumeSubmission.current.uncertain;
    if (consentConfirmed && resumeConsentFingerprint.current !== route.fingerprint) {
      setResumeConsentPending(false);
      setResumeError(translate("sharing.changed"));
      return;
    }
    if (cloudFeedback && !consentConfirmed && !rememberedConsent && !uncertainSameRequest) {
      resumeConsentFingerprint.current = route.fingerprint;
      setResumeConsentPending(true);
      return;
    }
    resumeConsentFingerprint.current = undefined;
    setResumeConsentPending(false);
    resumeInFlight.current = true;
    setResuming(true); setResumeError(""); setRunningResumeId("");
    const report = (review.payload.report || {}) as Record<string, unknown>;
    const id = String(report.session_id || review.reportId);
    if (consentConfirmed && requiresFreshTutorConsent(route)) resumeSubmission.current = null;
    if (resumeSubmission.current?.sessionId !== id || resumeSubmission.current.fingerprint !== route.fingerprint) resumeSubmission.current = {
      sessionId: id, requestId: crypto.randomUUID(), fingerprint: route.fingerprint, uncertain: false,
    };
    const requestId = resumeSubmission.current.requestId;
    const submit = async () => {
      const refreshed = await sharingQuery.refetch();
      if (!refreshed.data?.available || refreshed.data.fingerprint !== route.fingerprint) throw new Error(translate("sharing.changed"));
      const currentRestriction = assessmentFeedbackRestriction(readAgeBand(), refreshed.data, getFeedbackMode());
      if (currentRestriction) throw new AssessmentAgeError(currentRestriction);
      try { return await apiClient.resumeHistory(id, requestId, refreshed.data.fingerprint, cloudFeedback, getFeedbackMode); }
      catch (error) {
        if (uncertainResumeResponse(error) && resumeSubmission.current?.requestId === requestId) {
          resumeSubmission.current.uncertain = true;
        }
        if (!uncertainResumeResponse(error) || requiresFreshTutorConsent(route)) throw error;
        return apiClient.resumeHistory(id, requestId, refreshed.data.fingerprint, cloudFeedback, getFeedbackMode);
      }
    };
    void submit().then(created => {
      resumeSubmission.current = null;
      // The accepted receipt may already be terminal. Poll once to load its
      // report or failure instead of leaving the retained review on screen.
      setRecordingAssessing({assessmentId: created.assessment_id, status: "running", phase: "running", progress: 0, error: "", reportPath: ""});
    }).catch(error => {
      const running = runningResumeJob(error);
      if (running) {
        setRunningResumeId(running.jobId);
        setRunningResumeRoute(running.routeLabel);
        setResumeError(translate("review.resume_running"));
        return;
      }
      setResumeError(
      error instanceof AssessmentAgeError ? translate(error.messageKey)
        : error instanceof Error && error.message === translate("sharing.changed")
        ? translate("sharing.changed")
        : error instanceof Error && ["age_gate.blocked", "age_gate.required"]
          .some(key => error.message === translate(key)) ? error.message
        : assessmentRequestError(error, translate, route.analysis.provider),
      );
    }).finally(() => { resumeInFlight.current = false; setResuming(false); });
  };

  const handleTryAgain = async () => {
    setResumeError("");
    if (!await draftRecovery.prepareNewAttempt(draft.speakerId)) return;
    // A failed retry does not create new guidance. Keep the learner's existing
    // goal tied to its last assessable parent so the next take can continue it.
    const continueEarlierGoal = summary.eligibilityState !== "assessable" && followUp !== null;
    const reportSessionId = (review.payload.report as Record<string, unknown> | undefined)?.session_id;
    const nextDraft = buildSessionDraft({
      ...draft,
      sessionId: undefined,
      labelInput: "",
      retryOfSessionId: continueEarlierGoal ? draft.retryOfSessionId : typeof reportSessionId === "string" ? reportSessionId : "",
      coachingGoal: summary.eligibilityState === "assessable" ? chosenGoal.trim() : continueEarlierGoal ? followUp.goal : "",
      retryGoalEligible: summary.eligibilityState === "assessable" || continueEarlierGoal,
    });
    try { await draftRecovery.saveSetup(nextDraft); } catch { setResumeError(translate("draft.storage_error")); return; }
    clearAttempt({ keepSetup: true });
    applySetup(nextDraft);
    setReturnTo("review");
    navigate("/speak");
  };

  const handleChangeTask = () => {
    clearAttempt({ keepSetup: false });
    setReturnTo("review");
    navigate("/session-setup");
  };

  if (!hasReview && assessmentId && assessmentQuery.isPending && !isStillAssessing) {
    return (
      <section style={cardStyle} data-testid="review-route" data-semantic-id="review-route">
        <h2 style={{ margin: 0, fontSize: "1.5rem", color: "var(--color-text)" }}>{translate("review.title")}</h2>
        <p style={{ margin: 0, color: "var(--color-text-muted)", lineHeight: 1.6 }}>
          {translate("review.answer_result_pending")}
        </p>
      </section>
    );
  }

  if (!hasReview && (isStillAssessing || retryingPoll)) {
    return (
      <GuardCard
        body={translate(retryingPoll ? "review.poll_retry" : "review.guard_still_assessing")}
        buttonLabel={translate("review.go_back_speak")}
        onClick={() => {
          setReturnTo("review");
          navigate("/speak");
        }}
        testId="review-guard-still-assessing"
        title={translate("review.title")}
      />
    );
  }

  if (!hasReview) {
    return (
      <GuardCard
        body={translate(missingAssessment ? "review.assessment_missing" : "review.empty_body")}
        buttonLabel={translate(missingAssessment ? "review.view_history" : "review.empty_cta")}
        onClick={() => navigate(missingAssessment ? "/history" : "/session-setup")}
        testId="review-guard-missing-review"
        title={translate("review.empty_title")}
      />
    );
  }


  return (
    <div
      style={{ display: "grid", gap: "1rem" }}
      data-testid="review-route"
      data-semantic-id="review-route"
    >
      {retryingPoll && <p role="status">{translate("review.poll_retry")}</p>}
      {olderPaidCoaching && <p role="status" data-testid="review-older-paid-coaching">{translate("review.older_paid_coaching")}</p>}
      {unfinishedAnalysis && <section style={cardStyle}>
        <SharingSummary route={sharingQuery.data} locale={locale}
          jobError={assessmentQuery.data?.error?.code} reports={[retainedReport]} />
        <button type="button" disabled={resuming || recording.status === "assessing" || !sharingQuery.data?.available} onClick={() => handleResume()}>{({en: "Resume unfinished analysis", it: "Riprendi l’analisi incompleta", de: "Unvollständige Analyse fortsetzen", es: "Continuar el análisis pendiente", fr: "Reprendre l’analyse inachevée"})[locale]}</button>
        {resumeConsentPending && <section style={cardStyle} data-testid="review-cloud-tutor-consent">
          <h3 style={{ margin: 0 }}>{translate("tutor.consent_title")}</h3>
          <CloudConsentDetails route={sharingQuery.data} locale={locale} />
          <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
            <Button variant="primary" onClick={() => {
              const route = sharingQuery.data;
              if (!route?.available) return;
              if (route.fingerprint === resumeConsentFingerprint.current) rememberCloudConsent(route);
              handleResume(true);
            }}>{translate("tutor.consent_confirm")}</Button>
            <Button onClick={() => { resumeConsentFingerprint.current = undefined; setResumeConsentPending(false); }}>{translate("tutor.consent_cancel")}</Button>
          </div>
        </section>}
        {resumeError && <p role="alert">{resumeError}{resumeError === translate("primary_setup.practice_only_tutor") ? <>
          {" "}<Link to="/settings">{translate("settings.title")}</Link>
        </> : null}{runningResumeId && <>
          {runningResumeRoute && <> {runningResumeRoute}</>}
          {" "}<button type="button" onClick={() => {
            setRecordingAssessing({assessmentId: runningResumeId, status: "running", phase: "running", progress: 0, error: "", reportPath: ""});
            setRunningResumeId(""); setRunningResumeRoute(""); setResumeError("");
          }}>{translate("review.open_running_feedback")}</button>
        </>}</p>}
      </section>}

      <ReviewResult locale={locale} summary={summary} translate={translate} />
      {missingTutorFeedback && <section style={cardStyle} aria-label={translate(formatUnsupported ? "tutor_access.choose_another_connection" : handoffReport ? "tutor_access.review_setup" : "review.try_again")}>
        <p role="status" style={{margin:0}}>{translate(handoffReport ? "tutor_access.review_practice" : "tutor_access.review_missing")}</p>
        {handoffReport && <Button type="button" onClick={() => navigate("/runtime-setup#runtime-setup-cloud", {state:{returnTo:"/review"}})}>
          {translate("tutor_access.review_setup")}</Button>}
        {!handoffReport && <Button type="button" variant={formatUnsupported ? "primary" : undefined} onClick={() => navigate("/runtime-setup#runtime-setup-cloud", {state:{returnTo:"/review"}})}>
          {translate(formatUnsupported ? "tutor_access.choose_another_connection" : "tutor_access.check_setup")}</Button>}
      </section>}
      {handoffReport && <div className={styles.actionRow}>
        <Button variant="primary" onClick={handleTryAgain} data-testid="review-action-try-again">{translate("review.try_again")}</Button>
        <Button variant="secondary" onClick={handleChangeTask} data-testid="review-action-new-setup">{translate("review.new_setup")}</Button>
        <Button variant="quiet" onClick={() => navigate("/history")} data-testid="review-action-view-history">{translate("review.view_history")}</Button>
      </div>}
      {!handoffReport && <section
        style={nextStepCardStyle}
        data-testid="review-next-step-card"
        data-semantic-id="review-next-step-card"
      >
        {summary.hasAiCoaching && (summary.tutorReport || summary.compactReport?.summary || summary.compactReport?.fixes.length || summary.coachSummary) &&
          <p style={{ margin: 0, fontWeight: 600 }}>{translate("age_gate.ai_label")}</p>}
        <div className={styles.coachCardGrid}>
          <div className={styles.coachMain}>
            {showCoachTakeaway && <><p
              style={{
                margin: 0,
                fontSize: "0.875rem",
                fontWeight: 700,
                color: "var(--color-brand)",
              }}
            >
              {translate("review.coach_note_eyebrow")}
            </p>
            <h2 style={{ margin: 0, fontSize: "1.5rem", color: "var(--color-text)" }}>
              {translate(summary.compactReport ? "review.summary_title" : "review.next_step_title")}
            </h2>
            <p
              className={styles.coachTakeaway}
              lang={summary.compactReport?.summary && !summary.warnings.includes("coaching_unavailable") ? summary.compactReport.feedbackLanguage : undefined}
              data-testid="review-coach-takeaway"
              data-semantic-id="review-coach-takeaway"
            >
              {coachTakeaway}
            </p></>}
            {summary.compactReport && <CompactFixList fixes={summary.compactReport.fixes}
              practiceLanguage={summary.compactReport.practiceLanguage}
              feedbackLanguage={summary.compactReport.feedbackLanguage} translate={translate} />}
            {summary.compactReport && (!summary.compactReport.nextStepFiltered || safeCoachNextStep) &&
              <div className={styles.compactNext} data-testid="review-compact-next-step">
              <h3>{translate("review.compact_next_step")}</h3><p lang={summary.compactReport.nextStep ? summary.compactReport.feedbackLanguage : undefined}>
                {safeCoachNextStep || (summary.warnings.includes("llm_context_too_long")
                  ? translate("review.compact_context_too_long_step")
                  : translate("review.compact_unavailable_step", { duration: summary.targetDurationSec || 90 }))}
              </p>
            </div>}
            {followUp && <p className={styles.retryGoalLine} data-testid="review-retry-follow-up">
              <strong>{translate("retry.follow_up_eyebrow")}</strong>
              <span>{followUp.goal}</span>
              {summary.eligibilityState !== "assessable" &&
                <span data-testid="review-retry-incompatible">{translate("retry.not_assessable")}</span>}
              {summary.eligibilityState === "assessable" && !followUp.comparable &&
                <span data-testid="review-retry-incompatible">{translate("retry.incompatible")}</span>}
              {summary.eligibilityState === "assessable" && followUp.comparable && followUp.overallChange === null &&
                <span data-testid="review-retry-no-numeric-change">{translate("retry.no_numeric_change")}</span>}
              {summary.eligibilityState === "assessable" && followUp.comparable && followUp.overallChange === 0 &&
                <span data-testid="review-retry-no-visible-change">{translate("retry.no_visible_change")}</span>}
            </p>}
            {!summary.compactReport && <p className={styles.coachHelper}>
              {translate("review.coach_takeaway_body")}
            </p>}
            {summary.legacyFullText && <details className={styles.legacyFullText} data-testid="review-legacy-full-text">
              <summary>{translate("review.legacy_full_text")}</summary>
              {summary.legacyFullText.coachSummary && <p><strong>{translate("review.legacy_full_summary")}</strong> {summary.legacyFullText.coachSummary}</p>}
              {summary.legacyFullText.nextFocus && <p><strong>{translate("review.legacy_full_focus")}</strong> {summary.legacyFullText.nextFocus}</p>}
            </details>}
            {!summary.compactReport && <div style={focusChipGroupStyle}>
              <div
                style={focusChipStyle}
                data-testid="review-next-step-focus"
                data-semantic-id="review-next-step-focus"
              >
                <Icon name="target" size={18} />
                {summary.nextFocus
                  ? translate("review.answer_next_focus", { value: summary.nextFocus })
                  : translate(summary.warnings.includes("coaching_unavailable")
                    ? "review.coaching_unavailable_completed" : "review.answer_next_placeholder")}
              </div>
              {summary.nextExercise ? (
                <div
                  style={{
                    ...focusChipStyle,
                    backgroundColor: "var(--color-surface)",
                    color: "var(--color-text-muted)",
                  }}
                  data-testid="review-next-step-exercise"
                  data-semantic-id="review-next-step-exercise"
                >
                  <Icon name="play" size={18} />
                  {translate("review.next_exercise", { value: summary.nextExercise })}
                </div>
              ) : null}
            </div>}
            {summary.eligibilityState === "assessable" ? (
              <details open={!summary.compactReport} className={styles.goalDisclosure} data-testid="review-goal-disclosure">
                <summary>{translate("retry.choose_goal")}</summary>
              <div className={styles.goalPicker} data-testid="review-goal-picker">
                <strong>{translate("retry.choose_goal")}</strong>
                <div className={styles.goalOptions} role="group" aria-label={translate("retry.choose_goal")}>
                  {goalOptions.map((option, index) => (
                    <Button key={option} variant="secondary"
                      aria-pressed={chosenGoal === option} onClick={() => setChosenGoal(option.slice(0, 12000))}>
                      {index === 0 ? translate("retry.suggested_goal", { goal: option }) : option}
                    </Button>
                  ))}
                </div>
                <Field label={translate("retry.goal_label")} value={chosenGoal} maxLength={12000}
                  onChange={event => setChosenGoal(event.target.value)} hint={translate("retry.goal_hint")}
                  data-testid="review-goal-input" />
                <Button variant="quiet" onClick={() => setChosenGoal("")}>{translate("retry.clear_goal")}</Button>
              </div>
              </details>
            ) : null}
            {summary.requiresHumanReview ? (
              <p
                role="status"
                style={{
                  margin: 0,
                  color: "var(--color-error)",
                  lineHeight: 1.5,
                  fontWeight: 650,
                }}
                data-testid="review-human-review-guidance"
                data-semantic-id="review-human-review-guidance"
              >
                {translate("review.human_review_guidance")}
              </p>
            ) : null}
            <div
              className={styles.actionRow}
            >
              {!formatUnsupported && <Button
                variant="primary"
                onClick={handleTryAgain}
                data-testid="review-action-try-again"
                data-semantic-id="review-action-try-again"
              >
                <Icon name="play" size={18} />
                {translate("review.try_again")}
              </Button>}
              <Button
                variant="secondary"
                onClick={handleChangeTask}
                data-testid="review-action-new-setup"
                data-semantic-id="review-action-new-setup"
              >
                <Icon name="target" size={18} />
                {translate("review.new_setup")}
              </Button>
              <Button
                variant="quiet"
                onClick={() => navigate("/history")}
                data-testid="review-action-view-history"
                data-semantic-id="review-action-view-history"
              >
                <Icon name="history" size={18} />
                {translate("review.view_history")}
              </Button>
            </div>
          </div>
        </div>
      </section>}
      <ReviewSummary
        hideCoachSummary
        hideNextStep
        locale={locale}
        summary={summary}
        translate={translate}
        warningsSlot={
          <WarningsPanel
            locale={locale}
            report={retainedReport}
            requiresHumanReview={summary.requiresHumanReview}
            translate={translate}
            warnings={summary.warnings}
          />
        }
      />
    </div>
  );
};
