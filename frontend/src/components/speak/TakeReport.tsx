import { useLayoutEffect, useRef, type ReactNode } from "react";
import { gateItems, modeLabel, PracticeSentences, practiceTipLabel, selectReviewSummary, unavailableStep } from "@/components/review/ReviewSummary";
import { WarningsPanel } from "@/components/review/WarningsPanel";
import type { JsonRecord } from "@/lib/api/types";
import { formatDisplayedScore } from "@/lib/displayScore";
import { createTranslator } from "@/lib/i18n";
import { useAppStore } from "@/lib/state/appStore";

export function TakeReport({ sessionId, payload, uncertain, retry }: {
  retry: ReactNode;
  sessionId: string; payload?: JsonRecord | null; uncertain?: boolean;
}) {
  const locale = useAppStore(s => s.preferences.uiLocale);
  const t = createTranslator(locale);
  const heading = useRef<HTMLHeadingElement>(null);
  // Only opening feedback mounts this heading. A later response must not take focus again.
  useLayoutEffect(() => { heading.current?.focus({ preventScroll: true }); }, []);
  const loaded = !!payload;
  useLayoutEffect(() => {
    if (document.activeElement === heading.current) heading.current?.scrollIntoView?.({ block: "start" });
  }, [loaded]);
  const summary = selectReviewSummary({ payload: payload ?? {}, reportId: sessionId,
    band: "", scoreOverall: null, summary: "", transcript: "", transcriptUncertain: uncertain });
  const { compactReport: compact, tutorReport: tutor } = summary;
  const unreliable = summary.transcriptUncertain;
  const fixes = compact?.fixes.length ? compact.fixes : tutor?.errors.map(item => ({
    youSaid: item.quote, better: item.correction, why: tutor.offline ? "" : item.rule,
  })) ?? [];
  const language = compact?.practiceLanguage || summary.learningLanguage || undefined;
  const general = summary.generalPracticeTips && !tutor;
  const failed = summary.failedGates.length > 0;
  const warnings = <WarningsPanel locale={locale} report={payload?.report} failedGates={summary.failedGates}
    requiresHumanReview={summary.requiresHumanReview} translate={t} warnings={summary.warnings.filter(item =>
      !(unreliable && (item === "transcript_uncertain" || item === "llm_skipped_transcript_uncertain")) &&
      !(general && item === "coaching_unavailable"))} />;
  const savedNext = compact?.nextStepFull || summary.legacyFullText?.nextFocus || summary.nextFocus ||
    summary.nextAttemptInstruction || tutor?.retryTask || summary.nextExercise;
  const next = savedNext || (general && unavailableStep(summary, t));
  const text = compact?.summaryFull || summary.legacyFullText?.coachSummary || summary.coachSummary || tutor?.summary;
  const correction = (fix: typeof fixes[number], index: number) => <div key={index} data-testid="take.fix">
    <p><strong>{t("review.compact_you_said")}</strong> <span lang={language}>{fix.youSaid}</span></p>
    <p><strong>{t("review.compact_better")}</strong> <span lang={language}>{fix.better}</span></p>
    {fix.why && <p lang={compact?.feedbackLanguage}>{fix.why}</p>}
  </div>;
  return <section className="takeReport" data-testid="history-detail-panel">
    <h3 ref={heading} tabIndex={-1} data-testid="take.report">{t("review.summary_title")}</h3>
    {!payload ? <p role="status">{t("review.answer_result_pending")}</p> : <>
      {failed && warnings}
      {unreliable && <p>{t("review.transcript_uncertain")}</p>}
      {(failed || unreliable) && retry}
      {!unreliable && <>
        {fixes.length > 0 && correction(fixes[0], 0)}
        {!failed && tutor && !fixes.length && !tutor.checkQuotes.length && <p>{t("tutor.no_errors")}</p>}
        {general && <p role="status"><strong>{practiceTipLabel(summary, t)}</strong></p>}
        {next && <div data-testid="take.nextStep">
          <strong>{t("review.compact_next_step")}</strong><p lang={savedNext ? compact?.feedbackLanguage : undefined}>{next}</p>
        </div>}
        {fixes.slice(1).map((fix, index) => correction(fix, index + 1))}
        {!!tutor?.priorities.length && <details>
          <summary>{t("tutor.priorities_title")}</summary>
          <PracticeSentences summary={summary} />
        </details>}
        {text && <p lang={compact?.feedbackLanguage}>{text}</p>}
      </>}
      {!!tutor?.checkQuotes.length && <div>
        <strong>{t("tutor.listen_and_check_title")}</strong>
        <p>{t("tutor.listen_and_check_reason")}</p>
        {tutor.checkQuotes.map(quote => <p key={quote} lang={language}>{quote}</p>)}
      </div>}
      {summary.hasAiFeedback && <p data-testid="history-ai-feedback-label">{t("age_gate.ai_label")}</p>}
      {!failed && warnings}
      <details>
        <summary data-testid="take.details">{t("review.compact_details_title")}</summary>
        {(payload.meta as JsonRecord | undefined)?.provider === "chatgpt_handoff" &&
          <p data-testid="history-chatgpt-handoff">{t("chatgpt.history")}</p>}
        {!unreliable && summary.eligibilityState === "assessable" && tutor?.levelComment &&
          <p><strong>{t("tutor.level_title")}</strong> {tutor.levelComment}</p>}
        {!unreliable && summary.strengths.length > 0 && <>
          <strong>{t("review.strengths_title")}</strong>
          <ul>{summary.strengths.map((text, i) => <li key={i}>{text}</li>)}</ul>
        </>}
        {!unreliable && !tutor && summary.priorities.length > 0 && <>
          <strong>{t("review.priorities_title")}</strong>
          <ul>{summary.priorities.map((text, i) => <li key={i}>{text}</li>)}</ul>
        </>}
        {summary.scoreOverall !== null && <p data-testid="take.score">{t("review.score")} · {formatDisplayedScore(summary.scoreOverall, locale)}/5</p>}
        {summary.deterministicScore !== null && <p>{t("review.metric_deterministic")} · {formatDisplayedScore(summary.deterministicScore, locale)}</p>}
        {summary.llmScore !== null && <p>{t("review.metric_llm")} · {formatDisplayedScore(summary.llmScore, locale)}</p>}
        {summary.band && <p>{t("review.band")} · {summary.band}</p>}
        {summary.mode && <p>{t("review.mode_caption", { value: modeLabel(summary.mode, t) })}</p>}
        {gateItems(summary, t).map(([key, label, passed]) => passed &&
          <p key={key}>{label} · {t("review.gate_pass")}</p>)}
        <p data-testid="history-detail-caption">{t("review.metric_report_id")} · {summary.reportId}</p>
      </details>
    </>}
  </section>;
}
