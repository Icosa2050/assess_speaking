import type { ReactNode } from "react";

import type { ReviewState } from "@/lib/state/sessionDraft";
import { hasModelGeneratedFeedback, hasVisibleModelFeedback } from "@/lib/feedbackProvenance";
import { RecordingReplay } from "@/components/history/RecordingReplay";
import { resolvedDurationPass } from "@/lib/recordingPolicy";
import { displayedChangeFromRaw, formatDisplayedScore } from "@/lib/displayScore";
import { CompactFixList } from "./CompactFixList";
import { TranscriptFeedback } from "./TranscriptFeedback";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

type GateKey = "language_pass" | "topic_pass" | "content_validity_pass" | "duration_pass" | "min_words_pass";

type ProgressItem = {
  kind: string;
  value: unknown;
};

export type ReviewDisplaySummary = {
  hasAiFeedback: boolean;
  hasAiCoaching: boolean;
  tutorReport: { summary: string; errors: { quote: string; correction: string; rule: string; category: string; certainty: string; asrArtifact: boolean; listenToCheck: boolean }[];
    checkQuotes: string[]; priorities: { pattern: string; explanation: string; practice: string[] }[];
    retryTask: string; levelComment: string; offline: boolean } | null;
  tutorAnnotations: { original: string; suggestion: string; explanation: string; listenToCheck?: boolean }[];
  band: string;
  cefrLevel: string;
  dimensions: { key: string; score: number; confidence: string; method: string }[];
  eligibilityState?: string;
  baseline: Record<string, unknown> | null;
  coachSummary: string;
  legacyFullText: { coachSummary: string; nextFocus: string } | null;
  compactReport: { summary: string; summaryFull: string; summaryFiltered: boolean;
    fixes: { youSaid: string; better: string; why: string }[];
    nextStep: string; nextStepFull: string; nextStepFiltered: boolean;
    practiceLanguage: string; feedbackLanguage: string } | null;
  deterministicScore: number | null;
  failedGates: string[];
  generalPracticeTips: boolean;
  transcriptUncertain: boolean;
  targetDurationSec: number | null;
  spokenDurationSec: number | null;
  recordedDurationSec: number | null;
  gates: Record<GateKey, boolean | null>;
  label: string;
  learningLanguage: string;
  llmScore: number | null;
  mode: string;
  nextExercise: string;
  nextAttemptInstruction: string;
  nextFocus: string;
  notes: string;
  payload: Record<string, unknown>;
  priorities: string[];
  progressItems: ProgressItem[];
  recurringCoherence: string[];
  recurringGrammar: string[];
  reportId: string;
  requiresHumanReview: boolean;
  scoreOverall: number | null;
  strengths: string[];
  styleSuggestions: { original: string; suggestion: string; explanation: string }[];
  transcript: string;
  warnings: string[];
};

const cardStyle = {
  display: "grid",
  gap: "0.875rem",
  padding: "1.25rem",
  border: "1px solid var(--color-border-decorative)",
  borderRadius: "8px",
  backgroundColor: "var(--color-surface)",
  boxShadow: "0 18px 40px var(--color-shadow-ambient)",
} as const;

const metricGridStyle = {
  display: "grid",
  gap: "0.875rem",
  gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
} as const;

const detailGridStyle = {
  display: "grid",
  gap: "1rem",
  gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
} as const;

const qualityListStyle = {
  display: "flex",
  flexWrap: "wrap",
  alignItems: "flex-start",
  gap: "0.5rem",
  margin: 0,
  padding: 0,
  listStyle: "none",
} as const;

const disclosureSummaryStyle = {
  cursor: "pointer",
  color: "var(--color-text)",
  fontWeight: 700,
} as const;

const disclosureContentStyle = {
  display: "grid",
  gap: "0.875rem",
  marginTop: "0.875rem",
} as const;

const readOnlyInputStyle = {
  minHeight: "44px",
  padding: "0.75rem 0.875rem",
  borderRadius: "8px",
  border: "1px solid var(--color-border-control)",
  backgroundColor: "var(--color-surface)",
  color: "var(--color-text)",
  font: "inherit",
} as const;

const toRecord = (value: unknown): Record<string, unknown> =>
  typeof value === "object" && value !== null ? (value as Record<string, unknown>) : {};

const trimReportText = (value: unknown, limit: number): string => {
  const text = typeof value === "string" ? value.trim().replace(/\s+/g, " ") : "";
  if (Array.from(text).length <= limit) return text;
  const slice = Array.from(text).slice(0, limit - 1).join("");
  return `${slice.replace(/\s+\S*$/, "").trimEnd()}…`;
};

export const visibleCoachingText = (compactText: string | null | undefined, safeLegacyText: string): string =>
  compactText?.trim() ? compactText : safeLegacyText;

const asTextList = (value: unknown): string[] => {
  if (typeof value === "string") {
    return value.trim() ? [value] : [];
  }

  if (Array.isArray(value)) {
    return value.map((item) => String(item || "").trim()).filter((item) => item.length > 0);
  }

  return [];
};

const asNumberOrNull = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

const gateValue = (value: unknown): boolean | null => {
  if (value === true || value === false) {
    return value;
  }

  return null;
};

const humanizeIssueName = (value: string): string => {
  const normalized = String(value || "").trim();
  if (!normalized) {
    return "";
  }

  const spaced = normalized.replaceAll("_", " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
};

const evidenceKey = (value: string): string => value.normalize("NFKC").replaceAll("’", "'")
  .trim().replace(/\s+/gu, " ").toLocaleLowerCase().replaceAll("ß", "ss");
const wordChar = (value: string | undefined): boolean => Boolean(value && /[\p{L}\p{N}_]/u.test(value));
const closingQuote: Record<string, string> = { "\"": "\"", "'": "'", "“": "”", "„": "“", "«": "»", "‘": "'" };
const namesDoubtfulPhrase = (text: string, terms: string[]): boolean => {
  const value = evidenceKey(text);
  return terms.some(term => {
    const short = /^\p{L}{1,3}$/u.test(term);
    for (let at = value.indexOf(term); at >= 0; at = value.indexOf(term, at + 1)) {
      const end = at + term.length;
      if (wordChar(value[at - 1]) || wordChar(value[end])) continue;
      if (!short) return true;
      const before = value.slice(0, at).trimEnd();
      const after = value.slice(end).trimStart();
      const open = before.at(-1);
      if (open && closingQuote[open] === after[0] && !wordChar(before.at(-2)) && !wordChar(after[1])) return true;
    }
    return false;
  });
};

const buildProgressItems = (progressDelta: Record<string, unknown>, finalScore: number | null, overallScore: number | null): ProgressItem[] => {
  if (Object.keys(progressDelta).length === 0) {
    return [];
  }

  const items: ProgressItem[] = [];
  const scoreDelta = toRecord(progressDelta.score_delta);

  if (progressDelta.previous_session_id) {
    items.push({
      kind: "previous_session",
      value: String(progressDelta.previous_session_id),
    });
  }

  (["final", "overall", "wpm"] as const).forEach((key) => {
    const raw = scoreDelta[key];
    const value = key === "wpm" ? raw : displayedChangeFromRaw(key === "final" ? finalScore : overallScore,
      typeof raw === "number" ? raw : null);
    if (typeof value === "number" && Number.isFinite(value) && value !== 0) {
      items.push({
        kind: `delta_${key}`,
        value,
      });
    }
  });

  (["new_priorities", "resolved_priorities"] as const).forEach((key) => {
    const values = asTextList(progressDelta[key]);
    if (values.length > 0) {
      items.push({
        kind: key,
        value: values,
      });
    }
  });

  const repeatingGrammar = asTextList(progressDelta.repeating_grammar_categories).map(humanizeIssueName);
  if (repeatingGrammar.length > 0) {
    items.push({
      kind: "repeating_grammar",
      value: repeatingGrammar,
    });
  }

  const repeatingCoherence = asTextList(progressDelta.repeating_coherence_categories).map(humanizeIssueName);
  if (repeatingCoherence.length > 0) {
    items.push({
      kind: "repeating_coherence",
      value: repeatingCoherence,
    });
  }

  return items;
};

export const reviewEligibilityState = (payload: Record<string, unknown>, uncertain = false): string => {
  const report = toRecord(payload.report);
  const checks = toRecord(report.checks);
  const stored = toRecord(report.eligibility);
  const metrics = toRecord(payload.metrics);
  const duration = asNumberOrNull(metrics.duration_sec) ?? asNumberOrNull(toRecord(report.metrics).duration_sec);
  const warnings = asTextList(report.warnings);
  // Match assessment_runtime/eligibility.py, including its gate precedence.
  const computed = (duration !== null && duration < 30) || checks.min_words_pass === false ||
    warnings.includes("llm_skipped_low_word_count") ? "insufficient_speech"
    : ["language_pass", "topic_pass", "content_validity_pass"].some((key) => checks[key] === false) ? "invalid_content"
      : uncertain || warnings.includes("transcript_uncertain") ? "content_unverified"
      : duration === null || ["min_words_pass", "language_pass", "content_validity_pass"].some((key) => checks[key] !== true)
        ? "content_unverified" : "assessable";
  // A stale stored state may only further withhold grades, never revive them.
  return computed !== "assessable" ? computed
    : typeof stored.state === "string" && stored.state ? stored.state : computed;
};

export const selectReviewSummary = (review: Pick<ReviewState, "band" | "payload" | "reportId" | "scoreOverall" | "summary" | "transcript"> & { transcriptUncertain?: boolean }): ReviewDisplaySummary => {
  const payload = toRecord(review.payload);
  const meta = toRecord(payload.meta);
  const report = toRecord(payload.report);
  const reportInput = toRecord(report.input);
  const scores = toRecord(report.scores);
  const checks = toRecord(report.checks);
  const coaching = toRecord(report.coaching);
  const compactFixes = Array.isArray(coaching.fixes) ? coaching.fixes.slice(0, 3).map(toRecord).map(item => ({
    youSaid: trimReportText(item.you_said, 100), better: trimReportText(item.better, 100),
    why: trimReportText(item.why, 140),
  })).filter(item => item.youSaid && item.better && item.why) : [];
  const rubric = toRecord(report.rubric);
  const tutor = toRecord(report.tutor);
  const rawTutorErrors = Array.isArray(tutor.errors) ? tutor.errors.map(toRecord) : [];
  const quoteText = (value: unknown) => typeof value === "string" ? value.trim() : "";
  const correctionKey = (value: string) => evidenceKey(value).replace(/\s*\.$/u, "");
  const quoteGroups = new Map<string, Record<string, unknown>[]>();
  rawTutorErrors.forEach(item => {
    const key = evidenceKey(quoteText(item.quote));
    if (key) quoteGroups.set(key, [...(quoteGroups.get(key) || []), item]);
  });
  const warnings = asTextList(report.warnings);
  const transcriptUncertain = review.transcriptUncertain || warnings.includes("transcript_uncertain");
  const groups = [...quoteGroups.values()];
  const supportedTutorGroups = groups.filter(group => !transcriptUncertain &&
    group.every(item => item.certainty === "sure" && item.asr_artifact === false &&
      item.listen_to_check !== true &&
      ["correction", "rule", "category"].every(key => typeof item[key] === "string" && String(item[key]).trim())) &&
    group.every(item => correctionKey(String(item.correction)) === correctionKey(String(group[0].correction))));
  const supportedTutorErrors = supportedTutorGroups.map(group => group[0]);
  const doubtfulGroups = groups.filter(group => !supportedTutorErrors.includes(group[0]));
  const checkQuotes = doubtfulGroups.map(group => quoteText(group[0].quote));
  const doubtfulTerms = [...new Set(doubtfulGroups.flatMap(group => group.flatMap(item =>
    [item.quote, item.correction].filter((value): value is string => typeof value === "string")
      .map(value => evidenceKey(value).replace(/\s*[.!?]+$/u, "")))))].filter(Boolean);
  const namesDoubtful = (value: string) => namesDoubtfulPhrase(value, doubtfulTerms);
  const keepText = (value: string) => transcriptUncertain || namesDoubtful(value) ? "" : value;
  const firstSafeFullText = (...values: unknown[]) =>
    values.map(value => typeof value === "string" ? keepText(value.trim().replace(/\s+/g, " ")) : "")
      .find(Boolean) || "";
  const firstSafeText = (limit: number, ...values: unknown[]) => trimReportText(firstSafeFullText(...values), limit);
  const hasDoubtfulTutorEvidence = checkQuotes.length > 0;
  const tutorErrors = supportedTutorErrors.map(item => ({
    quote: String(item.quote || ""), correction: String(item.correction || ""), rule: String(item.rule || ""),
    category: String(item.category || ""), certainty: String(item.certainty || ""),
    asrArtifact: item.asr_artifact === true, listenToCheck: item.listen_to_check === true,
  }));
  const tutorOffline = typeof reportInput.analysis_local === "boolean" ? reportInput.analysis_local
    : ["ollama", "lmstudio"].includes(String(reportInput.provider || ""));
  const rawTutorPriorities = Array.isArray(tutor.priorities) ? tutor.priorities.map(toRecord).map(item => ({
    pattern: String(item.pattern || ""), explanation: String(item.explanation || ""),
    practice: Array.isArray(item.practice) ? item.practice.map(String) : [],
  })) : [];
  const safeTutorPriorities = rawTutorPriorities.filter(item => !transcriptUncertain &&
      !namesDoubtful(item.pattern) && !namesDoubtful(item.explanation))
    .map(item => ({ ...item, practice: item.practice.filter(line => !namesDoubtful(line)) }))
    .filter(item => item.practice.length > 0);
  const tutorReport = typeof tutor.summary === "string" && typeof tutor.retry_task === "string" &&
    typeof tutor.level_comment === "string" && Array.isArray(tutor.priorities)
      ? { summary: keepText(tutor.summary), errors: tutorErrors, checkQuotes,
        priorities: hasDoubtfulTutorEvidence && safeTutorPriorities.length === 0 ? tutorErrors.slice(0, 3).map(item => ({
          pattern: item.quote, explanation: "", practice: [item.correction],
        })) : safeTutorPriorities, retryTask: keepText(tutor.retry_task),
        levelComment: keepText(tutor.level_comment), offline: tutorOffline } : null;
  const progressDelta = toRecord(report.progress_delta);
  const baseline = toRecord(payload.baseline_comparison);
  const payloadMetrics = toRecord(payload.metrics);
  const metrics = Object.keys(payloadMetrics).length > 0 ? payloadMetrics : toRecord(report.metrics);
  const recordedDurationSec = asNumberOrNull(payloadMetrics.duration_sec) ?? asNumberOrNull(toRecord(report.metrics).duration_sec);
  const durationPass = resolvedDurationPass(recordedDurationSec, gateValue(checks.duration_pass));

  const recurringGrammar = Array.isArray(rubric.recurring_grammar_errors)
    ? rubric.recurring_grammar_errors
        .map((item) => toRecord(item))
        .map((item) => humanizeIssueName(String(item.type || item.category || "")))
        .filter((item) => item.length > 0)
    : [];

  const recurringCoherence = Array.isArray(rubric.coherence_issues)
    ? rubric.coherence_issues
        .map((item) => toRecord(item))
        .map((item) => humanizeIssueName(String(item.type || item.category || "")))
        .filter((item) => item.length > 0)
    : [];

  const failedGates = (["language_pass", "topic_pass", "content_validity_pass", "duration_pass", "min_words_pass"] as const).filter(
    (gateKey) => gateKey === "duration_pass" ? durationPass === false : checks[gateKey] === false,
  );

  const scoreOverall = review.scoreOverall ?? asNumberOrNull(scores.final);
  const eligibilityState = reviewEligibilityState(payload, transcriptUncertain);
  const notAssessable = eligibilityState !== "assessable";
  // A rejected rubric has no trustworthy score, but the backend still builds
  // deterministic practice guidance. Keep that guidance visible as a fallback.
  const showGuidance = !transcriptUncertain && (!notAssessable ||
    (asTextList(report.warnings).some(warning => ["llm_invalid_schema", "paid_tutor_invalid_answer",
      "paid_tutor_output_limit", "paid_tutor_format_unsupported"].includes(warning)) && Object.keys(rubric).length === 0));
  const compactSummaryFull = firstSafeFullText(coaching.summary, coaching.coach_summary);
  const compactNextStepFull = firstSafeFullText(coaching.next_step, coaching.next_focus);
  const compactSummary = trimReportText(compactSummaryFull, 160);
  const compactNextStep = trimReportText(compactNextStepFull, 160);
  const filteredCompactText = (safe: string, ...sources: unknown[]) => Boolean(tutorReport && !safe &&
    sources.some(source => typeof source === "string" && namesDoubtful(source)));
  const generatedCompact = !notAssessable && typeof coaching.summary === "string" &&
    typeof coaching.next_step === "string" && String(coaching.summary).trim() && String(coaching.next_step).trim() &&
    ["en", "it"].includes(String(coaching.practice_language)) &&
    ["en", "de", "it", "fr", "es"].includes(String(coaching.feedback_language))
    ? { summary: compactSummary, summaryFull: compactSummaryFull,
        summaryFiltered: filteredCompactText(compactSummary, coaching.summary, coaching.coach_summary),
        fixes: compactFixes.filter(item =>
          ![item.youSaid, item.better, item.why].some(namesDoubtful)),
        nextStep: compactNextStep, nextStepFull: compactNextStepFull,
        nextStepFiltered: filteredCompactText(compactNextStep, coaching.next_step, coaching.next_focus),
        practiceLanguage: String(coaching.practice_language),
        feedbackLanguage: String(coaching.feedback_language) }
    : null;
  const fallbackLanguage = String(reportInput.feedback_language || "");
  const compactReport = generatedCompact || (!notAssessable &&
    ["en", "de", "it", "fr", "es"].includes(fallbackLanguage) &&
    asTextList(report.warnings).some(warning => ["coaching_unavailable", "llm_unavailable", "llm_context_too_long",
      "llm_invalid_schema", "paid_tutor_output_limit", "paid_tutor_invalid_answer", "paid_tutor_format_unsupported"].includes(warning))
    ? { summary: "", summaryFull: "", summaryFiltered: false, fixes: [], nextStep: "", nextStepFull: "", nextStepFiltered: false,
        practiceLanguage: String(reportInput.expected_language || "it"),
        feedbackLanguage: fallbackLanguage }
    : null);
  const legacyCoachSummary = typeof coaching.coach_summary === "string" ? coaching.coach_summary : review.summary;
  const legacyNextFocus = typeof coaching.next_focus === "string" ? coaching.next_focus : "";
  const fullCoachSummary = !generatedCompact && !notAssessable && Array.from(legacyCoachSummary.trim()).length > 160 ? keepText(legacyCoachSummary) : "";
  const fullNextFocus = !generatedCompact && !notAssessable && Array.from(legacyNextFocus.trim()).length > 160 ? keepText(legacyNextFocus) : "";
  const safeCoachingPriorities = asTextList(coaching.top_3_priorities)
    .map(item => trimReportText(item, 140)).filter(item => !namesDoubtful(item)).slice(0, 3);
  const safeProgressItems = buildProgressItems(progressDelta, scoreOverall, asNumberOrNull(rubric.overall)).flatMap(item => {
    if (typeof item.value === "string") return namesDoubtful(item.value) ? [] : [item];
    if (Array.isArray(item.value)) {
      const values = item.value.filter(value => !namesDoubtful(String(value)));
      return values.length ? [{ ...item, value: values }] : [];
    }
    return [item];
  });
  const cefrEstimate = toRecord(scores.cefr_estimate);
  const dimensions = toRecord(scores.dimensions);
  const cefrLevel = String(cefrEstimate.level || "").toUpperCase();
  const dimensionKeys = ["fluency", "pronunciation_intelligibility", "grammar", "lexicon", "coherence", "task_fulfillment"];
  const hasAssessableScore = !notAssessable && scoreOverall !== null;
  const hasAiFeedback = hasModelGeneratedFeedback(report, "report", review.summary);
  const hasAiCoaching = hasModelGeneratedFeedback(report, "coaching", review.summary);

  return {
    hasAiFeedback,
    hasAiCoaching,
    tutorReport,
    tutorAnnotations: tutorReport ? supportedTutorGroups.flatMap(group =>
      [...new Set(group.map(item => String(item.quote)))].map(original => ({
        original, suggestion: String(group[0].correction),
        explanation: tutorOffline ? "" : String(group[0].rule), listenToCheck: false,
      }))) : [],
    eligibilityState,
    band: notAssessable ? "" : review.band || String(scores.band || ""),
    cefrLevel: hasAssessableScore && /^(A1|A2|B1|B2|C1|C2)$/.test(cefrLevel) ? cefrLevel : "",
    dimensions: !hasAssessableScore ? [] : dimensionKeys.flatMap((key) => {
      const item = toRecord(dimensions[key]);
      const score = asNumberOrNull(item.score);
      return score !== null && score >= 1 && score <= 5
        ? [{ key, score, confidence: String(item.confidence || ""), method: String(item.method || "") }]
        : [];
    }),
    baseline: Object.keys(baseline).length > 0 ? baseline : null,
    coachSummary: !showGuidance ? "" : firstSafeText(160, coaching.summary, coaching.coach_summary, review.summary),
    legacyFullText: fullCoachSummary || fullNextFocus ? { coachSummary: fullCoachSummary, nextFocus: fullNextFocus } : null,
    compactReport,
    deterministicScore: notAssessable ? null : asNumberOrNull(scores.deterministic),
    failedGates,
    generalPracticeTips: showGuidance && asTextList(report.warnings).some((warning) =>
      ["coaching_unavailable", "llm_unavailable", "llm_context_too_long", "llm_invalid_schema",
        "paid_tutor_output_limit", "paid_tutor_invalid_answer", "paid_tutor_format_unsupported",
        "llm_skipped_low_word_count", "llm_skipped_transcript_uncertain", "llm_skipped_language_mismatch"].includes(warning)),
    transcriptUncertain,
    targetDurationSec: asNumberOrNull(reportInput.target_duration_sec),
    spokenDurationSec: asNumberOrNull(metrics.speaking_time_sec),
    recordedDurationSec,
    gates: {
      language_pass: gateValue(checks.language_pass),
      topic_pass: gateValue(checks.topic_pass),
      content_validity_pass: gateValue(checks.content_validity_pass),
      duration_pass: durationPass,
      min_words_pass: gateValue(checks.min_words_pass),
    },
    label: String(meta.label || payload.label || ""),
    learningLanguage: String(
      reportInput.expected_language ||
        reportInput.learning_language ||
        meta.learning_language ||
        payload.learning_language ||
        "",
    )
      .trim()
      .toLowerCase(),
    llmScore: notAssessable ? null : asNumberOrNull(scores.llm),
    mode: String(scores.mode || ""),
    nextExercise: !showGuidance ? "" : keepText(trimReportText(coaching.next_exercise, 160)),
    nextAttemptInstruction: !showGuidance ? "" : keepText(trimReportText(coaching.next_attempt_instruction, 160)),
    nextFocus: !showGuidance ? "" : firstSafeText(160, coaching.next_step, coaching.next_focus),
    notes: String(payload.notes || ""),
    payload,
    priorities: !showGuidance ? [] : safeCoachingPriorities.length > 0 ? safeCoachingPriorities
      : hasDoubtfulTutorEvidence ? (safeTutorPriorities.length > 0
        ? safeTutorPriorities.map(item => item.pattern).slice(0, 3)
        : tutorErrors.map(item => item.correction).slice(0, 3)) : [],
    progressItems: !notAssessable && progressDelta.comparison_verified === true ? safeProgressItems : [],
    recurringCoherence: notAssessable ? [] : recurringCoherence.filter(item => !namesDoubtful(item)),
    recurringGrammar: notAssessable ? [] : recurringGrammar.filter(item => !namesDoubtful(item)),
    reportId: String(report.session_id || review.reportId || payload.report_path || ""),
    requiresHumanReview: Boolean(report.requires_human_review),
    scoreOverall: notAssessable ? null : scoreOverall,
    strengths: notAssessable ? [] : asTextList(coaching.strengths)
      .map(item => trimReportText(item, 140)).filter(item => !namesDoubtful(item)).slice(0, 3),
    styleSuggestions: !notAssessable && Array.isArray(rubric.style_suggestions) ? rubric.style_suggestions
      .map(toRecord)
      .map((item) => ({ original: String(item.original || ""), suggestion: trimReportText(item.suggestion, 100), explanation: trimReportText(item.explanation, 140) }))
      .filter((item) => item.original && Array.from(item.original).length <= 100 && item.suggestion && item.explanation &&
        ![item.original, item.suggestion, item.explanation].some(namesDoubtful)).slice(0, 3) : [],
    transcript: String(
      review.transcript ||
        payload.transcript_full ||
        payload.transcript_preview ||
        report.transcript_preview ||
        "",
    ),
    warnings: asTextList(report.warnings),
  };
};

const statusMessage = (summary: ReviewDisplaySummary, translate: Translate): string => {
  if (summary.eligibilityState === "content_unverified") return translate("review.eligibility_unverified");
  if (summary.eligibilityState === "invalid_content") return translate("review.eligibility_invalid");
  if (summary.eligibilityState === "insufficient_speech" || summary.gates.min_words_pass === false || summary.warnings.includes("llm_skipped_low_word_count")) {
    return translate("review.insufficient_speech");
  }
  if (summary.requiresHumanReview) {
    return translate("review.status_review");
  }

  if (summary.failedGates.length > 0) {
    const gateLabels = summary.failedGates
      .map((gateKey) => {
        const mapping: Record<string, string> = {
          language_pass: "review.gate_language",
          topic_pass: "review.gate_theme",
          content_validity_pass: "review.gate_content_validity",
          duration_pass: "review.gate_duration",
          min_words_pass: "review.gate_words",
        };

        return translate(mapping[gateKey] ?? gateKey);
      })
      .join(", ");

    return translate("review.status_unstable", { gates: gateLabels });
  }

  return translate("review.status_done");
};

export const modeLabel = (mode: string, translate: Translate): string => {
  if (mode === "hybrid") {
    return translate("review.mode_hybrid");
  }

  if (mode === "deterministic_only") {
    return translate("review.mode_deterministic_only");
  }

  return translate("review.mode_unknown");
};

const gateStatus = (value: boolean | null, translate: Translate): string => {
  if (value === true) {
    return translate("review.gate_pass");
  }

  if (value === false) {
    return translate("review.gate_fail");
  }

  return translate("review.gate_unknown");
};

export const practiceTipLabel = (summary: ReviewDisplaySummary, translate: Translate) =>
  translate(summary.warnings.includes("coaching_unavailable") && summary.scoreOverall !== null
    ? "review.coaching_unavailable_completed" : "review.general_practice_tips");

export const unavailableStep = (summary: ReviewDisplaySummary, translate: Translate) =>
  summary.warnings.includes("llm_context_too_long") ? translate("review.compact_context_too_long_step")
    : translate("review.compact_unavailable_step", { duration: summary.targetDurationSec || 90 });

export function PracticeSentences({ summary }: { summary: ReviewDisplaySummary }) {
  if (!summary.tutorReport?.priorities.length) return null;
  return <ol style={{ display: "grid", gap: "0.75rem", paddingInlineStart: "1.5rem" }}>
    {summary.tutorReport.priorities.map((item, index) => <li key={`${index}-${item.pattern}`}>
      <strong>{item.pattern}</strong>{!summary.tutorReport?.offline && item.explanation && <> — {item.explanation}</>}
      <ul>{item.practice.map((sentence, drillIndex) => <li key={drillIndex} lang={summary.learningLanguage}>{sentence}</li>)}</ul>
    </li>)}
  </ol>;
}

export const gateItems = (summary: ReviewDisplaySummary, translate: Translate) =>
  [
    ["review-gate-language", translate("review.gate_language"), summary.gates.language_pass],
    ["review-gate-topic", translate("review.gate_theme"), summary.gates.topic_pass],
    ["review-gate-content-validity", translate("review.gate_content_validity"), summary.gates.content_validity_pass],
    ["review-gate-duration", translate("review.gate_duration"), summary.gates.duration_pass],
    ["review-gate-min-words", translate("review.gate_words"), summary.gates.min_words_pass],
  ] as const;

/** Observed speech time, separate from the learner's optional duration aim. */
const durationExplanation = (summary: ReviewDisplaySummary, translate: Translate): string =>
  summary.spokenDurationSec !== null && summary.recordedDurationSec !== null
    ? translate("review.duration_spoken", {
        spoken: Math.round(summary.spokenDurationSec),
        recorded: Math.round(summary.recordedDurationSec),
      })
    : "";

const metricLabel = (metric: string, translate: Translate): string => {
  const translated = translate(`review.metric_names.${metric}`);
  if (!translated.startsWith("[")) return translated;
  const words = metric.replaceAll("_", " ").trim();
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : metric;
};

const qualitySummary = (summary: ReviewDisplaySummary, translate: Translate): string => {
  const items = gateItems(summary, translate);
  const passed = items.filter(([, , value]) => value === true).length;

  return translate("review.quality_summary", {
    passed,
    total: items.length,
  });
};

const baselineNotAssessed = (summary: ReviewDisplaySummary): boolean =>
  summary.eligibilityState !== "assessable" || summary.baseline?.valid === false || summary.failedGates.length > 0 ||
  summary.gates.content_validity_pass !== true || summary.gates.language_pass !== true ||
  summary.warnings.includes("llm_skipped_low_word_count");

const baselineStatus = (entry: Record<string, unknown>, summary: ReviewDisplaySummary, translate: Translate): string => {
  // Saved reports can predate the backend eligibility guard. Their numeric
  // observations remain visible, but cannot override failed/unknown checks.
  if (baselineNotAssessed(summary)) {
    return translate("review.baseline_status_not_assessed");
  }
  const status = String(entry.status || "").trim();
  if (status === "observed") {
    return translate("review.baseline_status_observed");
  }
  if (status === "not_assessed") {
    return translate("review.baseline_status_not_assessed");
  }
  if (entry.ok === true) {
    return translate("review.gate_pass");
  }
  if (entry.ok === false) {
    return translate("review.gate_fail");
  }
  return translate("review.gate_unknown");
};

const localizedLanguageLabel = (languageCode: string, translate: Translate): string => {
  if (!languageCode) {
    return "";
  }

  const translated = translate(`locale.${languageCode}`);
  return translated.startsWith("[") ? languageCode.toUpperCase() : translated;
};

const localizedCefrDescriptor = (level: string, translate: Translate): string => {
  if (!level) {
    return "";
  }

  const translated = translate(`review.baseline_descriptors.${level.toLowerCase()}`);
  return translated.startsWith("[") ? "" : translated;
};

const baselineCaption = (summary: ReviewDisplaySummary, translate: Translate): string => {
  if (!summary.baseline) {
    return "";
  }

  const level = String(summary.baseline.level || "").trim().toUpperCase();
  const descriptor = localizedCefrDescriptor(level, translate);
  const languageLabel = localizedLanguageLabel(summary.learningLanguage, translate);

  if (languageLabel && descriptor) {
    return translate("review.baseline_target_caption", {
      comment: descriptor,
      language: languageLabel,
      level,
    });
  }

  if (languageLabel) {
    return translate("review.baseline_target_caption_no_comment", {
      language: languageLabel,
      level,
    });
  }

  if (descriptor) {
    return translate("review.baseline_level_caption", {
      comment: descriptor,
      level,
    });
  }

  return translate("review.baseline_level_caption_no_comment", { level });
};

const progressText = (item: ProgressItem, translate: Translate, locale: string): string => {
  if (item.kind === "previous_session" && item.value) {
    return translate("review.progress_previous_session", { value: String(item.value) });
  }

  if (item.kind === "delta_final" && typeof item.value === "number") {
    return translate("review.progress_delta_final", { value: `${item.value >= 0 ? "+" : ""}${formatDisplayedScore(item.value, locale)}` });
  }

  if (item.kind === "delta_overall" && typeof item.value === "number") {
    return translate("review.progress_delta_overall", { value: `${item.value >= 0 ? "+" : ""}${formatDisplayedScore(item.value, locale)}` });
  }

  if (item.kind === "delta_wpm" && typeof item.value === "number") {
    return translate("review.progress_delta_wpm", { value: `${item.value >= 0 ? "+" : ""}${formatDisplayedScore(item.value, locale, 2, "fixed")}` });
  }

  if (item.kind === "new_priorities" && Array.isArray(item.value)) {
    return translate("review.progress_new_priorities", { value: item.value.map(String).join(", ") });
  }

  if (item.kind === "resolved_priorities" && Array.isArray(item.value)) {
    return translate("review.progress_resolved_priorities", { value: item.value.map(String).join(", ") });
  }

  if (item.kind === "repeating_grammar" && Array.isArray(item.value)) {
    return translate("review.progress_repeating_grammar", { value: item.value.map(String).join(", ") });
  }

  if (item.kind === "repeating_coherence" && Array.isArray(item.value)) {
    return translate("review.progress_repeating_coherence", { value: item.value.map(String).join(", ") });
  }

  return "";
};

export const ReviewSummary = ({
  hideCoachSummary = false,
  hideNextStep = false,
  locale,
  summary,
  translate,
  warningsSlot,
}: {
  hideCoachSummary?: boolean;
  hideNextStep?: boolean;
  locale: string;
  summary: ReviewDisplaySummary;
  translate: Translate;
  warningsSlot?: ReactNode;
}) => (
  <div
    style={{ display: "grid", gap: "1rem" }}
    data-testid="review-summary"
    data-semantic-id="review-summary"
  >
    {hasVisibleModelFeedback(summary, hideCoachSummary, hideNextStep) &&
      <p data-testid="ai-feedback-label" style={{ margin: 0, fontWeight: 600 }}>{translate("age_gate.ai_label")}</p>}
    <section style={cardStyle}>
      <p
        style={{
          margin: 0,
          fontSize: "0.875rem",
          fontWeight: 700,
          color: "var(--color-brand)",
        }}
      >
        {translate("review.answers_eyebrow")}
      </p>
      <h2
        style={{
          margin: 0,
          fontSize: "1.45rem",
          color: "var(--color-text)",
        }}
      >
        {translate("review.answers_title")}
      </h2>
      <p
        style={{
          margin: 0,
          color: summary.requiresHumanReview ? "var(--color-error)" : "var(--color-text-muted)",
          lineHeight: 1.6,
          fontWeight: 600,
        }}
      >
        {statusMessage(summary, translate)}
      </p>
      {warningsSlot}
      <div
        style={metricGridStyle}
        data-testid="review-metrics"
        data-semantic-id="review-metrics"
      >
        {[
          ["review-metric-score-overall", translate("review.result.estimate"), summary.scoreOverall !== null ? `${formatDisplayedScore(summary.scoreOverall, locale)}/5` : translate("review.result.no_estimate")],
          ["review-metric-band", translate("review.result.practice_band"), summary.band || "-"],
          ["review-metric-deterministic-score", translate("review.metric_deterministic"), summary.deterministicScore !== null ? formatDisplayedScore(summary.deterministicScore, locale) : "-"],
          ["review-metric-llm-score", translate("review.metric_llm"), summary.llmScore !== null ? formatDisplayedScore(summary.llmScore, locale) : "-"],
        ].map(([testId, label, value]) => (
          <div key={testId} style={cardStyle} data-testid={testId} data-semantic-id={testId}>
            <strong style={{ color: "var(--color-text-muted)" }}>{label}</strong>
            <span style={{ color: "var(--color-text)", fontSize: "1.25rem", fontWeight: 700 }}>{value}</span>
          </div>
        ))}
      </div>
      <p
        style={{
          margin: 0,
          color: "var(--color-text-muted)",
          lineHeight: 1.55,
        }}
        data-testid="review-metric-mode"
        data-semantic-id="review-metric-mode"
      >
        {translate("review.mode_caption", { value: modeLabel(summary.mode, translate) })}
      </p>
    </section>

    <section style={cardStyle}>
      <p
        style={{
          margin: 0,
          fontSize: "0.875rem",
          fontWeight: 700,
          color: "var(--color-brand)",
        }}
      >
        {translate("review.coaching_tab")}
      </p>
      <h2 style={{ margin: 0, fontSize: "1.35rem", color: "var(--color-text)" }}>
        {summary.tutorReport ? "Tutor" : translate(summary.compactReport ? "review.compact_details_title" : "review.summary_title")}
      </h2>
      {summary.transcriptUncertain && (
        <p role="status" data-testid="review-transcript-uncertain" style={{ margin: 0, color: "var(--color-error)", fontWeight: 700 }}>
          {translate("review.transcript_uncertain")}
        </p>
      )}
      {summary.tutorReport && <div data-testid="review-tutor" style={{ display: "grid", gap: "0.875rem" }}>
        <strong>{translate(summary.tutorReport.offline ? "tutor.mode_offline" : "tutor.mode_cloud")}</strong>
        {summary.tutorReport.summary && <p style={{ margin: 0 }}>{summary.tutorReport.summary}</p>}
        {(summary.tutorReport.errors.length > 0 || (summary.tutorReport.checkQuotes.length === 0 && !summary.transcriptUncertain)) && <section>
          <h3>{translate("tutor.errors_title")}</h3>
          {summary.tutorReport.errors.length === 0 && summary.tutorReport.checkQuotes.length === 0
            ? <p>{translate("tutor.no_errors")}</p> : summary.tutorReport.errors.length > 0 ?
            <ol data-testid="review-tutor-errors" style={{ display: "grid", gap: "0.75rem", paddingInlineStart: "1.5rem" }}>
              {summary.tutorReport.errors.map((item, index) => <li key={`${index}-${item.quote}`} data-testid={`review-tutor-error-${index}`}>
                <q lang={summary.learningLanguage}>{item.quote}</q> → <span lang={summary.learningLanguage}>{item.correction}</span>
                {!summary.tutorReport?.offline && <p style={{ margin: "0.25rem 0" }}><strong>{translate("tutor.rule_label")}:</strong> {item.rule}</p>}
              </li>)}
            </ol> : null}
        </section>}
        {summary.tutorReport.checkQuotes.length > 0 && <section data-testid="review-tutor-listen-check">
          <h3>{translate("tutor.listen_and_check_title")}</h3>
          <p>{translate("tutor.listen_and_check_reason")}</p>
          {summary.reportId && <RecordingReplay sessionId={summary.reportId}
            label={translate("tutor.listen_and_check_title")} unavailable={translate("practice.audio_unavailable")}
            durationSeconds={summary.recordedDurationSec} />}
          <ul>{summary.tutorReport.checkQuotes.map(quote => <li key={quote}><q lang={summary.learningLanguage}>{quote}</q></li>)}</ul>
        </section>}
        {summary.tutorReport.priorities.length > 0 && <section data-testid="review-tutor-drills">
          <h3>{translate("tutor.priorities_title")}</h3>
          <PracticeSentences summary={summary} />
        </section>}
        {(summary.tutorReport.retryTask || (summary.tutorReport.checkQuotes.length > 0 &&
          summary.tutorReport.errors.length > 0 && !summary.transcriptUncertain)) &&
          <p style={{ margin: 0 }}><strong>{translate("tutor.retry_title")}:</strong> {summary.tutorReport.retryTask || translate("tutor.retry_supported")}</p>}
        {summary.eligibilityState === "assessable" && summary.tutorReport.levelComment &&
          <p style={{ margin: 0 }}><strong>{translate("tutor.level_title")}:</strong> {summary.tutorReport.levelComment}</p>}
      </div>}
      {!summary.tutorReport && <>
      {summary.generalPracticeTips && (
        <p role="status" data-testid="review-general-practice-tips" style={{ margin: 0, color: "var(--color-warning)", fontWeight: 700 }}>
          {practiceTipLabel(summary, translate)}
        </p>
      )}
      {summary.compactReport && !hideCoachSummary && <>
        {(!summary.compactReport.summaryFiltered || visibleCoachingText(summary.compactReport.summary, summary.coachSummary)) &&
          <p lang={summary.compactReport.summary ? summary.compactReport.feedbackLanguage : undefined} style={{ margin: 0, color: "var(--color-text)", lineHeight: 1.6 }}>
          {visibleCoachingText(summary.compactReport.summary, summary.coachSummary) || translate("review.compact_unavailable_summary")}
        </p>}
        <CompactFixList fixes={summary.compactReport.fixes}
          practiceLanguage={summary.compactReport.practiceLanguage}
          feedbackLanguage={summary.compactReport.feedbackLanguage}
          translate={translate} testId="history-compact-fixes" />
        {!hideNextStep && (!summary.compactReport.nextStepFiltered || visibleCoachingText(summary.compactReport.nextStep, summary.nextFocus)) &&
          <div style={{ display: "grid", gap: "var(--space-2)" }}>
          <h3 style={{ margin: 0, color: "var(--color-text)" }}>{translate("review.compact_next_step")}</h3>
          <p lang={summary.compactReport.nextStep ? summary.compactReport.feedbackLanguage : undefined} style={{ margin: 0, color: "var(--color-text)" }}>
            {visibleCoachingText(summary.compactReport.nextStep, summary.nextFocus) || unavailableStep(summary, translate)}
          </p>
        </div>}
      </>}
      {!summary.compactReport && <>{hideCoachSummary ? null : (
        <p
          style={{ margin: 0, color: "var(--color-text)", lineHeight: 1.6 }}
          data-testid="review-coach-summary"
          data-semantic-id="review-coach-summary"
        >
          {summary.coachSummary || translate("review.summary_placeholder")}
        </p>
      )}
      {!hideCoachSummary && summary.legacyFullText && <details data-testid="review-legacy-full-text">
        <summary style={disclosureSummaryStyle}>{translate("review.legacy_full_text")}</summary>
        {summary.legacyFullText.coachSummary && <p style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
          <strong>{translate("review.legacy_full_summary")}</strong> {summary.legacyFullText.coachSummary}
        </p>}
        {summary.legacyFullText.nextFocus && <p style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
          <strong>{translate("review.legacy_full_focus")}</strong> {summary.legacyFullText.nextFocus}
        </p>}
      </details>}
      <div style={detailGridStyle}>
        <div data-testid="review-strengths" data-semantic-id="review-strengths">
          <strong style={{ color: "var(--color-text-muted)" }}>{translate("review.strengths_title")}</strong>
          {summary.strengths.length > 0 ? (
            <ul style={{ margin: "0.625rem 0 0", paddingInlineStart: "1.25rem", lineHeight: 1.55 }}>
              {summary.strengths.map((item, index) => (
                <li key={`${item}-${index}`} data-testid={`review-strength-item-${index}`} data-semantic-id={`review-strength-item-${index}`}>
                  {item}
                </li>
              ))}
            </ul>
          ) : (
            <p style={{ margin: "0.625rem 0 0", color: "var(--color-text-muted)" }}>{translate("review.no_strengths")}</p>
          )}
        </div>
        <div data-testid="review-priorities" data-semantic-id="review-priorities">
          <strong style={{ color: "var(--color-text-muted)" }}>{translate("review.priorities_title")}</strong>
          {summary.priorities.length > 0 ? (
            <ul style={{ margin: "0.625rem 0 0", paddingInlineStart: "1.25rem", lineHeight: 1.55 }}>
              {summary.priorities.map((item, index) => (
                <li key={`${item}-${index}`} data-testid={`review-priority-item-${index}`} data-semantic-id={`review-priority-item-${index}`}>
                  {item}
                </li>
              ))}
            </ul>
          ) : (
            <p style={{ margin: "0.625rem 0 0", color: "var(--color-text-muted)" }}>{translate("review.no_priorities")}</p>
          )}
        </div>
      </div>
      {!hideNextStep && summary.nextFocus ? (
        <p style={{ margin: 0, color: "var(--color-text)" }} data-testid="review-next-focus" data-semantic-id="review-next-focus">
          {translate("review.next_focus", { value: summary.nextFocus })}
        </p>
      ) : null}
      {!hideNextStep && summary.nextExercise ? (
        <p style={{ margin: 0, color: "var(--color-text)" }} data-testid="review-next-exercise" data-semantic-id="review-next-exercise">
          {translate("review.next_exercise", { value: summary.nextExercise })}
        </p>
      ) : null}
      <div style={detailGridStyle}>
        <div data-testid="review-recurring-grammar" data-semantic-id="review-recurring-grammar">
          <strong style={{ color: "var(--color-text-muted)" }}>{translate("review.recurring_grammar_title")}</strong>
          <p style={{ margin: "0.625rem 0 0", color: "var(--color-text)" }}>
            {summary.recurringGrammar.join(", ") || translate("review.none")}
          </p>
        </div>
        <div data-testid="review-recurring-coherence" data-semantic-id="review-recurring-coherence">
          <strong style={{ color: "var(--color-text-muted)" }}>{translate("review.recurring_coherence_title")}</strong>
          <p style={{ margin: "0.625rem 0 0", color: "var(--color-text)" }}>
            {summary.recurringCoherence.join(", ") || translate("review.none")}
          </p>
        </div>
      </div>
      {summary.styleSuggestions.length > 0 && (
        <div data-testid="review-style-suggestions" style={{ display: "grid", gap: "0.625rem" }}>
          <strong style={{ color: "var(--color-text-muted)" }}>{translate("review.style_suggestions_title")}</strong>
          <p style={{ margin: 0, color: "var(--color-text-muted)", lineHeight: 1.55 }}>{translate("review.style_suggestions_caption")}</p>
          <ul style={{ margin: 0, paddingInlineStart: "1.25rem", lineHeight: 1.55 }}>
            {summary.styleSuggestions.map((item, index) => (
              <li key={`${item.original}-${index}`}>
                <span>{item.original} → {item.suggestion}</span>
                <p style={{ margin: "0.25rem 0 0", color: "var(--color-text-muted)" }}>{item.explanation}</p>
              </li>
            ))}
          </ul>
        </div>
      )}
      {summary.nextAttemptInstruction && (
        <p data-testid="review-next-attempt-instruction" style={{ margin: 0, color: "var(--color-text-muted)", lineHeight: 1.6 }}>
          {translate("review.next_attempt_instruction", { value: summary.nextAttemptInstruction })}
        </p>
      )}
      </>}
      </>}
      <details open={!summary.compactReport} data-testid="review-supporting-details">
        <summary style={disclosureSummaryStyle}>{translate("review.compact_supporting_details")}</summary>
        <div style={disclosureContentStyle}>
      <div data-testid="review-progress" data-semantic-id="review-progress">
        <strong style={{ color: "var(--color-text-muted)" }}>{translate("review.progress_title")}</strong>
        {summary.progressItems.length > 0 ? (
          <ul style={{ margin: "0.625rem 0 0", paddingInlineStart: "1.25rem", lineHeight: 1.55 }}>
            {summary.progressItems
              .map((item) => progressText(item, translate, locale))
              .filter((item) => item.length > 0)
              .map((item, index) => (
                <li key={`${item}-${index}`} data-testid={`review-progress-item-${index}`} data-semantic-id={`review-progress-item-${index}`}>
                  {item}
                </li>
              ))}
          </ul>
        ) : (
          <p style={{ margin: "0.625rem 0 0", color: "var(--color-text-muted)" }}>{translate("review.progress_unavailable")}</p>
        )}
      </div>
      {summary.baseline ? (
        <div data-testid="review-baseline" data-semantic-id="review-baseline" style={{ display: "grid", gap: "0.625rem" }}>
          <strong style={{ color: "var(--color-text-muted)" }}>{translate("review.baseline_title")}</strong>
          <p style={{ margin: 0, color: "var(--color-text-muted)" }}>{baselineCaption(summary, translate)}</p>
          {baselineNotAssessed(summary) ? (
            <p data-testid="review-baseline-unassessed" style={{ margin: 0, color: "var(--color-text-muted)" }}>
              {translate("review.baseline_unassessed")}
            </p>
          ) : null}
          {typeof summary.baseline.targets === "object" && summary.baseline.targets !== null ? (
            <div style={{ display: "grid", gap: "0.5rem" }}>
              <div style={{ display: "grid", gap: "0.5rem", gridTemplateColumns: "minmax(140px, 1.4fr) repeat(3, minmax(0, 1fr))", padding: "0.75rem" }}>
                {["baseline_metric", "baseline_expected", "baseline_actual", "baseline_ok"].map((key) => (
                  <strong key={key}>{translate(`review.${key}`)}</strong>
                ))}
              </div>
              {Object.entries(summary.baseline.targets as Record<string, Record<string, unknown>>).map(([metric, entry]) => (
                <div
                  key={metric}
                  style={{
                    display: "grid",
                    gap: "0.5rem",
                    gridTemplateColumns: "minmax(140px, 1.4fr) repeat(3, minmax(0, 1fr))",
                    padding: "0.75rem",
                    borderRadius: "8px",
                    backgroundColor: "var(--color-surface-subtle)",
                  }}
                >
                  <span style={{ color: "var(--color-text)", fontWeight: 600 }} data-testid={`review-baseline-metric-${metric}`}>
                    {metricLabel(metric, translate)}
                  </span>
                  <span style={{ color: "var(--color-text-muted)" }}>{String(entry.expected ?? "-")}</span>
                  <span style={{ color: "var(--color-text-muted)" }}>{String(entry.actual ?? "-")}</span>
                  <span style={{ color: "var(--color-text-muted)" }}>
                    {baselineStatus(entry, summary, translate)}
                  </span>
                </div>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
        </div>
      </details>
    </section>

    <section style={cardStyle} data-testid="review-quality-checks" data-semantic-id="review-quality-checks">
      <p style={{ margin: 0, fontSize: "0.875rem", fontWeight: 700, color: "var(--color-brand)" }}>{translate("review.gates_eyebrow")}</p>
      <h2 style={{ margin: 0, fontSize: "1.35rem", color: "var(--color-text)" }}>{translate("review.gates_title")}</h2>
      <p
        style={{ margin: 0, color: "var(--color-text-muted)", lineHeight: 1.55, fontWeight: 650 }}
        data-testid="review-quality-summary"
        data-semantic-id="review-quality-summary"
      >
        {qualitySummary(summary, translate)}
      </p>
      <ul
        style={qualityListStyle}
        data-testid="review-gates"
        data-semantic-id="review-gates"
      >
        {gateItems(summary, translate).map(([testId, label, value]) => {
          const explanation = testId === "review-gate-duration" ? durationExplanation(summary, translate) : "";
          return (
            <li
              key={testId}
              style={{
                display: "grid",
                gap: "0.2rem",
                border: "1px solid var(--color-border-decorative)",
                borderRadius: "8px",
                backgroundColor: value === false ? "var(--color-warning-bg)" : "var(--color-surface-subtle)",
                color: value === false ? "var(--color-warning)" : "var(--color-text-muted)",
                fontWeight: 650,
                padding: "0.45rem 0.6rem",
              }}
              data-testid={testId}
              data-semantic-id={testId}
              data-gate-state={value === true ? "pass" : value === false ? "fail" : "unknown"}
            >
              <span>{`${label}: ${gateStatus(value, translate)}`}</span>
              {explanation ? (
                <span style={{ color: "var(--color-text)", fontWeight: 500 }} data-testid="review-duration-explanation">
                  {explanation}
                </span>
              ) : null}
            </li>
          );
        })}
      </ul>
    </section>

    <section style={cardStyle} data-testid="review-reference" data-semantic-id="review-reference">
      <p style={{ margin: 0, fontSize: "0.875rem", fontWeight: 700, color: "var(--color-brand)" }}>{translate("review.details_tab")}</p>
      <h2 style={{ margin: 0, fontSize: "1.35rem", color: "var(--color-text)" }}>{translate("review.details_title")}</h2>
      <details
        data-testid="review-evidence-disclosure"
        data-semantic-id="review-evidence-disclosure"
      >
        <summary
          style={disclosureSummaryStyle}
          data-testid="review-evidence-toggle"
          data-semantic-id="review-evidence-toggle"
        >
          {translate("review.reference_details_summary")}
        </summary>
        <div style={disclosureContentStyle}>
          <div style={detailGridStyle}>
            <label style={{ display: "grid", gap: "0.375rem", color: "var(--color-text)", fontWeight: 600 }}>
              <span>{translate("review.label_title")}</span>
              <input
                readOnly
                value={summary.label || translate("review.label_placeholder")}
                style={readOnlyInputStyle}
                data-testid="review-label"
                data-semantic-id="review-label"
              />
            </label>
            <div style={{ display: "grid", gap: "0.375rem" }}>
              <strong style={{ color: "var(--color-text)" }}>{translate("review.metric_report_id")}</strong>
              <span data-testid="review-report-id" data-semantic-id="review-report-id" style={{ color: "var(--color-text-muted)" }}>
                {summary.reportId || "-"}
              </span>
              <strong style={{ color: "var(--color-text)" }}>{translate("setup.learning_language")}</strong>
              <span data-testid="review-learning-language" data-semantic-id="review-learning-language" style={{ color: "var(--color-text-muted)" }}>
                {localizedLanguageLabel(summary.learningLanguage, translate) || "-"}
              </span>
            </div>
          </div>
          <label style={{ display: "grid", gap: "0.375rem", color: "var(--color-text)", fontWeight: 600 }}>
            <span>{translate("review.notes_title")}</span>
            <textarea
              readOnly
              value={summary.notes || translate("review.notes_placeholder")}
              style={{ ...readOnlyInputStyle, minHeight: "132px", resize: "vertical" }}
              data-testid="review-notes"
              data-semantic-id="review-notes"
            />
          </label>
          <label style={{ display: "grid", gap: "0.375rem", color: "var(--color-text)", fontWeight: 600 }}>
            <span>{translate("review.transcript_title")}</span>
            <textarea
              readOnly
              value={summary.transcript || translate("review.transcript_placeholder")}
              style={{ ...readOnlyInputStyle, minHeight: "260px", resize: "vertical" }}
              data-testid="review-transcript"
              data-semantic-id="review-transcript"
            />
          </label>
          <TranscriptFeedback transcript={summary.transcript} suggestions={summary.tutorReport ? summary.tutorAnnotations : summary.styleSuggestions} translate={translate} />
          <details data-testid="review-raw-payload" data-semantic-id="review-raw-payload">
            <summary style={{ cursor: "pointer", fontWeight: 600, color: "var(--color-text)" }}>
              {translate("review.raw_payload")}
            </summary>
            <pre
              style={{
                margin: "0.75rem 0 0",
                padding: "0.875rem",
                borderRadius: "8px",
                backgroundColor: "var(--color-surface-subtle)",
                overflowX: "auto",
                whiteSpace: "pre-wrap",
                color: "var(--color-text)",
                fontSize: "0.875rem",
              }}
            >
              {JSON.stringify(summary.payload, null, 2)}
            </pre>
          </details>
        </div>
      </details>
    </section>
  </div>
);
