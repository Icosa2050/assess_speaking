import type { ReviewDisplaySummary } from "@/components/review/ReviewSummary";

const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};

const fallbackWarnings = new Set([
  "coaching_unavailable", "llm_unavailable", "llm_context_too_long", "llm_invalid_schema", "paid_tutor_output_limit", "paid_tutor_invalid_answer", "paid_tutor_format_unsupported", "llm_skipped_manual_handoff",
  "llm_skipped_low_word_count", "llm_skipped_transcript_uncertain", "llm_skipped_language_mismatch",
]);

export const hasModelGeneratedFeedback = (reportValue: unknown, scope: "report" | "coaching" = "report",
  legacySummary = ""): boolean => {
  const report = record(reportValue);
  const warnings = Array.isArray(report.warnings) ? report.warnings : [];
  // These paths never accepted model feedback, even if a saved payload has stale fields.
  if (warnings.some(warning => !["coaching_unavailable", "llm_context_too_long"].includes(String(warning)) &&
    fallbackWarnings.has(String(warning)))) return false;
  const coaching = record(report.coaching);
  const scores = record(report.scores);
  const aiTutor = Object.keys(record(report.tutor)).length > 0;
  const aiRubric = Object.keys(record(report.rubric)).length > 0;
  const aiScore = typeof scores.llm === "number" && Number.isFinite(scores.llm);
  const modelRan = aiTutor || aiRubric || aiScore;
  const aiCoaching = modelRan && !warnings.some(warning => fallbackWarnings.has(String(warning))) &&
    Boolean(coaching.summary || coaching.coach_summary || legacySummary);
  if (scope === "coaching") return aiCoaching;
  return aiCoaching || aiTutor || aiRubric || aiScore;
};

export const hasVisibleModelFeedback = (summary: ReviewDisplaySummary, hideCoachSummary = false,
  hideNextStep = false): boolean => summary.hasAiFeedback && Boolean(
    summary.llmScore !== null || summary.tutorReport || summary.styleSuggestions.length ||
    summary.recurringGrammar.length || summary.recurringCoherence.length ||
    (summary.hasAiCoaching && (summary.strengths.length || summary.priorities.length ||
      (!hideCoachSummary && (summary.coachSummary || summary.compactReport?.summary || summary.compactReport?.fixes.length || summary.legacyFullText)) ||
      (!hideNextStep && (summary.nextFocus || summary.nextExercise || summary.compactReport?.nextStep)) ||
      summary.nextAttemptInstruction))
  );
