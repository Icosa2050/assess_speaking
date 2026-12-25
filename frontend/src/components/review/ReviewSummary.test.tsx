import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { createTranslator } from "@/lib/i18n";
import { hasModelGeneratedFeedback } from "@/lib/feedbackProvenance";
import reviewEligibilityMatrix from "@/test/reviewEligibilityMatrix.json";
import { ReviewSummary, reviewEligibilityState, selectReviewSummary } from "./ReviewSummary";
import { ReviewResult } from "./ReviewResult";

const eligibleChecks = { language_pass: true, topic_pass: true, content_validity_pass: true,
  duration_pass: true, min_words_pass: true };
const summarize = (report: Record<string, unknown>, metrics: Record<string, unknown> = { duration_sec: 120 }) => selectReviewSummary({
  band: "3", reportId: "saved", scoreOverall: null, summary: "", transcript: "Actual words",
  payload: { metrics, report: { checks: eligibleChecks, ...report } },
});

it("shows every Tutor correction and hides model-written rules only in offline mode", () => {
  const tutor = {
    summary: "A useful trip story.",
    errors: ["go", "was", "buyed", "we was"].map((quote, index) => ({
      quote, correction: `fix ${index}`, rule: `Rule ${index}`, category: "verb_form",
      certainty: "sure", asr_artifact: false, listen_to_check: false,
    })),
    priorities: [
      { pattern: "Past forms", explanation: "Retell the trip.", practice: ["I went."] },
      { pattern: "Agreement", explanation: "Match the subject.", practice: ["We were happy."] },
    ],
    retry_task: "Retell for 90 seconds.", level_comment: "Progress toward B1.",
  };
  const offline = summarize({ input: { provider: "ollama" }, tutor });
  const cloud = summarize({ input: { provider: "openrouter" }, tutor });
  const view = render(<ReviewSummary summary={offline} translate={createTranslator("en")} />);
  expect(screen.getAllByTestId(/review-tutor-error-\d+/)).toHaveLength(4);
  expect(screen.getByText(/Offline corrections/)).toBeVisible();
  expect(screen.queryByText("Rule 0")).not.toBeInTheDocument();
  expect(screen.queryByText("Match the subject.")).not.toBeInTheDocument();
  view.rerender(<ReviewSummary summary={cloud} translate={createTranslator("en")} />);
  expect(screen.getAllByTestId(/review-tutor-error-\d+/)).toHaveLength(4);
  expect(screen.getByText("Rule 0")).toBeVisible();
  expect(screen.getByTestId("review-tutor")).toHaveTextContent("Match the subject.");
  view.rerender(<ReviewSummary summary={summarize({ input: { provider: "openrouter" }, tutor,
    warnings: ["transcript_uncertain"] })} translate={createTranslator("en")} />);
  expect(screen.getByTestId("review-transcript-uncertain")).toHaveTextContent("Listen to the recording");
  expect(screen.getAllByTestId(/review-tutor-error-\d+/)).toHaveLength(4);
  view.rerender(<ReviewSummary summary={summarize({ input: { provider: "openai_compatible", analysis_local: true }, tutor })}
    translate={createTranslator("en")} />);
  expect(screen.getByText(/Offline corrections/)).toBeVisible();
  expect(screen.queryByText("Rule 0")).not.toBeInTheDocument();
  view.rerender(<ReviewSummary summary={summarize({ input: { provider: "openai_compatible", analysis_local: false }, tutor })}
    translate={createTranslator("en")} />);
  expect(screen.getByText("Rule 0")).toBeVisible();
  view.rerender(<ReviewSummary summary={summarize({ input: { provider: "openrouter", analysis_local: false }, tutor,
    checks: { ...eligibleChecks, language_pass: false } })} translate={createTranslator("en")} />);
  expect(screen.getByTestId("review-tutor")).toHaveTextContent("Retell for 90 seconds.");
  expect(screen.getByTestId("review-tutor")).not.toHaveTextContent("Progress toward B1.");
});

it.each(reviewEligibilityMatrix.cases)("matches backend eligibility for $name", (entry) => {
  const item = entry as { checks?: Record<string, boolean | null>; metrics?: Record<string, number>;
    omitChecks?: string[]; omitDuration?: boolean; warnings?: string[]; expected: string };
  const checks: Record<string, unknown> = { ...reviewEligibilityMatrix.baseline.checks, ...item.checks };
  const metrics: Record<string, unknown> = { ...reviewEligibilityMatrix.baseline.metrics, ...item.metrics };
  item.omitChecks?.forEach((key) => { delete checks[key]; });
  if (item.omitDuration) delete metrics.duration_sec;
  expect(reviewEligibilityState({ report: { checks, warnings: item.warnings || [] }, metrics })).toBe(item.expected);
});

describe("Review quality safeguards", () => {
  it("keeps an accepted AI rubric distinct from rule-based fallback coaching", () => {
    const report = { warnings: ["coaching_unavailable"], rubric: { style_suggestions: [{ suggestion: "Try a clearer phrase." }] },
      coaching: { coach_summary: "Rule-based practice tip." } };
    expect(hasModelGeneratedFeedback(report)).toBe(true);
    expect(hasModelGeneratedFeedback(report, "coaching")).toBe(false);
  });

  it("keeps a completed rubric after coaching resume hits the context limit", () => {
    const report = {warnings: ["coaching_unavailable", "llm_context_too_long"],
      rubric: {overall: 4}, coaching: {coach_summary: "Rule-based practice tip."}};
    expect(hasModelGeneratedFeedback(report)).toBe(true);
    expect(hasModelGeneratedFeedback(report, "coaching")).toBe(false);
  });

  it.each(["en", "it"] as const)("shows the AI label only after visible feedback or a successful context retry in %s", locale => {
    const translate = createTranslator(locale);
    const rubric = { overall: 4 };
    const fallback = { warnings: ["coaching_unavailable", "llm_context_too_long"], rubric,
      coaching: { coach_summary: "Rule-based practice tip." } };
    const view = render(<ReviewSummary summary={summarize(fallback)} translate={translate} />);
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();

    view.rerender(<ReviewSummary summary={summarize({ ...fallback, rubric: { ...rubric,
      style_suggestions: [{ original: "old", suggestion: "new", explanation: "Model advice" }] } })} translate={translate} />);
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(translate("age_gate.ai_label"));

    view.rerender(<ReviewSummary summary={summarize({ warnings: [], rubric,
      coaching: { coach_summary: "Coaching after retry." } })} translate={translate} />);
    expect(screen.getByTestId("review-coach-summary")).toHaveTextContent("Coaching after retry.");
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(translate("age_gate.ai_label"));
    view.unmount();
  });

  it.each(["en", "it"] as const)("labels only model-produced coaching in %s", locale => {
    const cases = [
      { warnings: [], llm: 3.8, expected: true },
      { warnings: [], llm: null, expected: false },
      { warnings: ["llm_skipped_manual_handoff"], llm: null, expected: false },
      { warnings: ["llm_invalid_schema"], llm: 3.8, expected: false },
    ];
    for (const { warnings, llm, expected } of cases) {
      const summary = summarize({ input: { provider: warnings[0] === "llm_skipped_manual_handoff" ? "chatgpt_handoff" : "openrouter" },
        warnings, rubric: null, scores: { llm }, coaching: { coach_summary: "Try one specific example." } });
      const view = render(<ReviewSummary summary={summary} translate={createTranslator(locale)} />);
      expect(Boolean(screen.queryByTestId("ai-feedback-label"))).toBe(expected);
      if (expected) expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
      view.unmount();
    }
  });

  it.each(["en", "it"] as const)("labels visible AI feedback, not withheld or practice-only feedback in %s", locale => {
    const translate = createTranslator(locale);
    const withheld = summarize({ eligibility: { version: 1, state: "invalid_content" },
      scores: { llm: 3.8, final: 3.8 }, rubric: { style_suggestions: [{
        original: "old", suggestion: "new", explanation: "Model advice",
      }] }, coaching: { coach_summary: "Model coaching" } });
    const view = render(<ReviewSummary summary={withheld} translate={translate} />);
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();
    expect(screen.queryByText("Model coaching")).not.toBeInTheDocument();

    view.rerender(<ReviewSummary summary={summarize({ scores: { llm: 3.8 },
      coaching: { coach_summary: "Visible model coaching" } })} translate={translate} />);
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(translate("age_gate.ai_label"));
    expect(screen.getByTestId("review-coach-summary")).toHaveTextContent("Visible model coaching");

    view.rerender(<ReviewSummary summary={summarize({ warnings: ["llm_skipped_manual_handoff"],
      coaching: { coach_summary: "Practice guidance" } })} translate={translate} />);
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();
    view.unmount();
  });

  const legacyBaseline = {
    level: "B1", valid: true, passed: true,
    targets: {
      wpm: { expected: "≥80", actual: 80, ok: true, status: "pass" },
      fillers: { expected: "≤6", actual: 0, ok: true, status: "pass" },
    },
  };
  const baselineSummary = (checks: Record<string, unknown>, baseline = legacyBaseline) => selectReviewSummary({
    band: "3", reportId: "saved", scoreOverall: 3, summary: "", transcript: "bla bla bla",
    payload: { metrics: { duration_sec: 120 }, baseline_comparison: baseline, report: { checks, scores: { deterministic: 3, final: 3 } } },
  });

  it("withholds grades and stale baseline passes for a three-word recording", () => {
    const summary = baselineSummary({ ...eligibleChecks, min_words_pass: false, duration_pass: false,
      content_validity_pass: null, topic_pass: null });
    expect(summary.scoreOverall).toBeNull();
    expect(summary.deterministicScore).toBeNull();
    expect(summary.band).toBe("");
    expect(summary.cefrLevel).toBe("");
    expect(summary.dimensions).toEqual([]);
    render(<ReviewSummary summary={summary} translate={createTranslator("en")} />);
    expect(screen.getByText(/Not enough speech to assess/)).toBeVisible();
    expect(screen.getByTestId("review-baseline")).not.toHaveTextContent("Pass");
    expect(screen.getAllByText("Not assessed")).toHaveLength(2);
    expect(legacyBaseline.targets.wpm.ok).toBe(true);
  });

  it("uses reported provisional CEFR and dimension confidence without deriving uncertainty", () => {
    const summary = summarize({ eligibility: { state: "assessable" }, scores: {
      final: 4.1, cefr_estimate: { level: "B2", calibrated: false },
      dimensions: { pronunciation_intelligibility: { score: 3.7, confidence: "low", method: "asr_proxy_v1" } },
    } });
    expect(summary.cefrLevel).toBe("B2");
    expect(summary.dimensions).toEqual([{ key: "pronunciation_intelligibility", score: 3.7, confidence: "low", method: "asr_proxy_v1" }]);
    const invalid = summarize({ eligibility: { state: "invalid_content" }, scores: {
      final: 4.1, cefr_estimate: { level: "B2" },
      dimensions: { pronunciation_intelligibility: { score: 3.7, confidence: "low" } },
    } });
    expect(invalid.scoreOverall).toBeNull();
    expect(invalid.cefrLevel).toBe("");
    expect(invalid.dimensions).toEqual([]);
    for (const failedCheck of ["language_pass", "topic_pass", "content_validity_pass"]) {
      const invalidLegacyReport = summarize({ checks: { [failedCheck]: false }, scores: {
        final: 4.1, cefr_estimate: { level: "B2" },
        dimensions: { pronunciation_intelligibility: { score: 3.7 } },
      } });
      expect(invalidLegacyReport.scoreOverall).toBeNull();
      expect(invalidLegacyReport.cefrLevel).toBe("");
      expect(invalidLegacyReport.dimensions).toEqual([]);
      expect(invalidLegacyReport.eligibilityState).toBe("invalid_content");
    }
  });

  it.each([
    { checks: { ...eligibleChecks, language_pass: null }, metrics: { duration_sec: 120 } },
    { checks: { ...eligibleChecks, content_validity_pass: undefined }, metrics: { duration_sec: 120 } },
    { checks: eligibleChecks, metrics: {} },
    { checks: eligibleChecks, metrics: { duration_sec: Number.NaN } },
  ])("withholds legacy grades when content is unverified: %j", ({ checks, metrics }) => {
    const summary = summarize({ checks, scores: { final: 4.1, cefr_estimate: { level: "B2" },
      dimensions: { pronunciation_intelligibility: { score: 3.7 } } } }, metrics);
    expect(summary.eligibilityState).toBe("content_unverified");
    expect(summary.scoreOverall).toBeNull();
    expect(summary.cefrLevel).toBe("");
    expect(summary.dimensions).toEqual([]);
  });

  it("withholds legacy grades for a known recording shorter than 30 seconds", () => {
    const summary = summarize({ scores: { final: 4.1 } }, { duration_sec: 29 });
    expect(summary.eligibilityState).toBe("insufficient_speech");
    expect(summary.scoreOverall).toBeNull();
  });

  it("retains an assessable legacy grade when topic completion alone is unknown", () => {
    const summary = summarize({ checks: { ...eligibleChecks, topic_pass: null }, scores: { final: 4.1 } });
    expect(summary.eligibilityState).toBe("assessable");
    expect(summary.scoreOverall).toBe(4.1);
  });

  it.each(["language_pass", "topic_pass", "content_validity_pass"])(
    "withholds a stale stored assessable result when %s fails", (gate) => {
      const summary = summarize({ eligibility: { state: "assessable" },
        checks: { ...eligibleChecks, [gate]: false }, scores: { final: 4.1, cefr_estimate: { level: "B2" },
          dimensions: { pronunciation_intelligibility: { score: 3.7 } } } });
      expect(summary.eligibilityState).toBe("invalid_content");
      expect(summary.scoreOverall).toBeNull();
      expect(summary.cefrLevel).toBe("");
      expect(summary.dimensions).toEqual([]);
    },
  );

  it("keeps a stored non-assessable state restrictive when current checks pass", () => {
    const summary = summarize({ eligibility: { state: "content_unverified" }, scores: { final: 4.1 } });
    expect(summary.eligibilityState).toBe("content_unverified");
    expect(summary.scoreOverall).toBeNull();
  });

  it.each([
    { ...eligibleChecks, duration_pass: false },
    { ...eligibleChecks, content_validity_pass: false },
    { ...eligibleChecks, content_validity_pass: null },
    { ...eligibleChecks, language_pass: null },
  ])("withholds baseline judgments when speech eligibility is not established: %j", (checks) => {
    render(<ReviewSummary summary={baselineSummary(checks)} translate={createTranslator("en")} />);
    expect(screen.getByTestId("review-baseline")).not.toHaveTextContent("Pass");
    expect(screen.getAllByText("Not assessed")).toHaveLength(2);
  });

  it("retains judgments for eligible speech and distinguishes targets from measurements", () => {
    render(<ReviewSummary summary={baselineSummary(eligibleChecks)} translate={createTranslator("en")} />);
    expect(screen.getByTestId("review-baseline")).toHaveTextContent("Expected");
    expect(screen.getByTestId("review-baseline")).toHaveTextContent("Actual");
    expect(screen.getByTestId("review-baseline")).toHaveTextContent("Pass");
    expect(screen.queryByTestId("review-baseline-unassessed")).not.toBeInTheDocument();
  });

  it("keeps legacy comparison evidence but hides its unverified deltas", () => {
    const report = { progress_delta: { previous_session_id: "older", score_delta: { final: 1 } } };
    const summary = summarize(report);
    expect(summary.progressItems).toEqual([]);
    expect(summary.payload.report).toEqual({ checks: eligibleChecks, ...report });
  });

  it("displays only explicitly verified comparisons", () => {
    const summary = summarize({ progress_delta: {
      comparison_verified: true, previous_session_id: "older", score_delta: { final: 1 },
    } });
    expect(summary.progressItems).toContainEqual({ kind: "delta_final", value: 1 });
  });

  it("withholds even a marked verified legacy comparison when its language gate failed", () => {
    const summary = summarize({ checks: { ...eligibleChecks, language_pass: false }, progress_delta: {
      comparison_verified: true, previous_session_id: "older", score_delta: { final: 1 },
    } });
    expect(summary.progressItems).toEqual([]);
  });

  it.each([
    ["hybrid", "Rule-based speech signals and a model rubric both contributed."],
    ["deterministic_only", "Only rule-based speech signals contributed"],
    ["unexpected_mode", "The scoring method was not reported"],
    ["", "The scoring method was not reported"],
  ])("describes scoring mode %s without guessing", (mode, expected) => {
    const summary = summarize({ scores: { final: 4.1, mode } });
    render(<MemoryRouter><ReviewResult summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
    fireEvent.click(screen.getByText("How this estimate was calculated"));
    expect(screen.getByText(new RegExp(expected, "i"))).toBeVisible();
  });

  it.each([[4.1, 4], [4.9, 5], [3.5, 4]])("rounds scale ticks for %.1f to %i", (value, count) => {
    const summary = summarize({ scores: { final: value, mode: "hybrid" } });
    render(<MemoryRouter><ReviewResult summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
    const ticks = screen.getAllByText(/^[1-5]$/, { selector: "li" });
    expect(ticks.filter((tick) => tick.className.includes("filled"))).toHaveLength(count);
    expect(screen.getByTestId("review-estimate-text")).toHaveTextContent(`${value.toFixed(1)}/5`);
  });

  it.each([
    ["fluency", "acoustic_plus_rubric_v1", "Source: measured pace and pauses, with a model rubric when available."],
    ["pronunciation_intelligibility", "asr_proxy_v1", "Source: ASR confidence and pausing proxy; not acoustic pronunciation scoring."],
    ["grammar", "rubric_plus_complexity_v1", "Source: grammar complexity and a model rubric when available."],
    ["lexicon", "rubric_plus_support_v1", "Source: vocabulary support and a model rubric when available."],
    ["coherence", "rubric_plus_discourse_v1", "Source: discourse signals and a model rubric when available."],
    ["task_fulfillment", "task_checks_plus_topic_v1", "Source: task checks and topic signals."],
    ["fluency", "future_method", "Source not reported for this signal."],
  ])("shows the reported source for %s with method %s", (key, method, expected) => {
    const summary = summarize({ scores: { final: 4.9, mode: "hybrid", dimensions: {
      [key]: { score: 3.7, confidence: "low", method },
    } } });
    render(<MemoryRouter><ReviewResult summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
    fireEvent.click(screen.getByText("How this estimate was calculated"));
    expect(screen.getByText(expected)).toBeVisible();
  });

  it("does not infer a rules-only method from an unrecognized mode with a rubric score", () => {
    const summary = summarize({ scores: { final: 4.1, llm: 4.2, mode: "legacy_v0" } });
    render(<MemoryRouter><ReviewResult summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
    fireEvent.click(screen.getByText("How this estimate was calculated"));
    expect(screen.getByText("The scoring method was not reported for this result.")).toBeVisible();
    expect(screen.queryByText(/Only rule-based speech signals contributed/)).not.toBeInTheDocument();
  });

  it.each(["insufficient_speech", "content_unverified", "invalid_content", "assessable"])(
    "does not revive saved language praise or score progress for %s", (state) => {
      const report = { eligibility: { version: 1, state },
        coaching: { coach_summary: "You spoke in the required language.", strengths: ["Verified Italian"] },
        progress_delta: { comparison_verified: true, previous_session_id: "older", score_delta: { final: 1 } },
      };
      const summary = summarize(report);
      render(<ReviewSummary summary={summary} translate={createTranslator("en")} />);
      if (state === "assessable") {
        expect(screen.getByTestId("review-coach-summary")).toHaveTextContent("You spoke in the required language.");
        expect(summary.progressItems).toContainEqual({ kind: "delta_final", value: 1 });
      } else {
        expect(screen.queryByText("You spoke in the required language.")).not.toBeInTheDocument();
        expect(screen.queryByText("Verified Italian")).not.toBeInTheDocument();
        expect(summary.progressItems).toEqual([]);
      }
      expect(summary.payload.report).toEqual({ checks: eligibleChecks, ...report });
      expect(report.coaching.coach_summary).toBe("You spoke in the required language.");
    },
  );

  it("labels fallback coaching and uncertain transcription at the coaching section", () => {
    const summary = summarize({ warnings: ["coaching_unavailable", "transcript_uncertain"],
      coaching: { coach_summary: "General tips", next_exercise: "Try a 30-second drill",
        next_attempt_instruction: "Repeat the full task for 90 seconds" },
    });
    render(<ReviewSummary summary={summary} translate={createTranslator("en")} />);
    expect(screen.getByTestId("review-general-practice-tips")).toHaveTextContent("General practice tips");
    expect(screen.getByTestId("review-transcript-uncertain")).toHaveTextContent("Listen to the recording");
    expect(screen.getByTestId("review-next-attempt-instruction")).toHaveTextContent("90 seconds");
    expect(screen.getByTestId("review-next-exercise")).toHaveTextContent("30-second drill");
  });

  it("shows deterministic guidance when AI rubric validation fails without inventing a grade", () => {
    const summary = summarize({
      eligibility: { version: 1, state: "content_unverified" },
      warnings: ["llm_invalid_schema"], rubric: null,
      scores: { mode: "rules_only", final: null },
      coaching: {
        coach_summary: "Try a longer answer with more detail.",
        next_focus: "Continue to the 90-second target.",
        top_3_priorities: ["Add one specific detail."],
        strengths: ["Unverified praise"],
      },
    });
    expect(summary.scoreOverall).toBeNull();
    expect(summary.strengths).toEqual([]);
    expect(summary.nextFocus).toBe("Continue to the 90-second target.");
    expect(summary.priorities).toEqual(["Add one specific detail."]);
    render(<ReviewSummary summary={summary} translate={createTranslator("en")} />);
    expect(screen.getByTestId("review-general-practice-tips")).toBeVisible();
    expect(screen.getByTestId("review-coach-summary")).toHaveTextContent("Try a longer answer with more detail.");
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();
  });

  it("leaves translated compact fallback in the current UI language", () => {
    const summary = summarize({ input: { feedback_language: "en", expected_language: "it" },
      warnings: ["coaching_unavailable"], coaching: {} });
    render(<ReviewSummary summary={summary} translate={createTranslator("fr")} />);
    expect(screen.getByText(createTranslator("fr")("review.compact_unavailable_summary"))).not.toHaveAttribute("lang");
    expect(screen.getByText(createTranslator("fr")("review.compact_unavailable_step", { duration: 90 }))).not.toHaveAttribute("lang");
  });

  it.each(["en", "it"] as const)("uses a shorter %s fallback after context overflow", locale => {
    const summary = summarize({ input: { feedback_language: locale, expected_language: locale },
      warnings: ["coaching_unavailable", "llm_context_too_long"], coaching: {} });
    render(<ReviewSummary summary={summary} translate={createTranslator(locale)} />);
    expect(screen.getByText(createTranslator(locale)("review.compact_context_too_long_step"))).toBeVisible();
    expect(screen.queryByText(createTranslator(locale)("review.compact_unavailable_step", {duration: 90}))).not.toBeInTheDocument();
  });

  it("preserves historical coaching without new optional instruction fields", () => {
    render(<ReviewSummary summary={summarize({ coaching: { coach_summary: "Saved feedback" } })}
      translate={createTranslator("en")} />);
    expect(screen.getByTestId("review-coach-summary")).toHaveTextContent("Saved feedback");
    expect(screen.queryByTestId("review-next-attempt-instruction")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-general-practice-tips")).not.toBeInTheDocument();
  });
});

describe("Optional style in saved feedback", () => {
  it.each(["en", "it"] as const)("keeps optional alternatives separate from grammar and priorities in %s", (locale) => {
    const report = { rubric: { recurring_grammar_errors: [], style_suggestions: [{
      original: "The trip was good", suggestion: "The trip was enjoyable", explanation: "Optional specificity.",
    }] }, coaching: { top_3_priorities: ["Add supporting examples"] } };
    const summary = summarize(JSON.parse(JSON.stringify(report)));
    render(<ReviewSummary summary={summary} translate={createTranslator(locale)} />);
    expect(screen.getByTestId("review-style-suggestions")).toHaveTextContent("The trip was good → The trip was enjoyable");
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
    expect(screen.getByTestId("review-style-suggestions")).toHaveTextContent(locale === "en" ? "Optional wording suggestions" : "Suggerimenti facoltativi");
    expect(screen.getByTestId("review-recurring-grammar")).not.toHaveTextContent("The trip was good");
    expect(screen.getByTestId("review-priorities")).not.toHaveTextContent("The trip was good");
    expect(summary.payload.report).toEqual({ checks: eligibleChecks, ...report });
  });

  it("preserves old reports without adding an empty style section", () => {
    render(<ReviewSummary summary={summarize({ rubric: { recurring_grammar_errors: [] } })} translate={createTranslator("en")} />);
    expect(screen.queryByTestId("review-style-suggestions")).not.toBeInTheDocument();
  });
});

describe("Quality check duration context", () => {
  const translate = createTranslator("en");
  const shortTake = (metrics: Record<string, unknown>, input: Record<string, unknown>) => selectReviewSummary({
    band: "", reportId: "short", scoreOverall: null, summary: "", transcript: "",
    payload: { metrics, report: { checks: { ...eligibleChecks, duration_pass: false }, input } },
  });

  it("reads the spoken duration from report metrics when payload metrics are absent", () => {
    const summary = selectReviewSummary({ band: "", reportId: "r", scoreOverall: null, summary: "", transcript: "",
      payload: { report: { checks: eligibleChecks, metrics: { duration_sec: 44 } } } });
    expect(summary.spokenDurationSec).toBe(44);
  });

  it("rounds the spoken and goal durations beside a failed Duration check", () => {
    render(<ReviewSummary summary={shortTake({ duration_sec: 31.6 }, { target_duration_sec: 90 })} translate={translate} />);
    expect(screen.getByTestId("review-duration-explanation")).toHaveTextContent("You spoke for 32 s of a 90 s goal.");
  });

  it("omits the sentence when either duration is unknown", () => {
    render(<ReviewSummary summary={shortTake({ duration_sec: 31 }, {})} translate={translate} />);
    expect(screen.getByTestId("review-gate-duration")).toHaveTextContent("Duration: Failed");
    expect(screen.queryByTestId("review-duration-explanation")).not.toBeInTheDocument();
  });

  it("humanises an unmapped baseline metric key", () => {
    const summary = selectReviewSummary({ band: "", reportId: "r", scoreOverall: null, summary: "", transcript: "",
      payload: { metrics: { duration_sec: 120 }, report: { checks: eligibleChecks },
        baseline_comparison: { level: "B1", targets: { pause_ratio: { expected: "-", actual: 0.1 } } } } });
    render(<ReviewSummary summary={summary} translate={translate} />);
    expect(screen.getByTestId("review-baseline-metric-pause_ratio")).toHaveTextContent("Pause ratio");
  });
});
