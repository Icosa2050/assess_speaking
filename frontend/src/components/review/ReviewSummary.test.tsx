import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { createTranslator } from "@/lib/i18n";
import { hasModelGeneratedFeedback } from "@/lib/feedbackProvenance";
import reviewEligibilityMatrix from "@/test/reviewEligibilityMatrix.json";
import { ReviewSummary, reviewEligibilityState, selectReviewSummary } from "./ReviewSummary";
import { ReviewResult } from "./ReviewResult";
import { HistoryDetailPanel } from "@/components/history/HistoryDetailPanel";

const eligibleChecks = { language_pass: true, topic_pass: true, content_validity_pass: true,
  duration_pass: true, min_words_pass: true };
const summarize = (report: Record<string, unknown>, metrics: Record<string, unknown> = { duration_sec: 120 }, transcript = "Actual words") => selectReviewSummary({
  band: "3", reportId: "saved", scoreOverall: null, summary: "", transcript,
  payload: { metrics, report: { checks: eligibleChecks, ...report } },
});

const doubtfulTutor = (allDoubtful = false) => ({
  summary: "Two mistakes: ghost phrase and I go.",
  errors: [
    { quote: "I go", correction: "I went", rule: "Past tense rule.", category: "tense_aspect",
      certainty: allDoubtful ? "possible_asr_artifact" : "sure", asr_artifact: false, listen_to_check: allDoubtful },
    { quote: "ghost phrase", correction: "invented correction", rule: "Invented rule.", category: "word_order",
      certainty: "possible_asr_artifact", asr_artifact: false, listen_to_check: true },
  ],
  priorities: [{ pattern: "Ghost phrase", explanation: "Practise the ghost phrase.", practice: ["Say the ghost phrase."] }],
  retry_task: "Repeat the ghost phrase.", level_comment: "The ghost phrase affects your level.",
});

describe("Tutor evidence in results", () => {
  it.each(["en", "it"] as const)("keeps a mixed take's estimate and isolates doubtful words in %s", locale => {
    const tutor = doubtfulTutor();
    const summary = summarize({ session_id: "saved", scores: { final: 3.5, band: "3" }, tutor,
      coaching: { summary: tutor.summary, top_3_priorities: ["Practise the ghost phrase."],
        next_step: tutor.retry_task, strengths: ["Ghost phrase strength."] },
      rubric: { recurring_grammar_errors: [{ category: "ghost phrase" }],
        coherence_issues: [{ category: "ghost phrase" }],
        style_suggestions: [{ original: "ghost phrase", suggestion: "invented correction", explanation: "Invented rule." }] },
      progress_delta: { comparison_verified: true, previous_session_id: "prior",
        score_delta: { final: 0.5 }, new_priorities: ["ghost phrase"] } },
    { duration_sec: 94, speaking_time_sec: 54 });
    const translate = createTranslator(locale);
    render(<MemoryRouter><ReviewResult locale={locale} summary={summary} translate={translate} /><ReviewSummary locale={locale} summary={summary} translate={translate} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(screen.getByTestId("review-estimate-text")).toHaveTextContent(locale === "it" ? "3,5/5" : "3.5/5");
    expect(screen.getByTestId("review-tutor-errors")).toHaveTextContent("I go");
    expect(screen.getByTestId("review-tutor-errors")).not.toHaveTextContent("ghost phrase");
    const check = screen.getByTestId("review-tutor-listen-check");
    expect(check).toHaveTextContent(locale === "en" ? "Listen and check" : "Ascolta e verifica");
    expect(check).toHaveTextContent("ghost phrase");
    expect(check).not.toHaveTextContent("invented correction");
    expect(within(check).getByLabelText(locale === "en" ? "Listen and check" : "Ascolta e verifica")).toHaveAttribute("src", expect.stringContaining("/v1/history/saved/audio"));
    expect(check).toHaveTextContent("94 s");
    expect(check).not.toHaveTextContent("54 s");
    expect(screen.getByTestId("review-duration-explanation")).toHaveTextContent("54");
    expect(summary.priorities).toEqual(["I went"]);
    expect(summary.tutorAnnotations.map(item => item.original)).toEqual(["I go"]);
    expect(summary.coachSummary).toBe("");
    expect(summary.nextFocus).toBe("");
    expect(summary.tutorReport?.summary).toBe("");
    expect(summary.tutorReport?.retryTask).toBe("");
    expect(summary.tutorReport?.levelComment).toBe("");
    expect(summary.strengths).toEqual([]);
    expect(summary.recurringGrammar).toEqual([]);
    expect(summary.recurringCoherence).toEqual([]);
    expect(summary.styleSuggestions).toEqual([]);
    expect(summary.progressItems).toContainEqual({ kind: "delta_final", value: 0.5 });
    expect(summary.progressItems.some(item => item.kind === "new_priorities")).toBe(false);
    expect(screen.getByTestId("review-tutor")).not.toHaveTextContent("Say the ghost phrase");
    expect(screen.getByTestId("review-tutor")).not.toHaveTextContent("Repeat the ghost phrase");
    expect(screen.getByTestId("review-tutor")).not.toHaveTextContent("Two mistakes");
    expect(screen.getByTestId("review-tutor-drills")).not.toHaveTextContent(/I go\s*—/);
    expect(screen.queryByTestId("review-strengths")).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("keeps unrelated Tutor guidance and prunes only unsafe drill lines in %s", locale => {
    const tutor = { ...doubtfulTutor(), summary: "The trip has a clear sequence.",
      retry_task: "Retell the trip in the past.", level_comment: "A connected B1 answer.",
      priorities: [
        { pattern: "Ghost phrase", explanation: "Practise ghost phrase.", practice: ["Say ghost phrase."] },
        { pattern: "Past forms", explanation: "Use the simple past.", practice: ["I went to Rome."] },
        { pattern: "Add detail", explanation: "Name one place.", practice: ["I visited Rome.", "Repeat ghost phrase."] },
      ] };
    const summary = summarize({ session_id: "saved", scores: { final: 3.5 }, tutor,
      coaching: { summary: "Repeat ghost phrase.", coach_summary: "Clear sequence.",
        next_step: "Repeat ghost phrase.", next_focus: "Use past forms.",
        next_exercise: "Repeat ghost phrase.", next_attempt_instruction: "Retell the trip.",
        top_3_priorities: ["Use past forms.", "Repeat ghost phrase."], strengths: ["Clear sequence.", "Ghost phrase strength."] },
      rubric: { recurring_grammar_errors: [{ category: "tense_aspect" }],
        style_suggestions: [{ original: "I go", suggestion: "I went", explanation: "Past tense." },
          { original: "ghost phrase", suggestion: "invented", explanation: "invented" }] },
      progress_delta: { comparison_verified: true, repeating_grammar_categories: ["tense_aspect"],
        score_delta: { final: 0.5 } } });
    render(<MemoryRouter><ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(summary.tutorReport?.summary).toBe("The trip has a clear sequence.");
    expect(summary.tutorReport?.priorities.map(item => [item.pattern, item.explanation, item.practice])).toEqual([
      ["Past forms", "Use the simple past.", ["I went to Rome."]],
      ["Add detail", "Name one place.", ["I visited Rome."]],
    ]);
    expect(summary.tutorReport?.retryTask).toBe("Retell the trip in the past.");
    expect(summary.tutorReport?.levelComment).toBe("A connected B1 answer.");
    expect(summary.coachSummary).toBe("Clear sequence.");
    expect(summary.nextFocus).toBe("Use past forms.");
    expect(summary.nextExercise).toBe("");
    expect(summary.nextAttemptInstruction).toBe("Retell the trip.");
    expect(summary.priorities).toEqual(["Use past forms."]);
    expect(summarize({ ...(summary.payload.report as Record<string, unknown>),
      coaching: { top_3_priorities: ["Repeat ghost phrase."] } }).priorities).toEqual(["Past forms", "Add detail"]);
    expect(summary.strengths).toEqual(["Clear sequence."]);
    expect(summary.styleSuggestions).toHaveLength(1);
    expect(summary.recurringGrammar).toEqual(["Tense aspect"]);
    expect(summary.progressItems.some(item => item.kind === "repeating_grammar")).toBe(true);
    expect(screen.getByTestId("review-tutor")).toHaveTextContent("The trip has a clear sequence.");
    expect(screen.getByTestId("review-tutor-drills")).toHaveTextContent("Use the simple past.");
    expect(screen.getByTestId("review-tutor-drills")).toHaveTextContent("I visited Rome.");
    expect(screen.getByTestId("review-tutor-drills")).not.toHaveTextContent("ghost phrase");
  });

  it.each(["en", "it"] as const)("matches a short Italian article only when quoted in %s", locale => {
    const tutor = { ...doubtfulTutor(), summary: "La storia è chiara.",
      errors: [{ quote: "la", correction: "il", rule: "Article rule.", category: "article_usage",
        certainty: "possible_asr_artifact", asr_artifact: false, listen_to_check: true }],
      priorities: [
        { pattern: "La storia", explanation: "Lavora sulla sequenza.", practice: ["La storia è chiara."] },
        { pattern: 'Controlla "la"', explanation: "Listen first.", practice: ['Ripeti "la".'] },
      ], retry_task: "Racconta la storia.", level_comment: "La risposta è collegata." };
    const summary = summarize({ session_id: "saved", scores: { final: 3.5 }, tutor });
    render(<MemoryRouter><ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(summary.tutorReport?.summary).toBe("La storia è chiara.");
    expect(summary.tutorReport?.priorities.map(item => item.pattern)).toEqual(["La storia"]);
    expect(summary.tutorReport?.retryTask).toBe("Racconta la storia.");
    expect(screen.getByTestId("review-tutor-drills")).not.toHaveTextContent('Controlla "la"');
  });

  it.each([["de", "Anhören und prüfen"], ["fr", "Écouter et vérifier"],
    ["es", "Escucha y comprueba"]] as const)("shows the check group in %s", (locale, title) => {
    const summary = summarize({ session_id: "saved", scores: { final: 3.5 }, tutor: doubtfulTutor(true) });
    render(<MemoryRouter><ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(screen.getByTestId("review-tutor-listen-check")).toHaveTextContent(title);
  });

  it.each(["en", "it"] as const)("shows replay but no drill or false clean message when all items are doubtful in %s", locale => {
    const tutor = doubtfulTutor(true);
    const summary = summarize({ session_id: "saved", scores: { final: 3.5, band: "3" }, tutor });
    render(<MemoryRouter><ReviewResult locale={locale} summary={summary} translate={createTranslator(locale)} />
      <ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(screen.getByTestId("review-estimate-text")).toHaveTextContent(locale === "it" ? "3,5/5" : "3.5/5");
    expect(screen.queryByTestId("review-tutor-errors")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-tutor-listen-check")).toHaveTextContent("ghost phrase");
    expect(screen.queryByText(createTranslator(locale)("tutor.no_errors"))).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-tutor-drills")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-tutor")).not.toHaveTextContent(createTranslator(locale)("tutor.retry_supported"));
    expect(screen.getByTestId("review-tutor")).not.toHaveTextContent(createTranslator(locale)("tutor.retry_title"));
  });

  it("keeps duplicate and conflicting quotes out of corrections and drills", () => {
    const tutor = doubtfulTutor();
    tutor.errors = [
      { quote: "Ghost phrase", correction: "First invented fix", rule: "Rule", category: "word_order",
        certainty: "sure", asr_artifact: false, listen_to_check: false },
      { quote: "ghost phrase", correction: "Second invented fix", rule: "Rule", category: "word_order",
        certainty: "possible_asr_artifact", asr_artifact: true, listen_to_check: true },
    ];
    const summary = summarize({ session_id: "saved", scores: { final: 3.5 }, tutor },
      { duration_sec: 120 }, "Ghost phrase");
    render(<MemoryRouter><ReviewSummary locale="en" summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(screen.queryByTestId("review-tutor-errors")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-tutor-drills")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-tutor-listen-check")).not.toHaveTextContent("invented fix");
    expect(summary.tutorAnnotations).toEqual([]);
    fireEvent.click(screen.getByTestId("review-evidence-toggle"));
    expect(screen.queryByTestId("transcript-feedback")).not.toBeInTheDocument();
  });

  it.each(["?", "!"])("filters a doubtful phrase ending in %s", punctuation => {
    const tutor = doubtfulTutor();
    tutor.errors[1].quote = `ghost phrase${punctuation}`;
    const summary = summarize({ scores: { final: 3.5 }, tutor,
      coaching: { summary: tutor.summary, next_step: tutor.retry_task,
        practice_language: "en", feedback_language: "en" } });
    expect(summary.tutorReport?.summary).toBe("");
    expect(summary.compactReport?.summary).toBe("");
  });

  it.each([
    { transcript: "abbiamo andato. Poi abbiamo andato.", quotes: ["abbiamo andato", "abbiamo andato"],
      corrections: ["siamo andati", "siamo andati"] },
    { transcript: "Ho andato a Roma. Poi ho andato a Milano.", quotes: ["Ho andato", "ho andato"],
      corrections: ["Sono andato", "sono andato"] },
    { transcript: "L’ho  visto. Poi l'ho visto.", quotes: ["L’ho  visto", "l'ho visto"],
      corrections: ["L’ho  visto bene", "l'ho visto bene"] },
  ])("shows one Italian correction for matching variants in $transcript", ({ transcript, quotes, corrections }) => {
    const error = { quote: quotes[0], correction: corrections[0], rule: "Usa essere.",
      category: "auxiliary_choice", certainty: "sure", asr_artifact: false, listen_to_check: false };
    const tutor = { summary: "Un errore da correggere.", errors: [error, { ...error,
      quote: quotes[1], correction: corrections[1], category: "number_agreement" }],
      priorities: [], retry_task: "Racconta di nuovo il viaggio.", level_comment: "Stima B1." };
    const summary = summarize({ session_id: "saved", scores: { final: 3.5 }, tutor }, { duration_sec: 120 }, transcript);
    render(<MemoryRouter><ReviewSummary locale="it" summary={summary} translate={createTranslator("it")} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(screen.getAllByTestId(/review-tutor-error-\d+/)).toHaveLength(1);
    expect(summary.tutorReport?.errors[0]).toMatchObject({ quote: quotes[0], correction: corrections[0] });
    expect(screen.getByTestId("review-tutor-errors").textContent).toContain(`${quotes[0]} → ${corrections[0]}`);
    expect(summary.tutorAnnotations.map(item => item.original)).toEqual([...new Set(quotes)]);
    fireEvent.click(screen.getByTestId("review-evidence-toggle"));
    const marked = within(screen.getByTestId("transcript-feedback")).getAllByRole("button");
    expect(marked.map(button => button.textContent?.replace(/ ✦$/, ""))).toEqual(quotes);
    marked.forEach(button => {
      fireEvent.click(button);
      expect(document.getElementById(button.getAttribute("aria-controls")!)).toHaveTextContent(corrections[0].replace(/\s+/gu, " "));
    });
    expect(screen.queryByTestId("review-tutor-listen-check")).not.toBeInTheDocument();
  });

  it("keeps a sure Italian correction with an optional final period in the confirmed list", () => {
    const error = { quote: "Ho andato", correction: "Sono andato", rule: "Usa essere.",
      category: "auxiliary_choice", certainty: "sure", asr_artifact: false, listen_to_check: false };
    const tutor = { summary: "Correzione confermata.", errors: [error, { ...error,
      quote: "ho andato", correction: "sono andato.", category: "number_agreement" }],
      priorities: [], retry_task: "Racconta di nuovo il viaggio.", level_comment: "Stima B1." };
    const summary = summarize({ session_id: "saved", scores: { final: 3.5 }, tutor }, { duration_sec: 120 },
      "Ho andato a Roma. Poi ho andato a Milano.");
    render(<MemoryRouter><ReviewSummary locale="it" summary={summary} translate={createTranslator("it")} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(screen.getAllByTestId(/review-tutor-error-\d+/)).toHaveLength(1);
    expect(summary.tutorReport?.errors[0]).toMatchObject({ quote: "Ho andato", correction: "Sono andato" });
    expect(screen.queryByTestId("review-tutor-listen-check")).not.toBeInTheDocument();
  });

  it("keeps a saved-history score while excluding doubtful words from its digest", () => {
    const tutor = doubtfulTutor();
    const payload = { metrics: { duration_sec: 120 }, report: { session_id: "saved", checks: eligibleChecks,
      scores: { final: 3.5 }, tutor, coaching: { coach_summary: "Fix ghost phrase",
        top_3_priorities: ["Practise ghost phrase"], next_focus: "Repeat ghost phrase" } } };
    render(<MemoryRouter><HistoryDetailPanel payload={payload} record={{ sessionId: "saved", scoreValue: 3.5,
      bandLabel: "3", languageLabel: "English", theme: "Travel" }} locale="en"
      error={null} isLoading={false} translate={createTranslator("en")} /></MemoryRouter>);
    expect(screen.getByTestId("history-detail-panel")).toBeInTheDocument();
    expect(screen.getByTestId("history-detail-digest-score")).toHaveTextContent("3.5");
    expect(screen.getByTestId("history-detail-digest-priority")).toHaveTextContent("I went");
    expect(screen.getByTestId("history-detail-digest-priority")).not.toHaveTextContent("ghost phrase");
    expect(screen.getByTestId("history-detail-digest-next-focus")).not.toHaveTextContent("ghost phrase");
    expect(screen.getByTestId("review-tutor-listen-check")).toHaveTextContent("ghost phrase");
  });

  it.each(["en", "it"] as const)("withholds the estimate when the whole transcript is unreliable in %s", locale => {
    const tutor = { ...doubtfulTutor(), summary: "Clear sequence.", retry_task: "Retell the trip.",
      level_comment: "A connected B1 answer.",
      priorities: [{ pattern: "Past forms", explanation: "Use past tense.", practice: ["I went."] }] };
    const summary = summarize({ scores: { final: 3.5, band: "3" }, tutor,
      warnings: ["transcript_uncertain"] });
    render(<MemoryRouter><ReviewResult locale={locale} summary={summary} translate={createTranslator(locale)} />
      <ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} /></MemoryRouter>);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(screen.queryByTestId("review-estimate-text")).not.toBeInTheDocument();
    expect(summary.tutorReport?.summary).toBe("");
    expect(summary.tutorReport?.priorities).toEqual([]);
    expect(summary.tutorReport?.retryTask).toBe("");
    expect(summary.tutorReport?.levelComment).toBe("");
    expect(screen.queryByTestId("review-tutor-drills")).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("does not claim no errors when an unreliable transcript has no Tutor items in %s", locale => {
    const tutor = { ...doubtfulTutor(), errors: [], priorities: [] };
    const summary = summarize({ scores: { final: 3.5 }, tutor, warnings: ["transcript_uncertain"] });
    render(<MemoryRouter><ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} /></MemoryRouter>);
    expect(screen.getByTestId("review-transcript-uncertain")).toBeVisible();
    expect(screen.queryByText(createTranslator(locale)("tutor.no_errors"))).not.toBeInTheDocument();
  });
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
  const view = render(<ReviewSummary locale="en" summary={offline} translate={createTranslator("en")} />);
  expect(screen.getAllByTestId(/review-tutor-error-\d+/)).toHaveLength(4);
  expect(screen.getByText(/Offline corrections/)).toBeVisible();
  expect(screen.queryByText("Rule 0")).not.toBeInTheDocument();
  expect(screen.queryByText("Match the subject.")).not.toBeInTheDocument();
  view.rerender(<ReviewSummary locale="en" summary={cloud} translate={createTranslator("en")} />);
  expect(screen.getAllByTestId(/review-tutor-error-\d+/)).toHaveLength(4);
  expect(screen.getByText("Rule 0")).toBeVisible();
  expect(screen.getByTestId("review-tutor")).toHaveTextContent("Match the subject.");
  view.rerender(<ReviewSummary locale="en" summary={summarize({ input: { provider: "openrouter" }, tutor,
    warnings: ["transcript_uncertain"] })} translate={createTranslator("en")} />);
  expect(screen.getByTestId("review-transcript-uncertain")).toHaveTextContent("Listen to the recording");
  expect(screen.queryAllByTestId(/review-tutor-error-\d+/)).toHaveLength(0);
  expect(screen.getByTestId("review-tutor-listen-check")).toHaveTextContent("go");
  expect(screen.getByTestId("review-metric-score-overall")).toHaveTextContent("No estimate");
  view.rerender(<ReviewSummary locale="en" summary={summarize({ input: { provider: "openai_compatible", analysis_local: true }, tutor })}
    translate={createTranslator("en")} />);
  expect(screen.getByText(/Offline corrections/)).toBeVisible();
  expect(screen.queryByText("Rule 0")).not.toBeInTheDocument();
  view.rerender(<ReviewSummary locale="en" summary={summarize({ input: { provider: "openai_compatible", analysis_local: false }, tutor })}
    translate={createTranslator("en")} />);
  expect(screen.getByText("Rule 0")).toBeVisible();
  view.rerender(<ReviewSummary locale="en" summary={summarize({ input: { provider: "openrouter", analysis_local: false }, tutor,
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
  it.each(["en", "it"] as const)("shows the AI label only after visible feedback or a successful context retry in %s", locale => {
    const translate = createTranslator(locale);
    const rubric = { overall: 4 };
    const fallback = { warnings: ["coaching_unavailable", "llm_context_too_long"], rubric,
      coaching: { coach_summary: "Rule-based practice tip." } };
    const view = render(<ReviewSummary locale={locale} summary={summarize(fallback)} translate={translate} />);
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();

    view.rerender(<ReviewSummary summary={summarize({ ...fallback, rubric: { ...rubric,
      style_suggestions: [{ original: "old", suggestion: "new", explanation: "Model advice" }] } })} locale={locale} translate={translate} />);
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(translate("age_gate.ai_label"));

    view.rerender(<ReviewSummary summary={summarize({ warnings: [], rubric,
      coaching: { coach_summary: "Coaching after retry." } })} locale={locale} translate={translate} />);
    expect(screen.getByTestId("review-coach-summary")).toHaveTextContent("Coaching after retry.");
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(translate("age_gate.ai_label"));
    view.unmount();
  });

  it.each(["en", "it"] as const)("labels visible model fixes when filtered coaching text is empty in %s", locale => {
    const base = summarize({ scores: { final: 3.5 }, rubric: { overall: 3.5 },
      coaching: { summary: "Model summary", next_step: "Model next step", fixes: [{
        you_said: "I goes", better: "I go", why: "Use the base form.",
      }], practice_language: "en", feedback_language: locale } });
    const summary = { ...base, llmScore: null, tutorReport: null, coachSummary: "", nextFocus: "", nextExercise: "",
      compactReport: base.compactReport && { ...base.compactReport, summary: "", nextStep: "" } };
    render(<ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} />);
    expect(screen.getByTestId("history-compact-fixes")).toHaveTextContent("I goes");
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
  });

  it.each(["en", "it"] as const)("does not label a too-short take or lost Tutor connection in %s", locale => {
    const report = { scores: { final: 3.5, llm: 3.8 }, rubric: { overall: 3.8 },
      coaching: { coach_summary: "Saved fallback advice" } };
    const short = summarize({ ...report, checks: { ...eligibleChecks, min_words_pass: false } });
    const view = render(<ReviewSummary locale={locale} summary={short} translate={createTranslator(locale)} />);
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();
    view.rerender(<ReviewSummary locale={locale} summary={summarize({ ...report, warnings: ["llm_unavailable"] })}
      translate={createTranslator(locale)} />);
    expect(screen.getByTestId("review-general-practice-tips")).toBeVisible();
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();
  });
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
      const view = render(<ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} />);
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
    const view = render(<ReviewSummary locale={locale} summary={withheld} translate={translate} />);
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();
    expect(screen.queryByText("Model coaching")).not.toBeInTheDocument();

    view.rerender(<ReviewSummary summary={summarize({ scores: { llm: 3.8 },
      coaching: { coach_summary: "Visible model coaching" } })} locale={locale} translate={translate} />);
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(translate("age_gate.ai_label"));
    expect(screen.getByTestId("review-coach-summary")).toHaveTextContent("Visible model coaching");

    view.rerender(<ReviewSummary summary={summarize({ warnings: ["llm_skipped_manual_handoff"],
      coaching: { coach_summary: "Practice guidance" } })} locale={locale} translate={translate} />);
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
    render(<ReviewSummary locale="en" summary={summary} translate={createTranslator("en")} />);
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
    { ...eligibleChecks, content_validity_pass: false },
    { ...eligibleChecks, content_validity_pass: null },
    { ...eligibleChecks, language_pass: null },
  ])("withholds baseline judgments when speech eligibility is not established: %j", (checks) => {
    render(<ReviewSummary locale="en" summary={baselineSummary(checks)} translate={createTranslator("en")} />);
    expect(screen.getByTestId("review-baseline")).not.toHaveTextContent("Pass");
    expect(screen.getAllByText("Not assessed")).toHaveLength(2);
  });

  it("keeps a historically invalid baseline unassessed while correcting the saved duration gate", () => {
    const summary = baselineSummary({ ...eligibleChecks, duration_pass: false },
      { ...legacyBaseline, valid: false, passed: false });
    expect(summary.gates.duration_pass).toBe(true);
    render(<ReviewSummary locale="en" summary={summary} translate={createTranslator("en")} />);
    expect(screen.getByTestId("review-baseline-unassessed")).toBeInTheDocument();
    expect(screen.getByTestId("review-baseline")).not.toHaveTextContent("Pass");
  });

  it("retains judgments for eligible speech and distinguishes targets from measurements", () => {
    render(<ReviewSummary locale="en" summary={baselineSummary(eligibleChecks)} translate={createTranslator("en")} />);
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
    const summary = summarize({ scores: { final: 3.5 }, progress_delta: {
      comparison_verified: true, previous_session_id: "older", score_delta: { final: 1 },
    } });
    expect(summary.progressItems).toContainEqual({ kind: "delta_final", value: 1 });
  });

  it("reports score changes from displayed tenths and drops a visually unchanged score", () => {
    const changed = summarize({ scores: { final: 3.56 }, rubric: { overall: 3.56 }, progress_delta: {
      comparison_verified: true, previous_session_id: "older", score_delta: { final: 0.42, overall: 0.42 },
    } });
    expect(changed.progressItems).toContainEqual({ kind: "delta_final", value: 0.5 });
    expect(changed.progressItems).toContainEqual({ kind: "delta_overall", value: 0.5 });
    const view = render(<ReviewSummary locale="en" summary={changed} translate={createTranslator("en")} />);
    expect(screen.getByTestId("review-progress")).toHaveTextContent("+0.5");
    view.rerender(<ReviewSummary locale="it" summary={changed} translate={createTranslator("it")} />);
    expect(screen.getByTestId("review-progress")).toHaveTextContent("+0,5");
    const same = summarize({ scores: { final: 3.14 }, progress_delta: {
      comparison_verified: true, previous_session_id: "older", score_delta: { final: 0.03 },
    } });
    expect(same.progressItems.some(item => item.kind === "delta_final")).toBe(false);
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
    render(<MemoryRouter><ReviewResult locale="en" summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
    fireEvent.click(screen.getByText("How this estimate was calculated"));
    expect(screen.getByText(new RegExp(expected, "i"))).toBeVisible();
  });

  it.each([[4.1, 4], [4.9, 5], [3.5, 4]])("rounds scale ticks for %.1f to %i", (value, count) => {
    const summary = summarize({ scores: { final: value, mode: "hybrid" } });
    render(<MemoryRouter><ReviewResult locale="en" summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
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
    render(<MemoryRouter><ReviewResult locale="en" summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
    fireEvent.click(screen.getByText("How this estimate was calculated"));
    expect(screen.getByText(expected)).toBeVisible();
  });

  it.each((["en", "it"] as const).flatMap(locale =>
    (["task_checks_plus_topic_v1", "task_checks_plus_topic_v2"] as const).map(method => ({ locale, method }))))(
    "explains saved and current task scoring methods in $locale ($method)", ({ locale, method }) => {
      const translate = createTranslator(locale);
      const summary = summarize({ scores: { final: 4.1, mode: "hybrid", dimensions: {
        task_fulfillment: { score: 3.7, confidence: "low", method },
      } } });
      render(<MemoryRouter><ReviewResult locale={locale} summary={summary} translate={translate} /></MemoryRouter>);
      fireEvent.click(screen.getByText(translate("review.result.how_calculated")));
      expect(screen.getByText(translate("review.result.dimension_method_task"))).toBeVisible();
      expect(screen.queryByText(translate("review.result.dimension_method_unknown"))).not.toBeInTheDocument();
      expect(translate("review.result.dimension_method_task").toLowerCase()).not.toMatch(/duration|durata/);
    },
  );

  it("does not infer a rules-only method from an unrecognized mode with a rubric score", () => {
    const summary = summarize({ scores: { final: 4.1, llm: 4.2, mode: "legacy_v0" } });
    render(<MemoryRouter><ReviewResult locale="en" summary={summary} translate={createTranslator("en")} /></MemoryRouter>);
    fireEvent.click(screen.getByText("How this estimate was calculated"));
    expect(screen.getByText("The scoring method was not reported for this result.")).toBeVisible();
    expect(screen.queryByText(/Only rule-based speech signals contributed/)).not.toBeInTheDocument();
  });

  it.each(["insufficient_speech", "content_unverified", "invalid_content", "assessable"])(
    "does not revive saved language praise or score progress for %s", (state) => {
      const report = { eligibility: { version: 1, state }, scores: { final: 3.5 },
        coaching: { coach_summary: "You spoke in the required language.", strengths: ["Verified Italian"] },
        progress_delta: { comparison_verified: true, previous_session_id: "older", score_delta: { final: 1 } },
      };
      const summary = summarize(report);
      render(<ReviewSummary locale="en" summary={summary} translate={createTranslator("en")} />);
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

  it("withholds fallback coaching for a wholly uncertain transcript", () => {
    const summary = summarize({ warnings: ["coaching_unavailable", "transcript_uncertain"],
      coaching: { coach_summary: "General tips", next_exercise: "Try a 30-second drill",
        next_attempt_instruction: "Repeat the full task for 90 seconds" },
    });
    render(<ReviewSummary locale="en" summary={summary} translate={createTranslator("en")} />);
    expect(screen.queryByTestId("review-general-practice-tips")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-transcript-uncertain")).toHaveTextContent("Listen to the recording");
    expect(screen.queryByTestId("review-next-attempt-instruction")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-next-exercise")).not.toBeInTheDocument();
  });

  it.each((["en", "it"] as const).flatMap(locale =>
    ["llm_invalid_schema", "paid_tutor_output_limit", "paid_tutor_invalid_answer",
      "paid_tutor_format_unsupported"].map(warning => ({ locale, warning }))))(
    "shows deterministic guidance after an unusable answer ($locale, $warning)", ({ locale, warning }) => {
    const summary = summarize({
      eligibility: { version: 1, state: "content_unverified" },
      input: { feedback_language: locale, expected_language: locale },
      warnings: [warning], rubric: null,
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
    render(<ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} />);
    expect(screen.getByTestId("review-general-practice-tips")).toBeVisible();
    expect(screen.getByTestId("review-coach-summary")).toHaveTextContent("Try a longer answer with more detail.");
    expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();
    expect(summary.generalPracticeTips).toBe(true);
  });

  it("leaves translated compact fallback in the current UI language", () => {
    const summary = summarize({ input: { feedback_language: "en", expected_language: "it" },
      warnings: ["coaching_unavailable"], coaching: {} });
    render(<ReviewSummary locale="fr" summary={summary} translate={createTranslator("fr")} />);
    expect(screen.getByText(createTranslator("fr")("review.compact_unavailable_summary"))).not.toHaveAttribute("lang");
    expect(screen.getByText(createTranslator("fr")("review.compact_unavailable_step", { duration: 90 }))).not.toHaveAttribute("lang");
  });

  it.each((["en", "it"] as const).flatMap(locale =>
    ["llm_invalid_schema", "llm_unavailable", "paid_tutor_output_limit", "paid_tutor_invalid_answer",
      "paid_tutor_format_unsupported"].map(warning => ({ locale, warning }))))(
    "shows safe legacy coaching beside an empty compact placeholder ($locale, $warning)", ({ locale, warning }) => {
      const summary = summarize({ input: { feedback_language: locale, expected_language: "en" },
        warnings: [warning], coaching: { coach_summary: "Rule-based practice tip.", next_focus: "Add one clear detail." } });
      expect(summary.compactReport?.summary).toBe("");
      expect(summary.coachSummary).toBe("Rule-based practice tip.");
      render(<ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} />);
      expect(screen.getByText("Rule-based practice tip.")).toBeVisible();
      expect(screen.getByText("Add one clear detail.")).toBeVisible();
      expect(screen.queryByText(createTranslator(locale)("review.compact_unavailable_summary"))).not.toBeInTheDocument();
      expect(screen.queryByTestId("ai-feedback-label")).not.toBeInTheDocument();
    });

  it.each(["en", "it"] as const)("uses a shorter %s fallback after context overflow", locale => {
    const summary = summarize({ input: { feedback_language: locale, expected_language: locale },
      warnings: ["coaching_unavailable", "llm_context_too_long"], coaching: {} });
    render(<ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} />);
    expect(screen.getByText(createTranslator(locale)("review.compact_context_too_long_step"))).toBeVisible();
    expect(screen.queryByText(createTranslator(locale)("review.compact_unavailable_step", {duration: 90}))).not.toBeInTheDocument();
  });

  it("preserves historical coaching without new optional instruction fields", () => {
    render(<ReviewSummary locale="en" summary={summarize({ coaching: { coach_summary: "Saved feedback" } })}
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
    render(<ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} />);
    expect(screen.getByTestId("review-style-suggestions")).toHaveTextContent("The trip was good → The trip was enjoyable");
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
    expect(screen.getByTestId("review-style-suggestions")).toHaveTextContent(locale === "en" ? "Optional wording suggestions" : "Suggerimenti facoltativi");
    expect(screen.getByTestId("review-recurring-grammar")).not.toHaveTextContent("The trip was good");
    expect(screen.getByTestId("review-priorities")).not.toHaveTextContent("The trip was good");
    expect(summary.payload.report).toEqual({ checks: eligibleChecks, ...report });
  });

  it("preserves old reports without adding an empty style section", () => {
    render(<ReviewSummary locale="en" summary={summarize({ rubric: { recurring_grammar_errors: [] } })} translate={createTranslator("en")} />);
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
      payload: { report: { checks: eligibleChecks, metrics: { duration_sec: 94, speaking_time_sec: 54 } } } });
    expect(summary.spokenDurationSec).toBe(54);
    expect(summary.recordedDurationSec).toBe(94);
  });

  it.each(["en", "it"] as const)("uses recorded length for old saved duration checks in %s", locale => {
    const translate = createTranslator(locale);
    for (const [duration, saved, passed] of [
      [31.4, false, true], [29, true, false], [null, false, false], [null, true, true],
    ] as const) {
      const summary = selectReviewSummary({ band: "3", reportId: "saved", scoreOverall: 3.5, summary: "", transcript: "",
        payload: { metrics: duration === null ? {} : { duration_sec: duration }, report: {
          checks: { ...eligibleChecks, duration_pass: saved }, scores: { final: 3.5 },
        } } });
      expect(summary.gates.duration_pass).toBe(passed);
      expect(summary.failedGates).toEqual(passed ? [] : ["duration_pass"]);
      const view = render(<ReviewSummary locale={locale} summary={summary} translate={translate} />);
      expect(screen.getByTestId("review-gate-duration")).toHaveAttribute("data-gate-state", passed ? "pass" : "fail");
      expect(screen.getByTestId("review-quality-summary")).toHaveTextContent(
        translate("review.quality_summary", { passed: passed ? 5 : 4, total: 5 }));
      view.unmount();
    }
    const partial = selectReviewSummary({ band: "3", reportId: "saved", scoreOverall: 3.5, summary: "", transcript: "",
      payload: { metrics: { wpm: 75 }, report: { metrics: { duration_sec: 31.4 },
        checks: { ...eligibleChecks, duration_pass: false }, scores: { final: 3.5 } } } });
    expect(partial.recordedDurationSec).toBe(31.4);
    expect(partial.gates.duration_pass).toBe(true);
    expect(partial.eligibilityState).toBe("assessable");
  });

  it.each(["en", "it"] as const)("shows spoken time out of recorded time in %s without a target failure", locale => {
    const summary = selectReviewSummary({ band: "3", reportId: "r", scoreOverall: 3.5, summary: "", transcript: "",
      payload: { metrics: { duration_sec: 94, speaking_time_sec: 54 }, report: {
        checks: eligibleChecks, input: { target_duration_sec: 90 }, scores: { final: 3.5 },
      } } });
    render(<ReviewSummary locale={locale} summary={summary} translate={createTranslator(locale)} />);
    expect(screen.getByTestId("review-summary")).toBeInTheDocument();
    expect(screen.getByTestId("review-gate-duration")).toHaveAttribute("data-gate-state", "pass");
    expect(screen.getByTestId("review-duration-explanation")).toHaveTextContent(locale === "en"
      ? "You spoke for 54 of 94 seconds." : "Hai parlato per 54 dei 94 secondi registrati.");
    expect(screen.getByTestId("review-duration-explanation")).not.toHaveTextContent("90");
  });

  it("omits the sentence when spoken time is unknown", () => {
    render(<ReviewSummary locale="en" summary={shortTake({ duration_sec: 29 }, {})} translate={translate} />);
    expect(screen.getByTestId("review-gate-duration")).toHaveTextContent("Duration: Failed");
    expect(screen.queryByTestId("review-duration-explanation")).not.toBeInTheDocument();
  });

  it("humanises an unmapped baseline metric key", () => {
    const summary = selectReviewSummary({ band: "", reportId: "r", scoreOverall: null, summary: "", transcript: "",
      payload: { metrics: { duration_sec: 120 }, report: { checks: eligibleChecks },
        baseline_comparison: { level: "B1", targets: { pause_ratio: { expected: "-", actual: 0.1 } } } } });
    render(<ReviewSummary locale="en" summary={summary} translate={translate} />);
    expect(screen.getByTestId("review-baseline-metric-pause_ratio")).toHaveTextContent("Pause ratio");
  });
});
