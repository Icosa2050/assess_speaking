import "@testing-library/jest-dom/vitest";

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { createQueryClient, queryKeys } from "@/lib/query/queryClient";

import { AppFrame } from "@/App";
import { createTranslator } from "@/lib/i18n";
import { formatTrendSummary, normalizeHistoryRecord, verifiedComparisonParentId } from "@/routes/HistoryRoute";
import { renderWithProviders } from "@/test/renderWithProviders";
import { draftAdapterFixture, savedDraftFixture } from "@/test/draftAdapterFixture";

vi.mock("@/lib/api/client", () => ({
  ApiClientError: class ApiClientError extends Error {},
  apiClient: {
    getSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getResumeSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getHistory: vi.fn(),
    getHistoryDetail: vi.fn(),
    getRuntime: vi.fn().mockResolvedValue({ configured: true, provider: "ollama_local", model: "llama3.2:3b", base_url: "http://localhost:11434", requires_api_key: false, has_api_key: false }),
    getRuntimeSettings: vi.fn().mockResolvedValue({ ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "conn-primary", connections: [] }),
    getDiagnostics: vi.fn().mockResolvedValue({ items: [] }),
    getReadiness: vi.fn().mockResolvedValue({ ready: true, checks: ["speech_recognition", "ai_tutor", "media_decoder", "storage"].map(key => ({ key, state: "available", blocking: true, reason: "available", detail_args: {} })) }),
    getWhisperModelStatus: vi.fn().mockResolvedValue({ available: true }),
  },
}));

import { apiClient } from "@/lib/api/client";

const mockedGetHistory = vi.mocked(apiClient.getHistory);
const mockedGetHistoryDetail = vi.mocked(apiClient.getHistoryDetail);

const validDraftState = {
  draft: {
    speakerId: "bern",
    learningLanguage: "it",
    learningLanguageLabel: "Italian",
    cefrLevel: "B2" as const,
    themeId: "trip-b2",
    themeLabel: "Holiday trip",
    taskFamily: "travel_narrative" as const,
    durationSec: 120 as const,
    promptId: "trip-b2",
    promptText: "Tell the story of a holiday trip.",
  },
  preferences: {
    activeConnectionId: "conn-primary",
    setupComplete: true,
  },
};

const historyRows = [
  {
    timestamp: "2026-04-20T09:00:00Z",
    session_id: "s1",
    speaker_id: "anna",
    learning_language: "it",
    theme: "Weekend trip",
    task_family: "travel_narrative",
    overall: 3.3,
    wpm: 95.9,
    report_path: "/tmp/s1.json",
    requires_human_review: false,
    duration_pass: true,
    topic_pass: true,
    language_pass: true,
    min_words_pass: true,
    top_priorities: ["More detail"],
    grammar_error_categories: ["preposition_choice"],
    coherence_issue_categories: ["missing_sequence_markers"],
    final_score: 3.6,
    band: "4",
  },
  {
    timestamp: "2026-04-21T09:00:00Z",
    session_id: "s2",
    speaker_id: "bern",
    learning_language: "it",
    theme: "Spring trip",
    task_family: "travel_narrative",
    overall: 3.7,
    wpm: 110.2,
    report_path: "/tmp/s2.json",
    requires_human_review: false,
    duration_pass: true,
    topic_pass: true,
    language_pass: true,
    min_words_pass: true,
    top_priorities: ["More detail", "Clearer ending"],
    grammar_error_categories: ["preposition_choice"],
    coherence_issue_categories: ["missing_sequence_markers"],
    final_score: 4.0,
    band: "4",
  },
  {
    timestamp: "2026-04-22T09:00:00Z",
    session_id: "s3",
    speaker_id: "bern",
    learning_language: "en",
    theme: "Remote work",
    task_family: "opinion_monologue",
    overall: 3.2,
    wpm: 118.0,
    report_path: "/tmp/s3.json",
    requires_human_review: true,
    duration_pass: true,
    topic_pass: false,
    language_pass: true,
    min_words_pass: true,
    top_priorities: ["Stay on topic"],
    grammar_error_categories: ["verb_tense"],
    coherence_issue_categories: ["weak_closing"],
    final_score: 3.7,
    band: "4",
  },
  {
    timestamp: "2026-04-23T09:00:00Z",
    session_id: "s4",
    speaker_id: "bern",
    learning_language: "it",
    theme: "Holiday return",
    task_family: "travel_narrative",
    overall: 4.0,
    wpm: 132.0,
    report_path: "/tmp/s4.json",
    requires_human_review: false,
    duration_pass: true,
    topic_pass: true,
    language_pass: true,
    min_words_pass: true,
    top_priorities: ["More precision"],
    grammar_error_categories: ["article_choice"],
    coherence_issue_categories: ["weak_closing"],
    final_score: 4.2,
    band: "5",
  },
];

it("marks a locally transcribed handoff take without claiming its answer is stored", () => {
  const record = normalizeHistoryRecord({ ...historyRows[0], feedback_mode: "chatgpt_handoff" }, "en", createTranslator("en"));
  expect(record.statusLabel).toBe("Practice saved, no Tutor feedback");
  const review = normalizeHistoryRecord({ ...historyRows[0], feedback_mode: "chatgpt_handoff", requires_human_review: true }, "en", createTranslator("en"));
  expect(review.statusLabel).toContain("Practice saved, no Tutor feedback");
  expect(review.statusLabel).toContain(createTranslator("en")("review.status_short_review"));
});

it.each(["en", "it"] as const)("does not label a saved %s take unstable for the retired speaking ratio", locale => {
  const record = normalizeHistoryRecord({ ...historyRows[0], duration_sec: 31.4, duration_pass: false }, locale, createTranslator(locale));
  expect(record.statusLabel).toBe(createTranslator(locale)("review.status_short_done"));
  const short = normalizeHistoryRecord({ ...historyRows[0], duration_sec: 29, duration_pass: true }, locale, createTranslator(locale));
  expect(short.statusLabel).toBe(createTranslator(locale)("review.status_short_unstable"));
  const unknown = normalizeHistoryRecord({ ...historyRows[0], duration_sec: undefined, duration_pass: false }, locale, createTranslator(locale));
  expect(unknown.statusLabel).toBe(createTranslator(locale)("review.status_short_unstable"));
});

const detailPayload = (sessionId: string, options: { review?: boolean; topicPass?: boolean } = {}) => ({
  meta: {
    label: `Label ${sessionId}`,
    learning_language: sessionId === "s3" ? "en" : "it",
  },
  notes: `Notes for ${sessionId}`,
  transcript_full: `Transcript for ${sessionId}`,
  metrics: { duration_sec: 120 },
  report: {
    session_id: sessionId,
    input: {
      expected_language: sessionId === "s3" ? "en" : "it",
    },
    scores: {
      final: sessionId === "s4" ? 4.2 : sessionId === "s2" ? 4.0 : 3.7,
      band: sessionId === "s4" ? "5" : "4",
      mode: "hybrid",
      llm: sessionId === "s4" ? 4.1 : 3.8,
      deterministic: sessionId === "s4" ? 4.0 : 3.7,
    },
    checks: {
      language_pass: true,
      topic_pass: options.topicPass ?? true,
      content_validity_pass: true,
      duration_pass: true,
      min_words_pass: true,
    },
    coaching: {
      coach_summary: `Coach summary for ${sessionId}`,
      strengths: ["Strong opening"],
      top_3_priorities: ["Add one more concrete detail"],
      next_focus: "Sharpen the structure.",
      next_exercise: "Repeat the story in two minutes.",
    },
    warnings: options.review ? ["llm_invalid_schema"] : [],
    requires_human_review: Boolean(options.review),
    rubric: {
      recurring_grammar_errors: [{ type: "verb_tense" }],
      coherence_issues: [{ type: "weak_closing" }],
    },
    progress_delta: {
      score_delta: {
        final: 0.2,
        overall: 0.1,
        wpm: 4.2,
      },
      previous_session_id: "prev-1",
      new_priorities: ["Add detail"],
    },
  },
});

describe("History route", () => {
  it.each(["en", "it"] as const)("keeps mixed Tutor fixes in saved detail without a false unavailable summary in %s", async locale => {
    const saved = detailPayload("s4");
    const tutor = { summary: "The ghost phrase needs work.", retry_task: "Repeat the ghost phrase.", level_comment: "Clear effort.",
      priorities: [], errors: [
        { quote: "I go", correction: "I went", rule: "Use past tense.", category: "tense_aspect", certainty: "sure", asr_artifact: false, listen_to_check: false },
        { quote: "ghost phrase", correction: "invented", rule: "Check the audio.", category: "word_order", certainty: "possible_asr_artifact", asr_artifact: false, listen_to_check: true },
      ] };
    mockedGetHistory.mockResolvedValue({ items: [historyRows[3]] });
    mockedGetHistoryDetail.mockResolvedValue({ payload: { ...saved, report: { ...saved.report, tutor,
      coaching: { summary: tutor.summary, next_step: tutor.retry_task, practice_language: "it", feedback_language: locale,
        fixes: [{ you_said: "I go", better: "I went", why: "Use past tense." }] },
    } } });
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale, appState: validDraftState });
    expect(await screen.findByTestId("history-detail-panel")).toBeVisible();
    expect(screen.queryByTestId("history-detail-digest-coach-summary")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("history-detail-full-report-summary"));
    expect(screen.getByTestId("review-tutor-errors")).toHaveTextContent("I went");
    expect(screen.getByTestId("history-detail-panel")).not.toHaveTextContent(createTranslator(locale)("review.compact_unavailable_summary"));
  });
  it("starts another learner's retry without restoring the active learner's take", async () => {
    const alex = savedDraftFixture("Alex");
    const adapter = draftAdapterFixture([alex]);
    const practice = { version: 1, goal: "B2", prompt_id: "trip", prompt_text: "Tell a trip story", retry_of_session_id: "",
      target_duration_sec: 120, scoring_version: "v1", scoring_mode: "hybrid" as const, analysis_signature: "settings-v1",
      provider: "ollama", model: "model", whisper_model: "large-v3-turbo", asr_provider: "faster_whisper", dry_run: false };
    mockedGetHistory.mockResolvedValue({ items: [{ ...historyRows[0], practice }] });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await screen.findByTestId("speak.recording_panel", {}, { timeout: 5_000 });
    fireEvent.click(screen.getByRole("link", { name: "Progress" }));
    fireEvent.click(await screen.findByTestId("practice-retry"));
    await waitFor(() => expect(store.getState().draft.speakerId).toBe("anna"));
    expect(await screen.findByTestId("speak.recording_panel", {}, { timeout: 5_000 })).toBeVisible();
    expect(screen.queryByText("Saved on this Mac.")).not.toBeInTheDocument();
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(adapter.saveSetup).toHaveBeenCalledWith(expect.objectContaining({ speakerId: "anna" }), undefined);
  });
  it("accepts only an explicitly verified report parent ID", () => {
    const payload = (verified: boolean | undefined) => ({ report: { progress_delta: {
      ...(verified === undefined ? {} : { comparison_verified: verified }), previous_session_id: "s1",
    } } });
    expect(verifiedComparisonParentId(payload(true))).toBe("s1");
    expect(verifiedComparisonParentId(payload(false))).toBeNull();
    expect(verifiedComparisonParentId(payload(undefined))).toBeNull();
    expect(verifiedComparisonParentId({ report: { progress_delta: { comparison_verified: true, previous_session_id: {} } } })).toBeNull();
  });
  it("formats score and pace trend summaries for the UI locale", () => {
    const translate = createTranslator("de");

    expect(formatTrendSummary([4, 4.2], "de", translate)).toBe("4,0 bis 4,2");
    expect(formatTrendSummary([110.2, 132], "de", translate)).toBe("110,2 bis 132,0");
    expect(formatTrendSummary([], "de", translate)).toBe("");
  });

  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.removeItem("assess-speaking.first-take-recorded");
    mockedGetHistory.mockResolvedValue({ items: historyRows });
    mockedGetHistoryDetail.mockImplementation(async (sessionId: string) => ({
      payload: detailPayload(sessionId, {
        review: sessionId === "s3",
        topicPass: sessionId !== "s3",
      }),
    }));
  });

  it.each((["en", "it"] as const).flatMap(locale =>
    (["ai", "practice", "rules"] as const).map(kind => ({ locale, kind }))))(
    "shows the AI label only for model feedback in saved $kind results ($locale)", async ({ locale, kind }) => {
      const payload = detailPayload("s4");
      const report = { ...payload.report,
        input: { ...payload.report.input, provider: kind === "practice" ? "chatgpt_handoff" : "openrouter" },
        warnings: kind === "practice" ? ["llm_skipped_manual_handoff"] : kind === "rules" ? ["llm_invalid_schema"] : [],
        rubric: kind === "ai" ? payload.report.rubric : null,
        scores: { ...payload.report.scores, llm: kind === "ai" ? 4.1 : null },
      };
      mockedGetHistory.mockResolvedValue({ items: [historyRows[3]] });
      mockedGetHistoryDetail.mockResolvedValue({ payload: { ...payload, report } });
      vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue({ ui_locale: locale, whisper_model: "large-v3-turbo",
        active_connection_id: "conn-primary", connections: [] });
      renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale, appState: validDraftState });
      await screen.findByTestId("history-detail-panel");
      if (kind === "ai") {
        expect(await screen.findByTestId("history-ai-feedback-label")).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
      } else {
        await waitFor(() => expect(screen.getByTestId("history-detail-digest-coach-summary")).toHaveTextContent("Coach summary for s4"));
        expect(screen.queryByTestId("history-ai-feedback-label")).not.toBeInTheDocument();
      }
      fireEvent.click(screen.getByTestId("history-detail-full-report-summary"));
      expect(Boolean(within(screen.getByTestId("history-detail-full-report")).queryByTestId("ai-feedback-label"))).toBe(kind === "ai");
    },
  );

  it.each(["en", "it"] as const)("labels an accepted AI score without coaching text in History (%s)", async locale => {
    const payload = detailPayload("s4");
    mockedGetHistory.mockResolvedValue({ items: [historyRows[3]] });
    mockedGetHistoryDetail.mockResolvedValue({ payload: { ...payload, report: { ...payload.report,
      coaching: {}, rubric: null,
    } } });
    vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue({ ui_locale: locale, whisper_model: "large-v3-turbo",
      active_connection_id: "conn-primary", connections: [] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale, appState: validDraftState });
    expect(await screen.findByTestId("history-detail-digest-score")).toHaveTextContent("4");
    expect(screen.getByTestId("history-ai-feedback-label")).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
  });

  it("shows the localized empty state when there are no saved rows", async () => {
    mockedGetHistory.mockResolvedValueOnce({ items: [] });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/history"],
      locale: "en",
      appState: validDraftState,
    });

    expect(await screen.findByTestId("history-empty")).toBeVisible();
    expect(screen.getByText("Your practice history starts here.")).toBeVisible();
    expect(screen.getByText("Each completed speaking session adds a saved result to this page.")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Start your first session" }));

    expect(await screen.findByRole("heading", { name: "Set up today's speaking practice" })).toBeVisible();
  });

  it("keeps the saved grade and explains missing coaching in history", async () => {
    const saved = detailPayload("s4");
    saved.report.scores.final = 3.1;
    saved.report.warnings = ["coaching_unavailable"];
    saved.report.coaching = { coach_summary: "", strengths: [], top_3_priorities: [],
      next_focus: "", next_exercise: "" };
    mockedGetHistory.mockResolvedValue({ items: [{ ...historyRows[3], final_score: 3.1 }] });
    mockedGetHistoryDetail.mockResolvedValue({ payload: saved });
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale: "en", appState: validDraftState });
    expect(await screen.findByTestId("history-detail-digest-score")).toHaveTextContent("3.1");
    expect(screen.getByTestId("history-attempt-card-s4")).toHaveTextContent("3.1");
    expect(screen.getByTestId("history-coaching-unavailable")).toHaveTextContent(
      createTranslator("en")("review.coaching_unavailable_completed"));
    fireEvent.click(screen.getByTestId("history-detail-full-report-summary"));
    expect(screen.getByTestId("review-general-practice-tips")).toHaveTextContent(
      createTranslator("en")("review.coaching_unavailable_completed"));
    expect(screen.queryByText("The next-step recommendation will appear after assessment.")).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("shows %s context advice in retained history", async locale => {
    const saved = detailPayload("s4");
    saved.report.warnings = ["coaching_unavailable", "llm_context_too_long"];
    saved.report.input = {...saved.report.input, feedback_language: locale} as typeof saved.report.input;
    saved.report.coaching = {coach_summary: "", strengths: [], top_3_priorities: [], next_focus: "", next_exercise: ""};
    mockedGetHistory.mockResolvedValue({items: [historyRows[3]]});
    mockedGetHistoryDetail.mockResolvedValue({payload: saved});
    renderWithProviders(<AppFrame />, {initialEntries: ["/history"], locale, appState: validDraftState});
    expect(await screen.findByTestId("review-warnings")).toHaveTextContent(
      createTranslator(locale)("review.warning_codes.llm_context_too_long"));
    expect(screen.getByTestId("review-record-again")).toHaveTextContent(createTranslator(locale)("review.record_again"));
    expect(screen.getByTestId("history-detail-panel")).toBeVisible();
    fireEvent.click(screen.getByTestId("history-detail-full-report-summary"));
    expect(screen.getByText(createTranslator(locale)("review.compact_context_too_long_step"))).toBeVisible();
  });

  it("shows a first-take milestone without a scored history row", async () => {
    mockedGetHistory.mockResolvedValueOnce({ items: [] });
    const { rerender } = renderWithProviders(<></>, { initialEntries: ["/history"], locale: "en" });
    window.localStorage.setItem("assess-speaking.first-take-recorded", "1");
    rerender(<AppFrame />);

    expect(await screen.findByTestId("history-empty")).toBeVisible();
    expect(screen.getByText("First take recorded on this Mac")).toBeVisible();
    expect(screen.getByText(/A score is not available here/)).toBeVisible();
    expect(screen.getByRole("link", { name: "Try another take" })).toHaveAttribute("href", "/session-setup");
    expect(screen.queryByRole("button", { name: "Start your first session" })).not.toBeInTheDocument();
  });

  it("does not keep the first-take banner above saved results", async () => {
    const { rerender } = renderWithProviders(<></>, { initialEntries: ["/history"], locale: "en" });
    window.localStorage.setItem("assess-speaking.first-take-recorded", "1");
    rerender(<AppFrame />);

    expect(await screen.findByTestId("history-route")).toBeVisible();
    expect(screen.queryByText("First take recorded on this Mac")).not.toBeInTheDocument();
  });

  it.each([[1, "First take recorded on this Mac"], [2, "Practice recorded without a score"]])("labels %i saved unscored take(s) accurately", async (count, title) => {
    mockedGetHistory.mockResolvedValueOnce({ items: historyRows.slice(0, count).map(row => ({ ...row, final_score: null, overall: null })) });
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale: "en", appState: validDraftState });
    expect(await screen.findByTestId("history-route")).toBeVisible();
    expect(await screen.findByText(title)).toBeVisible();
    expect(screen.getByTestId("history-attempts-list")).toBeVisible();
  });

  it.each([false, undefined])("withholds a score delta when report verification is %s", async verified => {
    const practice = { version: 1, goal: "B2", prompt_id: "trip", prompt_text: "Tell a trip story", retry_of_session_id: "",
      target_duration_sec: 120, scoring_version: "v1", scoring_mode: "hybrid" as const, analysis_signature: "settings-v1",
      provider: "ollama", model: "model", whisper_model: "large-v3-turbo", asr_provider: "faster_whisper", dry_run: false };
    mockedGetHistory.mockResolvedValueOnce({ items: [
      { ...historyRows[0], speaker_id: "bern", practice },
      { ...historyRows[1], practice },
    ] });
    const report = detailPayload("s2");
    mockedGetHistoryDetail.mockResolvedValue({ payload: { ...report, report: { ...report.report,
      progress_delta: { ...report.report.progress_delta, previous_session_id: "s1",
        ...(verified === undefined ? {} : { comparison_verified: verified }) },
    } } });
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale: "en", appState: validDraftState });
    await waitFor(() => expect(screen.getByTestId("practice-comparison")).toHaveTextContent("Earlier take is not verified"));
    expect(screen.queryByText(/Score change from verified previous take/)).not.toBeInTheDocument();
    expect(within(screen.getByTestId("practice-chart-table")).getAllByRole("row")).toHaveLength(3);
  });

  it("shows all languages on refresh and preserves an explicit filter", async () => {
    const queryClient = createQueryClient();
    queryClient.setQueryData(queryKeys.history, { items: historyRows.filter(row => row.learning_language === "en") });
    await queryClient.invalidateQueries({ queryKey: queryKeys.history });
    let finish!: (value: { items: typeof historyRows }) => void;
    mockedGetHistory.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/history"], locale: "en", appState: validDraftState, queryClient,
    });
    await waitFor(() => expect(mockedGetHistory).toHaveBeenCalled());
    expect(mockedGetHistoryDetail).not.toHaveBeenCalled();
    await act(async () => finish({ items: historyRows }));
    await waitFor(() => expect(mockedGetHistoryDetail).toHaveBeenCalledWith("s4"));
    await waitFor(() => expect(screen.getByTestId("history-language-filter")).toHaveValue("__all__"));
    // Explicit filtering must survive subsequent refreshes.
    fireEvent.change(screen.getByTestId("history-language-filter"), { target: { value: "it" } });
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.history }); });
    expect(screen.getByTestId("history-language-filter")).toHaveValue("it");
  });

  it("shows every saved review first and allows explicit learner and language filters", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/history"],
      locale: "en",
      appState: validDraftState,
    });

    await screen.findByTestId("history-attempts-list");
    expect(screen.getByTestId("history-language-filter")).toHaveValue("__all__");
    expect(screen.getByTestId("history-speaker-filter")).toHaveValue("");
    expect(within(screen.getByTestId("history-attempts-list")).getAllByRole("listitem")).toHaveLength(4);
    expect(screen.getByTestId("history-attempt-card-s1")).toHaveTextContent("anna");
    expect(screen.getByTestId("history-attempt-card-s3")).toHaveTextContent("English");
    fireEvent.change(screen.getByTestId("history-speaker-filter"), { target: { value: "bern" } });
    fireEvent.change(screen.getByTestId("history-language-filter"), { target: { value: "it" } });
    expect(screen.getByTestId("history-scope-caption")).toHaveTextContent(
      "Saved attempts for bern in Italian: 2.",
    );
    expect(screen.getByTestId("practice-progress")).toHaveTextContent("Attempts: 2");
    expect(screen.getByTestId("practice-legacy")).toBeVisible();
    expect(screen.getByTestId("practice-comparison")).toHaveTextContent("No earlier comparable attempt");
    expect(screen.queryByRole("img", { name: "Overall performance" })).not.toBeInTheDocument();
    expect(screen.getByTestId("history-attempt-card-s4")).toBeVisible();
    expect(screen.queryByTestId("history-attempt-card-s3")).not.toBeInTheDocument();
    expect(screen.getByTestId("history-attempts-list")).toBeVisible();
    expect(screen.getByTestId("history-attempt-card-s4")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("history-attempt-card-s4")).toHaveTextContent("Holiday return");
    expect(screen.getByTestId("history-attempt-card-s4")).toHaveTextContent("Score 4.2");
    expect(screen.getByTestId("history-attempt-card-s4")).toHaveAccessibleName(/Score 4\.2.*Done/);
    expect(screen.getByTestId("history-attempt-card-s4")).toHaveTextContent("Done");
    expect(screen.getByTestId("history-attempt-card-s2")).toHaveTextContent("Spring trip");
  });

  it("opens a saved German attempt after German is hidden from practice choices", async () => {
    mockedGetHistory.mockResolvedValueOnce({ items: [
      { ...historyRows[0], session_id: "german-1", learning_language: "de", theme: "Meine letzte Reise ins Ausland", report_path: "/tmp/german-1.json" },
    ] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale: "en", appState: validDraftState });

    expect(await screen.findByTestId("history-attempt-card-german-1")).toHaveTextContent("German");
    expect(screen.getByTestId("history-language-filter")).toHaveTextContent("German");
    await waitFor(() => expect(mockedGetHistoryDetail).toHaveBeenCalledWith("german-1"));
    expect(await screen.findByTestId("history-detail-caption")).toHaveTextContent("Showing saved report german-1");
  });

  it("keeps filters available when nothing matches and can restore the complete list", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale: "en", appState: validDraftState });
    await screen.findByTestId("history-attempts-list");
    fireEvent.change(screen.getByTestId("history-speaker-filter"), { target: { value: "anna" } });
    fireEvent.change(screen.getByTestId("history-language-filter"), { target: { value: "en" } });
    expect(screen.getByTestId("history-empty-filtered")).toBeVisible();
    expect(screen.getByTestId("history-speaker-filter")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(within(screen.getByTestId("history-attempts-list")).getAllByRole("listitem")).toHaveLength(4);
    expect(await screen.findByTestId("history-detail-panel")).toBeVisible();
  });

  it("does not pull other learners or languages into the journal through blank legacy IDs", async () => {
    mockedGetHistory.mockResolvedValueOnce({ items: [
      { ...historyRows[0], session_id: "", speaker_id: "bern", learning_language: "it", report_path: "" },
      { ...historyRows[0], session_id: "", speaker_id: "anna", learning_language: "it", report_path: "" },
      { ...historyRows[0], session_id: "", speaker_id: "bern", learning_language: "en", report_path: "" },
    ] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale: "en", appState: validDraftState });
    await screen.findByTestId("history-attempts-list");
    fireEvent.change(screen.getByTestId("history-speaker-filter"), { target: { value: "bern" } });
    fireEvent.change(screen.getByTestId("history-language-filter"), { target: { value: "it" } });
    expect(screen.getByTestId("practice-progress")).toHaveTextContent("Attempts: 1");
    expect(mockedGetHistoryDetail).not.toHaveBeenCalled();
  });

  it("explains an unavailable retry parent without calling it a first attempt", async () => {
    mockedGetHistory.mockResolvedValueOnce({ items: [{ ...historyRows[3], practice: {
      version: 1, goal: "B2", prompt_id: "travel", prompt_text: "Describe your trip", retry_of_session_id: "missing",
      target_duration_sec: 120, scoring_version: "scorer-v1", scoring_mode: "hybrid", analysis_signature: "v1",
      provider: "ollama", model: "model", asr_provider: "faster_whisper", whisper_model: "large-v3-turbo", dry_run: false,
    } }] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/history"], locale: "en", appState: validDraftState });
    await waitFor(() => expect(screen.getByTestId("practice-comparison")).toHaveTextContent("This retry has a saved parent"));
    expect(screen.getByTestId("practice-comparison")).not.toHaveTextContent("No earlier comparable attempt");
    expect(within(screen.getByRole("img", { name: "Overall performance" })).getByText("5", { exact: true })).toBeInTheDocument();
  });

  it("opens the most recent saved detail and lets the learner jump to another attempt", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/history"],
      locale: "en",
      appState: validDraftState,
    });

    expect(await screen.findByTestId("history-detail-panel")).toBeVisible();
    expect(screen.getByTestId("history-detail-caption")).toHaveTextContent("Showing saved report s4");
    expect(screen.getByTestId("history-detail-digest")).toHaveTextContent("Attempt summary");
    expect(screen.getByTestId("history-detail-digest")).toHaveTextContent("4.2");
    expect(screen.getByTestId("history-detail-digest")).toHaveTextContent("Coach summary for s4");
    expect(screen.getByTestId("history-ai-feedback-label")).toHaveTextContent("AI-generated feedback. It can be wrong.");
    expect(screen.getByTestId("history-detail-digest")).toHaveTextContent("Strong opening");
    expect(screen.getByTestId("history-detail-digest")).toHaveTextContent("Add one more concrete detail");
    expect(screen.getByTestId("history-detail-digest")).toHaveTextContent("Sharpen the structure.");
    expect(screen.queryByTestId("review-warnings")).not.toBeInTheDocument();
    const fullReport = screen.getByTestId("history-detail-full-report");
    expect(fullReport).not.toHaveAttribute("open");
    expect(screen.getByTestId("history-detail-full-report-summary")).toHaveTextContent("Show full breakdown");

    fireEvent.click(screen.getByTestId("history-detail-full-report-summary"));

    expect(fullReport).toHaveAttribute("open");
    expect(screen.getByTestId("review-summary")).toBeVisible();

    fireEvent.click(screen.getByTestId("history-attempt-card-s2"));

    await waitFor(() => {
      expect(screen.getByTestId("history-detail-caption")).toHaveTextContent("Showing saved report s2");
      expect(screen.getByTestId("history-attempt-card-s2")).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByTestId("history-detail-digest")).toHaveTextContent("Coach summary for s2");
    });

    fireEvent.click(screen.getByTestId("history-attempt-card-s4"));

    await waitFor(() => {
      expect(screen.getByTestId("history-detail-caption")).toHaveTextContent("Showing saved report s4");
      expect(screen.getByTestId("history-attempt-card-s4")).toHaveAttribute("aria-pressed", "true");
    });

    fireEvent.click(screen.getByTestId("history-attempt-card-s2"));

    await waitFor(() => {
      expect(screen.getByTestId("history-detail-caption")).toHaveTextContent("Showing saved report s2");
      expect(screen.getByTestId("history-detail-digest")).toHaveTextContent("Coach summary for s2");
    });
  });

  it("resets the opened detail when the learner switches to another filtered language", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/history"],
      locale: "en",
      appState: validDraftState,
    });

    expect(await screen.findByTestId("history-detail-digest-coach-summary")).toHaveTextContent(
      "Coach summary for s4",
    );

    fireEvent.change(screen.getByTestId("history-language-filter"), {
      target: { value: "en" },
    });

    await waitFor(() => {
      expect(screen.getByTestId("practice-progress")).toHaveTextContent("Attempts: 1");
      expect(screen.getByTestId("practice-progress")).toHaveTextContent("Stay on topic");
    });
    await waitFor(() => {
      expect(screen.getByTestId("history-detail-caption")).toHaveTextContent("Showing saved report s3");
    });
    // The saved English attempt failed its topic check, so its legacy coaching
    // cannot be presented as assessable feedback after the filter switches.
    expect(screen.queryByTestId("history-detail-digest-coach-summary")).not.toBeInTheDocument();
    expect(screen.getByTestId("history-detail-digest-priority")).not.toHaveTextContent("Add one more concrete detail");
    expect(screen.getByTestId("history-detail-digest-next-focus")).not.toHaveTextContent("Sharpen the structure");
    expect(screen.getByTestId("history-detail-digest-next-exercise")).not.toHaveTextContent("Repeat the story");
    expect(screen.getByTestId("review-requires-human-review")).toBeVisible();
  });

  it("shows the localized detail error when a saved report cannot be loaded", async () => {
    mockedGetHistoryDetail.mockRejectedValue(
      Object.assign(new Error("missing"), {
        responseStatus: 404,
      }),
    );

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/history"],
      locale: "en",
      appState: validDraftState,
    });

    expect(await screen.findByTestId("history-detail-error")).toBeVisible();
    expect(screen.getByText("The saved report for this attempt could not be loaded.")).toBeVisible();
  });
});
