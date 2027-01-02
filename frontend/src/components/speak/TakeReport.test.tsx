import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { apiClient } from "@/lib/api/client";
import type { SessionDraft } from "@/lib/state/sessionDraft";
import { renderWithProviders } from "@/test/renderWithProviders";
import { FeedbackProvider, TakeFeedback } from "./TakeFeedback";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });
const ready = { status: "ready", text: "A trip to Rome" } as const;
const page = () => <FeedbackProvider>
  <TakeFeedback id="test" setup={{ learningLanguage: "en" } as SessionDraft} />
</FeedbackProvider>;

it.each(["no errors", "doubtful", "unreliable", "legacy", "confirmed"])(
  "opens saved feedback with %s evidence, without inventing a correction", async kind => {
    const tutor = { summary: "Clear story", retry_task: "Speak again", priorities: [], level_comment: "",
      errors: kind === "no errors" ? [] : [{ quote: "I goes", correction: "I go", category: "grammar",
        rule: "Use the base form.", asr_artifact: false, certainty: kind === "doubtful" ? "maybe" : "sure" }] };
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "completed", report_id: "one" });
    vi.spyOn(apiClient, "getHistoryDetail").mockResolvedValue({ payload: { metrics: { duration_sec: 65 }, report: {
      checks: { language_pass: true, min_words_pass: true, content_validity_pass: true },
      warnings: kind === "unreliable" ? ["transcript_uncertain"] : [],
      ...(kind === "legacy" ? { coaching: { coach_summary: "Old summary", next_focus: "Old goal" } } : { tutor }),
    } } });
    renderWithProviders(page());
    fireEvent.click(await screen.findByTestId("take.open"));
    expect(await screen.findByTestId("take.report")).toHaveFocus();
    await screen.findByTestId("take.details");
    expect(screen.queryByTestId("take.score")).toBeNull();
    if (kind === "confirmed") {
      expect(screen.getByTestId("take.fix")).toHaveTextContent("Use the base form.");
      expect(screen.getByTestId("take.nextStep")).toHaveTextContent("Speak again");
      expect(screen.getByTestId("history-ai-feedback-label")).toBeVisible();
    } else {
      expect(screen.queryByTestId("take.fix")).toBeNull();
      expect(screen.queryByText("I go")).toBeNull();
    }
    if (kind === "legacy") {
      expect(screen.getByText("Old summary")).toBeVisible();
      expect(screen.getByTestId("take.nextStep")).toHaveTextContent("Old goal");
    }
    if (kind === "doubtful") expect(screen.getByText("Listen and check")).toBeVisible();
    if (kind === "unreliable") expect(screen.getByText(/The transcription may contain/)).toBeVisible();
    expect(!!screen.queryByText(/No errors found/)).toBe(kind === "no errors");
  });

async function openReport(report: Record<string, unknown>, duration = 65, provider?: string, locale: "en" | "it" = "en") {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "completed", report_id: "one" });
  vi.spyOn(apiClient, "getHistoryDetail").mockResolvedValue({ payload: { metrics: { duration_sec: duration }, meta: { provider }, report } });
  renderWithProviders(page(), { locale });
  fireEvent.click(await screen.findByTestId("take.open"));
  await screen.findByTestId("take.details");
}
const checks = { language_pass: true, min_words_pass: true, content_validity_pass: true, topic_pass: true };
for (const locale of ["en", "it"] as const) {
  it.each([true, false])(locale + " marks only saved next steps with the report language (saved=%s)", async saved => {
    const language = locale === "it" ? "en" : "it";
    const next = language === "en" ? "Try again" : "Riprova";
    await openReport({ checks, scores: { final: 3 }, input: { feedback_language: language },
      ...(saved ? { coaching: { summary: "OK", next_step: next, practice_language: "en", feedback_language: language } }
        : { warnings: ["llm_unavailable"] }) }, 65, undefined, locale);
    const text = screen.getByTestId("take.nextStep").querySelector("p");
    expect(text).toHaveTextContent(saved ? next : /90/);
    expect(text?.getAttribute("lang")).toBe(saved ? language : null);
  });
}

it.each([
  ["language_pass", "Language"], ["topic_pass", "Theme"], ["content_validity_pass", "Content validity"],
  ["duration_pass", "Duration"], ["min_words_pass", "Word count"],
])("explains %s once and offers another recording", async (gate, name) => {
  await openReport({ checks: { ...checks, [gate]: false } }, gate === "duration_pass" ? 29.9 : 65);
  expect(screen.getByTestId("review-failed-gate-item-0")).toHaveTextContent(name);
  expect(screen.getByRole("button", { name: "Record again" })).toBeVisible();
  expect(screen.getByTestId("take.details").parentElement).not.toHaveTextContent(name);
});

it.each([["en", true], ["it", true], ["en", false], ["it", false]] as const)(
  "offers another recording for failed or uncertain speech (%s, failed check %s)", async (locale, failed) => {
    const tutor = { summary: "", retry_task: "", errors: [], priorities: [], level_comment: "" };
    await openReport({ checks: { ...checks, language_pass: !failed }, tutor,
      warnings: failed ? [] : ["transcript_uncertain"] }, 65, undefined, locale);
    expect(screen.queryByText(/No errors found|Nessun errore trovato/)).toBeNull();
    const reason = failed ? screen.getByTestId("review-failed-gate-item-0")
      : screen.getByText(/The transcription may contain|La trascrizione può contenere/);
    const retry = screen.getByRole("button", { name: locale === "it" ? "Registra di nuovo" : "Record again" });
    expect(reason.compareDocumentPosition(retry) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

it.each(["llm_unavailable", "llm_context_too_long", "coaching_unavailable"])("labels %s advice before the step", async warning => {
  await openReport({ checks, warnings: [warning], scores: { final: 3 } });
  const label = screen.getByText(warning === "coaching_unavailable" ? /Personal feedback could not/ : /General practice tips/);
  const step = screen.getByTestId("take.nextStep");
  expect(label.compareDocumentPosition(step) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(step).toHaveTextContent(warning === "llm_context_too_long" ? "shorter answer" : "90-second retry");
  if (warning === "coaching_unavailable") expect(screen.queryByTestId("review-warnings")).toBeNull();
});

it.each([true, false])("keeps safe practice sentences and level in a saved report (offline=%s)", async offline => {
  await openReport({ checks, input: { analysis_local: offline }, tutor: {
    summary: "Good", retry_task: "Try it", level_comment: "B1 example", errors: [
      { quote: "I goes", correction: "I go", certainty: "maybe" } ],
    priorities: [{ pattern: "Past", explanation: "Use went", practice: ["I went out.", "I goes home."] }],
  } });
  fireEvent.click(screen.getByText("Your practice priorities"));
  expect(screen.getByText("I went out.")).toBeVisible();
  expect(screen.queryByText("I goes home.")).toBeNull();
  expect(!!screen.queryByText(/Use went/)).toBe(!offline);
  fireEvent.click(screen.getByTestId("take.details"));
  expect(screen.getByText(/B1 example/)).toBeVisible();
});

it("keeps older priorities and the hand-off note in details", async () => {
  await openReport({ checks, coaching: { top_3_priorities: ["Slow down"] } }, 60, "chatgpt_handoff");
  fireEvent.click(screen.getByTestId("take.details"));
  expect(screen.getByText("Slow down")).toBeVisible();
  expect(screen.getByTestId("history-chatgpt-handoff")).toBeVisible();
});

it("keeps strengths from an older report without inventing priorities", async () => {
  await openReport({ checks, coaching: { strengths: ["Clear timing"] } });
  fireEvent.click(screen.getByTestId("take.details"));
  expect(screen.getByText("Clear timing")).toBeVisible();
  expect(screen.queryByText("Top priorities")).toBeNull();
});

it.each(["en", "it"] as const)("shows estimates only for a reliable transcript (%s)", async locale => {
  const tutor = { summary: "Clear story", retry_task: "Speak again", priorities: [], level_comment: "",
    errors: [{ quote: "I goes", correction: "I go", category: "grammar", rule: "", certainty: "maybe" }] };
  const report = { checks, tutor, scores: { final: 3, deterministic: 3, llm: 3, band: "B2" } };
  await openReport(report, 65, undefined, locale);
  expect(screen.getByTestId("take.score")).toHaveTextContent("3");
  expect(screen.getByText(locale === "it" ? "Ascolta e verifica" : "Listen and check")).toBeVisible();
  expect(screen.queryByTestId("take.fix")).toBeNull();
  cleanup();
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ ...ready, uncertain: true });
  renderWithProviders(page(), { locale });
  fireEvent.click(await screen.findByTestId("take.open"));
  fireEvent.click(await screen.findByTestId("take.details"));
  expect(screen.queryByTestId("take.score")).toBeNull();
  expect(screen.queryByText(/B2|3[.,]0/)).toBeNull();
  expect(screen.getByRole("button", { name: locale === "it" ? "Registra di nuovo" : "Record again" })).toBeVisible();
});

it("retries opening a saved result without sending again", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "completed", report_id: "one" });
  vi.spyOn(apiClient, "getHistoryDetail").mockRejectedValueOnce(new Error("offline"))
    .mockRejectedValueOnce(new Error("offline")).mockResolvedValue({ payload: { report: { checks } } });
  const send = vi.spyOn(apiClient, "analyseTake");
  renderWithProviders(page());
  fireEvent.click(await screen.findByTestId("take.open"));
  await screen.findByRole("alert", {}, { timeout: 3000 });
  fireEvent.click(screen.getByTestId("take.open"));
  await screen.findByTestId("take.details");
  expect(send).not.toHaveBeenCalled();
});
