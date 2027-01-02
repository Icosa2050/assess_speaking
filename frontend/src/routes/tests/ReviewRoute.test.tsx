import "@testing-library/jest-dom/vitest";

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AppFrame } from "@/App";
import { createQueryClient, queryKeys } from "@/lib/query/queryClient";
import { renderWithProviders } from "@/test/renderWithProviders";
import { createTranslator } from "@/lib/i18n";
import { draftAdapterFixture, savedDraftFixture } from "@/test/draftAdapterFixture";

vi.mock("@/lib/api/client", () => ({
  ApiClientError: class ApiClientError extends Error {
    code = "runtime_error";
    detail: string;
    responseStatus = 500;

    constructor(responseStatus: number, error: { detail: string }) {
      super(error.detail);
      this.detail = error.detail;
      this.responseStatus = responseStatus;
    }
  },
  apiClient: {
    getSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getResumeSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getAssessmentStatus: vi.fn(),
    getAssessmentByRequest: vi.fn(),
    getHistoryResumeByRequest: vi.fn(),
    resumeHistory: vi.fn(),
    getDiagnostics: vi.fn(),
    getReadiness: vi.fn().mockResolvedValue({ ready: true, checks: [
      "speech_recognition", "ai_tutor", "media_decoder", "storage",
    ].map(key => ({ key, state: "available", blocking: true, reason: "available", detail_args: {} })) }),
    getRuntime: vi.fn(),
    getRuntimeSettings: vi.fn(),
    patchRuntimePreferences: vi.fn(),
  },
}));

import { ApiClientError, apiClient } from "@/lib/api/client";

const mockedResumeHistory = vi.mocked(apiClient.resumeHistory);
const mockedGetAssessmentStatus = vi.mocked(apiClient.getAssessmentStatus);
const mockedGetDiagnostics = vi.mocked(apiClient.getDiagnostics);
const mockedGetRuntime = vi.mocked(apiClient.getRuntime);
const mockedGetRuntimeSettings = vi.mocked(apiClient.getRuntimeSettings);

const reviewPayload = {
  meta: {
    label: "Morning run",
    learning_language: "en",
  },
  notes: "Mention two concrete examples.",
  transcript_full: "Full transcript text",
  metrics: { duration_sec: 120 },
  baseline_comparison: {
    level: "B2",
    targets: {
      fluency: {
        expected: "Sustains clear speech",
        actual: "Mostly sustained",
        ok: true,
      },
      cohesion_markers: {
        expected: ">=0",
        actual: 0,
        ok: null,
        status: "observed",
      },
    },
  },
  report: {
    session_id: "report-1",
    transcript_preview: "Transcript preview",
    input: {
      expected_language: "en",
    },
    scores: {
      final: 3.5,
      band: "4",
      mode: "hybrid",
      llm: 3.7,
      deterministic: 3.2,
      cefr_estimate: { level: "B2", calibrated: false, confidence: "low" },
      dimensions: { pronunciation_intelligibility: { score: 3.6, confidence: "low", method: "asr_proxy_v1" } },
    },
    checks: {
      language_pass: true,
      topic_pass: true,
      content_validity_pass: true,
      duration_pass: true,
      min_words_pass: true,
    },
    coaching: {
      coach_summary: "Focus on connectors.",
      strengths: ["Good range of vocabulary."],
      top_3_priorities: ["Link ideas more clearly."],
      next_focus: "Connect your examples more clearly.",
      next_exercise: "Repeat the task with explicit transitions.",
    },
    warnings: ["coaching_unavailable"],
    requires_human_review: true,
    rubric: {
      recurring_grammar_errors: [{ type: "verb_tense" }],
      coherence_issues: [{ type: "weak_closing" }],
    },
    progress_delta: {
      items: [{ kind: "delta_final", value: 0.5 }],
    },
  },
};

const resumableReviewPayload = { ...reviewPayload, report: { ...reviewPayload.report,
  rubric: null, scores: { ...reviewPayload.report.scores, final: null }, warnings: ["llm_unavailable"] } };
const resumablePaidPayload = { ...reviewPayload, report: { ...reviewPayload.report,
  rubric: null, warnings: ["paid_tutor_invalid_answer"],
  scores: { ...reviewPayload.report.scores, final: null, llm: null },
} };

const validDraftState = {
  draft: {
    speakerId: "bern",
    learningLanguage: "en",
    learningLanguageLabel: "English",
    cefrLevel: "B2" as const,
    themeId: "work-home-b2",
    themeLabel: "The pros and cons of working from home",
    taskFamily: "opinion_monologue" as const,
    durationSec: 120 as const,
    promptId: "work-home-b2",
    promptText: "Give your opinion on working from home.",
  },
  preferences: {
    activeConnectionId: "conn-primary",
  },
};

const expectDecorativeIcon = (element: HTMLElement) => {
  expect(element.querySelector('svg[aria-hidden="true"]')).toBeInTheDocument();
};

describe("Review route", () => {
  it.each(["en", "it"] as const)("keeps mixed Tutor fixes without a false unavailable summary in %s", async locale => {
    const tutor = { summary: "The ghost phrase needs work.", retry_task: "Repeat the ghost phrase.", level_comment: "Clear effort.",
      priorities: [], errors: [
        { quote: "I go", correction: "I went", rule: "Use past tense.", category: "tense_aspect", certainty: "sure", asr_artifact: false, listen_to_check: false },
        { quote: "ghost phrase", correction: "invented", rule: "Check the audio.", category: "word_order", certainty: "possible_asr_artifact", asr_artifact: false, listen_to_check: true },
      ] };
    const payload = { ...reviewPayload, report: { ...reviewPayload.report, tutor, coaching: {
      summary: tutor.summary, next_step: tutor.retry_task, coach_summary: tutor.summary,
      next_focus: tutor.retry_task, practice_language: "en", feedback_language: locale,
      fixes: [{ you_said: "I go", better: "I went", why: "Use past tense." }],
    } } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: { ...validDraftState,
      review: { reportId: "mixed", transcript: "I go", scoreOverall: 3.5, band: "4", summary: "", payload },
    } });
    const card = await screen.findByTestId("review-next-step-card");
    expect(within(card).getByTestId("review-compact-fixes")).toHaveTextContent("I go");
    expect(within(card).queryByTestId("review-coach-takeaway")).not.toBeInTheDocument();
    expect(within(card).queryByRole("heading", { name: createTranslator(locale)("review.summary_title") })).not.toBeInTheDocument();
    expect(within(card).queryByTestId("review-compact-next-step")).not.toBeInTheDocument();
    expect(card).not.toHaveTextContent(createTranslator(locale)("review.compact_unavailable_summary"));
    expect(screen.getByTestId("review-tutor-errors")).toHaveTextContent("I went");
  });

  it.each((["en", "it"] as const).flatMap(locale =>
    ["llm_invalid_schema", "llm_unavailable"].map(warning => ({ locale, warning }))))(
    "shows safe legacy coaching in the Coach card with an empty compact placeholder ($locale, $warning)",
    async ({ locale, warning }) => {
      const payload = { ...reviewPayload, report: { ...reviewPayload.report,
        input: { ...reviewPayload.report.input, feedback_language: locale }, warnings: [warning],
        coaching: { coach_summary: "Rule-based practice tip.", next_focus: "Add one clear detail." } } };
      renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: { ...validDraftState,
        review: { reportId: `fallback-${warning}`, transcript: "A complete answer", scoreOverall: 3.5,
          band: "4", summary: "", payload },
      } });
      const card = await screen.findByTestId("review-next-step-card");
      expect(within(card).getByTestId("review-coach-takeaway")).toHaveTextContent("Rule-based practice tip.");
      expect(within(card).getByTestId("review-compact-next-step")).toHaveTextContent("Add one clear detail.");
      expect(card).not.toHaveTextContent(createTranslator(locale)("review.compact_unavailable_summary"));
      expect(card).not.toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
    });

  it.each(["en", "it"] as const)("labels visible compact fixes in the Coach card of an older %s report", async locale => {
    const tutor = { summary: "Repeat ghost phrase.", level_comment: "Clear effort.", priorities: [], errors: [
      { quote: "I go", correction: "I went", rule: "Use past tense.", category: "tense_aspect",
        certainty: "sure", asr_artifact: false, listen_to_check: false },
      { quote: "ghost phrase", correction: "invented", rule: "Check the audio.", category: "word_order",
        certainty: "possible_asr_artifact", asr_artifact: false, listen_to_check: true },
    ] };
    const payload = { ...reviewPayload, report: { ...reviewPayload.report, warnings: [], tutor,
      coaching: { summary: tutor.summary, next_step: "Use invented next time.", practice_language: "en",
        feedback_language: locale, fixes: [{ you_said: "I go", better: "I went", why: "Use past tense." }] },
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: { ...validDraftState,
      review: { reportId: "saved-fixes", transcript: "I go", scoreOverall: 3.5, band: "4", summary: "", payload },
    } });
    const card = await screen.findByTestId("review-next-step-card");
    expect(within(card).getByTestId("review-compact-fixes")).toHaveTextContent("I went");
    expect(within(card).getByText(createTranslator(locale)("age_gate.ai_label"))).toBeVisible();
  });
  afterEach(() => vi.unstubAllGlobals());
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null });
    mockedGetDiagnostics.mockResolvedValue({ items: [] });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "small", active_connection_id: "conn-primary", connections: [], asr_provider: "local",
    });
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetAssessmentStatus.mockReset().mockResolvedValue({
      assessment_id: "asmt-1",
      status: "running",
      phase: "transcribing",
      progress: 0.4,
      error: null,
      payload: null,
      report_path: null,
      summary: null,
    });
  });

  it("shows practice-only recovery without exposing copy and paste", async () => {
    const payload = {
      ...reviewPayload,
      meta: { ...reviewPayload.meta, practice: { goal: "B1", prompt_text: "Describe your old trip.", target_duration_sec: 90 } },
      report: { ...reviewPayload.report, input: { provider: "chatgpt_handoff", asr_provider: "faster_whisper",
        expected_language: "it", theme: "Old trip", target_duration_sec: 90 }, warnings: ["llm_skipped_manual_handoff"] },
    };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      draft: { ...validDraftState.draft, cefrLevel: "C1", promptText: "Describe your new job.", durationSec: 120 },
      review: { reportId: "retained-take", transcript: "I went to Rome.", scoreOverall: null, band: "", summary: "", payload },
    } });
    expect(await screen.findByText(/You chose to practise without Tutor feedback/)).toBeVisible();
    expect(screen.queryByTestId("chatgpt-request-preview")).not.toBeInTheDocument();
    expect(screen.queryByText(createTranslator("en")("age_gate.ai_label"))).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("explains an %s practice-only take and offers Tutor setup", async (practiceLanguage) => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { provider: "chatgpt_handoff", asr_provider: "faster_whisper", expected_language: practiceLanguage },
      warnings: ["llm_skipped_manual_handoff"],
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      preferences:{...validDraftState.preferences, feedbackMode:"chatgpt_handoff"},
      review: { reportId: `practice-${practiceLanguage}`, transcript: "Saved transcript", scoreOverall: null,
        band: "", summary: "", payload },
    } });
    expect(await screen.findByText("You chose to practise without Tutor feedback. Your recording and transcript are here.")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Set up Tutor feedback" }));
    expect(await screen.findByRole("region", {name:"Cloud services"})).toBeVisible();
    const cloud = document.getElementById("runtime-setup-cloud");
    expect(cloud).toHaveFocus();
    expect(cloud?.closest("details")).toHaveAttribute("open");
  });

  it("offers an explicit switch from practice-only to an already ready Tutor", async () => {
    vi.mocked(apiClient.patchRuntimePreferences).mockResolvedValue({ui_locale:"en", whisper_model:"small",
      tutor_intent:"tutor", tutor_revision:8});
    const payload = {...reviewPayload, report:{...reviewPayload.report,
      input:{provider:"chatgpt_handoff", asr_provider:"faster_whisper", expected_language:"en"},
      warnings:["llm_skipped_manual_handoff"]}};
    mockedGetRuntimeSettings.mockResolvedValue({ui_locale:"en", whisper_model:"small", tutor_revision:7,
      active_connection_id:"conn-primary", asr_provider:"local", connections:[{
        connection_id:"conn-primary", provider_key:"openrouter", provider_choice:"openrouter",
        provider_label:"OpenRouter", label:"Tutor", model:"google/gemini-4-hydrogen",
        base_url:"https://openrouter.ai/api/v1", is_default:true, is_local:false,
        requires_api_key:true, has_api_key:true, secret_state:"present", last_test_status:"",
        last_tested_at:"", openrouter_http_referer:"", openrouter_app_title:"",
        provider_metadata:{auth:"openrouter-pkce"},
      }]});
    const {store} = renderWithProviders(<AppFrame />, {initialEntries:["/review"], locale:"en", appState:{
      ...validDraftState, preferences:{...validDraftState.preferences, feedbackMode:"chatgpt_handoff"},
      review:{reportId:"ready-practice", transcript:"Saved transcript", scoreOverall:null, band:"", summary:"", payload},
    }});
    fireEvent.click(await screen.findByRole("button", {name:"Set up Tutor feedback"}));
    const useTutor = await screen.findByRole("button", {name:"Use my Tutor"});
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    fireEvent.click(useTutor);
    expect(await screen.findByText("Tutor feedback is ready.")).toBeVisible();
    expect(apiClient.patchRuntimePreferences).toHaveBeenCalledWith({tutor_intent:"tutor", expected_revision:7});
    expect(store.getState().preferences.feedbackMode).toBe("openrouter");
    expect(store.getState().review).toMatchObject({reportId:"ready-practice", transcript:"Saved transcript", payload});
  });

  it("does not switch a practice-only review to a Tutor with a failed test", async () => {
    const payload = {...reviewPayload, report:{...reviewPayload.report,
      input:{provider:"chatgpt_handoff", asr_provider:"faster_whisper", expected_language:"en"},
      warnings:["llm_skipped_manual_handoff"]}};
    mockedGetRuntimeSettings.mockResolvedValue({ui_locale:"en", whisper_model:"small",
      active_connection_id:"conn-primary", asr_provider:"local", connections:[{
        connection_id:"conn-primary", provider_key:"openrouter", provider_choice:"openrouter",
        provider_label:"OpenRouter", label:"Tutor", model:"google/gemini-4-hydrogen",
        base_url:"https://openrouter.ai/api/v1", is_default:true, is_local:false,
        requires_api_key:true, has_api_key:true, secret_state:"present", last_test_status:"failed",
        last_tested_at:"", openrouter_http_referer:"", openrouter_app_title:"",
        provider_metadata:{auth:"openrouter-pkce"},
      }]});
    const {store} = renderWithProviders(<AppFrame />, {initialEntries:["/review"], locale:"en", appState:{
      ...validDraftState, preferences:{...validDraftState.preferences, feedbackMode:"chatgpt_handoff"},
      review:{reportId:"failed-practice", transcript:"Saved transcript", scoreOverall:null, band:"", summary:"", payload},
    }});
    fireEvent.click(await screen.findByRole("button", {name:"Set up Tutor feedback"}));
    expect(await screen.findByRole("region", {name:"Cloud services"})).toBeVisible();
    expect(screen.queryByRole("button", {name:"Use my Tutor"})).not.toBeInTheDocument();
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
  });

  it("opens visible Tutor checks from an interrupted feedback report", async () => {
    const payload = {...reviewPayload, report:{...reviewPayload.report, warnings:["llm_unavailable"]}};
    renderWithProviders(<AppFrame />, {initialEntries:["/review"], locale:"en", appState:{
      ...validDraftState,
      review:{reportId:"interrupted", transcript:"Saved transcript", scoreOverall:null, band:"", summary:"", payload},
    }});
    fireEvent.click(await screen.findByRole("button", {name:"Check Tutor setup"}));
    expect(await screen.findByRole("region", {name:"Cloud services"})).toBeVisible();
    expect(document.getElementById("runtime-setup-cloud")).toHaveFocus();
  });

  it("does not label rule-based next-step coaching when an AI rubric was accepted", async () => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      warnings: ["coaching_unavailable"],
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "rubric-with-fallback-coaching", transcript: "I went to Rome.", scoreOverall: 3.5,
        band: "4", summary: "", payload },
    } });
    const card = await screen.findByTestId("review-next-step-card");
    expect(screen.getByTestId("ai-feedback-label")).toHaveTextContent(createTranslator("en")("age_gate.ai_label"));
    expect(within(card).queryByText(createTranslator("en")("age_gate.ai_label"))).not.toBeInTheDocument();
  });

  it("uses cautious privacy copy for an unknown ASR provider", async () => {
    const payload = { ...reviewPayload,
      meta: { ...reviewPayload.meta, asr_provider: "faster_whisper" },
      report: { ...reviewPayload.report,
        input: { provider: "chatgpt_handoff", asr_provider: "future_cloud", expected_language: "en" },
        warnings: ["llm_skipped_manual_handoff"],
      },
    };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "unknown-asr", transcript: "I went to Rome.", scoreOverall: null, band: "", summary: "", payload },
    } });
    expect(await screen.findByText(/You chose to practise without Tutor feedback/)).toBeVisible();
    expect(screen.queryByTestId("chatgpt-request-preview")).not.toBeInTheDocument();
  });

  it("does not offer the old copy and paste choice on a retained take", async () => {
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "small", active_connection_id: "conn-primary", asr_provider: "local",
      connections: [{
        connection_id: "conn-primary", provider_key: "ollama", provider_choice: "ollama_local",
        provider_label: "Ollama local", label: "My Tutor", model: "test", base_url: "http://localhost:11434",
        is_default: true, is_local: true, requires_api_key: false, has_api_key: false, secret_state: "absent",
        last_test_status: "passed", last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    });
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { provider: "chatgpt_handoff", asr_provider: "faster_whisper", expected_language: "en" },
      warnings: ["llm_skipped_manual_handoff"],
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      preferences: { ...validDraftState.preferences, feedbackMode: "chatgpt_handoff" },
      review: { reportId: "handoff-take", transcript: "I went to Rome.", scoreOverall: null, band: "", summary: "", payload },
    } });
    expect(await screen.findByText(/You chose to practise without Tutor feedback/)).toBeVisible();
    expect(screen.queryByTestId("review-handoff-tutor-option")).not.toBeInTheDocument();
  });

  it.each(["en", "de", "it", "fr", "es"] as const)("shows compact bilingual feedback in %s", async (locale) => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report, warnings: [],
      coaching: { summary: "Your answer has a clear topic.",
        fixes: [{ you_said: "I goes to Rome", better: "I go to Rome", why: "Use the base verb with I." }],
        next_step: "Record a 120 seconds retry with one clear opening.",
        feedback_language: locale, practice_language: "en" },
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "compact", transcript: "I goes to Rome", scoreOverall: 3.5,
        band: "4", summary: "", payload },
    } });
    expect(await screen.findByTestId("review-compact-fixes")).toBeVisible();
    expect(screen.getByTestId("review-coach-takeaway")).toHaveTextContent("Your answer has a clear topic.");
    expect(screen.getAllByText(createTranslator(locale)("age_gate.ai_label")).length).toBeGreaterThan(0);
    expect(screen.getByTestId("review-coach-takeaway")).toHaveAttribute("lang", locale);
    const fixes = screen.getByTestId("review-compact-fixes");
    const translate = createTranslator(locale);
    expect(screen.getByTestId("review-result-estimate")).toHaveTextContent(translate("age_gate.ai_label"));
    expect(within(fixes).getByText(translate("review.compact_fixes_title"))).toBeVisible();
    expect(within(fixes).getByText(translate("review.compact_you_said"))).toBeVisible();
    expect(within(fixes).getByText(translate("review.compact_better"))).toBeVisible();
    expect(within(fixes).getByText("I goes to Rome")).toHaveAttribute("lang", "en");
    expect(within(fixes).getByText("I go to Rome")).toHaveAttribute("lang", "en");
    expect(screen.getByTestId("review-compact-next-step")).toHaveTextContent("120 seconds");
    const scoreHeader = screen.getByTestId("review-result-estimate");
    const coachCard = screen.getByTestId("review-next-step-card");
    expect(scoreHeader.compareDocumentPosition(coachCard) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(within(scoreHeader).getByText(translate("review.result.how_calculated")).closest("details")).not.toHaveAttribute("open");
    expect(screen.queryByTestId("review-strengths")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-next-step-exercise")).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("shows recovered %s coaching without stale record-again advice", async locale => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report, warnings: [],
      coaching: {summary: "Clear answer.", fixes: [], next_step: "Use one specific example next time.",
        feedback_language: locale, practice_language: locale},
    } };
    renderWithProviders(<AppFrame />, {initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: {reportId: "recovered", transcript: "Saved transcript", scoreOverall: 3.5,
        band: "4", summary: "", payload},
    }});
    expect(await screen.findByTestId("review-coach-takeaway")).toHaveTextContent("Clear answer.");
    expect(screen.getAllByText(createTranslator(locale)("age_gate.ai_label")).length).toBeGreaterThan(0);
    expect(screen.queryByTestId("review-record-again")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-general-practice-tips")).not.toBeInTheDocument();
  });

  it.each(["en", "de", "it", "fr", "es"] as const)("keeps safe legacy advice beside a localized fallback notice in %s", async (locale) => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { ...reviewPayload.report.input, feedback_language: "en", target_duration_sec: 120 },
      coaching: { ...reviewPayload.report.coaching, coach_summary: "Long legacy text. ".repeat(100) },
      warnings: ["coaching_unavailable"],
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "fallback", transcript: "Synthetic words", scoreOverall: 3.5,
        band: "4", summary: "", payload },
    } });
    const translate = createTranslator(locale);
    expect(await screen.findByTestId("review-coach-takeaway")).toHaveTextContent("Long legacy text.");
    expect(screen.getByTestId("review-coach-takeaway")).not.toHaveTextContent(translate("review.coaching_unavailable_completed"));
    expect(screen.getByTestId("review-coach-takeaway")).not.toHaveAttribute("lang");
    expect(screen.getByTestId("review-compact-next-step")).toHaveTextContent("Connect your examples more clearly.");
    expect(screen.getByTestId("review-compact-next-step").querySelector("p")).not.toHaveAttribute("lang");
    expect(screen.getByTestId("review-legacy-full-text")).toHaveTextContent("Long legacy text.");
    expect(within(screen.getByTestId("review-next-step-card")).queryByText(translate("age_gate.ai_label"))).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-strengths")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-general-practice-tips")).toHaveTextContent(
      translate("review.coaching_unavailable_completed"));
  });

  it("keeps a graded result visible when a coaching-only resume fails", async () => {
    mockedResumeHistory.mockResolvedValue({ assessment_id: "asmt-coaching", status: "queued" });
    mockedGetAssessmentStatus.mockResolvedValueOnce({
      assessment_id: "asmt-coaching", status: "running", phase: "coaching", progress: 0.6,
      error: null, payload: null, report_path: null, summary: null,
    }).mockResolvedValue({
      assessment_id: "asmt-coaching", status: "failed", phase: "failed", progress: 1,
      error: { code: "local_provider_not_running", detail: "[Errno 61] Connection refused" },
      payload: reviewPayload, report_path: "/tmp/saved-report.json", summary: null,
    });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: reviewPayload },
    } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Resume unfinished analysis" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Resume unfinished analysis" }));
    await waitFor(() => expect(store.getState().recording.job.assessmentId).toBe("asmt-coaching"));
    expect(screen.getByTestId("review-result-estimate")).toHaveTextContent("3.5/5");
    await waitFor(() => expect(store.getState().recording.job.status).toBe("running"));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Open Ollama, then Resume"), { timeout: 10000 });
    expect(screen.getByRole("alert")).not.toHaveTextContent("Errno 61");
    expect(mockedGetAssessmentStatus).toHaveBeenCalledTimes(2);
    expect(screen.getByTestId("review-result-estimate")).toHaveTextContent("3.5/5");
    expect(screen.queryByText("No estimate")).not.toBeInTheDocument();
  }, 15000);

  it("keeps the actionable sharing warning when the Resume route changes", async () => {
    const originalRoute = await apiClient.getResumeSharingRoute("report-1");
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: reviewPayload },
    } });
    const resume = await screen.findByRole("button", { name: "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue({ ...originalRoute, fingerprint: "b".repeat(64) });
    fireEvent.click(resume);
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(
      "Sharing destinations changed. Review the updated summary, then submit again.",
    ));
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it.each((["en", "it"] as const).flatMap(locale => [
    {provider:"openrouter", model:"vendor/paid", host:"openrouter.ai", local:false, fallback:false, blocked:true},
    {provider:"groq", model:"model", host:"api.groq.com", local:false, fallback:false, blocked:true},
    {provider:"xai", model:"model", host:"api.x.ai", local:false, fallback:false, blocked:true},
    {provider:"openai_compatible", model:"model", host:"example.org", local:false, fallback:false, blocked:true},
    {provider:"openrouter", model:"vendor/free:free", host:"openrouter.ai", local:false, fallback:true, blocked:true},
    {provider:"openrouter", model:"vendor/free:free", host:"openrouter.ai", local:false, fallback:false, blocked:false},
    {provider:"chatgpt", model:"model", host:"chatgpt.com", local:false, fallback:false, blocked:false},
    {provider:"ollama", model:"model", host:"ollama.com", local:false, fallback:false, blocked:false},
    {provider:"ollama", model:"model", host:"localhost", local:true, fallback:false, blocked:false},
    {provider:"openai_compatible", model:"model", host:"localhost", local:true, fallback:false, blocked:false},
  ].map(route => ({locale, ...route}))))(
    "old graded coaching recovery $provider $model ($locale, fallback=$fallback)", async ({ locale, provider, model, host, local, fallback, blocked }) => {
    const paid = { version: 1 as const, available: true, fingerprint: "p".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider, model, connection_id: "source", host, local,
        mode: model.endsWith(":free") ? "free" : "paid" },
      fallback: fallback ? { provider: "openrouter", model: "vendor/paid", connection_id: "paid",
        host: "openrouter.ai", local: false, mode: "paid" } : null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(paid);
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: reviewPayload },
    } });
    if (blocked) {
      expect(await screen.findByTestId("review-older-paid-coaching")).toHaveTextContent(
        createTranslator(locale)("review.older_paid_coaching"));
      expect(screen.queryByRole("button", { name: /Resume unfinished analysis|Riprendi l’analisi incompleta/ })).not.toBeInTheDocument();
      expect(screen.getByTestId("review-action-try-again")).toBeVisible();
    } else {
      expect(await screen.findByRole("button", { name: /Resume unfinished analysis|Riprendi l’analisi incompleta/ })).toBeVisible();
      expect(screen.queryByTestId("review-older-paid-coaching")).not.toBeInTheDocument();
    }
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it("asks before resuming a retained assessment through a cloud provider", async () => {
    const cloudRoute = { version: 1 as const, available: true, fingerprint: "f".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "chatgpt", model: "gpt-test", connection_id: "account", host: "chatgpt.com", local: false, mode: "" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(cloudRoute);
    mockedResumeHistory.mockResolvedValue({ assessment_id: "asmt-cloud", status: "queued" });
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: reviewPayload },
    } });
    const resume = await screen.findByRole("button", { name: "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    const consent = await screen.findByTestId("review-cloud-tutor-consent");
    expect(consent).toHaveTextContent("ChatGPT (OpenAI) at chatgpt.com");
    expect(mockedResumeHistory).not.toHaveBeenCalled();
    fireEvent.click(within(consent).getByRole("button", { name: "Not now" }));
    expect(mockedResumeHistory).not.toHaveBeenCalled();
    fireEvent.click(resume);
    fireEvent.click(within(await screen.findByTestId("review-cloud-tutor-consent")).getByRole("button", { name: "Agree and get Tutor feedback" }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledWith("report-1", expect.any(String), cloudRoute.fingerprint, true, expect.any(Function)));
  });

  it.each([
    ["en", "openrouter", "openrouter.ai", "vendor/paid", true],
    ["it", "openrouter", "openrouter.ai", "vendor/paid", true],
    ["en", "chatgpt", "api.openai.com", "gpt-test", false],
    ["it", "chatgpt", "api.openai.com", "gpt-test", false],
    ["en", "ollama", "ollama.com", "cloud-model", false],
    ["it", "ollama", "ollama.com", "cloud-model", false],
  ] as const)("uses current Tutor route consent on a kept take (%s, %s)", async (locale, provider, host, model, billed) => {
    const route = { version: 1 as const, available: true, fingerprint: "k".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider, model, connection_id: "account", host, local: false, mode: "" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    mockedResumeHistory.mockResolvedValue({ assessment_id: "asmt-resumed", status: "queued" });
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: resumableReviewPayload },
    } });
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.${provider === "openrouter" ? "v4" : "v2"}:${route.fingerprint}`, "yes");
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    if (billed) {
      expect(await screen.findByTestId("review-cloud-tutor-consent")).toBeVisible();
      expect(mockedResumeHistory).not.toHaveBeenCalled();
      fireEvent.click(within(screen.getByTestId("review-cloud-tutor-consent"))
        .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    }
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
  });

  it.each(["en", "it"] as const)("voids resume consent when the Tutor connection changes (%s)", async locale => {
    const route = { version: 1 as const, available: true, fingerprint: "o".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "old", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: resumableReviewPayload },
    } });
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.v4:${route.fingerprint}`, "yes");
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    expect(await screen.findByTestId("review-cloud-tutor-consent")).toBeVisible();
    act(() => queryClient.setQueryData(["runtime", "resume-sharing", "report-1"], {
      ...route, fingerprint: "n".repeat(64), analysis: { ...route.analysis, connection_id: "new" },
    }));
    fireEvent.click(within(screen.getByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it.each(["en", "it"] as const)("opens a running resume after a route conflict without another send (%s)", async locale => {
    mockedResumeHistory.mockRejectedValueOnce(Object.assign(new ApiClientError(409, { code: "resume_running", detail: "running" }),
      { code: "resume_running", assessmentId: "asmt_running", resumeProvider: "openrouter", resumeModel: "vendor/old" }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: resumablePaidPayload },
    } });
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(createTranslator(locale)("review.resume_running"));
    expect(alert).toHaveTextContent("openrouter · vendor/old");
    fireEvent.click(within(alert).getByRole("button", { name: createTranslator(locale)("review.open_running_feedback") }));
    await waitFor(() => expect(mockedGetAssessmentStatus).toHaveBeenCalledWith("asmt_running"));
    expect(mockedResumeHistory).toHaveBeenCalledOnce();
  });

  it.each(["en", "it"] as const)("uses a new request ID after a running paid resume fails and is approved again (%s)", async locale => {
    const route = { version: 1 as const, available: true, fingerprint: "r".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "new", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    mockedResumeHistory.mockRejectedValueOnce(Object.assign(new ApiClientError(409, { code: "resume_running", detail: "running" }),
      { code: "resume_running", assessmentId: "asmt_running", resumeProvider: "openrouter", resumeModel: "vendor/old" }))
      .mockResolvedValueOnce({ assessment_id: "asmt_new", status: "queued" });
    mockedGetAssessmentStatus.mockResolvedValue({ assessment_id: "asmt_running", status: "failed", phase: "failed",
      progress: 1, error: { code: "runtime_error", detail: "Earlier feedback failed" }, payload: null,
      report_path: null, summary: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: null,
        band: "", summary: "", payload: resumablePaidPayload },
    } });
    const resumeLabel = locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis";
    const resume = await screen.findByRole("button", { name: resumeLabel });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    fireEvent.click(within(await screen.findByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
    const firstId = mockedResumeHistory.mock.calls[0][1];
    fireEvent.click(within(await screen.findByRole("alert"))
      .getByRole("button", { name: createTranslator(locale)("review.open_running_feedback") }));
    await waitFor(() => expect(mockedGetAssessmentStatus).toHaveBeenCalledWith("asmt_running"));
    fireEvent.click(await screen.findByRole("button", { name: resumeLabel }));
    expect(await screen.findByTestId("review-cloud-tutor-consent")).toBeVisible();
    expect(mockedResumeHistory).toHaveBeenCalledOnce();
    fireEvent.click(within(screen.getByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledTimes(2));
    expect(mockedResumeHistory.mock.calls[1][1]).not.toBe(firstId);
  });

  it.each((["en", "it"] as const).flatMap(locale => (["completed", "failed", "cancelled"] as const)
    .map(status => ({ locale, status }))))("fetches a terminal result when a lost paid resume reply is replayed ($locale, $status)", async ({ locale, status }) => {
    const route = { version: 1 as const, available: true, fingerprint: "s".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    mockedResumeHistory.mockRejectedValueOnce(new TypeError("Reply lost"))
      .mockResolvedValueOnce({ assessment_id: "asmt_accepted", status });
    mockedGetAssessmentStatus.mockResolvedValue({ assessment_id: "asmt_accepted", status, phase: status, progress: 1,
      error: status === "failed" ? { code: "runtime_error", detail: "Feedback failed" } : null,
      payload: status === "completed" ? { ...reviewPayload, report: { ...reviewPayload.report, session_id: "report-new" } } : null,
      report_path: status === "completed" ? "report-new" : null, summary: null });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: null,
        band: "", summary: "", payload: resumablePaidPayload },
    } });
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    fireEvent.click(within(await screen.findByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
    fireEvent.click(resume);
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(mockedGetAssessmentStatus).toHaveBeenCalledWith("asmt_accepted"));
    if (status === "completed") await waitFor(() => expect(store.getState().review.reportId).toBe("report-new"));
    else await waitFor(() => expect(resume).toBeEnabled());
  });

  it.each((["en", "it"] as const).flatMap(locale => ["network", "timeout", "server"].map(failure => ({ locale, failure }))))(
    "replays an uncertain paid resume receipt without a new approval ($locale, $failure)", async ({ locale, failure }) => {
    mockedResumeHistory.mockReset();
    const route = { version: 1 as const, available: true, fingerprint: "s".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    const lostReply = failure === "network" ? new TypeError("Reply lost") : failure === "timeout"
      ? new DOMException("Timed out", "AbortError") : new ApiClientError(503, { code: "runtime_error", detail: "Server unavailable" });
    mockedResumeHistory.mockRejectedValueOnce(lostReply)
      .mockResolvedValueOnce({ assessment_id: "asmt_accepted", status: "queued" });
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: null,
        band: "", summary: "", payload: resumablePaidPayload },
    } });
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    fireEvent.click(within(await screen.findByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
    const firstId = mockedResumeHistory.mock.calls[0][1];
    fireEvent.click(resume);
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledTimes(2));
    expect(screen.queryByTestId("review-cloud-tutor-consent")).not.toBeInTheDocument();
    expect(mockedResumeHistory.mock.calls[1][1]).toBe(firstId);
    expect(mockedResumeHistory.mock.calls[1][2]).toBe(route.fingerprint);
  });

  it.each((["en", "it"] as const).flatMap(locale => ["other", "none"].flatMap(draftCase =>
    ["running", "completed", "failed", "missing"].map(outcome => ({ locale, draftCase, outcome }))))) (
    "checks the saved report receipt before changed-route approval ($locale, draft=$draftCase, outcome=$outcome)",
    async ({ locale, draftCase, outcome }) => {
      mockedResumeHistory.mockReset();
      const oldRoute = { version: 1 as const, available: true, fingerprint: "v".repeat(64),
        audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
        analysis: { provider: "openrouter", model: "vendor/old", connection_id: "old", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
      const newRoute = { ...oldRoute, fingerprint: "w".repeat(64),
        analysis: { ...oldRoute.analysis, model: "vendor/new", connection_id: "new" } };
      vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(oldRoute);
      mockedResumeHistory.mockRejectedValueOnce(new TypeError("Reply lost"))
        .mockResolvedValueOnce({ assessment_id: "asmt_new", status: "queued" });
      const saved = { ...savedDraftFixture("other", "another-report"), submission: {
        uploadRequestId: "upload-old", audioId: "aud_" + "a".repeat(32), assessmentRequestId: "",
        assessmentId: "", requestFingerprint: oldRoute.fingerprint, frozenRequestBody: "",
        lastConfirmedPhase: "upload" as const,
      } };
      const adapter = draftAdapterFixture(draftCase === "other" ? [saved] : []);
      const { queryClient, store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale,
        draftAdapter: adapter, appState: { ...validDraftState,
          review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: null,
            band: "", summary: "", payload: resumablePaidPayload },
        } });
      await waitFor(() => expect(adapter.list).toHaveBeenCalled());
      if (draftCase === "other") {
        const leaveRecovery = await screen.findByRole("button", {
          name: locale === "it" ? "Continua senza riprendere" : "Continue without resuming",
        });
        fireEvent.click(leaveRecovery);
      }
      const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
      await waitFor(() => expect(resume).toBeEnabled());
      fireEvent.click(resume);
      fireEvent.click(within(await screen.findByTestId("review-cloud-tutor-consent"))
        .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
      await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
      const oldId = mockedResumeHistory.mock.calls[0][1];
      await waitFor(() => expect(resume).toBeEnabled());
      vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(newRoute);
      await act(async () => { await queryClient.invalidateQueries({ queryKey: ["runtime", "resume-sharing", "report-1"] }); });
      await waitFor(() => expect(within(screen.getByTestId("sharing-summary")).getByText(/vendor\/new/)).toBeVisible());
      if (outcome !== "missing") vi.mocked(apiClient.getHistoryResumeByRequest).mockResolvedValueOnce({ assessment_id: "asmt_prior_resume",
        status: outcome as "running" | "completed" | "failed", report_id: null });
      else vi.mocked(apiClient.getHistoryResumeByRequest).mockRejectedValueOnce(new ApiClientError(404, {
        code: "validation_error", detail: "not found",
      }));
      if (outcome === "completed" || outcome === "failed") mockedGetAssessmentStatus.mockResolvedValueOnce({
        assessment_id: "asmt_prior_resume", status: outcome, phase: "done", progress: 1,
        error: outcome === "failed" ? { code: "runtime_error", detail: "Feedback failed" } : null,
        payload: null, report_path: null, summary: null,
      });
      fireEvent.click(resume);
      await waitFor(() => expect(apiClient.getHistoryResumeByRequest).toHaveBeenCalledWith(
        "report-1", oldId, oldRoute.fingerprint));
      expect(apiClient.getAssessmentByRequest).not.toHaveBeenCalled();
      expect(mockedResumeHistory).toHaveBeenCalledOnce();
      if (outcome !== "missing") {
        await waitFor(() => expect(mockedGetAssessmentStatus).toHaveBeenCalledWith("asmt_prior_resume"));
        if (outcome === "completed" || outcome === "failed")
          await waitFor(() => expect(store.getState().recording.job.status).toBe(outcome));
        expect(screen.queryByTestId("review-cloud-tutor-consent")).not.toBeInTheDocument();
      } else {
        expect(await screen.findByTestId("review-cloud-tutor-consent")).toBeVisible();
        fireEvent.click(within(screen.getByTestId("review-cloud-tutor-consent"))
          .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
        await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledTimes(2));
        expect(mockedResumeHistory.mock.calls[1][1]).not.toBe(oldId);
        expect(mockedResumeHistory.mock.calls[1][2]).toBe(newRoute.fingerprint);
      }
    });

  it.each(["en", "it"] as const)("continues on a remembered free route after a lost paid receipt was not accepted (%s)", async locale => {
    mockedResumeHistory.mockReset().mockRejectedValueOnce(new TypeError("Reply lost"))
      .mockResolvedValueOnce({ assessment_id: "asmt_free", status: "queued" });
    const paid = { version: 1 as const, available: true, fingerprint: "v".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    const free = { ...paid, fingerprint: "f".repeat(64),
      analysis: { ...paid.analysis, model: "vendor/free:free", connection_id: "free", mode: "free" } };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(paid);
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale,
      appState: { ...validDraftState, review: { reportId: "report-1", transcript: "Saved transcript", scoreOverall: null,
        band: "", summary: "", payload: resumablePaidPayload } } });
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    fireEvent.click(within(await screen.findByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
    const oldId = mockedResumeHistory.mock.calls[0][1];
    await waitFor(() => expect(resume).toBeEnabled());
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.v3:${free.fingerprint}`, "yes");
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(free);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: ["runtime", "resume-sharing", "report-1"] }); });
    await waitFor(() => expect(within(screen.getByTestId("sharing-summary")).getByText(/vendor\/free:free/)).toBeVisible());
    vi.mocked(apiClient.getHistoryResumeByRequest).mockRejectedValueOnce(new ApiClientError(404, {
      code: "validation_error", detail: "not found",
    }));
    fireEvent.click(resume);
    await waitFor(() => expect(apiClient.getHistoryResumeByRequest).toHaveBeenCalledWith("report-1", oldId, paid.fingerprint));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledTimes(2));
    expect(mockedResumeHistory.mock.calls[1][1]).not.toBe(oldId);
    expect(mockedResumeHistory.mock.calls[1][2]).toBe(free.fingerprint);
    expect(screen.queryByTestId("review-cloud-tutor-consent")).not.toBeInTheDocument();
  });

  it("looks up the fingerprint actually sent after a certain failure on another route", async () => {
    const routeA = { version: 1 as const, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "ollama", model: "model-a", connection_id: "local", host: "localhost", local: true, mode: "" }, fallback: null };
    const routeB = { ...routeA, fingerprint: "b".repeat(64), analysis: { ...routeA.analysis, model: "model-b" } };
    const routeC = { ...routeA, fingerprint: "c".repeat(64), analysis: { ...routeA.analysis, model: "model-c" } };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(routeA);
    mockedResumeHistory.mockReset().mockRejectedValueOnce(new ApiClientError(400, { code: "validation_error", detail: "refused" }))
      .mockRejectedValueOnce(new TypeError("reply lost")).mockRejectedValueOnce(new TypeError("reply lost"));
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en",
      appState: { ...validDraftState, review: { reportId: "report-1", transcript: "Saved transcript", scoreOverall: null,
        band: "", summary: "", payload: resumablePaidPayload } } });
    const resume = await screen.findByRole("button", { name: "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
    await waitFor(() => expect(resume).toBeEnabled());
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(routeB);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: ["runtime", "resume-sharing", "report-1"] }); });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledTimes(3));
    const sentId = mockedResumeHistory.mock.calls[1][1];
    expect(mockedResumeHistory.mock.calls[1][2]).toBe(routeB.fingerprint);
    await waitFor(() => expect(resume).toBeEnabled());
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(routeC);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: ["runtime", "resume-sharing", "report-1"] }); });
    await waitFor(() => expect(within(screen.getByTestId("sharing-summary")).getByText(/model-c/)).toBeVisible());
    vi.mocked(apiClient.getHistoryResumeByRequest).mockResolvedValueOnce({ assessment_id: "accepted-b",
      status: "running", report_id: null });
    fireEvent.click(screen.getByRole("button", { name: "Resume unfinished analysis" }));
    await waitFor(() => expect(apiClient.getHistoryResumeByRequest).toHaveBeenCalledWith("report-1", sentId, routeB.fingerprint));
    expect(mockedResumeHistory).toHaveBeenCalledTimes(3);
  });

  it.each((["en", "it"] as const).flatMap(locale => [503, 410].map(status => ({ locale, status }))))(
    "keeps the original resume receipt when its lookup fails ($locale, $status)", async ({ locale, status }) => {
    mockedResumeHistory.mockReset().mockRejectedValueOnce(new TypeError("Reply lost"));
    const oldRoute = { version: 1 as const, available: true, fingerprint: "v".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/old", connection_id: "old", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    const newRoute = { ...oldRoute, fingerprint: "w".repeat(64),
      analysis: { ...oldRoute.analysis, model: "vendor/new", connection_id: "new" } };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(oldRoute);
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale,
      appState: { ...validDraftState, review: { reportId: "report-1", transcript: "Saved transcript", scoreOverall: null,
        band: "", summary: "", payload: resumablePaidPayload } } });
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    fireEvent.click(within(await screen.findByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
    const oldId = mockedResumeHistory.mock.calls[0][1];
    await waitFor(() => expect(resume).toBeEnabled());
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(newRoute);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: ["runtime", "resume-sharing", "report-1"] }); });
    await waitFor(() => expect(within(screen.getByTestId("sharing-summary")).getByText(/vendor\/new/)).toBeVisible());
    vi.mocked(apiClient.getHistoryResumeByRequest).mockRejectedValue(new ApiClientError(status, {
      code: "runtime_error", detail: "Lookup unavailable",
    }));
    fireEvent.click(resume);
    await waitFor(() => expect(apiClient.getHistoryResumeByRequest).toHaveBeenCalledWith("report-1", oldId, oldRoute.fingerprint));
    await waitFor(() => expect(resume).toBeEnabled());
    expect(mockedResumeHistory).toHaveBeenCalledOnce();
    expect(screen.queryByTestId("review-cloud-tutor-consent")).not.toBeInTheDocument();
    fireEvent.click(resume);
    await waitFor(() => expect(apiClient.getHistoryResumeByRequest).toHaveBeenCalledTimes(2));
    expect(vi.mocked(apiClient.getHistoryResumeByRequest).mock.calls[1]).toEqual(["report-1", oldId, oldRoute.fingerprint]);
    expect(mockedResumeHistory).toHaveBeenCalledOnce();
  });

  it.each(["en", "it"] as const)("sends only one paid resume on a double confirmation (%s)", async locale => {
    const route = { version: 1 as const, available: true, fingerprint: "d".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    let finish!: (value: Awaited<ReturnType<typeof apiClient.resumeHistory>>) => void;
    mockedResumeHistory.mockReturnValue(new Promise(resolve => { finish = resolve; }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: resumableReviewPayload },
    } });
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    const confirm = within(await screen.findByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") });
    fireEvent.click(confirm);
    fireEvent.click(confirm);
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
    finish({ assessment_id: "one-job", status: "queued" });
  });

  it.each(["en", "it"] as const)("replays an uncertain paid resume only on learner action (%s)", async locale => {
    const route = { version: 1 as const, available: true, fingerprint: "u".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    mockedResumeHistory.mockRejectedValueOnce(new TypeError("Connection lost"))
      .mockResolvedValueOnce({ assessment_id: "asmt_recovered", status: "queued" });
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: resumableReviewPayload },
    } });
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.v4:${route.fingerprint}`, "yes");
    const resume = await screen.findByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    fireEvent.click(within(await screen.findByTestId("review-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
    const requestId = mockedResumeHistory.mock.calls[0][1];
    await waitFor(() => expect(resume).toBeEnabled());
    expect(mockedResumeHistory).toHaveBeenCalledOnce();
    fireEvent.click(resume);
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledTimes(2));
    expect(mockedResumeHistory.mock.calls[1][1]).toBe(requestId);
    expect(screen.queryByTestId("review-cloud-tutor-consent")).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("keeps a charged cutoff take and requires fresh consent in %s", async locale => {
    const cloudRoute = { version: 1 as const, available: true, fingerprint: "f".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "google/gemini-4-hydrogen", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(cloudRoute);
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { ...reviewPayload.report.input, provider: "openrouter", cloud_routes: [{
        provider: "openrouter", model: "google/gemini-4-hydrogen", cost_usd: 0.063,
        failure: "paid_tutor_output_limit" }] }, rubric: null,
      scores: { ...reviewPayload.report.scores, final: null }, warnings: ["paid_tutor_output_limit"] } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 0,
        band: "", summary: "", payload },
    } });
    const consentKey = `vostavo.tutor.cloud-consent.v4:${cloudRoute.fingerprint}`;
    window.localStorage.setItem(consentKey, "yes");
    expect(window.localStorage.getItem(consentKey)).toBe("yes");
    expect(await screen.findByTestId("review-warnings")).toHaveTextContent(
      createTranslator(locale)("review.warning_codes.paid_tutor_output_limit_charged", {
        amount: new Intl.NumberFormat(locale, { style: "currency", currency: "USD", minimumFractionDigits: 2,
          maximumFractionDigits: 4 }).format(0.063).replaceAll("\u00a0", " ") }));
    expect(screen.getByText("Full transcript text")).toBeInTheDocument();
    const resume = await screen.findByRole("button", { name: locale === "en" ? "Resume unfinished analysis" : "Riprendi l’analisi incompleta" });
    fireEvent.click(resume);
    expect(await screen.findByTestId("review-cloud-tutor-consent")).toBeInTheDocument();
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it.each(["en", "it"] as const)("requires fresh consent after an invalid paid answer in %s", async locale => {
    const cloudRoute = { version: 1 as const, available: true, fingerprint: "i".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(cloudRoute);
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { ...reviewPayload.report.input, provider: "openrouter", cloud_routes: [{
        provider: "openrouter", model: "vendor/paid", cost_usd: 0.01,
        failure: "paid_tutor_invalid_answer" }] }, rubric: null,
      scores: { ...reviewPayload.report.scores, final: null }, warnings: ["paid_tutor_invalid_answer"] } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 0,
        band: "", summary: "", payload },
    } });
    const consentKey = `vostavo.tutor.cloud-consent.v4:${cloudRoute.fingerprint}`;
    window.localStorage.setItem(consentKey, "yes");
    expect(window.localStorage.getItem(consentKey)).toBe("yes");
    expect(await screen.findByTestId("review-warnings")).toHaveTextContent(
      createTranslator(locale)("review.warning_codes.paid_tutor_invalid_answer_charged", {
        amount: new Intl.NumberFormat(locale, { style: "currency", currency: "USD", minimumFractionDigits: 2,
          maximumFractionDigits: 4 }).format(0.01).replaceAll("\u00a0", " ") }));
    expect(screen.getByText("Full transcript text")).toBeInTheDocument();
    fireEvent.click(await screen.findByRole("button", { name: locale === "en" ? "Resume unfinished analysis" : "Riprendi l’analisi incompleta" }));
    expect(await screen.findByTestId("review-cloud-tutor-consent")).toBeInTheDocument();
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it.each(["en", "it"] as const)("changes connection instead of retrying an unsupported paid format in %s", async locale => {
    const failedRoute = { version: 1 as const, available: true, fingerprint: "u".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid-old", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(failedRoute);
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { ...reviewPayload.report.input, provider: "openrouter", llm_model: "vendor/paid", llm_connection_id: "paid-old" }, rubric: null,
      scores: { ...reviewPayload.report.scores, final: null }, warnings: ["paid_tutor_format_unsupported"] } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 0,
        band: "", summary: "", payload },
    } });
    expect(await screen.findByTestId("review-warnings")).toHaveTextContent(
      createTranslator(locale)("review.warning_codes.paid_tutor_format_unsupported"));
    expect(screen.getByText("Full transcript text")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: locale === "en" ? "Resume unfinished analysis" : "Riprendi l’analisi incompleta" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-action-try-again")).not.toBeInTheDocument();
    const choose = screen.getByRole("button", { name: createTranslator(locale)("tutor_access.choose_another_connection") });
    fireEvent.click(choose);
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it.each([
    ["en", false], ["it", false], ["en", true], ["it", true],
  ] as const)("offers saved Review recovery after a paid backup refused the format (%s, new main: %s)", async (locale, newMain) => {
    const route = { version: 1 as const, available: true, fingerprint: "b".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: newMain ? "vendor/backup" : "vendor/model:free",
        connection_id: newMain ? "replacement" : "free", host: "openrouter.ai", local: false,
        mode: newMain ? "paid" : "free" },
      fallback: { provider: "openrouter", model: "vendor/backup", connection_id: "backup", host: "openrouter.ai", local: false, mode: "paid" } };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { ...reviewPayload.report.input, provider: "openrouter", llm_model: "vendor/model:free", llm_connection_id: "free",
        cloud_routes: [{ provider: "openrouter", model: "vendor/backup", connection_id: "backup",
          failure: "paid_tutor_format_unsupported", cost_usd: 0, request_sent: true }] },
      rubric: null, scores: { ...reviewPayload.report.scores, final: null }, warnings: ["paid_tutor_format_unsupported"] } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 0,
        band: "", summary: "", payload },
    } });
    const resume = await screen.findByRole("button", { name: locale === "en" ? "Resume unfinished analysis" : "Riprendi l’analisi incompleta" });
    fireEvent.click(resume);
    expect(await screen.findByTestId("review-cloud-tutor-consent")).toBeVisible();
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it.each([
    ["en", "paid-new", "vendor/paid"], ["it", "paid-new", "vendor/paid"],
    ["en", "paid-old", "vendor/other"], ["it", "paid-old", "vendor/other"],
  ] as const)("resumes retained feedback after replacing a format-incompatible connection or model in %s (%s, %s)", async (locale, connectionId, model) => {
    const replacementRoute = { version: 1 as const, available: true, fingerprint: "n".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model, connection_id: connectionId, host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(replacementRoute);
    mockedResumeHistory.mockResolvedValue({ assessment_id: "asmt-replacement", status: "queued" });
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { ...reviewPayload.report.input, provider: "openrouter", llm_model: "vendor/paid", llm_connection_id: "paid-old" }, rubric: null,
      scores: { ...reviewPayload.report.scores, final: null }, warnings: ["paid_tutor_format_unsupported"] } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 0,
        band: "", summary: "", payload },
    } });
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.v4:${replacementRoute.fingerprint}`, "yes");
    const resume = await screen.findByRole("button", { name: locale === "en" ? "Resume unfinished analysis" : "Riprendi l’analisi incompleta" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    const consent = await screen.findByTestId("review-cloud-tutor-consent");
    expect(mockedResumeHistory).not.toHaveBeenCalled();
    fireEvent.click(within(consent).getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledWith("report-1", expect.any(String), replacementRoute.fingerprint, true, expect.any(Function)));
  });

  it.each([
    ["en", "vendor/paid", "vendor/paid", false, "llm_unavailable", true],
    ["it", "vendor/paid", "vendor/paid", false, "llm_unavailable", true],
    ["en", "vendor/paid", "vendor/paid", false, "", true],
    ["it", "vendor/paid", "vendor/paid", false, "", true],
    ["en", "vendor/model:free", "vendor/model:free", true, "llm_unavailable", true],
    ["it", "vendor/model:free", "vendor/model:free", true, "llm_unavailable", true],
    ["en", "vendor/model:free", "vendor/paid", false, "llm_unavailable", true],
    ["it", "vendor/model:free", "vendor/paid", false, "llm_unavailable", true],
    ["en", "vendor/paid", "vendor/model:free", false, "llm_unavailable", false],
    ["it", "vendor/paid", "vendor/model:free", false, "llm_unavailable", false],
    ["en", "vendor/paid", "vendor/model:free", false, "paid_tutor_output_limit", false],
    ["it", "vendor/paid", "vendor/model:free", false, "paid_tutor_output_limit", false],
    ["en", "vendor/paid", "vendor/model:free", false, "paid_tutor_format_unsupported", false],
    ["it", "vendor/paid", "vendor/model:free", false, "paid_tutor_format_unsupported", false],
  ] as const)("uses the current route for consent on a retained %s take (%s -> %s, fallback %s, %s)", async (
    locale, priorModel, currentModel, paidFallback, warning, freshConsent,
  ) => {
    const route = { version: 1 as const, available: true, fingerprint: "r".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: currentModel, connection_id: "current", host: "openrouter.ai",
        local: false, mode: currentModel.endsWith(":free") ? "free" : "paid" },
      fallback: paidFallback ? { provider: "openrouter", model: "vendor/paid", connection_id: "fallback",
        host: "openrouter.ai", local: false, mode: "paid" } : null };
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
    mockedResumeHistory.mockResolvedValue({ assessment_id: "asmt-retry", status: "queued" });
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { ...reviewPayload.report.input, provider: "openrouter", llm_model: priorModel,
        llm_connection_id: priorModel === currentModel ? "current" : "prior" }, rubric: null,
      scores: { ...reviewPayload.report.scores, final: null }, warnings: warning ? [warning] : [] } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 0,
        band: "", summary: "", payload },
    } });
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.${freshConsent ? "v4" : "v3"}:${route.fingerprint}`, "yes");
    const resume = await screen.findByRole("button", { name: locale === "en" ? "Resume unfinished analysis" : "Riprendi l’analisi incompleta" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    if (freshConsent) {
      expect(await screen.findByTestId("review-cloud-tutor-consent")).toBeInTheDocument();
      expect(mockedResumeHistory).not.toHaveBeenCalled();
    } else {
      await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledOnce());
      expect(screen.queryByTestId("review-cloud-tutor-consent")).not.toBeInTheDocument();
    }
  });

  it.each([
    ["16_17", "Vostavo is for adults. You must be 18 or older to use this app."],
    ["under_16", "Vostavo is for adults. You must be 18 or older to use this app."],
  ] as const)("keeps %s's retained cloud analysis on this Mac", async (age, message) => {
    window.localStorage.setItem("vostavo.setup.age-band.v1", age);
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue({ version: 1, available: true,
      fingerprint: "f".repeat(64), audio: { provider: "local", model: "small", connection_id: "",
        host: "", local: true, mode: "" }, analysis: { provider: "openrouter", model: "model:free",
        connection_id: "account", host: "openrouter.ai", local: false, mode: "free" }, fallback: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: reviewPayload },
    } });
    const resume = await screen.findByRole("button", { name: "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    expect(await screen.findByRole("alert")).toHaveTextContent(message);
    expect(screen.queryByTestId("review-cloud-tutor-consent")).not.toBeInTheDocument();
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it("refuses a cloud resume when the age answer is missing", async () => {
    window.localStorage.removeItem("vostavo.setup.age-band.v1");
    vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue({ version: 1, available: true,
      fingerprint: "f".repeat(64), audio: { provider: "local", model: "small", connection_id: "",
        host: "", local: true, mode: "" }, analysis: { provider: "chatgpt", model: "gpt-test",
        connection_id: "account", host: "chatgpt.com", local: false, mode: "" }, fallback: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: reviewPayload },
    } });
    const resume = await screen.findByRole("button", { name: "Resume unfinished analysis" });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Confirm that you are 18 or older to continue.");
    expect(mockedResumeHistory).not.toHaveBeenCalled();
  });

  it("keeps polling a graded result until resumed coaching completes", async () => {
    const completedPayload = { ...reviewPayload, report: { ...reviewPayload.report,
      warnings: [], coaching: { ...reviewPayload.report.coaching, coach_summary: "Use a clear closing example." },
    } };
    mockedResumeHistory.mockResolvedValue({ assessment_id: "asmt-coaching", status: "queued" });
    mockedGetAssessmentStatus.mockResolvedValueOnce({
      assessment_id: "asmt-coaching", status: "running", phase: "coaching", progress: 0.6,
      error: null, payload: null, report_path: null, summary: null,
    }).mockResolvedValue({
      assessment_id: "asmt-coaching", status: "completed", phase: "completed", progress: 1,
      error: null, payload: completedPayload, report_path: "/tmp/new-report.json", summary: null,
    });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "", payload: reviewPayload },
    } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Resume unfinished analysis" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Resume unfinished analysis" }));
    await waitFor(() => expect(store.getState().recording.job.status).toBe("running"));
    expect(screen.getByTestId("review-result-estimate")).toHaveTextContent("3.5/5");
    await waitFor(() => expect(store.getState().recording.job.status).toBe("completed"), { timeout: 10000 });
    expect(mockedGetAssessmentStatus).toHaveBeenCalledTimes(2);
    expect(screen.getByTestId("review-coach-takeaway")).toHaveTextContent("Use a clear closing example.");
    expect(screen.getByTestId("review-result-estimate")).toHaveTextContent("3.5/5");
  }, 15000);

  it("describes completed unavailable coaching without promising a future recommendation", async () => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      scores: { ...reviewPayload.report.scores, final: 3.1 },
      coaching: { coach_summary: "", strengths: [], top_3_priorities: [], next_focus: "", next_exercise: "" },
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.1,
        band: "4", summary: "", payload },
    } });
    expect(await screen.findByTestId("review-result-estimate")).toHaveTextContent("3.1/5");
    expect(screen.getByTestId("review-coach-takeaway")).toHaveTextContent(
      createTranslator("en")("review.coaching_unavailable_completed"));
    expect(screen.getByTestId("review-next-step-focus")).toHaveTextContent(
      createTranslator("en")("review.coaching_unavailable_completed"));
    expect(screen.queryByText("The next-step recommendation will appear after assessment.")).not.toBeInTheDocument();
  });

  it("does not turn a three-word attempt into a scored result", async () => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      rubric: undefined,
      checks: { language_pass: true, topic_pass: null, content_validity_pass: null,
        duration_pass: false, min_words_pass: false },
      warnings: ["llm_skipped_low_word_count"],
    } };
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState, review: { reportId: "short", transcript: "bla bla bla", scoreOverall: 3.5,
        band: "4", summary: "Try again", payload },
    } });
    expect(await screen.findByText(/Not enough speech to assess/)).toBeVisible();
    const result = screen.getByTestId("review-result-estimate");
    expect(within(result).getByText("No estimate")).toBeVisible();
    fireEvent.click(within(result).getByText("How this estimate was calculated"));
    expect(within(result).getByText("No scoring method result is available for this recording.")).toBeVisible();
    expect(screen.queryByTestId("review-estimate-text")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-provisional-cefr")).not.toBeInTheDocument();
    expect(screen.getAllByText("There was not enough assessable speech for a score, or this response could not be assessed. Check the quality notes below.")).toHaveLength(1);
    expect(screen.getByTestId("review-metric-score-overall")).not.toHaveTextContent(/\b[1-5]\.\d\b/);
    expect(screen.queryByText(/\d\.\d\/5 · limited proxy/)).not.toBeInTheDocument();
    expect(screen.getByTestId("review-baseline")).not.toHaveTextContent("Pass");
    expect(screen.queryByRole("button", {name: "Resume unfinished analysis"})).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-goal-picker")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("review-action-try-again"));
    expect(await screen.findByTestId("speak.session_summary")).toBeVisible();
    expect(screen.queryByTestId("speak-retry-brief")).not.toBeInTheDocument();
    expect(store.getState().draft.coachingGoal).toBe("");
    expect(store.getState().draft.retryGoalEligible).toBe(false);
  });

  it("keeps a learner's earlier goal after an ineligible retry without suggesting or comparing it", async () => {
    const payload = { ...reviewPayload,
      meta: { ...reviewPayload.meta, practice: { retry_of_session_id: "first" } },
      report: { ...reviewPayload.report, session_id: "second", rubric: {
        recurring_grammar_errors: [{ type: "new_unverified_grammar" }],
        coherence_issues: [{ type: "new_unverified_coherence" }],
        style_suggestions: [{ original: "Old phrase", suggestion: "New unverified style", explanation: "Unverified explanation" }],
      },
        checks: { ...reviewPayload.report.checks, duration_pass: false, min_words_pass: false },
        warnings: ["llm_skipped_low_word_count"],
        coaching: { ...reviewPayload.report.coaching, next_focus: "New unverified advice",
          next_attempt_instruction: "New unverified instruction" },
        progress_delta: { comparison_verified: true, previous_session_id: "first", score_delta: { final: 1 } },
      },
    };
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      draft: { ...validDraftState.draft, retryOfSessionId: "first", coachingGoal: "Finish with one concrete example", retryGoalEligible: true },
      review: { reportId: "second", transcript: "Too short", payload },
    } });
    expect(await screen.findByTestId("review-retry-follow-up")).toHaveTextContent("Finish with one concrete example");
    expect(within(screen.getByTestId("review-next-step-card")).getByTestId("review-retry-follow-up")).toBeVisible();
    expect(screen.queryByTestId("review-goal-picker")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-retry-change")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-next-focus")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-next-step-focus")).toHaveTextContent("The next-step recommendation will appear after assessment.");
    expect(screen.queryByTestId("review-next-step-exercise")).not.toBeInTheDocument();
    expect(screen.queryByText("New unverified advice")).not.toBeInTheDocument();
    expect(screen.queryByText("New unverified instruction")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-style-suggestions")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-next-attempt-instruction")).not.toBeInTheDocument();
    expect(screen.queryByText(/new unverified grammar|new unverified coherence/i)).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-general-practice-tips")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("review-action-try-again"));
    expect(await screen.findByTestId("speak-retry-brief")).toHaveTextContent("Finish with one concrete example");
    expect(store.getState().draft).toMatchObject({ retryOfSessionId: "first", coachingGoal: "Finish with one concrete example", retryGoalEligible: true });
    const saved = JSON.parse(window.localStorage.getItem("vostavo.retry-draft.v2") || "null");
    expect(saved?.draft).toMatchObject({ retryOfSessionId: "first", coachingGoal: "Finish with one concrete example" });
  });

  it.each([
    [false, "review-retry-incompatible", "A score change is unavailable"],
    [true, "review-retry-no-numeric-change", "no overall score change was reported"],
  ])("keeps retry comparison status inside the Coach note when comparable is %s", async (comparable, testId, message) => {
    const payload = { ...reviewPayload,
      meta: { ...reviewPayload.meta, practice: { retry_of_session_id: "first" } },
      report: { ...reviewPayload.report, session_id: "second", warnings: [],
        progress_delta: { comparison_verified: comparable, previous_session_id: "first", score_delta: {} },
      },
    };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      draft: { ...validDraftState.draft, retryOfSessionId: "first", coachingGoal: "Add one concrete detail", retryGoalEligible: true },
      review: { reportId: "second", transcript: "A complete synthetic answer", scoreOverall: 3.5, payload },
    } });
    const coachCard = await screen.findByTestId("review-next-step-card");
    expect(within(coachCard).getByTestId("review-retry-follow-up")).toHaveTextContent("Add one concrete detail");
    expect(within(coachCard).getByTestId(testId)).toHaveTextContent(message);
  });

  it.each([
    ["en", "No visible overall score change."],
    ["it", "Nessuna variazione visibile del punteggio complessivo."],
  ] as const)("shows a truthful zero-change note for a comparable retry in %s", async (locale, message) => {
    const payload = { ...reviewPayload,
      meta: { ...reviewPayload.meta, practice: { retry_of_session_id: "first" } },
      report: { ...reviewPayload.report, session_id: "second", warnings: [],
        scores: { ...reviewPayload.report.scores, final: 3.14 },
        progress_delta: { comparison_verified: true, previous_session_id: "first", score_delta: { final: 0.03 } },
      },
    };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState,
      draft: { ...validDraftState.draft, retryOfSessionId: "first", coachingGoal: "Add one concrete detail", retryGoalEligible: true },
      review: { reportId: "second", transcript: "A complete synthetic answer", scoreOverall: 3.14, payload },
    } });
    const coachCard = await screen.findByTestId("review-next-step-card");
    expect(within(coachCard).getByTestId("review-retry-no-visible-change")).toHaveTextContent(message);
    expect(within(coachCard).queryByTestId("review-retry-no-numeric-change")).not.toBeInTheDocument();
  });

  it.each([
    ["en", "+0.5", "+12.34", "3.6", "3.2", "3.7"],
    ["de", "+0,5", "+12,34", "3,6", "3,2", "3,7"],
    ["it", "+0,5", "+12,34", "3,6", "3,2", "3,7"],
    ["fr", "+0,5", "+12,34", "3,6", "3,2", "3,7"],
    ["es", "+0,5", "+12,34", "3,6", "3,2", "3,7"],
  ] as const)("formats visible Review scores and changes for %s", async (locale, change, pace, score, rules, llm) => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report, warnings: [],
      scores: { ...reviewPayload.report.scores, final: 3.56 },
      rubric: { ...reviewPayload.report.rubric, overall: 3.56 },
      progress_delta: { comparison_verified: true, previous_session_id: "first",
        score_delta: { final: 0.42, overall: 0.42, wpm: 12.34 } },
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale, appState: {
      ...validDraftState,
      review: { reportId: "second", transcript: "A complete synthetic answer", scoreOverall: 3.56, payload },
    } });
    expect(await screen.findByTestId("review-progress")).toHaveTextContent(change);
    expect(screen.getByTestId("review-progress")).toHaveTextContent(pace);
    expect(screen.getByTestId("review-estimate-text")).toHaveTextContent(`${score}/5`);
    expect(screen.getByTestId("review-metric-score-overall")).toHaveTextContent(`${score}/5`);
    expect(screen.getByTestId("review-metric-deterministic-score")).toHaveTextContent(rules);
    expect(screen.getByTestId("review-metric-llm-score")).toHaveTextContent(llm);
    fireEvent.click(screen.getByText(createTranslator(locale)("review.result.how_calculated")));
    const estimate = screen.getByTestId("review-result-estimate");
    expect(estimate).toHaveTextContent(`${score}/5`);
    expect(estimate).not.toHaveTextContent(locale === "en" ? /\b[1-5],\d\b/ : /\b[1-5]\.\d\b/);
  });

  it("allows a learner-written goal on Review when an assessable report has no suggestions", async () => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report, coaching: {
      ...reviewPayload.report.coaching, next_focus: "", top_3_priorities: [],
    } } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState, review: { reportId: "report-1", payload },
    } });
    expect(await screen.findByTestId("review-goal-picker")).toBeVisible();
    expect(screen.getByTestId("review-goal-input")).toHaveValue("");
  });

  it("shows full legacy text on request without seeding a cut-off retry goal", async () => {
    const longSummary = "Clear opening. ".repeat(30);
    const longFocus = "Connect every example to your main point. ".repeat(12);
    const payload = { ...reviewPayload, report: { ...reviewPayload.report, coaching: {
      ...reviewPayload.report.coaching, coach_summary: longSummary, next_focus: longFocus,
    } } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState, review: { reportId: "legacy-long", payload },
    } });
    const coachCard = await screen.findByTestId("review-next-step-card");
    expect(within(coachCard).getByTestId("review-coach-takeaway").textContent?.length).toBeLessThanOrEqual(160);
    expect(screen.getByTestId("review-goal-input")).toHaveValue("");
    const disclosure = within(coachCard).getByTestId("review-legacy-full-text");
    expect(disclosure).not.toHaveAttribute("open");
    fireEvent.click(within(disclosure).getByText("Show full original feedback"));
    expect(disclosure).toHaveTextContent(longSummary.trim());
    expect(disclosure).toHaveTextContent(longFocus.trim());
  });

  it("carries one edited coaching goal into Speak and stores it with the retry draft", async () => {
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "Focus on connectors.", payload: reviewPayload },
    } });
    const goal = await screen.findByTestId("review-goal-input") as HTMLInputElement;
    expect(goal.value).toBe("Connect your examples more clearly.");
    fireEvent.change(goal, { target: { value: "Connect each example to your point" } });
    fireEvent.click(screen.getByTestId("review-action-try-again"));
    expect(await screen.findByTestId("speak-retry-brief")).toHaveTextContent("Connect each example to your point");
    expect(store.getState().draft.coachingGoal).toBe("Connect each example to your point");
    expect(window.localStorage.getItem("vostavo.retry-draft.v2")).toContain("Connect each example to your point");
  });

  it.each(["content_unverified", "invalid_content"])("withholds stale saved grades for %s reports", async state => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState, review: {reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5, band: "4", summary: "Saved report", payload: {
        ...reviewPayload, report: {...reviewPayload.report, rubric: undefined, warnings: [], eligibility: {version: 1, state, metrics_reliable: false, reasons: [], task_complete: null}},
      }},
    }});
    await screen.findByTestId("review-next-step-card");
    const result = screen.getByTestId("review-result-estimate");
    expect(within(result).getByText("No estimate")).toBeVisible();
    fireEvent.click(within(result).getByText("How this estimate was calculated"));
    expect(within(result).getByText("No scoring method result is available for this recording.")).toBeVisible();
    expect(screen.queryByTestId("review-estimate-text")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-provisional-cefr")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-metric-score-overall")).not.toHaveTextContent(/\b[1-5]\.\d\b/);
    expect(screen.queryByText(/\d\.\d\/5 · limited proxy/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", {name: "Resume unfinished analysis"})).not.toBeInTheDocument();
  });

  it("does not offer resume for a legacy invalid report without a rubric or skip warning", async () => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report, rubric: undefined,
      checks: { ...reviewPayload.report.checks, topic_pass: false, content_validity_pass: false },
      warnings: [],
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "Saved report", payload },
    } });
    expect(await screen.findByTestId("review-result-estimate")).toHaveTextContent("No estimate");
    expect(screen.queryByTestId("review-estimate-text")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Resume unfinished analysis" })).not.toBeInTheDocument();
  });

  it("recovers a lost resume response without creating a different submission", async () => {
    mockedResumeHistory.mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValue({assessment_id: "asmt-resume", status: "queued"});
    mockedGetAssessmentStatus.mockResolvedValue({assessment_id:"asmt-resume",status:"running",phase:"scoring_rubric",progress:.5,error:null,payload:null,report_path:null,summary:null});
    const {store} = renderWithProviders(<AppFrame />, {
      initialEntries: ["/review"], locale: "en", appState: {
        ...validDraftState,
        review: {reportId:"report-1",transcript:"Full transcript text",scoreOverall:3.5,band:"4",summary:"Saved partial report",payload:{...reviewPayload,report:{...reviewPayload.report,rubric:undefined,eligibility:{state:"content_unverified"},warnings:["llm_unavailable"]}}},
      },
    });
    await waitFor(() => expect(screen.getByRole("button", {name:"Resume unfinished analysis"})).toBeEnabled());
    fireEvent.click(screen.getByRole("button", {name:"Resume unfinished analysis"}));
    await waitFor(() => expect(mockedResumeHistory).toHaveBeenCalledTimes(2));
    expect(mockedResumeHistory.mock.calls[0][0]).toBe("report-1");
    expect(mockedResumeHistory.mock.calls[0][1]).toBeTruthy();
    expect(mockedResumeHistory.mock.calls[1]).toEqual(mockedResumeHistory.mock.calls[0]);
    await waitFor(() => expect(store.getState().recording.job.assessmentId).toBe("asmt-resume"));
  });

  it("does not offer unfinished-analysis recovery for a fully successful report", async () => {
    renderWithProviders(<AppFrame />, {initialEntries:["/review"],locale:"en",appState:{...validDraftState,
      review:{reportId:"report-1",transcript:"Full transcript text",scoreOverall:3.5,band:"4",summary:"Ready",
        payload:{...reviewPayload,report:{...reviewPayload.report,rubric:{overall:4},warnings:[]}}},
    }});
    await screen.findByTestId("review-next-step-card");
    expect(screen.queryByRole("button",{name:"Resume unfinished analysis"})).not.toBeInTheDocument();
  });

  it("does not offer full re-analysis when an assessable grade has no rubric", async () => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      rubric: undefined, warnings: ["llm_unavailable"],
    } };
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", appState: {
      ...validDraftState,
      review: { reportId: "report-1", transcript: "Full transcript text", scoreOverall: 3.5,
        band: "4", summary: "Saved estimate", payload },
    } });
    expect(await screen.findByTestId("review-result-estimate")).toHaveTextContent("3.5/5");
    expect(screen.queryByRole("button", { name: "Resume unfinished analysis" })).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("shows %s context advice and keeps the transcript available", async locale => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      rubric: undefined, eligibility: {state: "content_unverified"},
      warnings: ["llm_context_too_long"],
    } };
    renderWithProviders(<AppFrame />, {initialEntries: ["/review"], locale, appState: {
      ...validDraftState,
      review: {reportId: "report-1", transcript: "Full transcript text", scoreOverall: null,
        band: "", summary: "", payload},
    }});
    const translate = createTranslator(locale);
    expect(await screen.findByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.llm_context_too_long"));
    expect(screen.getByText(translate("tutor_access.review_missing"))).toBeVisible();
    expect(screen.getByRole("region", {name: translate("review.try_again")})).toHaveTextContent(translate("review.try_again"));
    expect(screen.queryByRole("button", {name: translate("tutor_access.review_setup")})).not.toBeInTheDocument();
    expect(screen.getByTestId("review-record-again")).toHaveAttribute("href", "/session-setup");
    expect(screen.getByTestId("review-record-again")).toHaveTextContent(translate("review.record_again"));
    fireEvent.click(screen.getByTestId("review-evidence-toggle"));
    expect(screen.getByDisplayValue("Full transcript text")).toBeVisible();
  });

  it.each(["en", "it"] as const)("offers a shorter %s next step after context overflow", async locale => {
    const payload = { ...reviewPayload, report: { ...reviewPayload.report,
      input: { ...reviewPayload.report.input, feedback_language: locale, target_duration_sec: 120 },
      coaching: {}, warnings: ["coaching_unavailable", "llm_context_too_long"],
    } };
    renderWithProviders(<AppFrame />, {initialEntries: ["/review"], locale, appState: {
      ...validDraftState, review: {reportId: "context", transcript: "Saved transcript", scoreOverall: 3.5,
        band: "4", summary: "", payload},
    }});
    const nextStep = await screen.findByTestId("review-compact-next-step");
    expect(nextStep).toHaveTextContent(createTranslator(locale)("review.compact_context_too_long_step"));
    expect(nextStep).not.toHaveTextContent(createTranslator(locale)("review.compact_unavailable_step", {duration: 120}));
  });

  it("renders an existing review summary with warnings and evidence", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/review"],
      locale: "en",
      appState: {
        ...validDraftState,
        review: {
          reportId: "report-1",
          transcript: "Full transcript text",
          scoreOverall: 3.5,
          band: "4",
          summary: "Focus on connectors.",
          payload: reviewPayload,
        },
      },
    });

    const nextStepCard = await screen.findByTestId("review-next-step-card");
    expect(nextStepCard).toBeVisible();
    expect(within(nextStepCard).getByText("Coach note")).toBeVisible();
    expect(within(nextStepCard).getByRole("heading", { name: "Your next step" })).toBeVisible();
    const coachTakeaway = within(nextStepCard).getByTestId("review-coach-takeaway");
    expect(coachTakeaway).toHaveAttribute("data-semantic-id", "review-coach-takeaway");
    expect(coachTakeaway).toHaveTextContent("Focus on connectors.");
    expect(within(nextStepCard).getByText("Choose one thing to work on in your next attempt.")).toBeVisible();
    const scoreVisual = screen.getByTestId("review-result-estimate");
    expect(scoreVisual).toHaveAttribute("data-semantic-id", "review-result-estimate");
    expect(within(scoreVisual).queryByRole("progressbar")).not.toBeInTheDocument();
    expect(within(scoreVisual).getByTestId("review-estimate-text")).toHaveTextContent("3.5/5");
    expect(scoreVisual).toHaveTextContent("Position on a 1–5 practice scale");
    expect(scoreVisual).toHaveTextContent("Provisional · not an exam result");
    expect(within(scoreVisual).getByTestId("review-provisional-cefr")).toHaveTextContent("Provisional CEFR B2");
    expect(screen.getByTestId("review-metric-band")).toHaveTextContent("Rounded practice band");
    expect(screen.getByTestId("review-metric-band")).toHaveTextContent("4");
    expect(screen.getByTestId("review-metric-band")).not.toHaveTextContent("B2");
    expect(scoreVisual).toHaveTextContent("3.6/5 · limited proxy");
    expect(scoreVisual).toHaveTextContent("does not assess individual sounds or accent quality");
    fireEvent.click(within(scoreVisual).getByText("How this estimate was calculated"));
    expect(scoreVisual).toHaveTextContent("Reported confidence: low");
    expect(scoreVisual).toHaveTextContent("Source: ASR confidence and pausing proxy; not acoustic pronunciation scoring.");
    expect(within(scoreVisual).getByRole("link", { name: "Read the scoring Guide" })).toHaveAttribute("href", "/guide");
    const focusChip = within(nextStepCard).getByTestId("review-next-step-focus");
    expect(focusChip).toHaveAttribute("data-semantic-id", "review-next-step-focus");
    expect(focusChip).toHaveTextContent(
      "Focus next on: Connect your examples more clearly.",
    );
    expectDecorativeIcon(focusChip);
    const exerciseChip = within(nextStepCard).getByTestId("review-next-step-exercise");
    expect(exerciseChip).toHaveAttribute("data-semantic-id", "review-next-step-exercise");
    expect(exerciseChip).toHaveTextContent(
      "Next exercise: Repeat the task with explicit transitions.",
    );
    expectDecorativeIcon(exerciseChip);
    expect(within(nextStepCard).getByRole("status")).toHaveTextContent(
      "Manual review is recommended before treating this score as final.",
    );
    const tryAgainButton = within(nextStepCard).getByRole("button", { name: "Try again" });
    const changeTaskButton = within(nextStepCard).getByRole("button", { name: "Change task" });
    const historyButton = within(nextStepCard).getByRole("button", { name: "Open history" });
    expect(tryAgainButton).toHaveAttribute("data-semantic-id", "review-action-try-again");
    expect(changeTaskButton).toHaveAttribute("data-semantic-id", "review-action-new-setup");
    expect(historyButton).toHaveAttribute("data-semantic-id", "review-action-view-history");
    expectDecorativeIcon(tryAgainButton);
    expectDecorativeIcon(changeTaskButton);
    expectDecorativeIcon(historyButton);
    expect(screen.getAllByRole("button", { name: "Try again" })).toHaveLength(1);
    // "Try again" is the one filled primary action; goal chips and the other actions are lighter.
    expect(tryAgainButton.className).toMatch(/primary/);
    expect(changeTaskButton.className).toMatch(/secondary/);
    expect(historyButton.className).toMatch(/quiet/);
    expect(within(nextStepCard).getAllByRole("button").filter(button => /primary/.test(button.className))).toEqual([tryAgainButton]);
    const suggestedGoal = within(nextStepCard).getByRole("button", { name: /Suggested:/ });
    expect(suggestedGoal).toHaveAttribute("aria-pressed", "true");
    expect(suggestedGoal.className).not.toMatch(/primary/);

    expect(await screen.findByTestId("review-summary")).toBeVisible();
    expect(screen.queryByTestId("review-coach-summary")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-requires-human-review")).toBeVisible();
    expect(screen.getByTestId("review-warning-item-0")).toHaveTextContent(
      "AI feedback was unavailable or took too long. General practice tips are shown instead.",
    );
    expect(screen.getByText("Warnings")).toBeVisible();
    expect(screen.queryByTestId("review-failed-gates")).not.toBeInTheDocument();
    expect(screen.getByText("Result")).toBeVisible();
    expect(screen.getByRole("heading", { name: "Score details" })).toBeVisible();
    expect(screen.getByRole("heading", { name: "Feedback summary" })).toBeVisible();
    expect(screen.getByRole("heading", { name: "Quality checks" })).toBeVisible();
    expect(screen.getByTestId("review-quality-summary")).toHaveTextContent("5 of 5 checks passed");
    // Each quality check is listed once, visibly, without a second disclosure of the same checks.
    expect(within(screen.getByTestId("review-gates")).getAllByRole("listitem")).toHaveLength(5);
    expect(screen.getByTestId("review-gate-content-validity")).toHaveTextContent("Content validity: Pass");
    expect(screen.getByTestId("review-gate-content-validity")).toBeVisible();
    expect(screen.getAllByText("Content validity: Pass")).toHaveLength(1);
    expect(screen.queryByTestId("review-gates-disclosure")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-duration-explanation")).not.toBeInTheDocument();
    expect(screen.getByTestId("review-baseline")).toHaveTextContent("Pass");
    // Baseline rows use learner-facing metric names instead of raw keys.
    expect(screen.getByTestId("review-baseline-metric-cohesion_markers")).toHaveTextContent("Linking words");
    expect(screen.getByTestId("review-baseline-metric-fluency")).toHaveTextContent("Fluency");
    expect(screen.getByTestId("review-baseline")).not.toHaveTextContent("cohesion_markers");
    expect(screen.getByRole("heading", { name: "Transcript and reference" })).toBeVisible();
    expect(screen.getByTestId("review-evidence-disclosure")).not.toHaveAttribute("open");
    expect(screen.getByTestId("review-evidence-toggle")).toHaveTextContent(
      "Show transcript and reference details",
    );
    fireEvent.click(screen.getByTestId("review-evidence-toggle"));
    expect(screen.getByTestId("review-evidence-disclosure")).toHaveAttribute("open");
    expect(screen.getByDisplayValue("Full transcript text")).toBeVisible();
  });

  it("reconciles an old duration check once, beside the check, with friendly metric names", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/review"],
      locale: "en",
      appState: {
        ...validDraftState,
        review: {
          reportId: "report-short",
          transcript: "Full transcript text",
          scoreOverall: 3.5,
          band: "4",
          summary: "Focus on connectors.",
          payload: {
            ...reviewPayload,
            metrics: { duration_sec: 31.4, speaking_time_sec: 15 },
            baseline_comparison: { level: "B1", targets: {
              wpm: { expected: "≥80", actual: 32.9, status: "not_assessed" },
              fillers: { expected: "≤6", actual: 0, status: "not_assessed" },
              complexity_index: { expected: "-", actual: 0, status: "not_assessed" },
            } },
            report: {
              ...reviewPayload.report,
              input: { expected_language: "en", target_duration_sec: 90 },
              checks: { ...reviewPayload.report.checks, duration_pass: false },
              warnings: [],
              requires_human_review: false,
            },
          },
        },
      },
    });

    const durationCheck = await screen.findByTestId("review-gate-duration");
    expect(durationCheck).toHaveAttribute("data-gate-state", "pass");
    expect(within(durationCheck).getByTestId("review-duration-explanation")).toHaveTextContent(
      "You spoke for 15 of 31 seconds.",
    );
    expect(screen.getAllByText("You spoke for 15 of 31 seconds.")).toHaveLength(1);
    expect(screen.getByTestId("review-quality-summary")).toHaveTextContent("5 of 5 checks passed");
    // The retired duration flag does not create a warning beside the corrected check.
    expect(screen.queryByTestId("review-warnings")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-failed-gates")).not.toBeInTheDocument();
    expect(screen.getAllByText("Duration: Pass")).toHaveLength(1);
    expect(screen.getByTestId("review-baseline-metric-wpm")).toHaveTextContent("Speaking pace (words per minute)");
    expect(screen.getByTestId("review-baseline-metric-fillers")).toHaveTextContent("Filler words");
    expect(screen.getByTestId("review-baseline-metric-complexity_index")).toHaveTextContent("Sentence variety");
  });

  const runningReview = (locale: "en" | "it") => renderWithProviders(<AppFrame />, {
    initialEntries: ["/review"], locale, appState: { ...validDraftState, recording: {
      status: "assessing", assessmentState: "running",
      job: { assessmentId: "asmt-1", status: "running", phase: "transcribing", progress: 0.4, error: "", reportPath: "" },
    } },
  });

  it("keeps polling the same job after two 503s and displays the completed report", async () => {
    const outage = new ApiClientError(503, { code: "runtime_error", detail: "Unavailable" });
    mockedGetAssessmentStatus.mockRejectedValueOnce(outage).mockRejectedValueOnce(outage).mockResolvedValueOnce({
      assessment_id: "asmt-1", status: "completed", phase: "completed", progress: 1,
      error: null, payload: reviewPayload, report_path: "/tmp/report-1.json", summary: null,
    });
    const { store } = runningReview("en");
    await waitFor(() => expect(mockedGetAssessmentStatus).toHaveBeenCalledTimes(2), { timeout: 3000 });
    expect(store.getState().recording.job.assessmentId).toBe("asmt-1");
    expect(await screen.findByText(createTranslator("en")("review.poll_retry"))).toBeVisible();
    expect(await screen.findByTestId("review-summary", {}, { timeout: 8000 })).toBeVisible();
    expect(mockedGetAssessmentStatus.mock.calls.map(([id]) => id)).toEqual(["asmt-1", "asmt-1", "asmt-1"]);
    expect(store.getState().review.reportId).toBe("report-1");
  }, 13000);

  it.each(["en", "it"] as const)("ends polling on 404 and points to saved results (%s)", async locale => {
    mockedGetAssessmentStatus.mockRejectedValueOnce(new ApiClientError(404, { code: "runtime_error", detail: "Missing" }));
    const { store } = runningReview(locale);
    const guard = await screen.findByTestId("review-guard-missing-review");
    expect(store.getState().recording.job.assessmentId).toBeFalsy();
    expect(guard).toHaveTextContent(createTranslator(locale)("review.assessment_missing"));
    expect(within(guard).getByRole("button", { name: createTranslator(locale)("review.view_history") })).toBeVisible();
    expect(mockedGetAssessmentStatus).toHaveBeenCalledOnce();
  });

  it("shows the still-assessing guard when the recording job is still running", async () => {
    runningReview("en");
    expect(await screen.findByTestId("review-guard-still-assessing")).toBeVisible();
    expect(screen.getByRole("button", { name: "Back to Speak" })).toBeVisible();
  });

  it("shows an actionable empty review state when there is no report to show", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/review"],
      locale: "en",
      appState: validDraftState,
    });

    expect(await screen.findByTestId("review-guard-missing-review")).toBeVisible();
    expect(screen.getByText("Nothing to review yet.")).toBeVisible();
    expect(screen.getByText("Complete a speaking session and your results will appear here.")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Start a session" }));

    expect(await screen.findByRole("heading", { name: "Set up today's speaking practice" })).toBeVisible();
  });

  it("restores a completed review from the assessment status endpoint", async () => {
    const queryClient = createQueryClient();
    queryClient.setQueryData(queryKeys.history, { items: [] });
    mockedGetAssessmentStatus.mockResolvedValueOnce({
      assessment_id: "asmt-1",
      status: "completed",
      phase: "finalizing_report",
      progress: 1,
      error: null,
      payload: reviewPayload,
      report_path: "/tmp/report-1.json",
      summary: {
        score_overall: 3.5,
        band: "4",
        next_focus: "Connect your examples more clearly.",
      },
    });

    const { store } = renderWithProviders(<AppFrame />, {
      queryClient,
      initialEntries: ["/review"],
      locale: "en",
      appState: {
        ...validDraftState,
        recording: {
          status: "submitted",
          assessmentState: "completed",
          job: {
            assessmentId: "asmt-1",
            status: "completed",
            phase: "finalizing_report",
            progress: 1,
            error: "",
            reportPath: "",
          },
        },
      },
    });

    expect(await screen.findByTestId("review-summary")).toBeVisible();
    expect(screen.getByText("Focus on connectors.")).toBeVisible();
    expect(mockedGetAssessmentStatus).toHaveBeenCalledTimes(1);
    expect(store.getState().review.reportId).toBe("report-1");
    expect(store.getState().review.transcript).toBe("Full transcript text");
    expect(queryClient.getQueryState(queryKeys.history)?.isInvalidated).toBe(true);
  });

  it("keeps setup details but clears the previous take label on Try again", async () => {
    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/review"],
      locale: "en",
      appState: {
        ...validDraftState,
        draft: { ...validDraftState.draft, labelInput: "Verona P3" },
        recording: { labelInput: "Verona P3" },
        review: {
          reportId: "report-1",
          transcript: "Full transcript text",
          scoreOverall: 3.5,
          band: "4",
          summary: "Focus on connectors.",
          payload: reviewPayload,
        },
      },
    });

    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));

    expect(await screen.findByTestId("speak.status_panel")).toBeVisible();
    expect(store.getState().review.reportId).toBe("");
    expect(store.getState().draft.themeLabel).toBe("The pros and cons of working from home");
    expect(store.getState().draft.labelInput).toBe("");
    expect(store.getState().recording.labelInput).toBe("");
    expect(screen.getByTestId("speak.label")).toHaveValue("");
  });

  it("confirms replacement before Try Again clears the prior saved take", async () => {
    const saved = savedDraftFixture("bern");
    const adapter = draftAdapterFixture([saved]);
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", draftAdapter: adapter,
      appState: { ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text",
        scoreOverall: 3.5, band: "4", summary: "Focus on connectors.", payload: reviewPayload } } });
    fireEvent.click(await screen.findByRole("button", { name: "Continue without resuming" }));
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("dialog", { name: "Confirm action" })).toBeVisible();
    fireEvent.click(screen.getByTestId("local-confirm-cancel"));
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(store.getState().review.reportId).toBe("report-1");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    fireEvent.click(await screen.findByTestId("local-confirm-accept"));
    await waitFor(() => expect(adapter.replaceSetup).toHaveBeenCalledWith(expect.objectContaining({ speakerId: "bern" }), saved));
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(await screen.findByTestId("speak.recording_panel")).toBeVisible();
    expect(store.getState().draft.sessionId).not.toBe(saved.setup.sessionId);
    expect(adapter.saveSetup).not.toHaveBeenCalled();
  });

  it("keeps the reviewed attempt when Try Again replacement storage fails", async () => {
    const saved = savedDraftFixture("bern");
    const adapter = draftAdapterFixture([saved]);
    adapter.replaceSetup.mockRejectedValue(new Error("disk unavailable"));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en", draftAdapter: adapter,
      appState: { ...validDraftState, review: { reportId: "report-1", transcript: "Full transcript text",
        scoreOverall: 3.5, band: "4", summary: "Focus on connectors.", payload: reviewPayload } } });
    fireEvent.click(await screen.findByRole("button", { name: "Continue without resuming" }));
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    fireEvent.click(await screen.findByTestId("local-confirm-accept"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not use local draft storage");
    expect(store.getState().review.reportId).toBe("report-1");
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  });

  it("clears task-specific setup when the learner chooses change task", async () => {
    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/review"],
      locale: "en",
      appState: {
        ...validDraftState,
        review: {
          reportId: "report-1",
          transcript: "Full transcript text",
          scoreOverall: 3.5,
          band: "4",
          summary: "Focus on connectors.",
          payload: reviewPayload,
        },
      },
    });

    fireEvent.click(await screen.findByRole("button", { name: "Change task" }));

    expect(await screen.findByRole("heading", { name: "Set up today's speaking practice" })).toBeVisible();
    await waitFor(() => {
      expect(store.getState().draft.themeLabel).toBe("");
      expect(store.getState().draft.promptText).toBe("");
    });
  });
});
