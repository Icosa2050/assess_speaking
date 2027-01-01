import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { useTutorChoice } from "@/lib/setup/useTutorStatus";
import { AppFrame } from "@/App";
import { RehearsalRoute } from "../RehearsalRoute";
import { renderWithProviders } from "@/test/renderWithProviders";
import { createRehearsal } from "@/lib/rehearsal/session";
import { getRehearsal, listRehearsals, loadPartRecording, saveRehearsal, stageRehearsals, withJournalLock } from "@/lib/rehearsal/storage";
import { commitLearnerRestore } from "@/lib/rehearsal/maintenance";
import { apiClient, ApiClientError } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { cloudConsentKey } from "@/lib/setup/sharing";

const assessableChecks = { language_pass: true, topic_pass: true, content_validity_pass: true,
  duration_pass: true, min_words_pass: true };
const deferred = <T,>() => {
  let resolve!: (value: T) => void;
  let reject!: (reason: Error) => void;
  const promise = new Promise<T>((onResolve, onReject) => { resolve = onResolve; reject = onReject; });
  return { promise, resolve, reject };
};

vi.mock("@/lib/rehearsal/storage", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/rehearsal/storage")>(),
  listRehearsals: vi.fn(),
  getRehearsal: vi.fn(),
  loadPartRecording: vi.fn(),
  saveRehearsal: vi.fn(),
  savePartRecording: vi.fn(async session => session),
  stageRehearsals: vi.fn(),
  commitRehearsals: vi.fn(),
  clearRehearsalMaintenance: vi.fn(),
  withJournalLock: vi.fn(),
}));
vi.mock("@/components/speak/RecorderPanel", () => ({
  RecorderPanel: ({ onFileSelected, onRecordingStarted, onRecordingActiveChange, previewUrl }: {
    onFileSelected: (file: File, duration: number) => void;
    onRecordingStarted?: () => void;
    onRecordingActiveChange?: (active: boolean) => void;
    previewUrl: string;
  }) => <div>
    <button onClick={() => {
      onRecordingActiveChange?.(false);
      onFileSelected(new File(["audio"], "first.webm", { type: "audio/webm" }), 40);
    }}>Finish first take</button>
    <button onClick={() => onFileSelected(new File(["audio"], "short.webm", { type: "audio/webm" }), 1)}>Finish short take</button>
    <button onClick={() => { onRecordingStarted?.(); onRecordingActiveChange?.(true); }}>Start replacement</button>
    <button onClick={() => undefined}>Permission denied</button>
    <span data-testid="rehearsal-preview-url">{previewUrl}</span>
  </div>,
}));
vi.mock("@/lib/api/client", () => ({
  ApiClientError: class extends Error {},
  apiClient: {
    getRuntime: vi.fn().mockResolvedValue({ configured: true, provider: "ollama_local", model: "test", base_url: "http://localhost:11434" }),
    patchRuntimePreferences: vi.fn(),
    getRuntimeSettings: vi.fn().mockResolvedValue({ whisper_model: "small" }),
    getSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getResumeSharingRoute: vi.fn(),
    resumeHistory: vi.fn(),
    getHistoryDetail: vi.fn(),
    getAssessmentByRequest: vi.fn(),
    getHistoryResumeByRequest: vi.fn(),
    getUploadLimits: vi.fn(),
    uploadAudio: vi.fn(),
    createAssessment: vi.fn(),
    getAssessmentStatus: vi.fn(),
  },
}));

beforeEach(() => {
  vi.clearAllMocks();
  window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
  const session = { ...createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: "en",
  }), phase: "speaking" as const };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(loadPartRecording).mockResolvedValue(undefined);
});

const savedTutor = {
  summary: "A clear story.", retry_task: "Retell the trip.", level_comment: "A clear answer.", priorities: [],
  errors: [
    { quote: "I go", correction: "I went", rule: "Use the past tense.", category: "tense_aspect",
      certainty: "sure", asr_artifact: false, listen_to_check: false },
    { quote: "ghost phrase", correction: "invented correction", rule: "Uncertain recognition.", category: "word_order",
      certainty: "possible_asr_artifact", asr_artifact: false, listen_to_check: true },
  ],
};

const openSavedTutorPart = async (locale: "en" | "it", coaching: Record<string, unknown>, reportId: string,
  options: { warnings?: string[]; input?: Record<string, unknown> } = {}) => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: locale,
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(loadPartRecording).mockResolvedValue(undefined);
  vi.mocked(apiClient.getHistoryDetail).mockResolvedValue({ payload: { report: {
    session_id: reportId, metrics: { duration_sec: 90 }, scores: { final: 3.5, llm: 3.5 },
    checks: assessableChecks, eligibility: { state: "assessable" }, rubric: {},
    warnings: options.warnings || [], input: options.input || {},
    tutor: savedTutor, coaching,
  } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  return screen.findByTestId("rehearsal-result-0");
};

const openFailedPaidPart = async (locale: "en" | "it", warning: string, cost: number | null = null,
  contentUnverified = false, includeSecond = false) => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "openrouter", model: "vendor/paid", baseUrl: "", whisper: "small", feedbackLanguage: locale,
  });
  session.phase = "review";
  session.parts = [{ ...session.parts[0], recorded: true, reportId: "failed-report", audioId: "saved-audio" }];
  if (includeSecond) session.parts.push({ ...session.parts[0], id: "first-other-part", reportId: "first-other-report" });
  const second = includeSecond ? structuredClone(session) : null;
  if (second) {
    second.id = "another-rehearsal";
    second.speaker = "Bea";
    second.parts[0] = { ...second.parts[0], id: "another-part", reportId: "another-report" };
  }
  const report = { session_id: "failed-report", metrics: { duration_sec: 90 }, scores: { final: null },
    checks: { ...assessableChecks, content_validity_pass: contentUnverified ? null : true },
    eligibility: { state: contentUnverified ? "content_unverified" : "assessable" }, rubric: null, warnings: [warning],
    input: { provider: "openrouter", llm_model: "vendor/paid", llm_connection_id: "paid",
      feedback_language: locale, cloud_routes: [{ provider: "openrouter", model: "vendor/paid", connection_id: "paid",
        failure: warning, cost_usd: cost, request_sent: true }] },
    coaching: { coach_summary: "Rule-based advice.", next_focus: "Practise the sequence." } };
  const route = { version: 1 as const, available: true, fingerprint: "p".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai",
      local: false, mode: "paid" }, fallback: null };
  vi.mocked(listRehearsals).mockResolvedValue(second ? [session, second] : [session]);
  vi.mocked(getRehearsal).mockImplementation(async id => id === session.id ? session : second ?? undefined);
  vi.mocked(loadPartRecording).mockResolvedValue(undefined);
  const detail = { payload: { report, transcript_full: "Saved transcript" } } as
    Awaited<ReturnType<typeof apiClient.getHistoryDetail>>;
  vi.mocked(apiClient.getHistoryDetail).mockResolvedValue(detail);
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
  vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(route);
  vi.mocked(saveRehearsal).mockImplementation(async next => next);
  vi.mocked(withJournalLock).mockImplementation(async action => action({} as Parameters<typeof action>[0]));
  Object.defineProperty(navigator, "locks", { configurable: true, value: {
    request: vi.fn(async (_key: string, _options: unknown, action: (lock: object) => Promise<unknown>) => action({})),
  } });
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  await screen.findByTestId("rehearsal-result-0");
  return { session, route, report, second };
};

it.each(["en", "it"] as const)("keeps only confirmed saved Tutor coaching in rehearsal (%s)", async locale => {
  const safeSummary = "Your story has a clear sequence. ".repeat(8).trim();
  const unsafeStep = `${"Add one clear detail. ".repeat(9)}Then repeat ghost phrase.`;
  const result = await openSavedTutorPart(locale, {
    summary: safeSummary, next_step: unsafeStep, feedback_language: locale, practice_language: "en",
    fixes: [
      { you_said: "I go", better: "I went", why: "Use the past tense." },
      { you_said: "ghost phrase", better: "invented correction", why: "Uncertain recognition." },
    ],
  }, `mixed-${locale}`);
  const score = screen.getByText(createTranslator(locale)("rehearsal.score")).nextElementSibling;
  expect(score).toHaveTextContent(locale === "it" ? "3,5" : "3.5");
  expect(score).not.toHaveTextContent(locale === "it" ? "3.5" : "3,5");
  expect(await screen.findByTestId("rehearsal-coaching-summary-0")).toHaveTextContent("Your story has a clear sequence.");
  expect(result).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
  expect(screen.getByTestId("rehearsal-compact-fixes-0")).toHaveTextContent("I went");
  expect(screen.getByTestId("rehearsal-compact-fixes-0")).not.toHaveTextContent("ghost phrase");
  expect(screen.queryByTestId("rehearsal-next-step-0")).not.toBeInTheDocument();
  const full = screen.getByTestId("rehearsal-full-feedback-0");
  fireEvent.click(full.querySelector("summary")!);
  expect(full).toHaveTextContent(safeSummary);
  expect(full).not.toHaveTextContent("ghost phrase");
  expect(result).not.toHaveTextContent("invented correction");
});

it.each(["en", "it"] as const)("omits wholly filtered saved Tutor coaching without a false failure (%s)", async locale => {
  const result = await openSavedTutorPart(locale, {
    summary: "Repeat ghost phrase.", next_step: "Use invented correction.",
    feedback_language: locale, practice_language: "en",
    fixes: [{ you_said: "ghost phrase", better: "invented correction", why: "Uncertain recognition." }],
  }, `filtered-${locale}`);
  expect(result).toHaveTextContent(createTranslator(locale)("rehearsal.score"));
  expect(screen.queryByTestId("rehearsal-coaching-summary-0")).not.toBeInTheDocument();
  expect(screen.queryByTestId("rehearsal-next-step-0")).not.toBeInTheDocument();
  expect(screen.queryByTestId("rehearsal-compact-fixes-0")).not.toBeInTheDocument();
  expect(screen.queryByTestId("rehearsal-full-feedback-0")).not.toBeInTheDocument();
  expect(result).not.toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
  expect(result).not.toHaveTextContent(createTranslator(locale)("rehearsal.report_missing"));
  expect(result).not.toHaveTextContent(createTranslator(locale)("review.compact_unavailable_summary"));
});

it.each(["en", "it"] as const)("labels a confirmed fix when other saved Tutor text is filtered (%s)", async locale => {
  const result = await openSavedTutorPart(locale, {
    summary: "Repeat ghost phrase.", next_step: "Use invented correction.",
    feedback_language: locale, practice_language: "en",
    fixes: [{ you_said: "I go", better: "I went", why: "Use the past tense." }],
  }, `fix-only-${locale}`);
  expect(result).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
  expect(screen.queryByTestId("rehearsal-coaching-summary-0")).not.toBeInTheDocument();
  expect(screen.getByTestId("rehearsal-compact-fixes-0")).toHaveTextContent("I went");
  expect(result).not.toHaveTextContent("ghost phrase");
  expect(result).not.toHaveTextContent("invented correction");
});

it.each(["en", "it"] as const)("filters full legacy text in an older saved rehearsal report (%s)", async locale => {
  const safeSummary = "This older report describes a clear story. ".repeat(7).trim();
  const unsafeFocus = `${"Connect examples to the main idea. ".repeat(7)}Avoid ghost phrase.`;
  const result = await openSavedTutorPart(locale, { coach_summary: safeSummary, next_focus: unsafeFocus }, `legacy-${locale}`);
  expect(await screen.findByTestId("rehearsal-coaching-summary-0")).toHaveTextContent("This older report describes a clear story.");
  expect(result).toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
  expect(screen.queryByTestId("rehearsal-next-step-0")).not.toBeInTheDocument();
  const full = screen.getByTestId("rehearsal-full-feedback-0");
  fireEvent.click(full.querySelector("summary")!);
  expect(full).toHaveTextContent(safeSummary);
  expect(full).not.toHaveTextContent("ghost phrase");
});

it.each((["en", "it"] as const).flatMap(locale =>
  ["llm_invalid_schema", "llm_unavailable", "coaching_unavailable"].map(warning => ({ locale, warning }))))(
  "keeps safe saved fallback coaching with an empty compact placeholder ($locale, $warning)", async ({ locale, warning }) => {
    const safeSummary = "Rule-based practice tip. ".repeat(9).trim();
    const safeNextStep = "Add one clear detail. ".repeat(9).trim();
    const result = await openSavedTutorPart(locale,
      { coach_summary: safeSummary, next_focus: safeNextStep },
      `fallback-${warning}-${locale}`, { warnings: [warning], input: { feedback_language: locale, expected_language: "en" } });
    expect(await screen.findByTestId("rehearsal-coaching-summary-0")).toHaveTextContent("Rule-based practice tip.");
    expect(screen.getByTestId("rehearsal-next-step-0")).toHaveTextContent("Add one clear detail.");
    const full = screen.getByTestId("rehearsal-full-feedback-0");
    fireEvent.click(full.querySelector("summary")!);
    expect(full).toHaveTextContent(safeSummary);
    expect(full).toHaveTextContent(safeNextStep);
    expect(result).not.toHaveTextContent(createTranslator(locale)("review.compact_unavailable_summary"));
    expect(result).not.toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
  });

it.each(["en", "it"] as const)("does not revive doubtful compact or legacy coaching (%s)", async locale => {
  const result = await openSavedTutorPart(locale, {
    summary: "Repeat ghost phrase.", next_step: "Use invented correction.",
    coach_summary: "Repeat ghost phrase.", next_focus: "Use invented correction.",
    feedback_language: locale, practice_language: "en",
  }, `unsafe-legacy-${locale}`);
  expect(screen.queryByTestId("rehearsal-coaching-summary-0")).not.toBeInTheDocument();
  expect(screen.queryByTestId("rehearsal-next-step-0")).not.toBeInTheDocument();
  expect(result).not.toHaveTextContent("ghost phrase");
  expect(result).not.toHaveTextContent("invented correction");
});

it.each(((["en", "it"] as const).flatMap(locale => [
  "paid_tutor_output_limit", "paid_tutor_invalid_answer", "paid_tutor_format_unsupported",
  "llm_unavailable",
].map(warning => ({ locale, warning }))))) (
  "shows saved paid failure and recovery in rehearsal ($locale, $warning)", async ({ locale, warning }) => {
    await openFailedPaidPart(locale, warning, warning === "paid_tutor_format_unsupported" ? null : 0.063);
    const result = await screen.findByTestId("rehearsal-result-0");
    expect(result.textContent?.replace(/\s/g, " ")).toContain(createTranslator(locale)(`review.warning_codes.${warning}${warning === "paid_tutor_format_unsupported" ? "" : warning === "llm_unavailable" ? "_paid_charged" : "_charged"}`,
      { amount: new Intl.NumberFormat(locale, { style: "currency", currency: "USD", minimumFractionDigits: 2,
        maximumFractionDigits: 4 }).format(0.063) }).replace(/\s/g, " "));
    expect(result).toHaveTextContent(createTranslator(locale)("rehearsal.resume_saved_part"));
    expect(result).toHaveTextContent(createTranslator(locale)("rehearsal.retry"));
    if (warning === "paid_tutor_format_unsupported") {
      expect(within(result).getByTestId("review-choose-another-connection")).toBeVisible();
    }
  });

it.each(["en", "it"] as const)("resumes one saved paid rehearsal part with one fresh yes (%s)", async locale => {
  const { session, route } = await openFailedPaidPart(locale, "paid_tutor_output_limit", 0.063);
  window.localStorage.setItem(cloudConsentKey(route), "yes");
  const pending = deferred<Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>>();
  vi.mocked(apiClient.resumeHistory).mockResolvedValue({ assessment_id: "resumed-job", status: "queued" });
  vi.mocked(apiClient.getAssessmentStatus).mockReturnValue(pending.promise);
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  const consent = await screen.findByTestId("rehearsal-resume-consent-0");
  expect(apiClient.resumeHistory).not.toHaveBeenCalled();
  const confirm = within(consent).getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") });
  fireEvent.click(confirm);
  fireEvent.click(confirm);
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
  expect(apiClient.resumeHistory).toHaveBeenCalledWith("failed-report", expect.any(String), route.fingerprint, true, expect.any(Function));
  await waitFor(() => expect(session.parts[0].resumeJobId).toBe("resumed-job"));
  expect(session.parts[0].reportId).toBe("failed-report");
  pending.resolve({ assessment_id: "resumed-job", phase: "done", progress: 1, status: "completed",
    payload: { report: { session_id: "recovered-report" } } } as Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  await waitFor(() => expect(session.parts[0].reportId).toBe("recovered-report"));
  expect(session.parts[0].resumeJobId).toBeUndefined();
});

it.each((["en", "it"] as const).flatMap(locale => ["timeout", "server"].map(failure => ({ locale, failure }))))(
  "keeps a saved-part receipt after an uncertain resume response ($locale, $failure)", async ({ locale, failure }) => {
    const { session } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer");
    const lostReply = failure === "timeout" ? new DOMException("Timed out", "AbortError")
      : Object.assign(new ApiClientError(503, { code: "runtime_error", detail: "Server unavailable" }), { responseStatus: 503 });
    vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(lostReply);
    fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
    fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
    const receipt = session.parts[0].resumeRequestId;
    expect(receipt).toBeTruthy();
    expect(session.parts[0].resumeRequestFingerprint).toBe("p".repeat(64));
    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValueOnce({ assessment_id: "accepted-resume",
      status: "running", report_id: null });
    vi.mocked(apiClient.getAssessmentStatus).mockResolvedValueOnce({ assessment_id: "accepted-resume", phase: "done",
      progress: 1, status: "completed", payload: { report: { session_id: "accepted-report" } } } as
      Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
    fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith(receipt, {
      audioId: session.parts[0].audioId, speakerId: "Alex", sharingFingerprint: "p".repeat(64),
    }));
    await waitFor(() => expect(session.parts[0].reportId).toBe("accepted-report"));
    expect(apiClient.resumeHistory).toHaveBeenCalledOnce();
  });

it.each(["en", "it"] as const)("recovers a restored saved-part receipt without a local audio ID (%s)", async locale => {
  const { session } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer");
  session.parts[0].audioId = undefined;
  session.parts[0].resumeRequestId = "saved-receipt";
  session.parts[0].resumeRequestFingerprint = "p".repeat(64);
  vi.mocked(apiClient.getHistoryResumeByRequest).mockResolvedValueOnce({ assessment_id: "accepted-resume",
    status: "running", report_id: null });
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValueOnce({ assessment_id: "accepted-resume", phase: "done",
    progress: 1, status: "completed", payload: { report: { session_id: "accepted-report" } } } as
    Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  await waitFor(() => expect(apiClient.getHistoryResumeByRequest).toHaveBeenCalledWith(
    "failed-report", "saved-receipt", "p".repeat(64)));
  await waitFor(() => expect(session.parts[0].reportId).toBe("accepted-report"));
  expect(apiClient.resumeHistory).not.toHaveBeenCalled();
});

it.each(["en", "it"] as const)("keeps safe rule guidance but no grade or AI label after paid failure (%s)", async locale => {
  await openFailedPaidPart(locale, "paid_tutor_invalid_answer", .01, true);
  const result = await screen.findByTestId("rehearsal-result-0");
  expect(result).toHaveTextContent("Rule-based advice.");
  expect(result).toHaveTextContent("Practise the sequence.");
  expect(within(result).getByTestId("rehearsal-ineligible-0")).toBeVisible();
  expect(within(result).queryByText(createTranslator(locale)("age_gate.ai_label"))).not.toBeInTheDocument();
  expect(result.querySelectorAll("dd")[2]).toHaveTextContent("—");
});

it.each(["en", "it"] as const)("reuses remembered consent for a free saved-part resume (%s)", async locale => {
  const { route } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer");
  const freeRoute = { ...route, analysis: { ...route.analysis, model: "vendor/model:free", mode: "free" } };
  vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(freeRoute);
  window.localStorage.setItem(cloudConsentKey(freeRoute), "yes");
  vi.mocked(apiClient.resumeHistory).mockResolvedValue({ assessment_id: "free-resume", status: "queued" });
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "free-resume", phase: "done",
    progress: 1, status: "completed", payload: { report: { session_id: "free-result" } } } as
    Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
  expect(screen.queryByTestId("rehearsal-resume-consent-0")).not.toBeInTheDocument();
});

it.each(["en", "it"] as const)("finds a running saved-part resume after restart (%s)", async locale => {
  const { session } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer", 0.063);
  let stored = structuredClone(session);
  vi.mocked(getRehearsal).mockImplementation(async () => structuredClone(stored));
  vi.mocked(listRehearsals).mockImplementation(async () => [structuredClone(stored)]);
  vi.mocked(saveRehearsal).mockImplementation(async next => {
    stored = structuredClone(next);
    return next;
  });
  vi.mocked(apiClient.resumeHistory).mockResolvedValue({ assessment_id: "resumed-job", status: "queued" });
  vi.mocked(apiClient.getAssessmentStatus).mockImplementationOnce(async (_id, options) => new Promise((_resolve, reject) => {
    options?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
  }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(stored.parts[0].resumeJobId).toBe("resumed-job"));
  expect(stored.parts[0].reportId).toBe("failed-report");
  cleanup();
  const completed = { assessment_id: "resumed-job", phase: "done", progress: 1,
    status: "completed", payload: { report: { session_id: "recovered-report" } } } as
    Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>;
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue(completed);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  await waitFor(() => expect(stored.parts[0].reportId).toBe("recovered-report"));
  expect(apiClient.resumeHistory).toHaveBeenCalledOnce();
  expect(apiClient.getAssessmentStatus).toHaveBeenCalledWith("resumed-job", expect.anything());
});

it.each(["en", "it"] as const)("finds a saved-part job after its submit reply is lost (%s)", async locale => {
  const { session, route } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer", 0.063);
  vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(new TypeError("Reply lost"));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
  const requestId = vi.mocked(apiClient.resumeHistory).mock.calls[0][1];
  expect(session.parts[0].resumeRequestId).toBe(requestId);
  expect(session.parts[0].resumeRequestFingerprint).toBe(route.fingerprint);
  vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "accepted-job", status: "queued", report_id: null });
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "accepted-job", phase: "done",
    progress: 1, status: "completed", payload: { report: { session_id: "recovered-report" } } } as
    Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  await waitFor(() => expect(session.parts[0].reportId).toBe("recovered-report"));
  expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith(requestId, {
    audioId: "saved-audio", speakerId: "Alex", sharingFingerprint: route.fingerprint,
  });
  expect(apiClient.resumeHistory).toHaveBeenCalledOnce();
});

it.each(["en", "it"] as const)("finds the same saved-part job after reopening Rehearsal (%s)", async locale => {
  const { session, route } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer", 0.063);
  let stored = structuredClone(session);
  vi.mocked(getRehearsal).mockImplementation(async () => structuredClone(stored));
  vi.mocked(listRehearsals).mockImplementation(async () => [structuredClone(stored)]);
  vi.mocked(saveRehearsal).mockImplementation(async next => { stored = structuredClone(next); return next; });
  vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(new TypeError("Reply lost"));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
  const requestId = vi.mocked(apiClient.resumeHistory).mock.calls[0][1];
  expect(stored.parts[0].resumeRequestId).toBe(requestId);
  cleanup();
  vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "accepted-job", status: "queued", report_id: null });
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "accepted-job", phase: "done",
    progress: 1, status: "completed", payload: { report: { session_id: "recovered-report" } } } as
    Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  await waitFor(() => expect(stored.parts[0].reportId).toBe("recovered-report"));
  expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith(requestId, {
    audioId: "saved-audio", speakerId: "Alex", sharingFingerprint: route.fingerprint,
  });
  expect(apiClient.resumeHistory).toHaveBeenCalledOnce();
});

it("clears a saved-part resume receipt after a clear preflight refusal", async () => {
  const { session } = await openFailedPaidPart("en", "paid_tutor_invalid_answer", 0.063);
  vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(Object.assign(
    new ApiClientError(402, { code: "review_limit", detail: "limit" }), { responseStatus: 402, code: "review_limit" }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator("en")("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
  await waitFor(() => expect(session.parts[0].resumeRequestId).toBeUndefined());
  expect(session.parts[0].resumeRequestFingerprint).toBeUndefined();
});

it.each(["en", "it"] as const)("looks up a saved resume request after a lost reply and route change (%s)", async locale => {
  const { session, route } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer", 0.063);
  vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(new TypeError("Reply lost"));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
  const requestId = vi.mocked(apiClient.resumeHistory).mock.calls[0][1];
  expect(session.parts[0].resumeRequestId).toBe(requestId);
  expect(session.parts[0].resumeRequestFingerprint).toBe(route.fingerprint);
  expect(session.parts[0].reportId).toBe("failed-report");
  const routeReadsBeforeRestart = vi.mocked(apiClient.getResumeSharingRoute).mock.calls.length;
  cleanup();
  const changedRoute = { ...route, fingerprint: "q".repeat(64),
    analysis: { ...route.analysis, connection_id: "another-account", model: "vendor/other-paid" } };
  vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue(changedRoute);
  vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "resumed-job", status: "queued", report_id: null });
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "resumed-job", phase: "done", progress: 1,
    status: "completed", payload: { report: { session_id: "recovered-report" } } } as
    Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  await waitFor(() => expect(session.parts[0].reportId).toBe("recovered-report"));
  expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith(requestId, {
    audioId: "saved-audio", speakerId: "Alex", sharingFingerprint: route.fingerprint,
  });
  expect(apiClient.resumeHistory).toHaveBeenCalledOnce();
  expect(apiClient.getResumeSharingRoute).toHaveBeenCalledTimes(routeReadsBeforeRestart);
});

it.each(["en", "it"] as const)("opens a running saved-part resume after a route conflict (%s)", async locale => {
  const { session } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer", 0.063);
  vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(Object.assign(new ApiClientError(409, { code: "resume_running", detail: "running" }),
    { code: "resume_running", assessmentId: "asmt_running", resumeProvider: "openrouter", resumeModel: "vendor/old", responseStatus: 409 }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  expect(await screen.findByRole("alert")).toHaveTextContent(createTranslator(locale)("review.resume_running"));
  expect(screen.getByRole("alert")).toHaveTextContent("openrouter · vendor/old");
  expect(session.parts[0].reportId).toBe("failed-report");
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "asmt_running", phase: "done",
    progress: 1, status: "completed", payload: { report: { session_id: "recovered-report" } } } as
    Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  fireEvent.click(await screen.findByTestId("rehearsal-open-running-0"));
  await waitFor(() => expect(session.parts[0].reportId).toBe("recovered-report"));
  expect(apiClient.resumeHistory).toHaveBeenCalledOnce();
  expect(apiClient.getAssessmentStatus).toHaveBeenCalledWith("asmt_running", expect.anything());
});

it.each(["newer-job", "newer-receipt"] as const)("does not replace a %s saved by another rehearsal tab", async newer => {
  const { session } = await openFailedPaidPart("en", "paid_tutor_invalid_answer", 0.063);
  vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(Object.assign(new ApiClientError(409, { code: "resume_running", detail: "running" }),
    { code: "resume_running", assessmentId: "older-job", resumeProvider: "openrouter", resumeModel: "vendor/old", responseStatus: 409 }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator("en")("tutor.consent_confirm") }));
  expect(await screen.findByTestId("rehearsal-open-running-0")).toBeVisible();
  const conflictedRequestId = session.parts[0].resumeRequestId;
  if (newer === "newer-job") {
    session.parts[0].resumeJobId = "newer-job";
    vi.mocked(apiClient.getAssessmentStatus).mockRejectedValueOnce(new ApiClientError(503, {
      code: "runtime_error", detail: "Status unavailable",
    }));
  }
  else {
    session.parts[0].resumeRequestId = "newer-receipt";
    vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValueOnce(new ApiClientError(503, {
      code: "runtime_error", detail: "Lookup unavailable",
    }));
  }
  fireEvent.click(screen.getByTestId("rehearsal-open-running-0"));
  await waitFor(() => expect(screen.queryByTestId("rehearsal-open-running-0")).not.toBeInTheDocument());
  expect(session.parts[0].resumeJobId).toBe(newer === "newer-job" ? "newer-job" : undefined);
  expect(session.parts[0].resumeRequestId).toBe(newer === "newer-receipt" ? "newer-receipt" : conflictedRequestId);
  expect(apiClient.getAssessmentStatus).not.toHaveBeenCalledWith("older-job", expect.anything());
});

it.each(["en", "it"] as const)("does not offer another rehearsal's running resume (%s)", async locale => {
  const { session: first, second } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer", 0.063, false, true);
  if (!second) throw new Error("Second rehearsal fixture was not created");
  const otherPartId = first.parts[1]?.reportId;
  vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(Object.assign(new ApiClientError(409, { code: "resume_running", detail: "running" }),
    { code: "resume_running", assessmentId: "asmt_running", resumeProvider: "openrouter", resumeModel: "vendor/old", responseStatus: 409 }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  expect(await screen.findByTestId("rehearsal-open-running-0")).toBeVisible();
  fireEvent.click(screen.getByTestId("rehearsal-back"));
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Bea/ }));
  await screen.findByTestId("rehearsal-result-0");
  expect(screen.queryByTestId("rehearsal-open-running-0")).not.toBeInTheDocument();
  expect(second.parts[0].reportId).toBe("another-report");
  expect(first.parts[1]?.reportId).toBe(otherPartId);
  expect(apiClient.getAssessmentStatus).not.toHaveBeenCalled();
});

it.each(["en", "it"] as const)("uses a new request ID after a running saved-part resume fails and is approved again (%s)", async locale => {
  const { session } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer", 0.063);
  vi.mocked(apiClient.resumeHistory).mockRejectedValueOnce(Object.assign(new ApiClientError(409, { code: "resume_running", detail: "running" }),
    { code: "resume_running", assessmentId: "asmt_running", resumeProvider: "openrouter", resumeModel: "vendor/old", responseStatus: 409 }))
    .mockResolvedValueOnce({ assessment_id: "asmt_new", status: "queued" });
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
  const firstId = vi.mocked(apiClient.resumeHistory).mock.calls[0][1];
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValueOnce({ assessment_id: "asmt_running", phase: "failed",
    progress: 1, status: "failed", error: { code: "runtime_error", detail: "Earlier feedback failed" }, payload: null } as
    Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  fireEvent.click(await screen.findByTestId("rehearsal-open-running-0"));
  await waitFor(() => expect(apiClient.getAssessmentStatus).toHaveBeenCalledWith("asmt_running", expect.anything()));
  expect(session.parts[0].resumeJobId).toBeUndefined();
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  expect(await screen.findByTestId("rehearsal-resume-consent-0")).toBeVisible();
  expect(apiClient.resumeHistory).toHaveBeenCalledOnce();
  fireEvent.click(within(screen.getByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledTimes(2));
  expect(vi.mocked(apiClient.resumeHistory).mock.calls[1][1]).not.toBe(firstId);
});

it.each(["en", "it"] as const)("asks again only after a saved resume request is absent (%s)", async locale => {
  const { session, route } = await openFailedPaidPart(locale, "paid_tutor_output_limit", 0.063);
  session.parts[0].resumeRequestId = "missing-request";
  session.parts[0].resumeRequestFingerprint = "old-fingerprint";
  const absent = Object.assign(new ApiClientError(404, { code: "runtime_error", detail: "not found" }), { responseStatus: 404 });
  vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValueOnce(absent);
  vi.mocked(apiClient.resumeHistory).mockResolvedValue({ assessment_id: "resumed-job", status: "queued" });
  vi.mocked(apiClient.getAssessmentStatus).mockImplementationOnce(async (_id, options) => new Promise((_resolve, reject) => {
    options?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
  }));
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  expect(await screen.findByTestId("rehearsal-resume-consent-0")).toBeVisible();
  expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith("missing-request", {
    audioId: "saved-audio", speakerId: "Alex", sharingFingerprint: "old-fingerprint",
  });
  expect(apiClient.resumeHistory).not.toHaveBeenCalled();
  fireEvent.click(within(screen.getByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.resumeHistory).toHaveBeenCalledOnce());
  expect(vi.mocked(apiClient.resumeHistory).mock.calls[0][1]).not.toBe("missing-request");
  expect(apiClient.resumeHistory).toHaveBeenCalledWith("failed-report", expect.any(String), route.fingerprint,
    true, expect.any(Function));
});

it.each(["en", "it"] as const)("requires another model before resuming an unsupported saved part (%s)", async locale => {
  const { route } = await openFailedPaidPart(locale, "paid_tutor_format_unsupported");
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  expect(await screen.findByRole("alert")).toHaveTextContent(createTranslator(locale)("review.warning_codes.paid_tutor_format_unsupported"));
  expect(apiClient.resumeHistory).not.toHaveBeenCalled();
  vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue({ ...route,
    analysis: { ...route.analysis, model: "vendor/other-paid", connection_id: "other" } });
  fireEvent.click(screen.getByTestId("rehearsal-resume-0"));
  expect(await screen.findByTestId("rehearsal-resume-consent-0")).toBeVisible();
});

it.each([
  ["en", false], ["it", false], ["en", true], ["it", true],
] as const)("offers saved-part recovery after a paid backup refused the format (%s, new main: %s)", async (locale, newMain) => {
  const { report, route } = await openFailedPaidPart(locale, "paid_tutor_format_unsupported");
  report.input.provider = "openrouter";
  report.input.llm_model = "vendor/model:free";
  report.input.llm_connection_id = "free";
  report.input.cloud_routes = [{ provider: "openrouter", model: "vendor/backup", connection_id: "backup",
    failure: "paid_tutor_format_unsupported", cost_usd: 0, request_sent: true }];
  vi.mocked(apiClient.getResumeSharingRoute).mockResolvedValue({ ...route,
    analysis: { ...route.analysis, model: newMain ? "vendor/backup" : "vendor/model:free",
      connection_id: newMain ? "replacement" : "free", mode: newMain ? "paid" : "free" },
    fallback: { ...route.analysis, model: "vendor/backup", connection_id: "backup" } });
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  expect(await screen.findByTestId("rehearsal-resume-consent-0")).toBeVisible();
  expect(apiClient.resumeHistory).not.toHaveBeenCalled();
});
const openTwoPartFeedback = async (locale: "en" | "it", provider: string, host: string, model: string,
  { existingJobs = 0, routeAvailable = true }: { existingJobs?: number; routeAvailable?: boolean } = {}) => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider, model, baseUrl: "", whisper: "small", feedbackLanguage: locale,
  });
  session.phase = "review";
  session.parts = session.parts.slice(0, 2).map(part => ({ ...part, recorded: true, audioId: `audio-${part.id}` }));
  session.parts.slice(0, existingJobs).forEach((part, index) => { part.jobId = `existing-job-${index + 1}`; });
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: routeAvailable, fingerprint: "m".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider, model, connection_id: "account", host, local: false, mode: "" }, fallback: null });
  vi.mocked(apiClient.createAssessment).mockImplementation(async () => ({ assessment_id: `job-${vi.mocked(apiClient.createAssessment).mock.calls.length}` } as Awaited<ReturnType<typeof apiClient.createAssessment>>));
  vi.mocked(apiClient.getAssessmentStatus).mockImplementation(async id => ({ assessment_id: id, phase: "completed", progress: 1,
    status: "completed", payload: { report: { session_id: `report-${id}` } } } as Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>));
  vi.mocked(saveRehearsal).mockImplementation(async next => next);
  vi.mocked(withJournalLock).mockImplementation(async action => action({} as Parameters<typeof action>[0]));
  Object.defineProperty(navigator, "locks", { configurable: true, value: {
    request: vi.fn(async (_key: string, _options: unknown, action: (lock: object) => Promise<unknown>) => action({})),
  } });
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  if (provider === "openrouter" && !model.endsWith(":free")) {
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.v4:${"m".repeat(64)}`, "yes");
  }
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  return session;
};

it.each([
  ["under_16", "Vostavo is for adults. You must be 18 or older to use this app."],
  ["16_17", "Vostavo is for adults. You must be 18 or older to use this app."],
] as const)("blocks %s from cloud rehearsal feedback before consent", async (age, message) => {
  window.localStorage.setItem("vostavo.setup.age-band.v1", age);
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "openrouter", model: "google/gemini-3.8-flash", baseUrl: "", whisper: "small", feedbackLanguage: "en",
  });
  session.phase = "review";
  session.parts = [{ ...session.parts[0], recorded: true }];
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "b".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "account", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null });
  vi.mocked(loadPartRecording).mockResolvedValue(undefined);
  vi.mocked(withJournalLock).mockImplementation(async action => action({} as Parameters<typeof action>[0]));
  Object.defineProperty(navigator, "locks", { configurable: true, value: {
    request: vi.fn(async (_key: string, _options: unknown, action: (lock: object) => Promise<unknown>) => action({})),
  } });

  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  expect(await screen.findByRole("alert")).toHaveTextContent(message);
  expect(screen.queryByTestId("rehearsal-cloud-tutor-consent")).not.toBeInTheDocument();
  expect(apiClient.uploadAudio).not.toHaveBeenCalled();
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
});

it("asks before uploading a cloud rehearsal and submits the confirmed consent", async () => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "openrouter", model: "google/gemini-3.8-flash", baseUrl: "", whisper: "small", feedbackLanguage: "en",
  });
  session.phase = "review";
  session.parts = [{ ...session.parts[0], recorded: true }];
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "b".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "", host: "openrouter.ai", local: false, mode: "" }, fallback: null });
  vi.mocked(loadPartRecording).mockResolvedValue(new Blob(["audio"], { type: "audio/webm" }));
  vi.mocked(apiClient.getUploadLimits).mockResolvedValue({ available_bytes: 1000 } as Awaited<ReturnType<typeof apiClient.getUploadLimits>>);
  vi.mocked(apiClient.uploadAudio).mockResolvedValue({ audio_id: "uploaded" } as Awaited<ReturnType<typeof apiClient.uploadAudio>>);
  vi.mocked(apiClient.createAssessment).mockResolvedValue({ assessment_id: "job" } as Awaited<ReturnType<typeof apiClient.createAssessment>>);
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "job", phase: "completed", progress: 1,
    status: "completed", payload: { report: { session_id: "report" } } } as Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  vi.mocked(saveRehearsal).mockImplementation(async next => next);
  vi.mocked(withJournalLock).mockImplementation(async action => action({} as Parameters<typeof action>[0]));
  Object.defineProperty(navigator, "locks", { configurable: true, value: {
    request: vi.fn(async (_key: string, _options: unknown, action: (lock: object) => Promise<unknown>) => action({})),
  } });

  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  expect(await screen.findByTestId("rehearsal-cloud-tutor-consent")).toBeVisible();
  expect(apiClient.uploadAudio).not.toHaveBeenCalled();
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Agree and get Tutor feedback" }));
  await waitFor(() => expect(apiClient.createAssessment).toHaveBeenCalledWith(expect.objectContaining({ cloud_feedback_consent: true, input_method: "record" }), { getFeedbackMode: expect.any(Function) }));
  expect(apiClient.uploadAudio).toHaveBeenCalledTimes(1);
});

it.each([
  ["en", "openrouter", "openrouter.ai", "vendor/paid", true],
  ["it", "openrouter", "openrouter.ai", "vendor/paid", true],
  ["en", "chatgpt", "api.openai.com", "gpt-test", false],
  ["it", "chatgpt", "api.openai.com", "gpt-test", false],
  ["en", "ollama", "ollama.com", "cloud-model", false],
  ["it", "ollama", "ollama.com", "cloud-model", false],
] as const)("uses one consent per billed rehearsal part, all parts for plan (%s, %s)", async (locale, provider, host, model, billed) => {
  const session = await openTwoPartFeedback(locale, provider, host, model);
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  expect(await screen.findByTestId("rehearsal-cloud-tutor-consent")).toHaveTextContent(
    createTranslator(locale)("rehearsal.part", { number: 1, total: 2 }));
  fireEvent.click(within(await screen.findByTestId("rehearsal-cloud-tutor-consent"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.createAssessment).toHaveBeenCalledTimes(billed ? 1 : 2));
  if (billed) {
    await waitFor(() => expect(session.parts[0].reportId).toBeTruthy());
    expect(session.parts[1].reportId).toBeUndefined();
    expect(screen.getByText(locale === "en"
      ? "Feedback for 1 of 2 parts. Each paid part needs your approval."
      : "Feedback per 1 parti su 2. Ogni parte a pagamento richiede la tua conferma.")).toBeVisible();
    fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
    expect(await screen.findByTestId("rehearsal-cloud-tutor-consent")).toBeVisible();
    expect(screen.getByTestId("rehearsal-cloud-tutor-consent")).toHaveTextContent(
      createTranslator(locale)("rehearsal.part", { number: 2, total: 2 }));
    expect(apiClient.createAssessment).toHaveBeenCalledOnce();
    fireEvent.click(within(screen.getByTestId("rehearsal-cloud-tutor-consent"))
      .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(apiClient.createAssessment).toHaveBeenCalledTimes(2));
  }
  await waitFor(() => expect(vi.mocked(saveRehearsal).mock.lastCall?.[0].parts.every(part => part.reportId)).toBe(true));
});

it.each(["en", "it"] as const)("asks for the new part when another tab finishes the consented part (%s)", async locale => {
  const session = await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", "vendor/paid");
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  const consent = await screen.findByTestId("rehearsal-cloud-tutor-consent");
  expect(consent).toHaveTextContent(createTranslator(locale)("rehearsal.part", { number: 1, total: 2 }));
  session.parts[0].reportId = "other-tab-report";
  fireEvent.click(within(consent).getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(screen.getByTestId("rehearsal-cloud-tutor-consent"))
    .toHaveTextContent(createTranslator(locale)("rehearsal.part", { number: 2, total: 2 })));
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
  fireEvent.click(within(screen.getByTestId("rehearsal-cloud-tutor-consent"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.createAssessment).toHaveBeenCalledOnce());
  expect(vi.mocked(apiClient.createAssessment).mock.calls[0][0].prompt_id).toBe(session.parts[1].id);
});

it.each(["en", "it"] as const)("pause during the analysis receipt write sends nothing and asks again (%s)", async locale => {
  const session = await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", "vendor/paid");
  const write = deferred<void>();
  vi.mocked(saveRehearsal).mockImplementation(async next => {
    if (next.parts[0].assessmentRequestId && !next.parts[0].jobId) await write.promise;
    return next;
  });
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-cloud-tutor-consent"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(session.parts[0].assessmentRequestId).toBeTruthy());
  fireEvent.click(screen.getByTestId("rehearsal-pause-analysis"));
  await act(async () => { write.resolve(); });
  await waitFor(() => expect(screen.queryByTestId("rehearsal-pause-analysis")).not.toBeInTheDocument());
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
  expect(session.parts[0].assessmentRequestId).toBeTruthy();
  vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValueOnce(Object.assign(
    new ApiClientError(404, { code: "validation_error", detail: "Not found" }), { responseStatus: 404 }));
  fireEvent.click(screen.getByTestId("rehearsal-analyse"));
  expect(await screen.findByTestId("rehearsal-cloud-tutor-consent")).toBeVisible();
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
});

it.each(["en", "it"] as const)("pause during the saved-part receipt write sends nothing and asks again (%s)", async locale => {
  const { session } = await openFailedPaidPart(locale, "paid_tutor_invalid_answer", 0.063);
  const write = deferred<void>();
  vi.mocked(saveRehearsal).mockImplementation(async next => {
    if (next.parts[0].resumeRequestId && !next.parts[0].resumeJobId) await write.promise;
    return next;
  });
  fireEvent.click(await screen.findByTestId("rehearsal-resume-0"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-resume-consent-0"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(session.parts[0].resumeRequestId).toBeTruthy());
  fireEvent.click(screen.getByTestId("rehearsal-pause-analysis"));
  await act(async () => { write.resolve(); });
  await waitFor(() => expect(screen.queryByTestId("rehearsal-pause-analysis")).not.toBeInTheDocument());
  expect(apiClient.resumeHistory).not.toHaveBeenCalled();
  expect(session.parts[0].resumeRequestId).toBeTruthy();
  vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValueOnce(Object.assign(
    new ApiClientError(404, { code: "validation_error", detail: "Not found" }), { responseStatus: 404 }));
  fireEvent.click(screen.getByTestId("rehearsal-resume-0"));
  expect(await screen.findByTestId("rehearsal-resume-consent-0")).toBeVisible();
  expect(apiClient.resumeHistory).not.toHaveBeenCalled();
});

it.each(["en", "it"] as const)("keeps a failed paid rehearsal part open without starting the next (%s)", async locale => {
  const session = await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", "vendor/paid");
  vi.mocked(apiClient.createAssessment).mockRejectedValueOnce(new Error("Tutor unavailable"));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  const confirm = within(await screen.findByTestId("rehearsal-cloud-tutor-consent"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") });
  fireEvent.click(confirm);
  expect(await screen.findByRole("alert")).toHaveTextContent("Tutor unavailable");
  expect(apiClient.createAssessment).toHaveBeenCalledOnce();
  expect(session.parts.every(part => !part.reportId)).toBe(true);
  vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValueOnce(Object.assign(
    new ApiClientError(404, { code: "runtime_error", detail: "not found" }), { responseStatus: 404 }));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  expect(await screen.findByTestId("rehearsal-cloud-tutor-consent")).toBeVisible();
  expect(apiClient.createAssessment).toHaveBeenCalledOnce();
});

it.each(["en", "it"] as const)("finds a lost paid job after restart even when the route changed (%s)", async locale => {
  const session = await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", "vendor/paid");
  vi.mocked(apiClient.createAssessment).mockRejectedValueOnce(new TypeError("reply lost"));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-cloud-tutor-consent"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  expect(await screen.findByRole("alert")).toHaveTextContent("reply lost");
  const oldId = session.parts[0].assessmentRequestId;
  expect(oldId).toMatch(/^[a-f0-9-]{36}$/);
  expect(vi.mocked(apiClient.createAssessment).mock.calls[0][0].request_id).toBe(oldId);
  expect(session.parts[0].assessmentRequestFingerprint).toBe("m".repeat(64));
  expect(apiClient.createAssessment).toHaveBeenCalledOnce();
  cleanup();
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: false, fingerprint: "n".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "vendor/new-paid", connection_id: "new", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null });
  vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "old-job", status: "running", report_id: null });
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith(oldId, {
    audioId: session.parts[0].audioId, speakerId: "Alex", sharingFingerprint: "m".repeat(64),
  }));
  await waitFor(() => expect(session.parts[0].reportId).toBe("report-old-job"));
  expect(apiClient.createAssessment).toHaveBeenCalledOnce();
});

it.each(["en", "it"] as const)("asks again with a new id if the old paid request was not accepted (%s)", async locale => {
  const session = await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", "vendor/paid");
  vi.mocked(apiClient.createAssessment).mockRejectedValueOnce(new TypeError("reply lost"));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  fireEvent.click(within(await screen.findByTestId("rehearsal-cloud-tutor-consent"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  expect(await screen.findByRole("alert")).toHaveTextContent("reply lost");
  const oldId = session.parts[0].assessmentRequestId;
  cleanup();
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "n".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "vendor/new-paid", connection_id: "new", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null });
  vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValue(Object.assign(
    new ApiClientError(404, { code: "runtime_error", detail: "not found" }), { responseStatus: 404 }));
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  expect(await screen.findByTestId("rehearsal-cloud-tutor-consent")).toBeVisible();
  expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith(oldId, {
    audioId: session.parts[0].audioId, speakerId: "Alex", sharingFingerprint: "m".repeat(64),
  });
  expect(apiClient.createAssessment).toHaveBeenCalledOnce();
  fireEvent.click(within(screen.getByTestId("rehearsal-cloud-tutor-consent"))
    .getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
  await waitFor(() => expect(apiClient.createAssessment).toHaveBeenCalledTimes(2));
  const sent = vi.mocked(apiClient.createAssessment).mock.calls[1][0];
  expect(sent.request_id).toMatch(/^[a-f0-9-]{36}$/);
  expect(sent.request_id).not.toBe(oldId);
  expect(sent.sharing_fingerprint).toBe("n".repeat(64));
});

it.each(["en", "it"] as const)("only polls an accepted paid job after restart, then asks for the next part (%s)", async locale => {
  const session = await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", "vendor/paid", { existingJobs: 1 });
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  await waitFor(() => expect(apiClient.getAssessmentStatus).toHaveBeenCalledWith("existing-job-1", expect.anything()));
  expect(await screen.findByTestId("rehearsal-cloud-tutor-consent")).toBeVisible();
  expect(session.parts[0].reportId).toBe("report-existing-job-1");
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
});

it.each(["en", "it"] as const)("polls every saved rehearsal job without a current route (%s)", async locale => {
  await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", "vendor/paid",
    { existingJobs: 2, routeAvailable: false });
  const analyse = await screen.findByTestId("rehearsal-analyse");
  expect(analyse).toBeEnabled();
  fireEvent.click(analyse);
  await waitFor(() => expect(vi.mocked(saveRehearsal).mock.lastCall?.[0].parts.every(part => part.reportId)).toBe(true));
  expect(apiClient.getAssessmentStatus).toHaveBeenCalledWith("existing-job-1", expect.anything());
  expect(apiClient.getAssessmentStatus).toHaveBeenCalledWith("existing-job-2", expect.anything());
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
});

it.each(["en", "it"] as const)("shows the unavailable route after polling a saved rehearsal job (%s)", async locale => {
  const session = await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", "vendor/paid",
    { existingJobs: 1, routeAvailable: false });
  const analyse = await screen.findByTestId("rehearsal-analyse");
  expect(analyse).toBeEnabled();
  fireEvent.click(analyse);
  await waitFor(() => expect(session.parts[0].reportId).toBe("report-existing-job-1"));
  expect(await screen.findByRole("alert")).toHaveTextContent(createTranslator(locale)("sharing.unavailable"));
  expect(session.parts[1].reportId).toBeUndefined();
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
});

it("rechecks consent against a reloaded rehearsal before a cross-tab upload", async () => {
  const stale = createRehearsal("en", "B1", "Alex", {
    provider: "openrouter", model: "google/gemini-3.8-flash", baseUrl: "", whisper: "small", feedbackLanguage: "en",
  });
  stale.phase = "review";
  stale.parts = [{ ...stale.parts[0], recorded: true, jobId: "old-job" }];
  const current = structuredClone(stale);
  current.parts[0].jobId = undefined;
  vi.mocked(listRehearsals).mockResolvedValue([stale]);
  vi.mocked(getRehearsal).mockResolvedValueOnce(stale).mockResolvedValue(current);
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "b".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "", host: "openrouter.ai", local: false, mode: "" }, fallback: null });
  vi.mocked(loadPartRecording).mockResolvedValue(new Blob(["audio"], { type: "audio/webm" }));
  vi.mocked(apiClient.getUploadLimits).mockResolvedValue({ available_bytes: 1000 } as Awaited<ReturnType<typeof apiClient.getUploadLimits>>);
  vi.mocked(apiClient.uploadAudio).mockResolvedValue({ audio_id: "uploaded" } as Awaited<ReturnType<typeof apiClient.uploadAudio>>);
  vi.mocked(apiClient.createAssessment).mockResolvedValue({ assessment_id: "job" } as Awaited<ReturnType<typeof apiClient.createAssessment>>);
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "job", phase: "completed", progress: 1,
    status: "completed", payload: { report: { session_id: "report" } } } as Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>);
  vi.mocked(saveRehearsal).mockImplementation(async next => next);
  vi.mocked(withJournalLock).mockImplementation(async action => action({} as Parameters<typeof action>[0]));
  Object.defineProperty(navigator, "locks", { configurable: true, value: {
    request: vi.fn(async (_key: string, _options: unknown, action: (lock: object) => Promise<unknown>) => action({})),
  } });

  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  expect(await screen.findByTestId("rehearsal-cloud-tutor-consent")).toBeVisible();
  expect(apiClient.uploadAudio).not.toHaveBeenCalled();
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Agree and get Tutor feedback" }));
  await waitFor(() => expect(apiClient.createAssessment).toHaveBeenCalledWith(expect.objectContaining({ cloud_feedback_consent: true }), { getFeedbackMode: expect.any(Function) }));
  expect(apiClient.uploadAudio).toHaveBeenCalledTimes(1);
});

it.each(["local", "tutor"] as const)("defers a late %s choice while recording and only enables Tutor after saving", async intent => {
  function Choice() {
    const choice = useTutorChoice(1);
    return <button onClick={() => choice.choose(intent)}>Choose</button>;
  }
  const reply = deferred<Awaited<ReturnType<typeof apiClient.patchRuntimePreferences>>>();
  vi.mocked(apiClient.patchRuntimePreferences).mockReturnValueOnce(reply.promise);
  const previous = intent === "local" ? "openrouter" : "chatgpt_handoff";
  const { store, queryClient, rerender } = renderWithProviders(<><Choice /><AppFrame /></>, {
    initialEntries: ["/rehearsal"], locale: "en", appState: {
      draft: { speakerId: "Alex" }, microphoneSetupPassed: true, preferences: { feedbackMode: previous },
    } });
  fireEvent.click(screen.getByText("Choose"));
  await waitFor(() => expect(apiClient.patchRuntimePreferences).toHaveBeenCalledOnce());
  rerender(<>{null}<AppFrame /></>);
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByText("Start replacement"));
  const updated = { ui_locale: "en", whisper_model: "small", tutor_revision: 2, tutor_intent: intent };
  vi.mocked(apiClient.getRuntimeSettings).mockResolvedValueOnce({ ...updated, connections: [], active_connection_id: "" });
  await act(async () => reply.resolve(updated));
  await waitFor(() => expect(queryClient.getQueryData(["runtime","settings"])).toMatchObject(updated));
  expect(store.getState().preferences.feedbackMode).toBe(previous);
  fireEvent.click(screen.getByText("Finish first take"));
  const save = await screen.findByTestId("rehearsal-save-part");
  await waitFor(() => expect(save).toBeEnabled());
  expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
  fireEvent.click(save);
  await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe(intent === "local" ? "chatgpt_handoff" : "openrouter"));
});

it.each(["local", "tutor"] as const)("applies %s to a held rehearsal take only when safe", async intent => {
  const { store, queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true,
      preferences: { feedbackMode: intent === "local" ? "openrouter" : "chatgpt_handoff" } } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByRole("button", { name: "Finish first take" }));
  const save = await screen.findByTestId("rehearsal-save-part");
  await waitFor(() => expect(save).toBeEnabled());
  const changes: string[] = [];
  store.subscribe((state, last) => {
    if (state.preferences.feedbackMode !== last.preferences.feedbackMode) changes.push(state.preferences.feedbackMode);
  });
  await act(async () => {
    queryClient.setQueryData(["runtime","settings"], { connections: [], tutor_intent: intent, tutor_revision: 2 });
    await new Promise(resolve => setTimeout(resolve, 0));
  });
  expect(changes).toEqual(intent === "local" ? ["chatgpt_handoff"] : []);
  fireEvent.click(save);
  await waitFor(() => expect(changes).toEqual([intent === "local" ? "chatgpt_handoff" : "openrouter"]));
});

it("keeps an old rehearsal part while replacement recording is in progress", async () => {
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByRole("button", { name: "Finish first take" }));
  await waitFor(() => expect(screen.getByTestId("rehearsal-save-part")).toBeEnabled());
  expect(screen.getByTestId("rehearsal-preview-url")).not.toBeEmptyDOMElement();
  fireEvent.click(screen.getByRole("button", { name: "Permission denied" }));
  expect(screen.getByTestId("rehearsal-save-part")).toBeEnabled();
  expect(screen.getByTestId("rehearsal-preview-url")).not.toBeEmptyDOMElement();
  fireEvent.click(screen.getByRole("button", { name: "Start replacement" }));
  expect(screen.getByTestId("rehearsal-save-part")).toBeDisabled();
  expect(screen.getByTestId("rehearsal-preview-url")).not.toBeEmptyDOMElement();
});

it("keeps a short part selected but never labels it ready or saves it", async () => {
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByRole("button", { name: "Finish short take" }));
  expect(screen.getByTestId("rehearsal-save-part")).toBeDisabled();
  expect(screen.getByRole("status")).toHaveTextContent("Record at least 30 seconds");
  fireEvent.click(screen.getByRole("button", { name: "Finish first take" }));
  await waitFor(() => expect(screen.getByTestId("rehearsal-save-part")).toBeEnabled());
});

it("shows neutral loading text before a saved compact report arrives", async () => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: "en",
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId: "compact-part" };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  const detail = deferred<Awaited<ReturnType<typeof apiClient.getHistoryDetail>>>();
  vi.mocked(apiClient.getHistoryDetail).mockReturnValue(detail.promise);
  const payload = { payload: { report: {
    session_id: "compact-part", metrics: { duration_sec: 180, wpm: 110 }, scores: { final: 4, llm: 4 },
    checks: assessableChecks, eligibility: { state: "assessable" },
    rubric: {}, warnings: [], coaching: {
      summary: "Your story has a clear sequence.",
      fixes: [{ you_said: "I goes to Rome", better: "I go to Rome.", why: "Use the base verb with I." }],
      next_step: "Record a 180 seconds retry with one clear ending.",
      feedback_language: "en", practice_language: "en",
    },
  } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>;
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "it",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  const result = await screen.findByTestId("rehearsal-result-0");
  const loading = screen.getByTestId("rehearsal-report-loading-0");
  expect(loading).toHaveTextContent("Caricamento del feedback salvato");
  expect(loading).not.toHaveAttribute("role");
  expect(result.querySelector('[role="status"]')).toBeNull();
  expect(screen.queryAllByRole("status").filter(node => node.textContent?.includes("feedback salvato"))).toHaveLength(0);
  expect(screen.queryByTestId("rehearsal-report-missing-0")).not.toBeInTheDocument();
  await act(async () => { detail.resolve(payload); });
  await waitFor(() => expect(screen.queryByTestId("rehearsal-report-loading-0")).not.toBeInTheDocument());
  expect(result).toHaveTextContent("Your story has a clear sequence.");
  expect(result).toHaveTextContent("Feedback generato dall’IA. Può essere sbagliato.");
  expect(result).toHaveTextContent("Record a 180 seconds retry with one clear ending.");
  expect(screen.getByTestId("rehearsal-coaching-summary-0")).toHaveAttribute("lang", "en");
  expect(screen.getByTestId("rehearsal-next-step-0")).toHaveAttribute("lang", "en");
  const fixes = screen.getByTestId("rehearsal-compact-fixes-0");
  expect(fixes.querySelector("h4")).toBeInTheDocument();
  expect(fixes).toHaveTextContent("I goes to Rome");
  expect(fixes).toHaveTextContent("I go to Rome.");
  expect(fixes).toHaveTextContent("Use the base verb with I.");
  expect(screen.getByText("I goes to Rome")).toHaveAttribute("lang", "en");
  expect(result).not.toHaveTextContent("Report unavailable");
});

it.each(["en", "it"] as const)("shows the saved practice transcript without Tutor feedback (%s)", async locale => {
  const session = createRehearsal("it", "B1", "Alex", {
    provider: "chatgpt_handoff", model: "", baseUrl: "", whisper: "small", feedbackLanguage: locale,
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId: "practice-part" };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getHistoryDetail).mockResolvedValue({ payload: {
    transcript_full: "Ho parlato del mio viaggio a Roma.", report: {
      session_id: "practice-part", metrics: { duration_sec: 90, wpm: 75 },
      eligibility: { state: "assessable" }, scores: { final: null },
      warnings: ["llm_skipped_manual_handoff"], coaching: { coach_summary: "Rule-based practice tip." },
    },
  } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { preferences: { feedbackMode: "openrouter" }, draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /IT.*Alex/ }));
  expect(await screen.findByTestId("rehearsal-transcript-0")).toHaveTextContent("Ho parlato del mio viaggio a Roma.");
  expect(screen.getByTestId("rehearsal-result-0")).not.toHaveTextContent(locale === "it" ? "Punteggio di pratica" : "Practice score");
  expect(screen.queryByTestId("rehearsal-coaching-summary-0")).not.toBeInTheDocument();
  expect(screen.getByTestId("rehearsal-result-0")).not.toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
});

it.each(["en", "it"] as const)("does not label rule-based rehearsal coaching as AI feedback (%s)", async locale => {
  const session = createRehearsal("it", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: locale,
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId: "fallback-part" };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getHistoryDetail).mockResolvedValue({ payload: { report: {
    session_id: "fallback-part", input: { feedback_language: locale, expected_language: "it" },
    metrics: { duration_sec: 90 }, checks: assessableChecks,
    eligibility: { state: "assessable" }, scores: { final: null, llm: null }, rubric: null,
    warnings: ["llm_invalid_schema"], coaching: { coach_summary: "Rule-based practice tip." },
  } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /IT.*Alex/ }));
  expect(await screen.findByTestId("rehearsal-coaching-summary-0")).toHaveTextContent("Rule-based practice tip.");
  expect(screen.getByTestId("rehearsal-result-0")).not.toHaveTextContent(createTranslator(locale)("age_gate.ai_label"));
});

it.each(["en", "it"] as const)("shows %s context advice and a retry action for a retained rehearsal part", async locale => {
  const session = createRehearsal("it", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: locale,
  });
  session.phase = "review";
  session.parts[0] = {...session.parts[0], recorded: true, reportId: "long-part"};
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getHistoryDetail).mockResolvedValue({payload: {report: {
    session_id: "long-part", metrics: {duration_sec: 90}, checks: assessableChecks,
    eligibility: {state: "content_unverified"}, scores: {final: null}, rubric: null,
    warnings: ["llm_context_too_long"], coaching: {coach_summary: "Rule-based practice tip."},
  }}} as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
  renderWithProviders(<RehearsalRoute />, {initialEntries: ["/rehearsal"], locale,
    appState: {draft: {speakerId: "Alex"}, microphoneSetupPassed: true}});
  fireEvent.click(await screen.findByRole("button", {name: /IT.*Alex/}));
  expect(await screen.findByTestId("rehearsal-context-too-long-0")).toHaveTextContent(
    createTranslator(locale)("review.warning_codes.llm_context_too_long"));
  expect(screen.getByTestId("rehearsal-retry-0")).toHaveTextContent(createTranslator(locale)("review.record_again"));
  expect(screen.getByTestId("rehearsal-result-0")).toContainElement(screen.getByTestId("rehearsal-retry-0"));
});

it("shows the current cloud route for an old local rehearsal awaiting analysis", async () => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "old-local-model", baseUrl: "http://localhost:11434",
    whisper: "small", feedbackLanguage: "en",
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "b".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "cloud-model", connection_id: "cloud", host: "openrouter.ai", local: false, mode: "free" },
    fallback: null });
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  expect(await screen.findByText(/Feedback: openrouter · cloud-model/)).toBeVisible();
  expect(screen.queryByText(/No AI Tutor is connected/)).not.toBeInTheDocument();
});

it("withholds retained compact corrections when a rehearsal part is ineligible", async () => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: "en",
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId: "short-part" };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getHistoryDetail).mockResolvedValue({ payload: { report: {
    session_id: "short-part", metrics: { duration_sec: 20, wpm: 110 }, scores: { final: 4 },
    checks: assessableChecks, eligibility: { state: "insufficient_speech" },
    rubric: {}, warnings: [], coaching: {
      summary: "Your story has a clear sequence.",
      fixes: [{ you_said: "I goes to Rome", better: "I go to Rome.", why: "Use the base verb with I." }],
      next_step: "Record a 180 seconds retry with one clear ending.",
      feedback_language: "en", practice_language: "en",
    },
  } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  const result = await screen.findByTestId("rehearsal-result-0");
  expect(screen.getByTestId("rehearsal-ineligible-0")).toBeVisible();
  expect(result).toHaveTextContent("Not enough speech");
  expect(result).not.toHaveTextContent("Your story has a clear sequence.");
  expect(result).not.toHaveTextContent("I goes to Rome");
  expect(result).not.toHaveTextContent("Record a 180 seconds retry");
  expect(screen.queryByTestId("rehearsal-compact-fixes-0")).not.toBeInTheDocument();
  expect(screen.queryByTestId("rehearsal-coaching-summary-0")).not.toBeInTheDocument();
  expect(result.querySelectorAll("dd")[2]).toHaveTextContent("—");
});

it.each(["en", "it"] as const)("keeps a saved rehearsal take assessable despite its retired duration flag (%s)", async locale => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: locale,
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId: `legacy-duration-${locale}` };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(loadPartRecording).mockResolvedValue(undefined);
  vi.mocked(apiClient.getHistoryDetail).mockResolvedValue({ payload: { report: {
    session_id: `legacy-duration-${locale}`, metrics: { duration_sec: 31.4 }, scores: { final: 3.5 },
    checks: { ...assessableChecks, duration_pass: false }, eligibility: { state: "assessable" },
    rubric: {}, warnings: [], coaching: { coach_summary: "Saved practice guidance." },
  } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  expect(await screen.findByTestId("rehearsal-coaching-summary-0")).toHaveTextContent("Saved practice guidance.");
  expect(screen.queryByTestId("rehearsal-ineligible-0")).not.toBeInTheDocument();
});

it("shows unavailable feedback only after a saved report fetch fails", async () => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: "en",
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId: "missing-part" };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  const detail = deferred<Awaited<ReturnType<typeof apiClient.getHistoryDetail>>>();
  vi.mocked(apiClient.getHistoryDetail).mockReturnValue(detail.promise);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  const result = await screen.findByTestId("rehearsal-result-0");
  expect(screen.getByTestId("rehearsal-report-loading-0")).toBeVisible();
  expect(result.querySelector('[role="status"]')).toBeNull();
  expect(screen.queryAllByRole("status").filter(node => node.textContent?.includes("Saved feedback"))).toHaveLength(0);
  expect(screen.queryByTestId("rehearsal-report-missing-0")).not.toBeInTheDocument();
  await act(async () => { detail.reject(new Error("History detail unavailable")); });
  await waitFor(() => expect(screen.queryByTestId("rehearsal-report-loading-0")).not.toBeInTheDocument());
  expect(screen.getByTestId("rehearsal-report-missing-0")).toBeVisible();
  expect(result).toHaveTextContent("Saved feedback is unavailable");
  expect(screen.queryByTestId("rehearsal-ineligible-0")).not.toBeInTheDocument();
  expect(result).not.toHaveTextContent("could not be verified");
});

it("settles each saved part independently", async () => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: "en",
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId: "first-part" };
  session.parts[1] = { ...session.parts[1], recorded: true, reportId: "second-part" };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  const first = deferred<Awaited<ReturnType<typeof apiClient.getHistoryDetail>>>();
  const second = deferred<Awaited<ReturnType<typeof apiClient.getHistoryDetail>>>();
  vi.mocked(apiClient.getHistoryDetail).mockImplementation(id => id === "first-part" ? first.promise : second.promise);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  await screen.findByTestId("rehearsal-report-loading-0");
  expect(screen.getByTestId("rehearsal-report-loading-1")).toBeVisible();
  await act(async () => { first.resolve({ payload: { report: {
    session_id: "first-part", metrics: {}, scores: {}, checks: assessableChecks,
    eligibility: { state: "insufficient_speech" }, rubric: {}, warnings: [], coaching: {},
  } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>); });
  expect(screen.queryByTestId("rehearsal-report-loading-0")).not.toBeInTheDocument();
  expect(screen.getByTestId("rehearsal-ineligible-0")).toBeVisible();
  expect(screen.getByTestId("rehearsal-report-loading-1")).toBeVisible();
  expect(screen.queryByTestId("rehearsal-report-missing-1")).not.toBeInTheDocument();
  await act(async () => { second.reject(new Error("History detail unavailable")); });
  expect(screen.getByTestId("rehearsal-report-missing-1")).toBeVisible();
});

it("bounds legacy rehearsal feedback at word boundaries and offers its full text", async () => {
  const summary = "This legacy summary repeats one useful point for the learner. ".repeat(6).trim();
  const focus = "Connect every example to the main idea before you close. ".repeat(6).trim();
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama_local", model: "test", baseUrl: "http://localhost:11434", whisper: "small", feedbackLanguage: "en",
  });
  session.phase = "review";
  session.parts[0] = { ...session.parts[0], recorded: true, reportId: "legacy-part" };
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(apiClient.getHistoryDetail).mockResolvedValue({ payload: { report: {
    session_id: "legacy-part", metrics: { duration_sec: 180 }, scores: {},
    checks: assessableChecks, eligibility: { state: "assessable" }, rubric: {}, warnings: [],
    coaching: { coach_summary: summary, next_focus: focus },
  } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  const preview = (await screen.findByTestId("rehearsal-coaching-summary-0")).textContent || "";
  expect(preview.length).toBeLessThanOrEqual(160);
  expect(preview.endsWith("…")).toBe(true);
  expect(summary.startsWith(`${preview.slice(0, -1)} `)).toBe(true);
  const disclosure = screen.getByTestId("rehearsal-full-feedback-0");
  expect(disclosure).not.toHaveAttribute("open");
  fireEvent.click(screen.getByText("Show full original feedback"));
  expect(disclosure).toHaveTextContent(summary);
  expect(disclosure).toHaveTextContent(focus);
});

it("uploads a refused part from an older backup and analyses it on the first attempt without resuming the old job", async () => {
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "ollama", model: "test", baseUrl: "", whisper: "small", feedbackLanguage: "en",
  });
  session.parts = [{ ...session.parts[0], recorded: true, resumeAssessmentId: "old-refusal",
    resumeJobId: "old-job", resumeRequestId: "old-request", resumeRequestFingerprint: "a".repeat(64),
    assessmentRequestId: "old-assessment", assessmentRequestFingerprint: "b".repeat(64) }];
  vi.mocked(withJournalLock).mockImplementation(async action => action({} as Parameters<typeof action>[0]));
  const fetch = vi.spyOn(window, "fetch").mockResolvedValueOnce(new Response("saved recording"))
    .mockResolvedValueOnce(new Response("{}")).mockResolvedValueOnce(new Response("{}"));
  try {
    await commitLearnerRestore({ id: "restore", attempts: 0, skipped_attempts: [], skipped_rehearsals: [], missing: [],
      browser: { sessions: [session], recordings: [{ key: `${session.id}:0`, file: "media/take.wav", type: "audio/wav" }] },
    }, new AbortController().signal, vi.fn());
  } finally { fetch.mockRestore(); }
  const restored = vi.mocked(stageRehearsals).mock.calls[0][0];
  expect(restored.sessions[0].parts[0]).not.toHaveProperty("resumeJobId");
  expect(restored.sessions[0].parts[0]).not.toHaveProperty("resumeRequestId");
  expect(restored.sessions[0].parts[0]).not.toHaveProperty("assessmentRequestId");
  vi.mocked(listRehearsals).mockResolvedValue(restored.sessions);
  vi.mocked(getRehearsal).mockResolvedValue(restored.sessions[0]);
  vi.mocked(loadPartRecording).mockResolvedValue(restored.recordings[0].blob);
  vi.mocked(saveRehearsal).mockImplementation(async next => next);
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null });
  vi.mocked(apiClient.getUploadLimits).mockResolvedValue({ available_bytes: 1000 } as Awaited<ReturnType<typeof apiClient.getUploadLimits>>);
  vi.mocked(apiClient.uploadAudio).mockResolvedValue({ audio_id: "new-upload" } as Awaited<ReturnType<typeof apiClient.uploadAudio>>);
  vi.mocked(apiClient.createAssessment).mockResolvedValue({ assessment_id: "new-job", status: "queued" });
  vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "new-job", status: "completed",
    phase: "done", progress: 1, payload: { report: { session_id: "new-report" } } });
  Object.defineProperty(navigator, "locks", { configurable: true, value: {
    request: vi.fn(async (_key: string, _options: unknown, action: (lock: object) => Promise<unknown>) => action({})),
  } });
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale: "en",
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  await waitFor(() => expect(restored.sessions[0].parts[0].reportId).toBe("new-report"));
  expect(apiClient.uploadAudio).toHaveBeenCalledOnce();
  expect(apiClient.createAssessment).toHaveBeenCalledOnce();
  const [request] = vi.mocked(apiClient.createAssessment).mock.calls[0];
  expect(request.audio_id).toBe("new-upload");
  expect(request).not.toHaveProperty("resume_assessment_id");
});

it.each([
  ["en", "sharing_changed"], ["it", "sharing_changed"], ["en", "review_limit"], ["it", "review_limit"],
] as const)("reconfirms and resumes a refused rehearsal part in %s after %s", async (locale, code) => {
  const t = createTranslator(locale);
  const session = createRehearsal("en", "B1", "Alex", {
    provider: "openrouter", model: "original", baseUrl: "", whisper: "small", feedbackLanguage: locale,
  });
  session.phase = "review";
  session.parts = [{ ...session.parts[0], recorded: true, jobId: "refused", audioId: "retained" }];
  vi.mocked(listRehearsals).mockResolvedValue([session]);
  vi.mocked(getRehearsal).mockResolvedValue(session);
  vi.mocked(saveRehearsal).mockImplementation(async next => next);
  vi.mocked(withJournalLock).mockImplementation(async action => action({} as Parameters<typeof action>[0]));
  Object.defineProperty(navigator, "locks", { configurable: true, value: {
    request: vi.fn(async (_key: string, _options: unknown, action: (lock: object) => Promise<unknown>) => action({})),
  } });
  const fingerprint = (code === "review_limit" ? locale === "en" ? "e" : "f" : locale === "en" ? "c" : "d").repeat(64);
  const route = { version: 1, available: true, fingerprint,
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "updated", connection_id: "account", host: "openrouter.ai", local: false, mode: "paid" },
    fallback: null } as const;
  vi.mocked(apiClient.getSharingRoute).mockResolvedValueOnce({ ...route, fingerprint: "a".repeat(64) }).mockResolvedValue(route);
  vi.mocked(apiClient.getAssessmentStatus)
    .mockResolvedValueOnce({ assessment_id: "refused", phase: "failed", progress: 1, status: "failed",
      error: { code, detail: "raw failure" } })
    .mockResolvedValueOnce({ assessment_id: "retry", phase: "done", progress: 1, status: "completed",
      payload: { report: { session_id: "recovered" } } });
  vi.mocked(apiClient.createAssessment).mockResolvedValue({ assessment_id: "retry", status: "queued" });
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale,
    appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  fireEvent.click(await screen.findByTestId("rehearsal-analyse"));
  if (code === "review_limit") {
    expect(await screen.findByRole("link", { name: t("tutor_access.review_limit") })).toHaveAttribute("href", "/runtime-setup#runtime-setup-cloud");
    expect(screen.getByRole("alert")).toHaveTextContent(t("tutor_access.limit_kept"));
  } else expect(await screen.findByText(t("sharing.changed"))).toBeVisible();
  expect(session.parts[0].reportId).toBeUndefined();
  fireEvent.click(screen.getByTestId("rehearsal-analyse"));
  const confirm = await screen.findByRole("button", { name: t("tutor.consent_confirm") });
  expect(apiClient.createAssessment).not.toHaveBeenCalled();
  fireEvent.click(confirm);
  await waitFor(() => expect(session.parts[0].reportId).toBe("recovered"));
  expect(apiClient.createAssessment).toHaveBeenCalledWith(expect.objectContaining({
    audio_id: "retained", resume_assessment_id: "refused", sharing_fingerprint: fingerprint, cloud_feedback_consent: true,
  }), { getFeedbackMode: expect.any(Function) });
  expect(apiClient.uploadAudio).not.toHaveBeenCalled();
});

it.each((["en", "it"] as const).flatMap(locale => (["paid", "free-to-paid", "free"] as const).flatMap(kind => (["resume-id", "new"] as const).map(start => [locale, kind, start] as const))))("double click analyse (%s, %s, %s)", async (locale, kind, start) => {
  const model = kind === "paid" ? "vendor/paid" : "vendor/m:free";
  const session = await openTwoPartFeedback(locale, "openrouter", "openrouter.ai", model);
  cleanup();
  if (start === "resume-id") session.parts[0].resumeAssessmentId = "old-refused";
  const fp = "w".repeat(64);
  vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: fp,
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model, connection_id: "a", host: "openrouter.ai", local: false, mode: kind === "paid" ? "paid" : "free" },
    fallback: kind === "free-to-paid" ? { provider: "openrouter", model: "vendor/paid", connection_id: "b", host: "openrouter.ai", local: false, mode: "paid" } : null });
  renderWithProviders(<RehearsalRoute />, { initialEntries: ["/rehearsal"], locale, appState: { draft: { speakerId: "Alex" }, microphoneSetupPassed: true } });
  for (const v of ["v2", "v3", "v4"]) window.localStorage.setItem(`vostavo.tutor.cloud-consent.${v}:${fp}`, "yes");
  fireEvent.click(await screen.findByRole("button", { name: /EN.*Alex/ }));
  const go = await screen.findByTestId("rehearsal-analyse");
  await waitFor(() => expect(go).toBeEnabled());
  fireEvent.click(go); fireEvent.click(go);
  const calls = vi.mocked(apiClient.createAssessment).mock.calls;
  if (kind === "free") {
    await waitFor(() => expect(calls.length).toBe(2));
    expect(screen.queryByTestId("rehearsal-cloud-tutor-consent")).not.toBeInTheDocument();
  } else {
    for (const n of [1, 2]) {
      const box = await screen.findByTestId("rehearsal-cloud-tutor-consent");
      await new Promise(r => setTimeout(r, 60));
      expect(calls.length).toBe(n - 1);
      const yes = within(box).getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") });
      fireEvent.click(yes); fireEvent.click(yes);
      await waitFor(() => expect(session.parts[n - 1].reportId ?? vi.mocked(saveRehearsal).mock.lastCall?.[0].parts[n - 1].reportId).toBeTruthy());
      await new Promise(r => setTimeout(r, 60));
      expect(calls.length).toBe(n);
      if (n === 1) { vi.mocked(getRehearsal).mockResolvedValue(vi.mocked(saveRehearsal).mock.lastCall![0]); const g = await screen.findByTestId("rehearsal-analyse"); await waitFor(() => expect(g).toBeEnabled()); fireEvent.click(g); }
    }
  }
  if (start === "resume-id") expect(calls[0][0]).toMatchObject({ resume_assessment_id: "old-refused", cloud_feedback_consent: true });
});
