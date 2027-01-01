import "@testing-library/jest-dom/vitest";

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { Link, Route, Routes, useNavigate } from "react-router-dom";
import { AppFrame } from "@/App";
import { ReviewRoute } from "@/routes/ReviewRoute";
import TaskRoute from "@/routes/TaskRoute";
import { buildPracticeBrief, draftThemeLabel, draftThemeTitle, themeEntryId } from "@/lib/setup/sessionSetupContent";
import { renderWithProviders } from "@/test/renderWithProviders";
import { readyReadiness, readinessWith } from "@/test/readinessFixtures";
import type { DesktopDraftStoreBridge, SavedDraft } from "@/lib/runtime/desktopBridge";
import { createDraftStoreAdapter } from "@/lib/state/draftStore";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { buildSessionDraft } from "@/lib/state/sessionDraft";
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
    getDiagnostics: vi.fn(),
    getReadiness: vi.fn().mockResolvedValue({ ready: true, checks: [
      "speech_recognition", "ai_tutor", "media_decoder", "storage",
    ].map(key => ({ key, state: "available", blocking: true, reason: "available", detail_args: {} })) }),
    getHistory: vi.fn(),
    getHistoryDetail: vi.fn().mockResolvedValue({ payload: {} }),
    getRuntime: vi.fn(),
    getRuntimeSettings: vi.fn(),
  },
}));

import { apiClient } from "@/lib/api/client";

const mockedGetRuntime = vi.mocked(apiClient.getRuntime);
const mockedGetRuntimeSettings = vi.mocked(apiClient.getRuntimeSettings);
const mockedGetDiagnostics = vi.mocked(apiClient.getDiagnostics);
const mockedGetReadiness = vi.mocked(apiClient.getReadiness);
const mockedGetHistory = vi.mocked(apiClient.getHistory);
const STORAGE_KEY = "assess-speaking.session-setup.theme-library";
const PRACTICE_LANGUAGE = "Which language do you want to practise?";
const choosePracticeLanguage = (languageCode: string) =>
  fireEvent.change(screen.getByLabelText(PRACTICE_LANGUAGE), { target: { value: languageCode } });
const createLocalStorageMock = () => {
  const store = new Map<string, string>();

  return {
    clear: () => {
      store.clear();
    },
    getItem: (key: string) => store.get(key) ?? null,
    removeItem: (key: string) => {
      store.delete(key);
    },
    setItem: (key: string, value: string) => {
      store.set(key, value);
    },
  };
};

describe("Session Setup route", () => {
  it("keeps the previous task and take when atomic setup replacement fails", async () => {
    const saved = savedDraftFixture("Alex");
    const adapter = draftAdapterFixture([saved]);
    adapter.replaceSetup.mockRejectedValue(new Error("disk unavailable"));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en", draftAdapter: adapter,
      appState: { draft: saved.setup, preferences: { activeConnectionId: "conn-primary" } } });
    fireEvent.click(await screen.findByRole("button", { name: "Continue without resuming" }));
    fireEvent.click(await screen.findByTestId("setup.recommended_start"));
    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));
    fireEvent.click(await screen.findByTestId("local-confirm-accept"));
    await waitFor(() => expect(adapter.replaceSetup).toHaveBeenCalledWith(expect.any(Object), saved));
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(adapter.saveSetup).not.toHaveBeenCalled();
    expect(store.getState().draft.themeId).toBe(saved.setup.themeId);
    expect(screen.queryByTestId("speak.recording_panel")).not.toBeInTheDocument();
  });

  it("keeps a resumed retry take and goal when Continue leaves its task unchanged", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "ollama_local", model: "test",
      base_url: "http://localhost:11434", requires_api_key: false, has_api_key: false });
    const seedAdapter = draftAdapterFixture();
    const first = renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en",
      draftAdapter: seedAdapter, appState: { draft: { speakerId: "Alex" },
        preferences: { activeConnectionId: "conn-primary" } } });
    fireEvent.change(await screen.findByLabelText(PRACTICE_LANGUAGE), { target: { value: "it" } });
    fireEvent.click(screen.getByTestId("setup.recommended_start"));
    // Readiness can still be pending after the practice step appears.
    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));
    await waitFor(() => expect(seedAdapter.saveSetup).toHaveBeenCalledOnce());
    const retrySetup = buildSessionDraft({ ...seedAdapter.saveSetup.mock.calls[0][0],
      retryOfSessionId: "parent-attempt", coachingGoal: "Add a clear ending", retryGoalEligible: true,
      labelInput: "Verona P3" });
    first.unmount();

    const saved: SavedDraft = { ...savedDraftFixture("Alex", retrySetup.sessionId), setup: retrySetup };
    const adapter = draftAdapterFixture([saved]);
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en",
      draftAdapter: adapter, appState: { draft: retrySetup,
        preferences: { activeConnectionId: "conn-primary" } } });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    fireEvent.click(await screen.findByRole("link", { name: "Session Setup" }));
    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), { target: { value: "alex" } });
    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));
    await waitFor(() => expect(adapter.saveSetup).toHaveBeenCalledOnce());
    expect(adapter.replaceSetup).not.toHaveBeenCalled();
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog", { name: "Confirm action" })).not.toBeInTheDocument();
    expect(adapter.saveSetup.mock.calls[0][0]).toMatchObject({
      retryOfSessionId: "parent-attempt", coachingGoal: "Add a clear ending", retryGoalEligible: true,
      labelInput: "Verona P3",
    });
    expect(store.getState().recording.labelInput).toBe("Verona P3");
  });

  it("clears retry goal and parent when a resumed retry changes task", async () => {
    const setup = buildSessionDraft({ ...savedDraftFixture("Alex").setup,
      retryOfSessionId: "parent-attempt", coachingGoal: "Add a clear ending", retryGoalEligible: true,
      labelInput: "Verona P3" });
    const saved: SavedDraft = { ...savedDraftFixture("Alex", setup.sessionId), setup };
    const adapter = draftAdapterFixture([saved]);
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en", draftAdapter: adapter,
      appState: { draft: setup, preferences: { activeConnectionId: "conn-primary" } } });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    fireEvent.click(await screen.findByRole("link", { name: "Session Setup" }));
    fireEvent.click(await screen.findByTestId("setup.recommended_start"));
    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));
    fireEvent.click(await screen.findByTestId("local-confirm-accept"));
    await waitFor(() => expect(adapter.replaceSetup).toHaveBeenCalledOnce());
    expect(adapter.replaceSetup.mock.calls[0][0]).toMatchObject({
      retryOfSessionId: "", coachingGoal: "", retryGoalEligible: false, labelInput: "",
    });
    expect(store.getState().draft.retryOfSessionId).toBe("");
    expect(adapter.discard).not.toHaveBeenCalled();
  });
  beforeEach(() => {
    vi.clearAllMocks();
    mockedGetReadiness.mockResolvedValue(readyReadiness);
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: createLocalStorageMock(),
    });
    mockedGetDiagnostics.mockResolvedValue({
      items: [
        {
          key: "whisper",
          status: "ok",
          title_key: "diagnostics.whisper_title",
          detail_key: "diagnostics.whisper_warning_detail",
          detail_args: {
            model: "small",
            path: "/tmp/whisper",
          },
        },
      ],
    });
    mockedGetHistory.mockResolvedValue({ items: [] });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "", connections: [], asr_provider: "local",
    });
  });

  it("confirms a learner switch and leaves the saved take with its original learner", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "ollama_local", model: "test",
      base_url: "http://localhost:11434", requires_api_key: false, has_api_key: false });
    const savedSetup = buildSessionDraft({ speakerId: "Alex", themeId: "trip", themeLabel: "Describe a trip", promptText: "Describe a trip." });
    const saved: SavedDraft = { version: 1, draftId: "a".repeat(32), speakerId: "alex", setup: savedSetup,
      createdAt: Date.now(), updatedAt: Date.now(), expiresAt: Date.now() + 86400000, revision: 1,
      status: "take_ready", take: { mediaId: "b".repeat(32), originalFilename: "take.webm", mime: "audio/webm",
        size: 5, sha256: "c".repeat(64), durationSec: 8, captureEndedAt: Date.now(), inputMethod: "record" }, submission: null };
    const bridge: DesktopDraftStoreBridge = {
      list: vi.fn().mockResolvedValue({ drafts: [], unreadableIds: [] }), recoveryIds: vi.fn().mockResolvedValue([]),
      saveSetup: vi.fn().mockResolvedValue(saved), replaceSetup: vi.fn(), importLegacyBrief: vi.fn(), beginTake: vi.fn(), writeTakeChunk: vi.fn(),
      abortTake: vi.fn(), abortTakeForDraft: vi.fn(), finishTake: vi.fn(), loadTakeChunk: vi.fn(),
      markSubmission: vi.fn(), discard: vi.fn(), expire: vi.fn(),
    };
    const Seed = () => {
      const recovery = useDraftRecovery();
      return <><button onClick={() => void recovery.saveSetup(savedSetup)}>Seed saved take</button>
        <span data-testid="active-draft">{recovery.active?.draftId}</span></>;
    };
    const { store } = renderWithProviders(<><Seed /><AppFrame /></>, {
      initialEntries: ["/session-setup"], locale: "en", draftAdapter: createDraftStoreAdapter(bridge),
      appState: { draft: savedSetup },
    });
    const field = await screen.findByLabelText("Learner name or nickname");
    fireEvent.click(screen.getByRole("button", { name: "Seed saved take" }));
    await waitFor(() => expect(screen.getByTestId("active-draft")).toHaveTextContent(saved.draftId));
    fireEvent.change(field, { target: { value: "Bea" } });
    expect(await screen.findByRole("dialog", { name: "Confirm action" })).toHaveTextContent("saved take stays with Alex");
    fireEvent.click(screen.getByTestId("local-confirm-cancel"));
    expect(store.getState().draft.speakerId).toBe("Alex");
    fireEvent.change(field, { target: { value: "Bea" } });
    fireEvent.click(await screen.findByTestId("local-confirm-accept"));
    await waitFor(() => expect(store.getState().draft.speakerId).toBe("Bea"));
    expect(bridge.discard).not.toHaveBeenCalled();
  });

  it("routes a restored retry through confirmation before showing setup fields", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "ollama_local", model: "test",
      base_url: "http://localhost:11434", requires_api_key: false, has_api_key: false });
    renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en", appState: {
      retryRestorePending: true,
      preferences: { activeConnectionId: "conn-primary" },
      draft: { speakerId: "private learner", learningLanguage: "it", themeId: "private-theme",
        themeLabel: "Private task", promptText: "Private prompt", retryOfSessionId: "first",
        coachingGoal: "Private goal", retryGoalEligible: true },
    } });
    expect(await screen.findByTestId("speak-retry-resume")).toBeVisible();
    expect(screen.queryByTestId("setup.wizard")).not.toBeInTheDocument();
    expect(screen.queryByText("Private goal")).not.toBeInTheDocument();
  });

  it("offers only profiled languages with a stored German theme and draft", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama_local", model: "test", base_url: "http://localhost:11434",
      requires_api_key: false, has_api_key: false,
    });

    const { rerender, store } = renderWithProviders(<></>, {
      initialEntries: ["/session-setup"], locale: "en",
      appState: { draft: { speakerId: "maria", learningLanguage: "de", learningLanguageLabel: "Deutsch",
        themeId: "german-theme", themeLabel: "Meine letzte Reise ins Ausland" } },
    });
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      de: { label: "Deutsch", themes: [{ title: "Gespeichertes Thema", level: "B1", task_family: "free_monologue" }] },
    }));
    rerender(<AppFrame />);
    const language = await screen.findByLabelText(PRACTICE_LANGUAGE) as HTMLSelectElement;
    // The saved German draft is not offered, so the learner is asked instead of being given a guess.
    expect(within(language).getAllByRole("option").map((option) => option.textContent))
      .toEqual(["Choose a language", "English", "Italiano"]);
    expect(language).toHaveValue("");
    choosePracticeLanguage("en");
    expect(language).toHaveValue("en");
    expect(within(language).getAllByRole("option")).toHaveLength(2);
    expect(screen.getByLabelText("Theme")).toHaveValue("My last trip abroad");
    expect(screen.queryAllByText("Meine letzte Reise ins Ausland")).toHaveLength(0);
    expect(screen.queryByText("Gespeichertes Thema")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Learner name or nickname")).toHaveValue("maria");
    await waitFor(() => expect(screen.getByTestId("setup.layout")).toHaveTextContent(
      "Speak about 'My last trip abroad' in a clear sequence",
    ));
    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    await waitFor(() => expect(store.getState().draft.learningLanguage).toBe("en"));
    expect(store.getState().draft.themeLabel).toBe("My last trip abroad");
  });

  it.each([
    { initial: "", edited: "maria", description: "an unsubmitted nickname" },
    { initial: "maria", edited: "alex", description: "an edited nickname" },
    { initial: "maria", edited: "", description: "an explicitly cleared nickname" },
  ])("keeps $description when leaving setup and returning", async ({ initial, edited }) => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: { draft: { speakerId: initial } },
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), {
      target: { value: edited },
    });
    fireEvent.click(screen.getByRole("link", { name: "Practice" }));
    await screen.findByRole("button", { name: "Start new session" });
    fireEvent.click(screen.getByRole("link", { name: "Session Setup" }));

    expect(await screen.findByLabelText("Learner name or nickname")).toHaveValue(edited);
  });

  it("guides a beginner from learner name to a recommended practice", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });

    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    const wizard = await screen.findByTestId("setup.wizard");
    expect(wizard).toHaveAttribute("data-semantic-id", "setup.wizard");
    // One form with numbered sections, not tab-like step buttons.
    expect(within(wizard).queryByRole("button", { name: /Learner basics|Practice details/ })).not.toBeInTheDocument();
    expect(screen.getByTestId("setup.section_learner")).toHaveTextContent("1. Learner basics");
    expect(screen.queryByTestId("setup.section_practice")).not.toBeInTheDocument();
    // An English-interface learner who has chosen nothing is asked, not handed an Italian task.
    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveValue("");
    expect(screen.getByTestId("setup.recommendation_hint")).toHaveTextContent(
      "Choose your practice language to see a recommended starter.",
    );
    // DESIGN.md: the action that starts practice is the filled primary button, not a pale tint.
    expect(screen.getByTestId("setup.recommended_start").className).toContain("primary");
    expect(screen.getByTestId("setup.recommended_start")).not.toHaveAttribute("style");
    expect(screen.getByTestId("setup.customize_details").className).toContain("secondary");
    expect(screen.queryByText(/Il mio ultimo viaggio/)).not.toBeInTheDocument();
    expect(screen.getByTestId("setup.recommended_start")).toHaveAttribute(
      "data-semantic-id",
      "setup.recommended_start",
    );

    expect(screen.getByTestId("setup.layout")).toHaveStyle({
      gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 22rem), 1fr))",
    });
    expect(screen.getByLabelText("Learner name or nickname")).toHaveAttribute(
      "data-semantic-id",
      "setup.speaker_id",
    );

    fireEvent.change(screen.getByLabelText("Learner name or nickname"), {
      target: { value: "maria" },
    });
    fireEvent.click(screen.getByTestId("setup.recommended_start"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Choose the language you want to practise.");
    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveAttribute(
      "aria-describedby",
      expect.stringContaining("setup-error-practice-language"),
    );
    expect(screen.queryByTestId("setup.section_practice")).not.toBeInTheDocument();

    choosePracticeLanguage("en");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByTestId("setup.recommendation_hint")).toHaveTextContent(
      "Recommended starter: English · B1 · 90 s",
    );
    fireEvent.click(screen.getByTestId("setup.recommended_start"));

    expect(screen.getByTestId("setup.section_practice")).toHaveTextContent("2. Practice details");
    expect(screen.getByTestId("setup.section_learner")).toBeVisible();
    expect(screen.queryByTestId("setup.customize_details")).not.toBeInTheDocument();
    // Once details are open, only the continue action stays primary.
    expect(screen.getByTestId("setup.continue").className).toContain("primary");
    expect(screen.getByTestId("setup.recommended_start").className).toContain("secondary");
    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveValue("en");
    expect(screen.getByLabelText("Level for this practice")).toHaveValue("B1");
    expect(screen.getByLabelText("Speaking time goal")).toHaveValue("90");
    expect(screen.getByLabelText("Theme")).toHaveValue("My last trip abroad");
    expect(screen.queryByLabelText("Save this topic for reuse")).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Today's speaking brief" })).toBeVisible();
    expect(screen.getByRole("heading", { name: "Your practice summary" })).toBeVisible();
    expect(screen.getByTestId("setup.runtime_callout")).toHaveAttribute(
      "data-semantic-id",
      "setup.runtime_callout",
    );
    expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("Upload is available now");
    expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("allow Vostavo to use the microphone");
    expect(screen.getByTestId("setup.runtime_callout")).not.toHaveTextContent("permission prompt");
    expect(screen.getByTestId("setup.runtime_callout")).not.toHaveTextContent("Ready to record");
    expect(screen.getByTestId("setup.continue")).toHaveTextContent("Continue with upload");

    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));

    await waitFor(() => {
      expect(screen.getByTestId("speak.status_panel")).toBeVisible();
    });
    expect(screen.getByTestId("speak.input_mode_upload")).toHaveAttribute("aria-pressed", "true");

    expect(store.getState().draft.speakerId).toBe("maria");
    expect(store.getState().draft.learningLanguage).toBe("en");
    expect(store.getState().draft.cefrLevel).toBe("B1");
    expect(store.getState().draft.themeLabel).toBe("My last trip abroad");
    expect(store.getState().draft.durationSec).toBe(90);
    expect(window.localStorage.getItem("assess-speaking.session-setup.practice-language")).toBe("en");
  });

  it("preselects the last-used practice language for the next session", async () => {
    const { rerender } = renderWithProviders(<></>, {
      initialEntries: ["/session-setup"],
      locale: "de",
      appState: { preferences: { activeConnectionId: "conn-primary" } },
    });
    window.localStorage.setItem("assess-speaking.session-setup.practice-language", "en");
    rerender(<AppFrame />);

    const language = await screen.findByLabelText("Welche Sprache möchtest du üben?");
    expect(language).toHaveValue("en");
    expect(within(language).queryByRole("option", { name: "Sprache auswählen" })).not.toBeInTheDocument();
    expect(screen.getByTestId("setup.recommendation_hint")).toHaveTextContent("Empfohlener Start: English · B1 · 90 s");
  });

  it("does not call cloud transcription ready without its selected Groq account", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("speech_recognition", "credential_missing"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "groq", model: "test", base_url: "https://example.test",
      requires_api_key: true, has_api_key: true,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "cloud-connection",
      connections: [], asr_provider: "groq",
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"], locale: "en",
      appState: {
        microphoneStatus: "ready", microphoneSetupPassed: true,
        preferences: { activeConnectionId: "cloud-connection" },
      },
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), { target: { value: "maria" } });
    choosePracticeLanguage("it");
    fireEvent.click(screen.getByTestId("setup.recommended_start"));
    await waitFor(() => expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("Device setup needed"));
    expect(screen.queryByText("Your checks are ready")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save practice and set up device" })).toBeVisible();
  });

  it("keeps a configured local tutor out of Speak when the speech model is missing", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("speech_recognition", "model_not_cached"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "llama3.2:3b", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "warning", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
    ] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en" });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), { target: { value: "maria" } });
    choosePracticeLanguage("it");
    fireEvent.click(screen.getByTestId("setup.recommended_start"));
    expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("Device setup needed");
    expect(screen.queryByRole("button", { name: /^(Start speaking|Continue with upload)$/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Save practice and set up device" }));
    expect(await screen.findByTestId("runtime_setup.screen")).toBeVisible();
  });

  it("sends stale saved preferences to device setup when the backend has no runtime", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "not_configured"));
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "",
      requires_api_key: false, has_api_key: false,
    });
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"], locale: "en",
      appState: { preferences: { activeConnectionId: "old-connection" } },
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), { target: { value: "maria" } });
    choosePracticeLanguage("it");
    fireEvent.click(screen.getByTestId("setup.recommended_start"));
    await waitFor(() => expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("Device setup needed"));
    expect(screen.queryByRole("button", { name: /^(Start speaking|Continue with upload)$/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Save practice and set up device" }));
    expect(await screen.findByTestId("runtime_setup.screen")).toBeVisible();
  });

  it("keeps the recommended library theme authoritative over a populated prior draft", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });

    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: {
        draft: {
          speakerId: "returning-learner",
          learningLanguage: "en",
          learningLanguageLabel: "English",
          cefrLevel: "B2",
          themeId: "prior-b2-theme",
          themeLabel: "The pros and cons of working from home",
          taskFamily: "opinion_monologue",
          durationSec: 120,
          promptText: "Prior prompt",
        },
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    fireEvent.click(await screen.findByTestId("setup.recommended_start"));

    expect(screen.getByLabelText("Level for this practice")).toHaveValue("B1");
    expect(screen.getByLabelText("Theme")).toHaveValue("My last trip abroad");
    expect(screen.queryByLabelText("My own topic")).not.toBeInTheDocument();

    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));

    await waitFor(() => {
      expect(screen.getByTestId("speak.status_panel")).toBeVisible();
    });
    expect(store.getState().draft.cefrLevel).toBe("B1");
    expect(store.getState().draft.themeLabel).toBe("My last trip abroad");
    expect(store.getState().draft.taskFamily).toBe("travel_narrative");
  });

  it("personalizes the recommended starter from recent learner history", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetHistory.mockResolvedValue({
      items: [
        {
          timestamp: new Date().toISOString(),
          session_id: "history-1",
          speaker_id: "maria",
          learning_language: "en",
          theme: "My last trip abroad",
          task_family: "travel_narrative",
          overall: 4.1,
          wpm: 112,
          report_path: "/tmp/history-1.json",
          requires_human_review: false,
          duration_pass: true,
          topic_pass: true,
          language_pass: true,
          min_words_pass: true,
          top_priorities: [],
          grammar_error_categories: [],
          coherence_issue_categories: [],
          final_score: 4.1,
          band: "4",
        },
      ],
    });

    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), {
      target: { value: "maria" },
    });

    await waitFor(() => {
      expect(screen.getByTestId("setup.recommendation_hint")).toHaveTextContent(
        "Picking up from your last English practice · B1 · 90 s",
      );
    });

    fireEvent.click(screen.getByTestId("setup.recommended_start"));

    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveValue("en");
    expect(screen.getByLabelText("Level for this practice")).toHaveValue("B1");
    expect(screen.getByLabelText("Theme")).toHaveValue("My last trip abroad");
    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));

    await waitFor(() => {
      expect(screen.getByTestId("speak.status_panel")).toBeVisible();
    });
    expect(store.getState().draft.learningLanguage).toBe("en");
    expect(store.getState().draft.themeLabel).toBe("My last trip abroad");
    expect(store.getState().draft.taskFamily).toBe("travel_narrative");
    expect(store.getState().draft.durationSec).toBe(90);
  });

  it("keeps the generic starter when learner history is stale", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetHistory.mockResolvedValue({
      items: [
        {
          timestamp: "2025-01-01T12:00:00Z",
          session_id: "history-old",
          speaker_id: "maria",
          learning_language: "en",
          theme: "My last trip abroad",
          task_family: "travel_narrative",
          overall: 4.1,
          wpm: 112,
          report_path: "/tmp/history-old.json",
          requires_human_review: false,
          duration_pass: true,
          topic_pass: true,
          language_pass: true,
          min_words_pass: true,
          top_priorities: [],
          grammar_error_categories: [],
          coherence_issue_categories: [],
          final_score: 4.1,
          band: "4",
        },
      ],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), {
      target: { value: "maria" },
    });

    expect(screen.getByTestId("setup.recommendation_hint")).toHaveTextContent(
      "Choose your practice language to see a recommended starter.",
    );
    choosePracticeLanguage("it");
    expect(screen.getByTestId("setup.recommendation_hint")).toHaveTextContent(
      "Recommended starter: Italiano · B1 · 90 s",
    );

    fireEvent.click(screen.getByTestId("setup.recommended_start"));

    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveValue("it");
    expect(screen.getByLabelText("Theme")).toHaveValue("Il mio ultimo viaggio all'estero");
  });

  it("lets learners customize details and routes to runtime setup when no runtime connection exists", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "not_configured"));
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });

    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), {
      target: { value: "bern" },
    });
    fireEvent.click(screen.getByTestId("setup.customize_details"));
    fireEvent.change(screen.getByLabelText(PRACTICE_LANGUAGE), {
      target: { value: "en" },
    });
    fireEvent.change(screen.getByLabelText("Level for this practice"), {
      target: { value: "B2" },
    });
    fireEvent.change(screen.getByLabelText("Theme"), {
      target: { value: "The pros and cons of working from home" },
    });
    fireEvent.change(screen.getByLabelText("Speaking time goal"), {
      target: { value: "120" },
    });

    expect(
      await screen.findByText(
        "Give your opinion about 'The pros and cons of working from home' with at least two distinct arguments.",
      ),
    ).toBeVisible();
    expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("Device setup needed");

    fireEvent.click(screen.getByRole("button", { name: "Save practice and set up device" }));

    expect(await screen.findByRole("heading", { name: "Section A · Download speech model (1.6 GB)" })).toBeVisible();
    expect(store.getState().draft.speakerId).toBe("bern");
    expect(store.getState().draft.learningLanguage).toBe("en");
    expect(store.getState().draft.cefrLevel).toBe("B2");
    expect(store.getState().draft.themeLabel).toBe("The pros and cons of working from home");
    expect(store.getState().draft.taskFamily).toBe("opinion_monologue");
    expect(store.getState().draft.durationSec).toBe(120);
    expect(store.getState().draft.promptText).toContain("Give your opinion about");
  });

  it.each([
    ["local_service_not_running", "Choose another provider"],
    ["model_unavailable", "Choose a model"],
  ] as const)("confirms before %s recovery discards edited practice choices", async (reason, action) => {
    const unavailable = readinessWith("ai_tutor", reason, "unavailable");
    unavailable.checks[1] = { ...unavailable.checks[1], detail_args: { provider: "ollama", address: "localhost:11434", connection_scope: "local" } };
    mockedGetReadiness.mockResolvedValue(unavailable);
    renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en" });
    choosePracticeLanguage("it");
    fireEvent.click(screen.getByTestId("setup.customize_details"));
    const recovery = await screen.findByTestId("local-provider-recovery");
    const button = within(recovery).getByRole("button", { name: action });
    fireEvent.click(button);
    expect(await screen.findByText("Your practice choices on this page are not saved yet. Leave for provider setup and discard them?")).toBeVisible();
    fireEvent.click(screen.getByTestId("local-confirm-cancel"));
    expect(screen.getByTestId("setup.layout")).toBeVisible();
    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveValue("it");
    fireEvent.click(button);
    fireEvent.click(await screen.findByTestId("local-confirm-accept"));
    expect(await screen.findByTestId("runtime_setup.screen")).toBeVisible();
  });

  it.each(["topic", "idle report", "custom", "language", "time", "level", "name", "unchanged", "cancel", "back", "continue"])(
    "keeps the task and finished report together on %s", async action => {
      const topics = ["topic", "custom", "back"].includes(action);
      const draft = { ...savedDraftFixture("Bea").setup, durationSec: 90 as const, cefrLevel: "B1" as const,
        learningLanguage: action === "language" ? "de" : "it", retryOfSessionId: "parent",
        coachingGoal: "Previous goal", retryGoalEligible: true };
      function Exercise() {
        const navigate = useNavigate();
        return <><button onClick={() => navigate(-1)}>Back to Review</button><TaskRoute /></>;
      }
      const { store } = renderWithProviders(<Routes>
        <Route path="/review" element={<ReviewRoute />} /><Route path="/speak" element={<p>Speak</p>} />
        <Route path="*" element={<Exercise />} />
      </Routes>, { locale: "en", initialEntries: ["/review", topics ? "/library" : "/"], appState: {
        draft, ...(action === "continue" ? {} : {
          recording: { assessmentState: action === "idle report" ? "idle" : "completed" },
          review: { reportId: "trip", payload: { metrics: { duration_sec: 60 }, report: { session_id: "trip",
            checks: { language_pass: true, min_words_pass: true, content_validity_pass: true },
            rubric: { overall: 4 }, coaching: { next_focus: "Finish clearly" } } } } }),
      } });
      const before = store.getState();
      if (topics) {
        const meal = await screen.findByText("A meal to remember");
        if (action === "topic") fireEvent.click(meal);
        if (action === "custom") {
          fireEvent.click(screen.getByText("Write a prompt"));
          fireEvent.change(screen.getByRole("textbox"), { target: { value: "A new question?" } });
          fireEvent.click(screen.getByText("Use this prompt"));
        }
      } else if (action === "language") fireEvent.click(await screen.findByTestId("task.en"));
      else {
        fireEvent.click(await screen.findByTestId("task.options"));
        const name = await screen.findByTestId("setup.speaker_id");
        if (action === "name" || action === "idle report" || action === "cancel") fireEvent.change(name, { target: { value: "Jo" } });
        if (action === "level") fireEvent.change(screen.getByTestId("setup.cefr"), { target: { value: "C1" } });
        if (action === "time" || action === "continue")
          fireEvent.change(screen.getByTestId("setup.duration"), { target: { value: "120" } });
        fireEvent.click(screen.getByText(action === "cancel" ? "Cancel" : "Apply"));
      }
      const after = store.getState();
      if (action === "continue") {
        expect(after.draft).toMatchObject({ sessionId: draft.sessionId, durationSec: 120,
          retryOfSessionId: "", coachingGoal: "", retryGoalEligible: false });
      } else if (["unchanged", "cancel", "back"].includes(action)) {
        expect(after.draft).toBe(before.draft);
        expect(after.recording).toBe(before.recording);
        expect(after.review).toBe(before.review);
        fireEvent.click(screen.getByText("Back to Review"));
        fireEvent.click(await screen.findByTestId("review-action-try-again"));
        await screen.findByText("Speak");
        expect(store.getState().draft).toMatchObject({ promptText: draft.promptText,
          retryOfSessionId: "trip", coachingGoal: "Finish clearly" });
      } else {
        expect(after.recording.assessmentState).toBe("idle");
        expect(after.review.reportId).toBe("");
        expect(after.draft.sessionId).not.toBe(draft.sessionId);
        expect(after.draft).toMatchObject({ retryOfSessionId: "", coachingGoal: "", retryGoalEligible: false });
      }
    });

  describe.each(["en", "it"] as const)("Task entry (%s)", locale => {
    const italian = locale === "it";
    const proceed = italian ? "Continua senza riprendere" : "Continue without resuming";
    const resume = italian ? "Riprendi" : "Resume";

    it.each(["empty", "saved", "retry", "finished", "finished retry", "failed", "cancelled", "uncertain", "busy"] as const)(
      "starts the right attempt from %s", async state => {
        const saved: SavedDraft = { ...savedDraftFixture("Bea"), status: "setup", take: null };
        const assessmentState = state === "failed" || state === "cancelled" || state === "uncertain"
          ? state : state.startsWith("finished") ? "completed" : "idle";
        const draft = { ...saved.setup, labelInput: "Old label", ...(state === "retry" || assessmentState !== "idle" && state !== "finished"
          ? { retryOfSessionId: "parent", coachingGoal: "Finish clearly", retryGoalEligible: true } : {}) };
        saved.setup = draft;
        const adapter = draftAdapterFixture(state === "empty" ? [] : [saved]);
        if (state === "busy") adapter.saveSetup.mockReturnValue(new Promise(() => {}));
        const { store } = renderWithProviders(<Routes>
          <Route path="/" element={<TaskRoute />} /><Route path="/speak" element={<p>Speak</p>} />
        </Routes>, { locale, draftAdapter: state === "uncertain" ? undefined : adapter, appState: {
          draft: state === "empty" ? undefined : draft, recording: { assessmentState },
        } });
        if (state === "empty") fireEvent.click(await screen.findByTestId("task.it"));
        else if (state !== "uncertain") fireEvent.click(await screen.findByText(proceed));
        fireEvent.click(await screen.findByTestId("task.start"));
        if (state === "busy") {
          await waitFor(() => expect(adapter.saveSetup).toHaveBeenCalledOnce());
          expect(screen.getByTestId("task.start")).toBeDisabled();
          expect(screen.getByTestId("task.options").closest("details")).toHaveAttribute("inert");
          return;
        }
        expect(await screen.findByText("Speak")).toBeVisible();
        const started = store.getState().draft;
        if (assessmentState !== "idle") {
          expect(started.sessionId).not.toBe(draft.sessionId);
          expect(started).toMatchObject({ ...draft, sessionId: started.sessionId, retryOfSessionId: "",
            coachingGoal: "", retryGoalEligible: false, labelInput: "" });
        } else if (state === "empty") expect(started.learningLanguage).toBe("it");
        else expect(started).toEqual(draft);
      });

    it.each(["queued", "running", "uncertain"] as const)("returns to the %s submission", async assessmentState => {
      const { store } = renderWithProviders(<Routes>
        <Route path="/" element={<TaskRoute />} /><Route path="/speak" element={<p>Speak</p>} />
      </Routes>, { locale, draftAdapter: assessmentState === "uncertain" ? draftAdapterFixture([]) : undefined,
        appState: { draft: savedDraftFixture().setup, recording: { assessmentState } } });
      expect(await screen.findByRole("heading", { level: 2, name: italian
        ? "Continuare una pratica incompleta?" : "Continue an unfinished practice?" })).toBeVisible();
      expect(screen.queryByTestId("task.start")).toBeNull();
      fireEvent.click(screen.getByTestId("task.resume"));
      expect(await screen.findByText("Speak")).toBeVisible();
      expect(store.getState().recording.assessmentState).toBe(assessmentState);
    });

    it.each(["en", "it"])("resumes the saved Italian task from %s on the same setup page", async language => {
      const saved: SavedDraft = { ...savedDraftFixture("Bea"), status: "setup", take: null };
      saved.setup.promptText = "Parla di Roma.";
      const { store } = renderWithProviders(<TaskRoute />, { locale, draftAdapter: draftAdapterFixture([saved]),
        initialEntries: ["/session-setup"], appState: { draft: { speakerId: "Alex", learningLanguage: language } } });
      fireEvent.click(await screen.findByText(proceed));
      fireEvent.click(await screen.findByTestId("task.options"));
      expect(await screen.findByTestId("setup.speaker_id")).toHaveValue("Alex");
      fireEvent.click(screen.getByText(italian ? "Gestisci bozze salvate" : "Manage saved drafts"));
      fireEvent.click(await screen.findByRole("button", { name: resume }));
      await waitFor(() => expect(store.getState().draft.speakerId).toBe("Bea"));
      expect(screen.getByTestId("task.prompt")).toHaveTextContent("Parla di Roma.");
      expect(screen.getByTestId("task.prompt")).toHaveAttribute("lang", "it");
      expect(screen.queryByTestId("setup.speaker_id")).toBeNull();
      fireEvent.click(screen.getByTestId("task.options"));
      expect(await screen.findByTestId("setup.speaker_id")).toHaveValue("Bea");
    });

    it.each(["/", "/session-setup", "/library"])("can switch learners on %s without losing a held take", async path => {
      const alex = savedDraftFixture("Alex");
      const adapter = draftAdapterFixture([alex, { ...savedDraftFixture("Bea", "other"), status: "setup", take: null }]);
      const { store } = renderWithProviders(<Routes>
        <Route path="/speak" element={<Link to={path}>Back</Link>} />
        <Route path="*" element={<TaskRoute />} />
      </Routes>, { locale, draftAdapter: adapter });
      const open = async (learner: string) => {
        const entry = (await screen.findAllByTestId("draft.entry")).find(row => row.textContent?.includes(learner))!;
        fireEvent.click(within(entry).getByRole("button", { name: resume }));
      };
      const manage = italian ? "Gestisci bozze salvate" : "Manage saved drafts";
      await open("Alex");
      fireEvent.click(await screen.findByText("Back"));
      expect(await screen.findByTestId("task.resume")).toBe(screen.getAllByRole("button")[0]);
      fireEvent.click(screen.getByText(manage));
      await open("Bea");
      await screen.findByTestId("task.prompt");
      expect(store.getState().draft.speakerId).toBe("Bea");
      fireEvent.click(screen.getByText(manage));
      await open("Alex");
      await screen.findByText("Back");
      expect(adapter.loadTake).toHaveBeenCalledTimes(2);
      expect(adapter.loadTake).toHaveBeenLastCalledWith(alex);
      expect(adapter.discard).not.toHaveBeenCalled();
    });

    it.each(["/", "/session-setup", "/library"])("protects a pending retry on %s", async path => {
      const { store } = renderWithProviders(<Routes>
        <Route path={path} element={<TaskRoute />} /><Route path="/speak" element={<p>Speak</p>} />
      </Routes>, { locale, initialEntries: [path], appState: {
        retryRestorePending: true, draft: { ...savedDraftFixture().setup, retryOfSessionId: "parent", retryGoalEligible: true },
      } });
      fireEvent.click(await screen.findByTestId("task.resume"));
      expect(await screen.findByText("Speak")).toBeVisible();
      expect(store.getState().retryRestorePending).toBe(true);
    });

    it.each([["de", "idle"], ["it", "idle"], ["it", "failed"], ["it", "cancelled"]] as const)(
      "offers Resume for a held %s take (%s)", async (language, assessmentState) => {
      const saved = savedDraftFixture();
      saved.setup.learningLanguage = language;
      const { store } = renderWithProviders(<Routes>
        <Route path="/session-setup" element={<TaskRoute />} />
        <Route path="/speak" element={<Link to="/session-setup">Back</Link>} />
      </Routes>, { locale, initialEntries: ["/session-setup"], draftAdapter: draftAdapterFixture([saved]) });
      fireEvent.click(await screen.findByRole("button", { name: resume }));
      const back = await screen.findByText("Back");
      act(() => store.getState().updateRecording({ assessmentState }));
      fireEvent.click(back);
      expect(await screen.findByRole("heading", { level: 2 })).toBeVisible();
      fireEvent.click(await screen.findByTestId("task.resume"));
      expect(await screen.findByText("Back")).toBeVisible();
    });
  });

  it("restores a long repeated topic even when the generated prompt has the same short label", () => {
    const title = "Speak in English about '".repeat(60);
    const promptText = buildPracticeBrief({ theme: title, languageCode: "en", taskFamily: "free_monologue",
      targetDurationSec: 90 }).prompt;
    const draft = buildSessionDraft({ learningLanguage: "en", themeLabel: draftThemeLabel(title), promptText });
    expect(draftThemeTitle(draft)).toBe(title);
    expect(draftThemeTitle({ ...draft, promptId: "task-custom-en" })).toBe(promptText);
  });

  it("limits new learner input without cutting an existing name in Task", async () => {
    const speakerId = "A".repeat(75);
    renderWithProviders(<TaskRoute />, { appState: { draft: { speakerId, learningLanguage: "en" } } });
    fireEvent.click(await screen.findByTestId("task.options"));
    expect(await screen.findByTestId("setup.speaker_id")).toHaveAttribute("maxlength", "64");
    expect(screen.getByTestId("setup.speaker_id")).toHaveValue(speakerId);
  });

  it("keeps existing topic IDs up to the Session Setup prompt suffix", () => {
    expect(themeEntryId({ title: "Climate transitions", level: "B1" })).toBe("b1-climate-transitions");
    expect(themeEntryId({ title: "La città!", level: "C1" })).toBe("c1-la-citt");
    expect(themeEntryId({ title: "a".repeat(250), level: "B2" })).toBe("b2-" + "a".repeat(250));
  });

  it("checks the entire generated prompt, keeping the full topic when reopening a short label", async () => {
    const first = renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en" });
    fireEvent.change(await screen.findByTestId("setup.speaker_id"), { target: { value: "Jo" } });
    fireEvent.click(screen.getByTestId("setup.customize_details"));
    choosePracticeLanguage("en");
    fireEvent.click(screen.getByTestId("setup.advanced_topic"));
    const field = screen.getByTestId("setup.custom_theme");
    const topic = "a".repeat(300) + "è".repeat(5850);
    fireEvent.change(field, { target: { value: topic } });
    fireEvent.click(screen.getByTestId("setup.continue"));
    expect(await screen.findByText(/This question is too long/)).toBeVisible();
    expect(field).toHaveValue(topic);
    const shorter = topic.slice(0, -100);
    fireEvent.change(field, { target: { value: shorter } });
    fireEvent.click(screen.getByTestId("setup.continue"));
    await waitFor(() => expect(first.store.getState().draft.promptText).toContain(shorter));
    const draft = first.store.getState().draft;
    expect(draft.promptId).toBe("b1-" + "a".repeat(250) + "-b1");
    expect(new TextEncoder().encode(draft.themeLabel).length).toBeLessThanOrEqual(1000);
    first.unmount();
    renderWithProviders(<AppFrame />, { initialEntries: ["/session-setup"], locale: "en", appState: { draft } });
    expect(await screen.findByTestId("setup.custom_theme")).toHaveValue(shorter);
  });

  it("saves a custom theme for reuse and routes to speak when runtime is ready", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });

    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), {
      target: { value: "alex" },
    });
    fireEvent.click(screen.getByTestId("setup.customize_details"));
    fireEvent.change(screen.getByLabelText(PRACTICE_LANGUAGE), {
      target: { value: "en" },
    });
    fireEvent.click(screen.getByTestId("setup.advanced_topic"));
    expect(screen.getByTestId("setup.advanced_topic")).toHaveAttribute(
      "data-semantic-id",
      "setup.advanced_topic",
    );
    fireEvent.change(screen.getByLabelText("My own topic"), {
      target: { value: "Climate transitions" },
    });
    fireEvent.click(screen.getByLabelText("Save this topic for reuse"));

    expect(
      await screen.findByText("Speak in English about 'Climate transitions' with a simple but clear structure."),
    ).toBeVisible();

    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));

    await waitFor(() => {
      expect(screen.getByTestId("speak.status_panel")).toBeVisible();
    });

    const storedLibrary = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || "{}") as {
      en?: { themes?: Array<{ level: string; task_family: string; title: string }> };
    };
    expect(storedLibrary.en?.themes).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          title: "Climate transitions",
          level: "B1",
          task_family: "free_monologue",
        }),
      ]),
    );

    expect(store.getState().draft.speakerId).toBe("alex");
    expect(store.getState().draft.themeLabel).toBe("Climate transitions");
    expect(store.getState().draft.taskFamily).toBe("free_monologue");
    expect(store.getState().draft.promptText).toContain("Climate transitions");
  });

  it("restores the visible library theme when advanced topic details close", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });

    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), {
      target: { value: "alex" },
    });
    fireEvent.click(screen.getByTestId("setup.customize_details"));
    fireEvent.change(screen.getByLabelText(PRACTICE_LANGUAGE), {
      target: { value: "en" },
    });
    const visibleLibraryTheme = String((screen.getByLabelText("Theme") as HTMLSelectElement).value);

    fireEvent.click(screen.getByTestId("setup.advanced_topic"));
    fireEvent.change(screen.getByLabelText("My own topic"), {
      target: { value: "Hidden custom authority" },
    });
    fireEvent.click(screen.getByTestId("setup.advanced_topic"));

    expect(screen.queryByLabelText("My own topic")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Theme")).toHaveValue(visibleLibraryTheme);

    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));

    await waitFor(() => {
      expect(screen.getByTestId("speak.status_panel")).toBeVisible();
    });
    expect(store.getState().draft.themeLabel).toBe(visibleLibraryTheme);
    expect(store.getState().draft.themeLabel).not.toBe("Hidden custom authority");
  });

  it("announces validation errors and links them to invalid setup fields", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    fireEvent.click(await screen.findByTestId("setup.customize_details"));
    fireEvent.click(screen.getByTestId("setup.advanced_topic"));
    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));

    const languageAlert = await screen.findByRole("alert");
    expect(languageAlert).toHaveTextContent("Learner name or nickname is required.");
    expect(languageAlert).toHaveTextContent("Choose the language you want to practise.");
    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveAttribute("aria-invalid", "true");

    choosePracticeLanguage("it");
    expect(screen.getByLabelText(PRACTICE_LANGUAGE)).toHaveAttribute("aria-invalid", "false");
    fireEvent.click(screen.getByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Learner name or nickname is required.");
    expect(alert).toHaveTextContent("Choose or enter a theme.");
    expect(screen.getByLabelText("Learner name or nickname")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText("Learner name or nickname")).toHaveAttribute(
      "aria-describedby",
      expect.stringContaining("setup-error-speaker-id"),
    );
    expect(screen.getByLabelText("Theme")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText("My own topic")).toHaveAttribute("aria-invalid", "true");
  });

  it("ignores invalid CEFR and duration select values", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });

    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/session-setup"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), {
      target: { value: "alex" },
    });
    choosePracticeLanguage("it");
    fireEvent.click(screen.getByTestId("setup.customize_details"));
    fireEvent.change(screen.getByLabelText("Level for this practice"), {
      target: { value: "Z9" },
    });
    fireEvent.change(screen.getByLabelText("Speaking time goal"), {
      target: { value: "999" },
    });
    fireEvent.click(await screen.findByRole("button", { name: /^(Start speaking|Continue with upload)$/ }));

    await waitFor(() => {
      expect(screen.getByTestId("speak.status_panel")).toBeVisible();
    });
    expect(store.getState().draft.cefrLevel).toBe("B1");
    expect(store.getState().draft.durationSec).toBe(90);
  });
});
