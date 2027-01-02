import "@testing-library/jest-dom/vitest";

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { onlineManager, QueryClient } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";

import { useLocation } from "react-router-dom";
import { renderWithProviders } from "@/test/renderWithProviders";
import { createTranslator } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { readyReadiness, readinessWith } from "@/test/readinessFixtures";
import * as setupReadiness from "@/lib/setup/readiness";

vi.mock("@/lib/api/client", () => ({
  ApiClientError: class ApiClientError extends Error {
    code = "runtime_error";
    detail: string;
    constructor(_status: number, error: { detail: string }) {
      super(error.detail);
      this.detail = error.detail;
    }
  },
  apiClient: {
    getSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getResumeSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getDiagnostics: vi.fn(),
    getHistory: vi.fn().mockResolvedValue({ items: [] }),
    getReadiness: vi.fn().mockResolvedValue({ ready: true, checks: [
      "speech_recognition", "ai_tutor", "media_decoder", "storage",
    ].map(key => ({ key, state: "available", blocking: true, reason: "available", detail_args: {} })) }),
    getRuntime: vi.fn(),
    getRuntimeSettings: vi.fn(),
    getWhisperModelStatus: vi.fn(),
    postWhisperModelDownload: vi.fn(),
    getOllamaModelPullStatus: vi.fn().mockResolvedValue({ model: "qwen3.5:4b", download: null }),
    postOllamaModelPull: vi.fn(),
    postRuntimeSettingsTestConnection: vi.fn(),
    postRuntimeSettingsSetDefault: vi.fn(),
    patchRuntimePreferences: vi.fn(),
    putRuntimeSettings: vi.fn(),
  },
}));

import { apiClient, ApiClientError } from "@/lib/api/client";
import { AppFrame } from "@/App";
import { practiceReadinessPercent } from "@/routes/HomeRoute";
import { draftAdapterFixture } from "@/test/draftAdapterFixture";

// Poll the Whisper download status quickly so download tests do not wait 1.5 s per poll.
vi.mock("@/lib/query/queryClient", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/query/queryClient")>();
  return { ...actual, pollingIntervals: { ...actual.pollingIntervals, liveMs: 20 } };
});

const mockedGetRuntime = vi.mocked(apiClient.getRuntime);
const mockedGetDiagnostics = vi.mocked(apiClient.getDiagnostics);
const mockedGetReadiness = vi.mocked(apiClient.getReadiness);
const mockedGetRuntimeSettings = vi.mocked(apiClient.getRuntimeSettings);
const mockedGetWhisperModelStatus = vi.mocked(apiClient.getWhisperModelStatus);
const mockedPostWhisperModelDownload = vi.mocked(apiClient.postWhisperModelDownload);
const mockedPostRuntimeSettingsTestConnection = vi.mocked(apiClient.postRuntimeSettingsTestConnection);
const mockedPostRuntimeSettingsSetDefault = vi.mocked(apiClient.postRuntimeSettingsSetDefault);
const mockedPutRuntimeSettings = vi.mocked(apiClient.putRuntimeSettings);

// The download route starts a background job; the status route later reports it finished.
const whisperDownload = (status: "running" | "completed") => ({
  status, stage: status === "running" ? "downloading" : "ready",
  downloaded_bytes: status === "running" ? 100 : 400, total_bytes: 400, completed_files: 0, total_files: 4,
  progress: status === "running" ? 0.25 : 1, error: null, started_at: null, updated_at: null,
});
const DOWNLOAD_POLL_WAIT = { timeout: 2_000 };

const SETUP_BUTTON_NAME = /^(get ready to practice|set up local ai|open setup guide|test microphone)$/i;

const openOtherWays = async () => {
  const summary = await screen.findByText("Other ways");
  const disclosure = summary.closest("details");
  expect(disclosure).not.toBeNull();
  if (!disclosure?.open) fireEvent.click(summary);
  await waitFor(() => expect(disclosure).toHaveAttribute("open"));
};

const optionalTutorReadiness = () => {
  const response = readinessWith("ai_tutor", "not_configured");
  response.ready = true;
  response.checks[1].blocking = false;
  return response;
};

describe("Home and Runtime Setup routes", () => {
  for (const locale of ["en", "it"] as const) {
    it.each(["openrouter", "chatgpt", "groq", "xai", "ollama_cloud"])(
      "offers a usable %s Tutor without changing practice only (" + locale + ")", async provider => {
        const t = createTranslator(locale);
        const account = { connection_id: "chosen", provider_key: provider, provider_choice: provider, provider_label: provider,
          label: "Personal", model: "example", base_url: "https://example.test", is_default: true, is_local: false,
          requires_api_key:true, has_api_key:true, secret_state:"present" as const, last_test_status:"", last_tested_at:"",
          openrouter_http_referer:"", openrouter_app_title:"", provider_metadata:{} };
        const current = { ui_locale: locale, whisper_model:"large-v3-turbo", active_connection_id:"chosen",
          tutor_revision:7, tutor_intent:"local" as const, connections:[account] };
        mockedGetRuntimeSettings.mockResolvedValue(current);
        mockedGetRuntime.mockResolvedValue({ configured:true, provider, model:account.model, base_url:account.base_url,
          requires_api_key:true, has_api_key:true });
        vi.stubGlobal("fetch", vi.fn(async () => Response.json({settings:{openrouter_modes:{chosen:"paid"}}})));
        const stale = provider === "openrouter";
        const patch = vi.mocked(apiClient.patchRuntimePreferences).mockReset();
        let reject!: () => void;
        patch.mockImplementationOnce(() => new Promise((_, fail) => { reject = () => {
          if (stale) mockedGetRuntimeSettings.mockResolvedValue({ ...current, tutor_revision: 8, connections: [{ ...account, label: "Renamed" }] });
          fail(Object.assign(new Error("offline"), { responseStatus: stale ? 409 : 503 }));
        }; }))
          .mockImplementationOnce(async () => {
            const accepted = { ...current, tutor_intent: "tutor" as const, tutor_revision:9 };
            mockedGetRuntimeSettings.mockResolvedValue(accepted);
            return accepted;
          });
        const { store } = renderWithProviders(<AppFrame />, {initialEntries:["/runtime-setup#runtime-setup-connection"], locale,
          appState:{preferences:{feedbackMode:"chatgpt_handoff"}, draft:{speakerId:"Alex"}}});
        const use = await screen.findByRole("button", {name:t("settings.feedback_mode_use_tutor")});
        expect(screen.getByText(t("tutor_access.practice_still_on"))).toBeVisible();
        expect(patch).not.toHaveBeenCalled();
        if (stale) fireEvent.change(await screen.findByTestId("runtime_connection.connection_label"), {target:{value:"Draft name"}});
        use.focus();
        fireEvent.click(use);
        fireEvent.click(use);
        await waitFor(() => expect(use).toBeDisabled());
        expect(patch).toHaveBeenCalledOnce();
        expect(patch).toHaveBeenCalledWith({tutor_intent:"tutor", expected_revision:7});
        expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
        use.blur();
        await act(async () => reject());
        await screen.findByText(t(stale ? "tutor_access.choice_changed" : "tutor_access.choice_failed"));
        expect(patch).toHaveBeenCalledOnce();
        if (stale) expect(screen.getByTestId("runtime_connection.connection_label")).toHaveValue("Draft name");
        expect(use).toHaveFocus();
        expect(store.getState().draft.speakerId).toBe("Alex");
        fireEvent.click(use);
        await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("openrouter"));
        expect(patch).toHaveBeenLastCalledWith({tutor_intent:"tutor", expected_revision:stale ? 8 : 7});
        expect(screen.queryByText(t(stale ? "tutor_access.choice_changed" : "tutor_access.choice_failed"))).toBeNull();
      });
  }
  it.each([true, false])("keeps a direct practice-only exit when Tutor is ready (online %s)", async online => {
    const prior = onlineManager.isOnline();
    onTestFinished(() => onlineManager.setOnline(prior));
    vi.mocked(apiClient.patchRuntimePreferences).mockResolvedValue({ui_locale:"en", whisper_model:"large-v3-turbo",
      tutor_intent:"local", tutor_revision:8});
    mockedGetRuntime.mockResolvedValue({configured:true, provider:"openrouter", model:"google/gemini-4-hydrogen",
      base_url:"https://openrouter.ai/api/v1", requires_api_key:true, has_api_key:true});
    mockedGetRuntimeSettings.mockResolvedValue({ui_locale:"en", whisper_model:"large-v3-turbo",
      active_connection_id:"paid", asr_provider:"local", tutor_revision:7, connections:[{
        connection_id:"paid", provider_key:"openrouter", provider_choice:"openrouter", provider_label:"OpenRouter",
        label:"Tutor", model:"google/gemini-4-hydrogen", base_url:"https://openrouter.ai/api/v1",
        is_default:true, is_local:false, requires_api_key:true, has_api_key:true, secret_state:"present",
        last_test_status:"passed", last_tested_at:"2026-12-26", openrouter_http_referer:"",
        openrouter_app_title:"", provider_metadata:{auth:"openrouter-pkce"},
      }]});
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({settings:{
      version:1, asr_provider:"local", asr_connection_id:"", asr_model:"whisper-large-v3",
      openrouter_modes:{paid:"paid"}, fallback_connection_id:"", paid_fallback_enabled:false,
      monthly_budget_usd:5, max_output_tokens:4096,
    }, spending:{spent_usd:0, reserved_usd:0, unresolved_requests:[]}}))));
    const {store} = renderWithProviders(<AppFrame />, {initialEntries:["/runtime-setup"], locale:"en",
      appState:{preferences:{feedbackMode:"openrouter", activeConnectionId:"paid"}}});
    const practice = await screen.findByRole("button", {name:"Practise without feedback"});
    onlineManager.setOnline(online);
    fireEvent.click(practice);
    expect(await screen.findByTestId("setup.speaker_id")).toBeVisible();
    expect(apiClient.patchRuntimePreferences).toHaveBeenCalledWith({tutor_intent:"local", expected_revision:7});
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
  });
  it("focuses and scrolls to the feedback choice revealed by Continue", async () => {
    mockedGetRuntime.mockResolvedValue({configured:false, provider:"", model:"", base_url:"",
      requires_api_key:false, has_api_key:false});
    mockedGetReadiness.mockResolvedValue(optionalTutorReadiness());
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({settings:{
      version:1, asr_provider:"local", asr_connection_id:"", asr_model:"whisper-large-v3",
      openrouter_modes:{}, fallback_connection_id:"", paid_fallback_enabled:false,
      monthly_budget_usd:5, max_output_tokens:4096,
    }, spending:{spent_usd:0, reserved_usd:0, unresolved_requests:[]}}))));
    const scroll = vi.fn();
    const previous = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "scrollIntoView");
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {configurable:true, value:scroll});
    try {
      renderWithProviders(<AppFrame />, {initialEntries:["/runtime-setup"], locale:"en"});
      const continueButton = await screen.findByTestId("primary_setup.continue");
      await waitFor(() => expect(continueButton).toBeEnabled());
      fireEvent.click(continueButton);
      const choice = await screen.findByRole("region", {name:"Choose how to practise"});
      await waitFor(() => expect(choice).toHaveFocus());
      expect(scroll).toHaveBeenCalledWith({block:"start", behavior:"smooth"});
    } finally {
      if (previous) Object.defineProperty(HTMLElement.prototype, "scrollIntoView", previous);
      else Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
    }
  });
  it.each(["none", "free", "paid"] as const)("keeps model and key repair visible for a typed-key connection with %s mode", async mode => {
    mockedGetRuntime.mockResolvedValue({configured:false, provider:"openrouter", model:"",
      base_url:"https://openrouter.ai/api/v1", requires_api_key:true, has_api_key:false});
    mockedGetRuntimeSettings.mockResolvedValue({ui_locale:"en", whisper_model:"large-v3-turbo",
      active_connection_id:"typed-key", connections:[{connection_id:"typed-key", provider_key:"openrouter",
        provider_choice:"openrouter", provider_label:"OpenRouter", label:"Typed key", model:"",
        base_url:"https://openrouter.ai/api/v1", is_default:true, is_local:false,
        requires_api_key:true, has_api_key:false, secret_state:"missing", last_test_status:"", last_tested_at:"",
        openrouter_http_referer:"", openrouter_app_title:"", provider_metadata:{}}]});
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({settings:{
      version:1, asr_provider:"local", asr_connection_id:"", asr_model:"whisper-large-v3",
      openrouter_modes:mode === "none" ? {} : {"typed-key":mode}, fallback_connection_id:"",
      paid_fallback_enabled:false, monthly_budget_usd:5, max_output_tokens:4096,
    }, spending:{spent_usd:0, reserved_usd:0, unresolved_requests:[]}}))));
    renderWithProviders(<AppFrame />, {initialEntries:["/runtime-setup#runtime-setup-connection"], locale:"en"});
    await openOtherWays();
    expect(await screen.findByTestId("runtime_connection.model")).toBeVisible();
    expect(screen.getByTestId("runtime_connection.api_key")).toBeVisible();
  });
  it("keeps copy and paste out of Other ways after the app gate", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: false, provider: "", model: "", base_url: "", requires_api_key: false, has_api_key: false });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    expect(screen.queryByTestId("primary_setup.age")).not.toBeInTheDocument();
    expect(await screen.findByTestId("primary_setup.continue")).toBeVisible();
    await openOtherWays();
    expect(screen.queryByTestId("chatgpt-handoff-choose")).not.toBeInTheDocument();
    expect(mockedPostRuntimeSettingsTestConnection).not.toHaveBeenCalled();
  });
  it.each([
    ["chatgpt", "openrouter"], ["chatgpt", "chatgpt_handoff"], ["openrouter", "openrouter"], ["groq", "openrouter"],
  ] as const)("continues with a ready %s Tutor and unset intent from saved %s mode", async (provider, savedMode) => {
    const base_url = "https://" + provider + ".example.test";
    mockedGetRuntime.mockResolvedValue({ configured: true, provider, model: "test",
      base_url, requires_api_key: true, has_api_key: true });
    mockedGetReadiness.mockImplementation(async (_options, mode) => mode === "chatgpt_handoff"
      ? readinessWith("ai_tutor", "not_configured") : readyReadiness);
    mockedGetRuntimeSettings.mockResolvedValue({ ui_locale: "en", whisper_model: "large-v3-turbo",
      tutor_intent: "unset", tutor_revision: 1, active_connection_id: "connected-account", asr_provider: "local", connections: [{
        connection_id: "connected-account", provider_key: provider, provider_choice: provider,
        provider_label: provider, label: "Connected account", model: "test", base_url,
        is_default: true, is_local: false, requires_api_key: true, has_api_key: true,
        secret_state: "present", last_test_status: "passed", last_tested_at: "2026-12-16T00:00:00Z",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: { persistent: true },
      }] });
    const fetchMock = vi.fn(async (_url: string) => new Response(JSON.stringify({ settings: {
      paid_fallback_enabled: false, fallback_connection_id: "", openrouter_modes: provider === "openrouter" ? { "connected-account": "paid" } : {},
    } }), { status: 200, headers: { "Content-Type": "application/json" } }));
    vi.stubGlobal("fetch", fetchMock);
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true,
        preferences: { activeConnectionId: "connected-account", feedbackMode: savedMode } } });
    await waitFor(() => expect(mockedGetReadiness).toHaveBeenCalledWith({ signal: expect.any(AbortSignal) }, "openrouter"));
    await waitFor(() => expect(screen.getByTestId("primary_setup.continue")).toBeEnabled());
    fireEvent.click(screen.getByTestId("primary_setup.continue"));
    expect(await screen.findByTestId("setup.speaker_id")).toBeVisible();
    expect(store.getState().preferences.activeConnectionId).toBe("connected-account");
    expect(store.getState().preferences.feedbackMode).toBe(savedMode === "chatgpt_handoff" ? "chatgpt_handoff" : "openrouter");
    expect(apiClient.patchRuntimePreferences).not.toHaveBeenCalled();
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes("/openrouter/sign-in"))).toBe(false);
  });
  it.each(["en", "it"] as const)("uses the Tutor decision over a legacy available check on Continue (%s)", async locale => {
    const t = createTranslator(locale);
    mockedGetRuntimeSettings.mockResolvedValue({ ui_locale: locale, whisper_model: "large-v3-turbo",
      tutor_intent: "tutor", tutor_revision: 7, active_connection_id: "", connections: [] });
    mockedGetReadiness.mockResolvedValue({ ...readyReadiness, tutor: {
      revision: 7, can_request: false, reason: "connection_missing", action: "sign_in",
    } });
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings: { openrouter_modes: {} } })));
    renderWithProviders(<AppFrame />, { locale, initialEntries: ["/runtime-setup"] });
    const next = await screen.findByTestId("primary_setup.continue");
    await waitFor(() => expect(next).toBeEnabled());
    fireEvent.click(next);
    expect(await screen.findByText(t("tutor_access.choice_title"))).toBeVisible();
    expect(screen.queryByTestId("setup.speaker_id")).toBeNull();
    expect(apiClient.patchRuntimePreferences).not.toHaveBeenCalled();
  });

  it("waits for cloud settings before an adult can use primary Continue", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "openrouter", model: "meta/muse-ember-1.1:free",
      base_url: "https://openrouter.ai/api/v1", requires_api_key: true, has_api_key: true });
    mockedGetRuntimeSettings.mockResolvedValue({ ui_locale: "en", whisper_model: "large-v3-turbo",
      active_connection_id: "saved-account", asr_provider: "local", connections: [{
        connection_id: "saved-account", provider_key: "openrouter", provider_choice: "openrouter",
        provider_label: "OpenRouter", label: "Connected account", model: "meta/muse-ember-1.1:free",
        base_url: "https://openrouter.ai/api/v1", is_default: true, is_local: false,
        requires_api_key: true, has_api_key: true, secret_state: "present", last_test_status: "passed",
        last_tested_at: "2026-12-16T00:00:00Z", openrouter_http_referer: "", openrouter_app_title: "",
        provider_metadata: {},
      }] });
    let finishSettings!: (value: Response) => void;
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(resolve => { finishSettings = resolve; })));
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true } });
    await waitFor(() => expect(vi.mocked(fetch)).toHaveBeenCalled());
    const continueButton = screen.getByTestId("primary_setup.continue");
    expect(continueButton).toBeDisabled();
    fireEvent.click(continueButton);
    expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/openrouter/sign-in"))).toBe(false);
    await act(async () => finishSettings(new Response(JSON.stringify({ settings: {
      paid_fallback_enabled: false, fallback_connection_id: "", openrouter_modes: {},
    } }), { status: 200, headers: { "Content-Type": "application/json" } })));
    await waitFor(() => expect(continueButton).toBeEnabled());
    fireEvent.click(continueButton);
    expect(await screen.findByTestId("setup.speaker_id")).toBeVisible();
    expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/openrouter/sign-in"))).toBe(false);
  });
  it("keeps saved practice-only mode when an adult chooses a task without a Tutor", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: false, provider: "", model: "", base_url: "",
      requires_api_key: false, has_api_key: false });
    mockedGetReadiness.mockResolvedValue(optionalTutorReadiness());
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { feedbackMode: "chatgpt_handoff" },
        microphoneStatus: "ready", microphoneSetupPassed: true } });
    fireEvent.click(await screen.findByRole("button", { name: "Choose a practice task" }));
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(await screen.findByTestId("setup.speaker_id")).toBeVisible();
  });
            it("confirms a native quit in the accessible webview dialog", async () => {
    const respondToQuit = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("__VOSTAVO_DESKTOP__", { respondToQuit });
    renderWithProviders(<AppFrame />, { locale: "en" });
    await act(async () => {
      const request = (window as Window & { __VOSTAVO_DESKTOP_QUIT_REQUEST__?: (id: number, message: string) => void })
        .__VOSTAVO_DESKTOP_QUIT_REQUEST__;
      expect(request).toBeTypeOf("function");
      request?.(42, "This take will be lost. Close anyway?");
    });
    const dialog = screen.getByRole("dialog", { name: "Confirm action" });
    expect(dialog).toHaveAttribute("aria-modal", "true");
    expect(dialog).toHaveTextContent("This take will be lost. Close anyway?");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(respondToQuit).toHaveBeenCalledWith(42, false));
  });

  it("keeps unreadable-only drafts manageable after dismissing recovery", async () => {
    const adapter = draftAdapterFixture();
    adapter.list.mockResolvedValue({ drafts: [], unreadableIds: ["a".repeat(32)] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", draftAdapter: adapter });
    expect(await screen.findByTestId("draft.unreadable")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Continue without resuming" }));
    const manage = await screen.findAllByRole("button", { name: "Manage saved drafts" });
    fireEvent.click(manage[0]);
    expect(screen.getByTestId("draft.unreadable")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Discard draft and take" }));
    fireEvent.click(screen.getByRole("button", { name: "Discard draft and take" }));
    await waitFor(() => expect(adapter.discard).toHaveBeenCalledWith("a".repeat(32)));
  });
  it("keeps readiness complete when no checks are required", () => {
    expect(practiceReadinessPercent(0, 0)).toBe(100);
    expect(practiceReadinessPercent(3, 4)).toBe(75);
  });
  afterEach(() => vi.unstubAllGlobals());
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    vi.mocked(apiClient.getHistory).mockResolvedValue({ items: [] });
    mockedGetReadiness.mockResolvedValue(readyReadiness);
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "",
      connections: [], asr_provider: "local",
    });
    mockedGetDiagnostics.mockResolvedValue({
      items: [
        {
          key: "whisper",
          status: "warning",
          title_key: "diagnostics.whisper_title",
          detail_key: "diagnostics.whisper_warning_detail",
          detail_args: {
            model: "large-v3-turbo",
            path: "/tmp/whisper",
          },
        },
        {
          key: "runtime",
          status: "warning",
          title_key: "diagnostics.runtime_title",
          detail_key: "diagnostics.runtime_warning_detail",
          detail_args: {},
        },
      ],
    });
    mockedGetWhisperModelStatus.mockResolvedValue({
      model: "large-v3-turbo",
      repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
      cached: false,
      cached_path: "",
      recommended: true,
      recommendation_reason: "Practice tier",
    });
    mockedPostWhisperModelDownload.mockResolvedValue({
      model: "large-v3-turbo",
      repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
      cached: true,
      cached_path: "/tmp/large-v3-turbo",
      recommended: true,
      recommendation_reason: "Practice tier",
    });
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({
      provider: "ollama", base_url: "http://localhost:11434/v1", service_base_url: "http://localhost:11434",
      health_endpoint: "http://localhost:11434/api/tags", discovered_models: [],
      tested_at: new Date().toISOString(), content_preview: "",
    });
  });

  it.each(["en", "it"] as const)("keeps paid connection test failures translated in %s", async locale => {
    const connection = { connection_id: "paid-1", provider_key: "openrouter", provider_choice: "openrouter",
      provider_label: "OpenRouter", label: "Tutor", model: "vendor/paid", base_url: "https://openrouter.ai/api/v1",
      is_default: true, is_local: false, requires_api_key: true, has_api_key: true, secret_state: "present" as const,
      last_test_status: "", last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {} };
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "openrouter", model: connection.model,
      base_url: connection.base_url, requires_api_key: true, has_api_key: true });
    mockedGetRuntimeSettings.mockResolvedValue({ ui_locale: locale, whisper_model: "small", active_connection_id: "paid-1",
      asr_provider: "local", connections: [connection] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale });
    for (const detail of ["HTTP 502: <html>provider failure</html>", "Invalid JSON response: <script>bad</script>",
      "Chat completion refused the request"]) {
      mockedPostRuntimeSettingsTestConnection.mockRejectedValueOnce(new ApiClientError(502, { code: "runtime_error", detail }));
      fireEvent.click(await screen.findByTestId("runtime_connection.test_connection"));
      await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent(
        createTranslator(locale)("runtime_setup.test_error_generic")));
      expect(screen.getByTestId("runtime_connection.form_status")).not.toHaveTextContent(detail);
    }
    for (const [detail, key] of [
      ["HTTP 401: Unauthorized", "unauthorized"],
      ["HTTP 404: The model was not found.", "model_missing"],
      ["HTTP 402: Payment required", "credit"],
      ["Network error: connection refused", "remote_unreachable"],
      ["HTTP 429: Too many requests", "busy"],
      ["OpenRouter has reached its request limit. Try later or choose another connection.", "busy"],
      ["HTTP 307: The server redirected the request. Check the server address in Settings.", "redirect"],
      ["The OpenRouter workspace guardrail blocks every endpoint for vendor/paid. Choose another model in Vostavo, or check the OpenRouter guardrail: https://openrouter.ai/workspaces/default/guardrails", "private_route"],
    ] as const) {
      mockedPostRuntimeSettingsTestConnection.mockRejectedValueOnce(new ApiClientError(502, { code: "runtime_error", detail }));
      fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
      await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent(
        createTranslator(locale)(`runtime_setup.connection_errors.${key}`, key === "model_missing"
          ? { app: "OpenRouter", model: connection.model } : { app: "OpenRouter" })));
    }
    mockedPostRuntimeSettingsTestConnection.mockResolvedValueOnce({
      provider: "openrouter", base_url: connection.base_url, service_base_url: connection.base_url,
      health_endpoint: `${connection.base_url}/models`, discovered_models: [connection.model],
      tested_at: "2027-01-01T00:00:00Z", content_preview: "", output_cutoff: true,
    });
    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent(
      createTranslator(locale)("runtime_setup.test_output_cutoff", { model: connection.model })));
  });

  it.each([["en", "Test connection", "Save and use connection"], ["it", "Verifica connessione", "Salva e usa la connessione"]] as const)(
    "opens the form for a failed local test in %s", async (locale, test, save) => {
      const response = readinessWith("ai_tutor", "test_failed");
      response.checks[1].detail_args = { provider: "ollama", connection_scope: "local" };
      mockedGetReadiness.mockResolvedValue(response);
      const settings = { ui_locale: locale, whisper_model: "large-v3-turbo", active_connection_id: "local", connections: [{
        connection_id: "local", provider_key: "ollama", provider_choice: "ollama_local", provider_label: "Ollama local",
        label: "Local", model: "local-model", base_url: "http://localhost:11434", is_default: true, is_local: true,
        requires_api_key: false, has_api_key: false, secret_state: "absent" as const, last_test_status: "failed",
        last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }] };
      mockedGetRuntimeSettings.mockResolvedValue(settings);
      mockedPutRuntimeSettings.mockResolvedValue(settings);
      renderWithProviders(<AppFrame />, { locale, initialEntries: ["/runtime-setup"] });
      const row = await screen.findByTestId("runtime_setup.setup_guide.ai_tutor");
      expect(await within(row).findByText(test + " → " + save)).toBeVisible();
      fireEvent.click(within(row).getByRole("button"));
      expect(await screen.findByTestId("runtime_connection.test_connection")).toHaveTextContent(test);
      const submit = screen.getByTestId("runtime_connection.save_connection");
      expect(submit).toHaveTextContent(save);
      fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
      await waitFor(() => expect(mockedPostRuntimeSettingsTestConnection).toHaveBeenCalled());
      await waitFor(() => expect(submit).toBeEnabled());
      fireEvent.click(submit);
      await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({
        connection: expect.objectContaining({ connection_id: "local" }), last_test_status: "passed",
      })));
    },
  );

  it("keeps configured Home focused on the next speaking action", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
    });

    const startNewButton = await screen.findByTestId("home.start_new");
    const diagnosticsHeading = await screen.findByRole("heading", { name: "One thing left before you can record" });
    const readinessMeter = screen.getByRole("progressbar", { name: "Practice readiness" });

    expect(startNewButton).toBeVisible();
    expect(startNewButton.closest("section")?.className).toContain("primaryPracticeCard");
    expect(readinessMeter).toHaveAttribute("aria-valuemin", "0");
    expect(readinessMeter).toHaveAttribute("aria-valuemax", "100");
    expect(readinessMeter).toHaveAttribute("aria-valuenow", "80");
    expect(readinessMeter).toHaveAttribute("aria-valuetext", "Still needed: Microphone");
    expect(diagnosticsHeading.closest("section")?.className).toContain("supportCard");
    expect(within(screen.getByTestId("home.missing_checks")).getAllByRole("listitem").map(item => item.textContent)).toEqual([
      "MicrophoneRecord a test sample, listen to it and confirm clear sound before recording.",
    ]);
    expect(screen.queryByText("Please review these notices")).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: SETUP_BUTTON_NAME })).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Test microphone" })).toHaveAttribute(
      "data-semantic-id",
      "home.setup_guide_button",
    );
    expect(screen.queryByText("See what is ready and what still needs to be set up.")).not.toBeInTheDocument();
    expect(screen.queryByTestId("home.runtime_setup_button")).not.toBeInTheDocument();
  });

  it("renders a finite, complete meter when no Home checks are required", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "local-model", base_url: "http://localhost:11434",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [] });
    const rows = vi.spyOn(setupReadiness, "buildSetupReadinessRows").mockReturnValue([]);
    try {
      renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en" });
      const meter = await screen.findByRole("progressbar", { name: "Practice readiness" });
      expect(meter).toHaveAttribute("aria-valuenow", "100");
      expect(meter).toHaveTextContent("0/0");
      expect(meter).not.toHaveTextContent("NaN");
      expect(await screen.findByText("All checks ready")).toBeVisible();
      expect(await screen.findByText("Ready on this device")).toBeVisible();
    } finally {
      rows.mockRestore();
    }
  });

  it("keeps cached Home diagnostics visible after a background refresh fails", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "local-model", base_url: "http://localhost:11434",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
    ] });
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en" });
    expect(await screen.findByText("One thing left before you can record")).toBeVisible();

    mockedGetDiagnostics.mockRejectedValue(new Error("offline"));
    mockedGetReadiness.mockRejectedValue(new Error("offline"));
    await act(async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["diagnostics"] }),
        queryClient.invalidateQueries({ queryKey: queryKeys.readiness }),
      ]);
    });
    expect(queryClient.getQueryState(["diagnostics"])?.status).toBe("error");
    expect(queryClient.getQueryState(queryKeys.readiness)?.status).toBe("error");
    expect(screen.getByText("One thing left before you can record")).toBeVisible();
    expect(screen.queryByText("The setup checks could not run. Open setup to check your connections.")).not.toBeInTheDocument();
  });

  it("opens timed rehearsal from configured Home", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
    });

    const rehearsalLink = await screen.findByRole("link", { name: "Timed speaking rehearsal" });
    expect(rehearsalLink).toHaveAttribute("href", "/rehearsal");
    fireEvent.click(rehearsalLink);

    expect(await screen.findByTestId("rehearsal-screen")).toBeVisible();
    expect(screen.getByRole("heading", { name: "Timed speaking rehearsal" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Timed speaking rehearsal", current: "page" })).toBeVisible();
  });

  it("keeps timed rehearsal discoverable on first-run Home", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en" });

    expect(await screen.findByRole("button", { name: "Get ready to practice" })).toBeVisible();
    expect(await screen.findByTestId("first-run.preview")).toHaveTextContent("SAMPLE REPORT · ILLUSTRATIVE");
    expect(screen.queryByRole("button", { name: "Open Setup Guide" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("home.setup_guide_button")).not.toBeInTheDocument();
    expect(screen.getByTestId("first-run.preview")).toHaveTextContent("This is a sample, never your result or score.");
    expect(screen.getByRole("region", { name: /SAMPLE REPORT · ILLUSTRATIVE/ })).toHaveAccessibleDescription(/never your result or score/);
    expect(screen.getByRole("region", { name: /Example first task/ })).toBeVisible();
    fireEvent.click(screen.getByRole("link", { name: "Timed speaking rehearsal" }));
    expect(await screen.findByTestId("rehearsal-screen")).toBeVisible();
  });

  it("keeps the German UI sample task language-neutral", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "",
      requires_api_key: false, has_api_key: false,
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "de" });

    const preview = await screen.findByTestId("first-run.preview");
    expect(preview).toHaveTextContent("Antworte in der Sprache, die du übst");
    expect(preview).toHaveTextContent("Beispiel · B1 · 90 Sekunden");
    expect(preview).not.toHaveTextContent("Italienisch");
    expect(preview).toHaveTextContent("BEISPIELBERICHT · NUR ZUR VERANSCHAULICHUNG");
  });

  it.each([
    ["en", "Italian"], ["de", "Italienisch"], ["es", "italiano"], ["fr", "italien"], ["it", "in italiano"],
  ] as const)("does not tie the %s example task to Italian", async (locale, italian) => {
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "",
      requires_api_key: false, has_api_key: false,
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale });
    const preview = await screen.findByTestId("first-run.preview");
    expect(preview.textContent?.toLowerCase()).not.toContain(italian.toLowerCase());
  });

  it("does not call stale saved preferences ready when the runtime is not configured", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "not_configured"));
    mockedGetRuntime.mockResolvedValue({ configured: false, provider: "", model: "", base_url: "", requires_api_key: false, has_api_key: false });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
    ] });

    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", appState: {
      preferences: { activeConnectionId: "old-connection" },
      microphoneStatus: "ready", microphoneSetupPassed: true,
    } });

    expect(await screen.findByRole("button", { name: "Get ready to practice" })).toBeVisible();
    await waitFor(() => expect(screen.getByRole("progressbar", { name: "Practice readiness" })).toHaveAttribute("aria-valuenow", "80"));
    expect(screen.queryByText("Ready on this device")).not.toBeInTheDocument();
  });

  it("keeps a cloud tutor without its key unavailable on Home and Runtime Setup", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "openrouter", model: "vendor/model", base_url: "https://example.test",
      requires_api_key: true, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime_api_key", status: "error", title_key: "", detail_key: "", detail_args: {} },
    ] });
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"], locale: "en",
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true },
    });

    await waitFor(() => expect(screen.getByRole("progressbar", { name: "Practice readiness" })).toHaveAttribute("aria-valuenow", "80"));
    expect(screen.queryByText("Ready on this device")).not.toBeInTheDocument();
    const missing = await screen.findByTestId("home.missing_checks");
    expect(missing).toHaveTextContent("AI tutor");
    expect(missing).toHaveTextContent("The selected service needs a saved account key.");
    expect(screen.getByRole("progressbar", { name: "Practice readiness" })).toHaveAttribute("aria-valuetext", "Still needed: AI tutor");
    // Home may be in setup mode (primary button) or practice mode (support-card button); either way there is one.
    const setupButtons = screen.getAllByRole("button", { name: SETUP_BUTTON_NAME });
    expect(setupButtons).toHaveLength(1);
    fireEvent.click(setupButtons[0]);
    const tutor = await screen.findByTestId("runtime_setup.setup_guide.ai_tutor");
    await waitFor(() => expect(tutor).toHaveAttribute("data-status", "setup"));
    expect(tutor).toHaveTextContent("The selected service needs a saved account key.");
    expect(tutor).toHaveTextContent("Add the key to the selected connection");
  });

  it("names every missing required check on Home instead of only counting them", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "local_service_unreachable"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "qwen", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en" });

    expect(await screen.findByRole("heading", { name: "2 things left before you can record" })).toBeVisible();
    const items = within(screen.getByTestId("home.missing_checks")).getAllByRole("listitem");
    expect(items.map(item => item.querySelector("strong")?.textContent)).toEqual(["AI tutor", "Microphone"]);
    expect(items[0]).toHaveTextContent("Ollama or LM Studio is not reachable at its configured address.");
    const meter = screen.getByRole("progressbar", { name: "Practice readiness" });
    expect(meter).toHaveAttribute("aria-valuetext", "Still needed: AI tutor and Microphone");
    expect(screen.queryByText(/checks ready/)).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: SETUP_BUTTON_NAME })).toHaveLength(1);
  });

  it("keeps a denied microphone in the missing list instead of calling all checks ready", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "qwen", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", appState: { microphoneStatus: "denied" } });

    expect(await screen.findByRole("heading", { name: "One thing left before you can record" })).toBeVisible();
    const items = within(screen.getByTestId("home.missing_checks")).getAllByRole("listitem");
    expect(items).toHaveLength(1);
    expect(items[0]).toHaveTextContent("Microphone");
    expect(items[0]).toHaveTextContent("The microphone test did not pass. Check permission and input volume");
    const meter = screen.getByRole("progressbar", { name: "Practice readiness" });
    expect(meter).toHaveAttribute("aria-valuenow", "80");
    expect(meter).toHaveAttribute("aria-valuetext", "Still needed: Microphone");
    expect(screen.queryByText("All checks ready")).not.toBeInTheDocument();
    expect(screen.queryByText("Ready on this device")).not.toBeInTheDocument();
  });

  it("counts an unavailable microphone alongside another missing check", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "local_service_unreachable"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "qwen", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", appState: { microphoneStatus: "missing" } });

    expect(await screen.findByRole("heading", { name: "2 things left before you can record" })).toBeVisible();
    const items = within(screen.getByTestId("home.missing_checks")).getAllByRole("listitem");
    expect(items.map(item => item.querySelector("strong")?.textContent)).toEqual(["AI tutor", "Microphone"]);
    expect(screen.getByRole("progressbar", { name: "Practice readiness" })).toHaveAttribute("aria-valuetext", "Still needed: AI tutor and Microphone");
  });

  it("explains why Resume draft is disabled and drops the reason once a draft exists", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "qwen", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    const first = renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en" });
    const resume = await screen.findByTestId("home.resume");
    expect(resume).toBeDisabled();
    expect(resume).toHaveAccessibleDescription(/Nothing to resume yet\. After you start a session/);
    expect(screen.getByTestId("home.resume_reason")).toBeVisible();
    first.unmount();

    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", appState: {
      draft: { speakerId: "ana", themeId: "travel", promptText: "Describe a trip.", cefrLevel: "B1" },
    } });
    expect(await screen.findByTestId("home.resume")).toBeEnabled();
    expect(screen.getByTestId("home.resume")).not.toHaveAttribute("aria-describedby");
    expect(screen.queryByTestId("home.resume_reason")).not.toBeInTheDocument();
  });

  it("hides the example task and sample report after the first real attempt", async () => {
    vi.mocked(apiClient.getHistory).mockResolvedValue({ items: [{ session_id: "s1", timestamp: "2026-12-01T10:00:00Z" }] } as never);
    mockedGetRuntime.mockResolvedValue({ configured: false, provider: "", model: "", base_url: "", requires_api_key: false, has_api_key: false });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en" });

    expect(await screen.findByText("Check the speech tools and microphone on this Mac before your next recording.")).toBeVisible();
    await waitFor(() => expect(apiClient.getHistory).toHaveBeenCalled());
    expect(screen.queryByTestId("first-run.preview")).not.toBeInTheDocument();
    expect(screen.queryByText(/See an example task/)).not.toBeInTheDocument();
  });

  it("hides the example cards while a submitted review is in this session even before history loads", async () => {
    vi.mocked(apiClient.getHistory).mockImplementation(() => new Promise(() => undefined));
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "ollama", model: "qwen", base_url: "", requires_api_key: false, has_api_key: false });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", appState: { review: { reportId: "r1" } } });

    expect(await screen.findByTestId("home.start_new")).toBeVisible();
    expect(screen.queryByTestId("first-run.preview")).not.toBeInTheDocument();
  });

  it("treats ok and informational diagnostics as healthy after actual microphone capture", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({
      items: [
        {
          key: "whisper",
          status: "ok",
          title_key: "diagnostics.whisper_title",
          detail_key: "diagnostics.whisper_ok_detail",
          detail_args: {},
        },
        {
          key: "runtime",
          status: "ok",
          title_key: "diagnostics.runtime_title",
          detail_key: "diagnostics.runtime_ok_detail",
          detail_args: {},
        },
        {
          key: "microphone",
          status: "info",
          title_key: "diagnostics.microphone_title",
          detail_key: "diagnostics.microphone_info_detail",
          detail_args: {},
        },
      ],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
      appState: {
        microphoneStatus: "ready",
        microphoneSetupPassed: true,
      },
    });

    expect(await screen.findByText("Ready on this device")).toBeVisible();
    expect(screen.queryByText("Please review these notices")).not.toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: "Practice readiness" })).toHaveAttribute(
      "aria-valuenow",
      "100",
    );
  });

  it("updates readiness only after confirming calibration while retaining unrelated notices", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "ollama", model: "test", base_url: "", requires_api_key: false, has_api_key: false });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "maintenance", status: "warning", title_key: "", detail_key: "", detail_args: {} },
    ] });
    const { store } = renderWithProviders(<AppFrame />, { locale: "en" });
    await screen.findByText("One thing left before you can record");
    const meter = screen.getByRole("progressbar", { name: "Practice readiness" });
    expect(meter).toHaveAttribute("aria-valuenow", "80");
    act(() => store.getState().setMicrophoneStatus("ready"));
    expect(meter).toHaveAttribute("aria-valuenow", "80");
    act(() => store.getState().setMicrophoneSetupPassed(true));
    expect(meter).toHaveAttribute("aria-valuenow", "100");
    expect(meter).toHaveAttribute("aria-valuetext", "All checks ready");
    expect(screen.getByRole("heading", { name: "Worth a look in setup" })).toBeVisible();
    expect(screen.getByText("See what is ready and what still needs to be set up.")).toBeVisible();
    act(() => store.getState().setMicrophoneStatus("denied"));
    expect(meter).toHaveAttribute("aria-valuenow", "80");
  });

  it("counts only actionable diagnostics in the attention summary", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({
      items: [
        {
          key: "runtime",
          status: "ok",
          title_key: "diagnostics.runtime_title",
          detail_key: "diagnostics.runtime_ok_detail",
          detail_args: {},
        },
        {
          key: "microphone",
          status: "info",
          title_key: "diagnostics.microphone_title",
          detail_key: "diagnostics.microphone_info_detail",
          detail_args: {},
        },
        {
          key: "whisper",
          status: " DeGrAdEd ",
          title_key: "diagnostics.whisper_title",
          detail_key: "diagnostics.whisper_warning_detail",
          detail_args: {},
        },
      ],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
      appState: {
        microphoneStatus: "ready",
        microphoneSetupPassed: true,
      },
    });

    expect(await screen.findByRole("heading", { name: "Worth a look in setup" })).toBeVisible();
    expect(screen.getByText("You can practice. Setup flagged: Whisper model.")).toBeVisible();
    expect(screen.queryByText(/Items to check/)).not.toBeInTheDocument();
  });

  it.each([
    ["de", "Ein Blick in die Einrichtung lohnt sich"],
    ["en", "Worth a look in setup"],
    ["fr", "À vérifier dans la configuration"],
    ["es", "Conviene revisar la configuración"],
    ["it", "Da controllare nella configurazione"],
  ] as const)("uses a neutral %s heading for maintenance-only warnings after setup", async (locale, heading) => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({
      items: [
        {
          key: "whisper",
          status: "ok",
          title_key: "diagnostics.whisper_title",
          detail_key: "diagnostics.whisper_ok_detail",
          detail_args: { model: "large-v3-turbo", path: "/tmp/whisper" },
        },
        {
          key: "runtime",
          status: "ok",
          title_key: "diagnostics.runtime_title",
          detail_key: "diagnostics.runtime_ok_detail",
          detail_args: { provider: "ollama", model: "llama3.2:3b" },
        },
        {
          key: "maintenance_tmp",
          status: "warning",
          title_key: "diagnostics.maintenance_tmp_title",
          detail_key: "diagnostics.maintenance_tmp_warning_detail",
          detail_args: { file_count: 1, size_bytes: 1024, oldest_age_hours: 48 },
        },
      ],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale,
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true },
    });

    expect(await screen.findByRole("heading", { name: heading })).toBeVisible();
    expect(screen.getByTestId("home.start_new")).toBeEnabled();
    expect(screen.queryByTestId("home.runtime_setup_button")).not.toBeInTheDocument();
  });

  it("keeps UI language in Settings and avoids duplicate Home navigation copy", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
    });

    expect(await screen.findByRole("button", { name: "Start new session" })).toBeVisible();
    expect(screen.queryByLabelText("Interface language")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "English" })).not.toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "Settings" }).length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText("Explore more")).not.toBeInTheDocument();
  });

  it("groups the configured navigation around practice without showing runtime setup as a peer route", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
    });

    const nav = screen.getByRole("navigation", { name: "Main navigation" });

    expect(await screen.findByRole("button", { name: "Start new session" })).toBeVisible();
    expect(within(nav).getByText("Practice")).toBeVisible();
    expect(within(nav).getByText("Progress")).toBeVisible();
    expect(within(nav).getByRole("link", { name: "Practice" })).toHaveAttribute("aria-current", "page");
    expect(within(nav).getByRole("link", { name: "Progress" })).toHaveAttribute("href", "/history");
    expect(within(nav).getByRole("link", { name: "Library" })).toHaveAttribute("href", "/library");
    expect(within(nav).getByRole("link", { name: "How scores work" })).toHaveAttribute("href", "/guide");
    expect(within(nav).getByRole("link", { name: "Settings" })).toHaveAttribute("href", "/settings");
    expect(within(nav).queryByRole("link", { name: "Session Setup" })).not.toBeInTheDocument();
    expect(within(nav).queryByRole("link", { name: "Speak" })).not.toBeInTheDocument();
    expect(within(nav).queryByRole("link", { name: "Review" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute("href", "#main-content");
    expect(within(nav).queryByRole("link", { name: "Set up local AI" })).not.toBeInTheDocument();
    expect(screen.getByTestId("home.open_history")).toHaveAttribute("href", "/history");
    expect(screen.getByTestId("home.open_library")).toHaveAttribute("href", "/library");
    expect(screen.getByTestId("home.open_guide")).toHaveAttribute("href", "/guide");
    expect(screen.getByTestId("home.open_settings")).toHaveAttribute("href", "/settings");
  });

  it("uses backend runtime readiness to remove runtime setup from primary navigation", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
    });

    const nav = screen.getByRole("navigation", { name: "Main navigation" });

    expect(await screen.findByRole("button", { name: "Start new session" })).toBeVisible();
    await waitFor(() => {
      expect(within(nav).queryByRole("link", { name: "Set up local AI" })).not.toBeInTheDocument();
    });
  });

  it("keeps runtime setup reachable in navigation before setup is complete", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "",
      connections: [],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"],
      locale: "en",
    });

    const nav = screen.getByRole("navigation", { name: "Main navigation" });

    expect(await screen.findByTestId("runtime_setup.screen")).toBeVisible();
    expect(document.title).toBe("Get ready to practise");
    expect(within(nav).getByText("Practice")).toBeVisible();
    expect(within(nav).getByRole("link", { name: "Get ready to practise" })).toHaveAttribute(
      "href",
      "/runtime-setup",
    );
    expect(within(nav).getByRole("link", { name: "Timed speaking rehearsal" })).toHaveAttribute("href", "/rehearsal");
    expect(nav.querySelectorAll('[aria-current="page"]')).toHaveLength(1);
  });

  it("shows the return step from route state on Home", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: [{ pathname: "/", state: { from: "/runtime-setup" } }],
      locale: "en",
    });

    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    expect(await screen.findByRole("button", { name: "Get ready to practice" })).toBeVisible();
    expect(within(nav).getByRole("group", { name: "Return to step" })).toBeVisible();
    expect(within(nav).getByRole("link", { name: "Get ready to practise" })).toHaveAttribute("href", "/runtime-setup");
    expect(nav.querySelectorAll('[aria-current="page"]')).toHaveLength(1);
  });

  it("shows a setup next step instead of an empty startup checklist", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [] });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
    });

    expect(await screen.findByRole("heading", { name: "One thing left before you can record" })).toBeVisible();
    expect(screen.getByTestId("home.missing_checks")).toHaveTextContent("Microphone");
    expect(screen.queryByText("Run the guided checks to prepare your first recording.")).not.toBeInTheDocument();
    expect(screen.queryByText("See what is ready and what still needs to be set up.")).not.toBeInTheDocument();
  });

  it("keeps startup checks in a loading state until readiness is known", () => {
    mockedGetRuntime.mockImplementation(() => new Promise(() => undefined));
    mockedGetDiagnostics.mockImplementation(() => new Promise(() => undefined));

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
    });

    expect(screen.getByText("Running startup checks...")).toBeVisible();
    expect(screen.queryByText("Next step")).not.toBeInTheDocument();
    expect(screen.queryByText("Run the guided checks to prepare your first recording.")).not.toBeInTheDocument();
  });

  it("shows the setup guide readiness rows before runtime controls", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "",
      connections: [],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"],
      locale: "en",
    });
    await openOtherWays();

    expect(await screen.findByTestId("runtime_setup.setup_guide")).toBeVisible();
    expect(screen.getByTestId("runtime_setup.local_path")).toHaveTextContent("Your current setup");
    expect(screen.getByRole("heading", { name: "Setup Guide" })).toBeVisible();
    expect(screen.getByTestId("runtime_setup.setup_guide.speech_recognition")).toHaveTextContent(
      "Speech recognition",
    );
    expect(screen.getByTestId("runtime_setup.setup_guide.ai_tutor")).toHaveTextContent("AI tutor");
    expect(screen.getByTestId("runtime_setup.setup_guide.microphone")).toHaveTextContent("Microphone");
    expect(screen.queryByRole("button", { name: "Start a session" })).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Check again" })).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Refresh setup status" })).not.toBeInTheDocument();
    expect(screen.getByTestId("runtime_connection.form")).toBeVisible();
    expect(screen.getByTestId("runtime_connection.provider")).toHaveValue("openrouter");
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("");
    expect(screen.queryByTestId("runtime_connection.custom_model")).not.toBeInTheDocument();
  });

  it("offers browser login when a saved Tutor model has no available credential", async () => {
    const connection = {
      connection_id: "missing-key", provider_key: "openrouter", provider_choice: "openrouter",
      provider_label: "OpenRouter", label: "Tutor", model: "google/gemini-3.8-flash",
      base_url: "https://openrouter.ai/api/v1", is_default: true, is_local: false,
      requires_api_key: true, has_api_key: false, secret_state: "missing" as const,
      last_test_status: "", last_tested_at: "", openrouter_http_referer: "",
      openrouter_app_title: "", provider_metadata: {},
    };
    mockedGetRuntimeSettings.mockResolvedValue({ ui_locale: "en", whisper_model: "large-v3-turbo",
      active_connection_id: connection.connection_id, connections: [connection], asr_provider: "local" });
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    await waitFor(() => expect(queryClient.getQueryData(["runtime", "settings"])).toMatchObject({
      active_connection_id: connection.connection_id,
    }));
    expect(screen.getByTestId("primary_setup.continue")).toBeVisible();
  });

  it("does not call cloud transcription ready without its selected Groq account", async () => {
    const readiness = readinessWith("speech_recognition", "credential_missing");
    readiness.checks[0].detail_args = { provider: "groq" };
    mockedGetReadiness.mockResolvedValue(readiness);
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "groq", model: "test", base_url: "https://example.test",
      requires_api_key: true, has_api_key: true,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "cloud-connection",
      connections: [], asr_provider: "groq",
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"], locale: "en",
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true },
    });

    expect(await screen.findByText("Follow the next action in the checklist below; a check is ready only after it passes.")).toBeVisible();
    expect(screen.getByTestId("runtime_setup.local_path")).toHaveTextContent("Your current setup");
    expect(screen.getByTestId("runtime_setup.local_path")).not.toHaveTextContent("Recommended local path");
    expect(screen.queryByRole("button", { name: "Choose a practice task" })).not.toBeInTheDocument();
    expect(screen.getByTestId("runtime_setup.setup_guide.speech_recognition.action")).toHaveTextContent("Configure cloud transcription");
    const cloud = document.getElementById("runtime-setup-cloud");
    const otherWays = screen.getByText("Other ways", { exact: true }).closest("details");
    expect(otherWays).not.toHaveAttribute("open");
    expect(cloud).not.toBeVisible();
    const scrollCloud = vi.fn();
    cloud!.scrollIntoView = scrollCloud;
    fireEvent.click(screen.getByTestId("runtime_setup.setup_guide.speech_recognition.action"));
    await waitFor(() => expect(otherWays).toHaveAttribute("open"));
    expect(cloud).toBeVisible();
    expect(scrollCloud).toHaveBeenCalledWith({ block: "start", behavior: "smooth" });
  });

  it("opens Other ways before showing the AI connection checklist target", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    mockedGetWhisperModelStatus.mockResolvedValue({
      model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
      cached: true, cached_path: "/tmp/large-v3-turbo", recommended: true, recommendation_reason: "Practice tier",
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    const action = await screen.findByTestId("runtime_setup.setup_guide.ai_tutor.action");
    await waitFor(() => expect(action).toBeEnabled());
    const otherWays = screen.getByText("Other ways", { exact: true }).closest("details");
    const connection = document.getElementById("runtime-setup-connection");
    expect(otherWays).not.toHaveAttribute("open");
    expect(connection).not.toBeVisible();
    const scrollConnection = vi.fn();
    connection!.scrollIntoView = scrollConnection;
    fireEvent.click(action);
    await waitFor(() => expect(otherWays).toHaveAttribute("open"));
    expect(connection).toBeVisible();
    expect(scrollConnection).toHaveBeenCalledWith({ block: "start", behavior: "smooth" });
  });

  it("waits for speech settings before starting a local Whisper download", async () => {
    let releaseSettings: (value: Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>) => void = () => undefined;
    let releaseReadiness: (value: Awaited<ReturnType<typeof apiClient.getReadiness>>) => void = () => undefined;
    mockedGetRuntimeSettings.mockImplementation(() => new Promise(resolve => { releaseSettings = resolve; }));
    mockedGetReadiness.mockImplementation(() => new Promise(resolve => { releaseReadiness = resolve; }));
    const cloudReady = structuredClone(readyReadiness);
    cloudReady.checks[0].detail_args = { provider: "groq", model: "whisper-large-v3" };
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    await waitFor(() => expect(queryClient.getQueryData(["runtime", "whisper", "large-v3-turbo"])).toMatchObject({ cached: false }));
    expect(mockedPostWhisperModelDownload).not.toHaveBeenCalled();
    await act(async () => {
      releaseSettings({ ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "",
        connections: [], asr_provider: "groq" });
      releaseReadiness(cloudReady);
    });
    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.speech_recognition")).toHaveAttribute("data-status", "ready"));
    expect(mockedPostWhisperModelDownload).not.toHaveBeenCalled();
  });

  it("marks Groq transcription ready only with its selected saved account and key", async () => {
    const cloudReady = structuredClone(readyReadiness);
    cloudReady.checks[0].detail_args = { provider: "groq", model: "whisper-large-v3" };
    mockedGetReadiness.mockResolvedValue(cloudReady);
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({
      settings: {
        version: 1, asr_provider: "groq", asr_connection_id: "groq-1", asr_model: "whisper-large-v3",
        openrouter_modes: {}, fallback_connection_id: "", paid_fallback_enabled: false,
        monthly_budget_usd: 5, max_output_tokens: 4096,
      },
      spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] },
    }), { status: 200, headers: { "Content-Type": "application/json" } })));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "groq", model: "test", base_url: "https://example.test",
      requires_api_key: true, has_api_key: true,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "groq-1", asr_provider: "groq",
      connections: [{
        connection_id: "groq-1", provider_key: "groq", provider_choice: "groq", provider_label: "Groq",
        label: "Groq speech", model: "test", base_url: "https://example.test", is_default: true,
        is_local: false, requires_api_key: true, has_api_key: true, secret_state: "present",
        last_test_status: "", last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"], locale: "en",
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true },
    });

    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.speech_recognition")).toHaveAttribute("data-status", "ready"));
    expect(screen.getByTestId("runtime_setup.setup_guide.speech_recognition")).toHaveTextContent("Groq cloud transcription is selected and its saved key is present.");
    expect(screen.queryByTestId("runtime_setup.setup_guide.speech_recognition.action")).not.toBeInTheDocument();
    expect(screen.getByText("All required checks passed. You can choose a task.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Choose a practice task" })).toBeEnabled();
  });

  it("opens cloud rescue when Groq readiness is known but saved settings fail", async () => {
    const cloudReady = structuredClone(readyReadiness);
    cloudReady.checks[0].detail_args = { provider: "groq", model: "whisper-large-v3" };
    mockedGetReadiness.mockResolvedValue(cloudReady);
    mockedGetRuntimeSettings.mockRejectedValue(new Error("settings offline"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "test", base_url: "http://localhost:11434",
      requires_api_key: false, has_api_key: false,
    });
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({
      settings: { version: 1, asr_provider: "groq", asr_connection_id: "", asr_model: "whisper-large-v3",
        openrouter_modes: {}, fallback_connection_id: "", paid_fallback_enabled: false,
        monthly_budget_usd: 5, max_output_tokens: 4096 },
      spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] },
    }), { status: 200, headers: { "Content-Type": "application/json" } })));

    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    await openOtherWays();
    const speech = await screen.findByTestId("runtime_setup.setup_guide.speech_recognition");
    await waitFor(() => expect(speech).toHaveAttribute("data-status", "ready"));
    expect(screen.queryByTestId("runtime_setup.setup_guide.speech_recognition.action")).not.toBeInTheDocument();
    expect(await screen.findByText("Saved cloud connections could not be loaded. Retry saved settings before changing Groq transcription.")).toBeVisible();
    const cloud = document.getElementById("runtime-setup-cloud");
    expect(cloud?.querySelector("details")).toHaveAttribute("open");
    expect(document.getElementById("runtime-setup-whisper")).toBeNull();
    expect(screen.getByRole("button", { name: "Retry saved settings" })).toBeVisible();
  });

  it("counts only required checks in Home progress when an optional check needs setup", async () => {
    mockedGetReadiness.mockResolvedValue(optionalTutorReadiness());
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "test", base_url: "http://localhost:11434",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [] });
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en",
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true } });

    expect(await screen.findByText("Ready on this device")).toBeVisible();
    expect(screen.getByRole("progressbar", { name: "Practice readiness" })).toHaveAttribute("aria-valuenow", "100");
    expect(screen.getByText("All checks ready")).toBeVisible();
    expect(screen.queryByTestId("home.missing_checks")).not.toBeInTheDocument();
  });

  it("offers Speak return without calling an optional check a blocker", async () => {
    mockedGetReadiness.mockResolvedValue(optionalTutorReadiness());
    renderWithProviders(<AppFrame />, {
      initialEntries: [{ pathname: "/runtime-setup", state: { returnTo: "/speak" } }],
      locale: "en", appState: { microphoneStatus: "ready", microphoneSetupPassed: true },
    });

    expect(await screen.findByRole("button", { name: "Return to the recording step" })).toBeVisible();
    expect(screen.getByText("The speaking checks now allow you to continue. Test your microphone before recording.")).toBeVisible();
    expect(screen.queryByText(/check needs attention before you can continue/)).not.toBeInTheDocument();
  });

  it("refreshes backend readiness across Setup and Home after a local connection test", async () => {
    let connected = false;
    mockedGetReadiness.mockImplementation(async () => connected ? readyReadiness : readinessWith("ai_tutor", "local_service_unreachable"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "llama3.2:3b", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
    ] });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "local-1", asr_provider: "local",
      connections: [{
        connection_id: "local-1", provider_key: "ollama", provider_choice: "ollama_local", provider_label: "Ollama local",
        label: "Local tutor", model: "llama3.2:3b", base_url: "http://localhost:11434", is_default: true,
        is_local: true, requires_api_key: false, has_api_key: false, secret_state: "absent",
        last_test_status: "", last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    });
    mockedGetWhisperModelStatus.mockResolvedValue({
      model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", cached: true, cached_path: "/tmp/large-v3-turbo",
      recommended: true, recommendation_reason: "Practice tier",
    });
    mockedPostRuntimeSettingsTestConnection.mockImplementation(async (request) => {
      if (!request.discover_only) connected = true;
      return {
      provider: "ollama", base_url: "http://localhost:11434/v1", service_base_url: "http://localhost:11434",
      health_endpoint: "http://localhost:11434/api/tags", discovered_models: ["llama3.2:3b"],
      tested_at: "2026-10-27T09:00:00Z", content_preview: "ok",
      };
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"], locale: "en",
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true },
    });

    const tutor = await screen.findByTestId("runtime_setup.setup_guide.ai_tutor");
    await waitFor(() => expect(tutor).toHaveAttribute("data-status", "setup"));
    expect(screen.getByText("Follow the next action in the checklist below; a check is ready only after it passes.")).toBeVisible();
    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    await waitFor(() => expect(tutor).toHaveAttribute("data-status", "ready"));
    expect(screen.getByText("All required checks passed. You can choose a task.")).toBeVisible();

    fireEvent.click(screen.getByRole("link", { name: "Practice" }));
    expect(await screen.findByText("Ready on this device")).toBeVisible();
    expect(screen.getByRole("progressbar", { name: "Practice readiness" })).toHaveAttribute("aria-valuenow", "100");
    fireEvent.click(screen.getByTestId("home.start_new"));
    expect(await screen.findByText("Your checks are ready")).toBeVisible();
    fireEvent.change(screen.getByLabelText("Learner name or nickname"), { target: { value: "maria" } });
    fireEvent.change(screen.getByLabelText("Which language do you want to practise?"), { target: { value: "it" } });
    fireEvent.click(screen.getByTestId("setup.recommended_start"));
    expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("Ready to record");
    expect(screen.getByRole("button", { name: "Start speaking" })).toBeVisible();
  });

  it("lets a learner choose a task and enter Speak before testing the microphone", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "local-model", base_url: "http://localhost:11434",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
    ] });
    mockedGetWhisperModelStatus.mockResolvedValue({
      model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", cached: true, cached_path: "/tmp/large-v3-turbo",
      recommended: true, recommendation_reason: "Practice tier",
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });

    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.microphone")).toHaveAttribute("data-status", "setup"));
    expect(screen.queryByText("All three checks passed. You can choose a task.")).not.toBeInTheDocument();
    fireEvent.click(await screen.findByRole("button", { name: "Choose a practice task" }));
    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), { target: { value: "maria" } });
    fireEvent.change(screen.getByLabelText("Which language do you want to practise?"), { target: { value: "it" } });
    fireEvent.click(screen.getByTestId("setup.recommended_start"));
    expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("Upload is available now");
    expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("allow Vostavo to use the microphone");
    expect(screen.queryByRole("button", { name: "Start speaking" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Continue with upload" }));
    expect(await screen.findByTestId("speak.recording_panel")).toBeVisible();
    expect(screen.queryByTestId("speak.record_start")).not.toBeInTheDocument();
    expect(screen.getByTestId("speak.input_mode_upload")).toBeEnabled();
    expect(screen.getByTestId("speak.input_mode_upload")).toHaveAttribute("aria-pressed", "true");
  });

  it("keeps practice only after saving a local Tutor connection", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "not_configured"));
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
    ] });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "", connections: [], asr_provider: "local",
    });
    mockedGetWhisperModelStatus.mockResolvedValue({
      model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", cached: true, cached_path: "/tmp/large-v3-turbo",
      recommended: true, recommendation_reason: "Practice tier",
    });
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({
      provider: "ollama", base_url: "http://localhost:11434/v1", service_base_url: "http://localhost:11434",
      health_endpoint: "http://localhost:11434/api/tags", discovered_models: ["local-model"],
      tested_at: "2026-10-27T09:00:00Z", content_preview: "ok",
    });
    mockedPutRuntimeSettings.mockImplementation(async () => {
      mockedGetReadiness.mockResolvedValue(readyReadiness);
      mockedGetRuntime.mockResolvedValue({
        configured: true, provider: "ollama", model: "local-model", base_url: "http://localhost:11434/v1",
        requires_api_key: false, has_api_key: false,
      });
      return {
        ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "new-local", asr_provider: "local",
        connections: [{
          connection_id: "new-local", provider_key: "ollama", provider_choice: "ollama_local", provider_label: "Ollama local",
          label: "Ollama local", model: "local-model", base_url: "http://localhost:11434", is_default: true,
          is_local: true, requires_api_key: false, has_api_key: false, secret_state: "absent",
          last_test_status: "", last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
        }],
      };
    });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");

    fireEvent.change(await screen.findByTestId("runtime_connection.model"), { target: { value: "local-model" } });
    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    await screen.findByText(/Connection to .* succeeded/);
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.ai_tutor")).toHaveAttribute("data-status", "ready"));
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(window.localStorage.getItem("vostavo.tutor.feedback-mode.v1")).not.toBe("openrouter");
    expect(screen.getByText("Start speaking opens the recording step. Finish the device checks before you record; the microphone check is required there.")).toBeVisible();
  });

  it("refreshes speech diagnostics after a model download before entering Session Setup", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("speech_recognition", "model_not_cached"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "llama3.2:3b", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetDiagnostics
      .mockResolvedValueOnce({ items: [
        { key: "whisper", status: "warning", title_key: "", detail_key: "", detail_args: {} },
        { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      ] })
      .mockResolvedValue({ items: [
        { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
        { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      ] });
    mockedGetWhisperModelStatus
      .mockResolvedValueOnce({
        model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", cached: false, cached_path: "",
        recommended: true, recommendation_reason: "Practice tier", disk_available_bytes: 10_000_000_000,
        disk_download_bytes: 1_622_000_000, disk_required_bytes: 2_134_000_000,
      })
      .mockResolvedValue({
        model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", cached: true, cached_path: "/Users/tester/Library/Caches/Vostavo/whisper/snapshot",
        recommended: true, recommendation_reason: "Practice tier", download: whisperDownload("completed"),
      });
    mockedPostWhisperModelDownload.mockImplementation(async () => {
      mockedGetReadiness.mockResolvedValue(readyReadiness);
      return { model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", cached: false, cached_path: "",
        recommended: true, recommendation_reason: "Practice tier", download: whisperDownload("running") };
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"], locale: "en",
      appState: { microphoneStatus: "ready", microphoneSetupPassed: true },
    });
    const speech = await screen.findByTestId("runtime_setup.setup_guide.speech_recognition");
    await waitFor(() => expect(speech).toHaveAttribute("data-status", "setup"));
    // Missing local speech models start downloading without an extra setup step.
    await waitFor(() => expect(mockedPostWhisperModelDownload).toHaveBeenCalledTimes(1));
    // The mocked download can complete before the transient progress bar is queried.
    await waitFor(() => expect(speech).toHaveAttribute("data-status", "ready"), DOWNLOAD_POLL_WAIT);
    expect(screen.getByTestId("runtime_setup.whisper_status")).toHaveTextContent("~/Library/Caches/Vostavo/whisper/snapshot");
    expect(screen.getByTestId("runtime_setup.whisper_status")).not.toHaveTextContent("tester");
    expect(screen.getByTestId("runtime_setup.download_model")).toBeDisabled();
    expect(mockedGetDiagnostics).toHaveBeenCalledTimes(3);
    fireEvent.click(screen.getByRole("button", { name: "Choose a practice task" }));
    fireEvent.change(await screen.findByLabelText("Learner name or nickname"), { target: { value: "maria" } });
    fireEvent.change(screen.getByLabelText("Which language do you want to practise?"), { target: { value: "it" } });
    fireEvent.click(screen.getByTestId("setup.recommended_start"));
    expect(screen.getByTestId("setup.runtime_callout")).toHaveTextContent("Ready to record");
    expect(screen.getByRole("button", { name: "Start speaking" })).toBeVisible();
  });

  it("uses turbo for a legacy saved model and offers no picker", async () => {
    let cached = false;
    mockedGetReadiness.mockImplementation(async () => cached ? readyReadiness : readinessWith("speech_recognition", "model_not_cached"));
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "small", active_connection_id: "", connections: [], asr_provider: "local",
    });
    mockedGetWhisperModelStatus.mockImplementation(async (model) => ({
      model, repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", cached,
      cached_path: cached ? "/tmp/large-v3-turbo" : "",
      recommended: true, recommendation_reason: "",
      download: cached ? whisperDownload("completed") : null,
    }));
    mockedPostWhisperModelDownload.mockImplementation(async (model) => {
      cached = true;
      return { model, repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", cached: false,
        cached_path: "", recommended: true, recommendation_reason: "", download: whisperDownload("running") };
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    expect(await screen.findByText("Whisper model: large-v3-turbo")).toBeVisible();
    expect(screen.queryByRole("combobox", { name: "Whisper model" })).not.toBeInTheDocument();
    await waitFor(() => expect(mockedPostWhisperModelDownload).toHaveBeenCalledWith("large-v3-turbo"));
    await waitFor(() => expect(screen.getByTestId("runtime_setup.whisper_status")).toHaveTextContent("/tmp/large-v3-turbo"), DOWNLOAD_POLL_WAIT);
    expect(mockedPutRuntimeSettings).not.toHaveBeenCalled();
  });

  it("keeps Setup in download state at 0% even with stale cached readiness", async () => {
    mockedGetReadiness.mockResolvedValue(readyReadiness);
    mockedGetWhisperModelStatus.mockResolvedValue({
      model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
      cached: true, cached_path: "/tmp/large-v3-turbo", recommended: true, recommendation_reason: "",
      download: { ...whisperDownload("running"), progress: 0, downloaded_bytes: 0 },
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    const status = await screen.findByTestId("runtime_setup.whisper_status");
    await waitFor(() => expect(status).toHaveTextContent("Speech model download in progress"));
    expect(status).not.toHaveTextContent("ready");
    expect(screen.getByRole("progressbar", { name: "Whisper model download progress" })).not.toHaveAttribute("value");
    expect(screen.getByText(/Downloading speech model.*elapsed/)).toBeVisible();
    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.speech_recognition")).toHaveAttribute("data-status", "setup"));
  });

  it("shows the runtime setup branch on Home and renders interactive runtime controls", async () => {
    stubLocalCloudSettings();
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "",
      connections: [],
    });
    mockedPutRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "conn-ollama",
      connections: [
        {
          connection_id: "conn-ollama",
          provider_key: "ollama",
          provider_choice: "ollama_local",
          provider_label: "Ollama local",
          label: "Ollama local",
          model: "llama3.2:3b",
          base_url: "http://localhost:11434",
          is_default: true,
          is_local: true,
          requires_api_key: false,
          has_api_key: false,
          secret_state: "absent",
          last_test_status: "",
          last_tested_at: "",
          openrouter_http_referer: "",
          openrouter_app_title: "",
          provider_metadata: {},
        },
      ],
    });
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({
      provider: "ollama",
      base_url: "http://localhost:11434/v1",
      service_base_url: "http://localhost:11434",
      health_endpoint: "http://localhost:11434/api/tags",
      discovered_models: ["llama3.2:3b", "qwen2.5"],
      tested_at: "2026-04-30T12:00:00+00:00",
      content_preview: "ok",
    });
    mockedPutRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "conn-ollama",
      connections: [
        {
          connection_id: "conn-ollama",
          provider_key: "ollama",
          provider_choice: "ollama_local",
          provider_label: "Ollama local",
          label: "Ollama local",
          model: "llama3.2:3b",
          base_url: "http://localhost:11434",
          is_default: true,
          is_local: true,
          requires_api_key: false,
          has_api_key: false,
          secret_state: "absent",
          last_test_status: "",
          last_tested_at: "",
          openrouter_http_referer: "",
          openrouter_app_title: "",
          provider_metadata: {},
        },
      ],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/"],
      locale: "en",
    });

    fireEvent.click(await screen.findByRole("button", { name: "Get ready to practice" }));

    expect(await screen.findByTestId("runtime_setup.screen")).toBeVisible();
    await openOtherWays();
    expect(screen.getByTestId("runtime_connection.form")).toBeVisible();
    const providerField = screen.getByTestId("runtime_connection.provider");
    expect(within(providerField).getByRole("option", { name: "Ollama local" })).toBeInTheDocument();
    expect(within(providerField).getByRole("option", { name: "LM Studio local" })).toBeInTheDocument();
    expect(within(providerField).getByRole("option", { name: "OpenRouter" })).toBeInTheDocument();
    expect(providerField).toHaveValue("openrouter");
    fireEvent.change(providerField, { target: { value: "ollama_local" } });
    const otherRoutes = screen.getByText("Choose another route: cloud or expert setup").closest("details");
    expect(otherRoutes).not.toHaveAttribute("open");
    expect(screen.queryByRole("region", { name: "Cloud services" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("Choose another route: cloud or expert setup"));
    expect(otherRoutes).toHaveAttribute("open");
    expect(await screen.findByRole("region", { name: "Cloud services" })).toBeVisible();
    expect(screen.getByTestId("runtime_setup.detect_local_models")).toBeVisible();
    expect(screen.queryByTestId("runtime_connection.api_key")).not.toBeInTheDocument();
    const diagnosticsSummary = screen.getByText("Connection diagnostics");
    expect(diagnosticsSummary).toBeVisible();
    expect(diagnosticsSummary.closest("details")).not.toHaveAttribute("open");

    fireEvent.click(screen.getByTestId("runtime_setup.detect_local_models"));

    await waitFor(() => {
      expect(mockedPostRuntimeSettingsTestConnection).toHaveBeenCalled();
    });
    expect(screen.getByText("Local models found via http://localhost:11434/api/tags: 2.")).toBeVisible();

    const detectedModelField = screen.getByLabelText("Detected local models");
    await waitFor(() => expect(screen.getByTestId("runtime_connection.model")).toHaveValue("llama3.2:3b"));
    expect(
      within(detectedModelField).queryByText("Local model discovery can populate this field from the running service."),
    ).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    const healthCheckMessage =
      "Connection to http://localhost:11434/api/tags succeeded. Model llama3.2:3b responded via http://localhost:11434/v1. Preview: ok";
    expect(await screen.findByText(healthCheckMessage)).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Show cloud and advanced providers" }));
    fireEvent.change(screen.getByTestId("runtime_connection.provider"), {
      target: { value: "lmstudio_local" },
    });
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("");
    expect(screen.getByTestId("runtime_connection.base_url")).toHaveValue("http://localhost:1234/v1");
    expect(screen.queryByLabelText("Detected local models")).not.toBeInTheDocument();
    expect(screen.queryByText("Local models found via http://localhost:11434/api/tags: 2.")).not.toBeInTheDocument();
    expect(screen.queryByText(healthCheckMessage)).not.toBeInTheDocument();

    fireEvent.change(screen.getByTestId("runtime_connection.provider"), {
      target: { value: "ollama_local" },
    });
    fireEvent.change(screen.getByTestId("runtime_connection.model"), {
      target: { value: "llama3.2:3b" },
    });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));

    await waitFor(() => {
      expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          ui_locale: "en",
          whisper_model: "large-v3-turbo",
          connection: expect.objectContaining({
            provider_choice: "ollama_local",
            model: "llama3.2:3b",
          }),
        }),
      );
    });
    expect(await screen.findByText("Connection saved and set as active.")).toBeVisible();
  });

  it("offers cloud Tutor and offline providers on runtime setup", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "",
      connections: [],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"],
      locale: "en",
    });
    await openOtherWays();

    const providerField = await screen.findByTestId("runtime_connection.provider");
    expect(providerField).toHaveValue("openrouter");
    expect(within(providerField).getByRole("option", { name: "LM Studio local" })).toBeInTheDocument();
    expect(within(providerField).getByRole("option", { name: "OpenRouter" })).toBeInTheDocument();
    expect(within(providerField).getByRole("option", { name: "Generic OpenAI-compatible" })).toBeInTheDocument();

    fireEvent.change(providerField, {
      target: { value: "openrouter" },
    });

    expect(screen.queryByTestId("runtime_setup.detect_local_models")).not.toBeInTheDocument();
    expect(screen.getByTestId("runtime_connection.api_key")).toBeVisible();
    expect(screen.getByLabelText("OpenRouter HTTP-Referer")).toBeVisible();

    fireEvent.change(screen.getByTestId("runtime_connection.api_key"), {
      target: { value: "temporary-cloud-key" },
    });
    fireEvent.change(providerField, {
      target: { value: "ollama_local" },
    });
    expect(screen.queryByTestId("runtime_connection.api_key")).not.toBeInTheDocument();

    fireEvent.change(screen.getByTestId("runtime_connection.model"), {
      target: { value: "llama3.2:3b" },
    });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));

    await waitFor(() => {
      expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          connection: expect.objectContaining({
            provider_choice: "ollama_local",
            api_key: "",
          }),
        }),
      );
    });
  });

  it("finishes OpenRouter authorization after the cloud disclosure is collapsed", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "",
      requires_api_key: false, has_api_key: false,
    });
    let accountConnected = false;
    mockedGetRuntimeSettings.mockImplementation(async () => ({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "",
      asr_provider: "local", connections: accountConnected ? [{
        connection_id: "openrouter-account", provider_key: "openrouter",
        provider_choice: "openrouter", provider_label: "OpenRouter",
        label: "New OpenRouter account", model: "vendor/model:free",
        base_url: "", is_default: false, is_local: false,
        requires_api_key: true, has_api_key: true, secret_state: "present",
        last_test_status: "", last_tested_at: "",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }] : [],
    }));
    let finishPoll: ((response: Response) => void) | undefined;
    const pollResponse = new Promise<Response>((resolve) => { finishPoll = resolve; });
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const path = String(url);
      if (path.endsWith("/openrouter/sign-in")) {
        return new Response(JSON.stringify({ attempt_id: "pending-account", authorization_url: "https://openrouter.ai/auth" }));
      }
      if (path.endsWith("/openrouter/attempts/pending-account/open-browser")) return new Response("{}");
      if (path.endsWith("/openrouter/attempts/pending-account")) return pollResponse;
      return new Response(JSON.stringify({ settings: {
        version: 1, asr_provider: "local", asr_connection_id: "", asr_model: "whisper-large-v3",
        openrouter_modes: {}, fallback_connection_id: "", paid_fallback_enabled: false,
        monthly_budget_usd: 5, max_output_tokens: 4096,
      }, spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } }));
    }));

    const { queryClient } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"], locale: "en",
    });
    await openOtherWays();
    const invalidateQueries = vi.spyOn(queryClient, "invalidateQueries");
    const disclosure = (await screen.findByText("Choose another route: cloud or expert setup")).closest("details");
    expect(disclosure).not.toHaveAttribute("open");
    expect(screen.queryByRole("region", { name: "Cloud services" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByText("Choose another route: cloud or expert setup"));
    fireEvent.click(await screen.findByRole("button", { name: "Connect OpenRouter" }));
    await waitFor(() => expect(finishPoll).toBeDefined());
    fireEvent.click(screen.getByText("Choose another route: cloud or expert setup"));
    expect(disclosure).not.toHaveAttribute("open");
    expect(disclosure?.querySelector('section[aria-label="Cloud services"]')).toBeInTheDocument();

    accountConnected = true;
    await act(async () => {
      finishPoll?.(new Response(JSON.stringify({ status: "connected" })));
    });
    await waitFor(() => expect(invalidateQueries).toHaveBeenCalledWith({ queryKey: ["runtime"] }));
    await waitFor(() => expect(mockedGetRuntimeSettings).toHaveBeenCalledTimes(2));
    fireEvent.click(screen.getByText("Choose another route: cloud or expert setup"));
    expect(await screen.findByText("OpenRouter access: New OpenRouter account")).toBeVisible();
  });

  for (const locale of ["en", "it"] as const) {
    it.each(["chatgpt", "openrouter"])("selects a new %s account offline without enabling Tutor (" + locale + ")", async provider => {
      const prior = onlineManager.isOnline();
      onTestFinished(() => onlineManager.setOnline(prior));
      const t = createTranslator(locale);
      const account = { connection_id: "personal", label: provider === "openrouter" ? "OpenRouter" : "Personal", provider_key: "openrouter", provider_choice: "openrouter",
        provider_label: "OpenRouter", model: "example", base_url: "https://openrouter.ai/api/v1", is_local: false,
        requires_api_key: true, has_api_key: true, secret_state: "present" as const, last_test_status: "", last_tested_at: "",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {} };
      const school = { ...account, connection_id: "school", label: provider === "openrouter" ? "OpenRouter" : "School", provider_key: provider, provider_choice: provider,
        provider_metadata: { persistent: true, auth: provider === "openrouter" ? "openrouter-pkce" : "chatgpt" } };
      let connected = false;
      let active = "personal";
      const settings = () => ({ ui_locale: locale, whisper_model:"large-v3-turbo", active_connection_id: active,
        tutor_revision: active === "school" ? 9 : connected ? 8 : 7, tutor_intent: "local" as const,
        connections: (connected ? [account, school] : [account]).map(c => ({...c, is_default:c.connection_id === active})) });
      mockedGetRuntime.mockResolvedValue({ configured:true, provider:"openrouter", model:account.model, base_url:account.base_url,
        requires_api_key:true, has_api_key:true });
      mockedGetRuntimeSettings.mockImplementation(async () => settings());
      mockedPostRuntimeSettingsSetDefault.mockImplementationOnce(async id => { active = id; return settings(); });
      const access = vi.fn();
      vi.stubGlobal("fetch", vi.fn(async (url: string) => {
        if (url.endsWith("/sign-in") || url.endsWith("/pending")) return Response.json({attempt_id:"login", authorization_url:"https://openrouter.ai/auth"});
        if (url.endsWith("/attempts/login")) {
          connected = true;
          return Response.json({status:"connected", connection_id:"school", persistent:true, became_active:false});
        }
        if (url.endsWith("/access")) access();
        return Response.json({settings:{openrouter_modes:{school:"paid"}, monthly_budget_usd:5},spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}});
      }));
      const { store } = renderWithProviders(<AppFrame />, { locale,
        initialEntries:["/runtime-setup#runtime-setup-" + (provider === "openrouter" ? "cloud" : "connection")],
        appState:{ preferences:{ feedbackMode:"chatgpt_handoff" } } });
      if (provider === "openrouter") fireEvent.click(await screen.findByText(locale === "en" ? "Connect OpenRouter" : "Collega OpenRouter"));
      else fireEvent.change(await screen.findByTestId("runtime_connection.provider"), {target:{value:"chatgpt"}});
      await screen.findByText(provider === "openrouter" ? t("tutor_access.other_active_same_label") :
        t("tutor_access.other_active", { connected:"School", active:"Personal" }));
      expect(screen.queryByText(t("tutor_access.practice_still_on"))).toBeNull();
      expect(mockedPostRuntimeSettingsSetDefault).not.toHaveBeenCalled();
      onlineManager.setOnline(false);
      fireEvent.click(screen.getByText(t("tutor_access.use_account")));
      await waitFor(() => expect(store.getState().preferences.activeConnectionId).toBe("school"));
      expect(await screen.findByText(t("tutor_access.practice_still_on"))).toBeVisible();
      expect(await screen.findByRole("button", {name:t("settings.feedback_mode_use_tutor")})).toBeEnabled();
      expect(mockedPostRuntimeSettingsSetDefault).toHaveBeenCalledOnce();
      expect(apiClient.patchRuntimePreferences).not.toHaveBeenCalled();
      expect(access).not.toHaveBeenCalled();
      expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
      fireEvent.click(screen.getByTestId("primary_setup.continue"));
      expect(await screen.findByTestId("setup.speaker_id")).toBeVisible();
    });
  }

  it("keeps practice only when a ChatGPT account connection completes", async () => {
    let connected = false;
    let pendingServed = false;
    mockedGetRuntime.mockResolvedValue({ configured: false, provider: "", model: "", base_url: "",
      requires_api_key: false, has_api_key: false });
    mockedGetRuntimeSettings.mockImplementation(async () => ({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: connected ? "chatgpt-account" : "",
      asr_provider: "local", connections: connected ? [{
        connection_id: "chatgpt-account", provider_key: "chatgpt", provider_choice: "chatgpt",
        provider_label: "ChatGPT", label: "Connected account", model: "gpt-test", base_url: "https://chatgpt.com",
        is_default: true, is_local: false, requires_api_key: true, has_api_key: true,
        secret_state: "present", last_test_status: "", last_tested_at: "",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: { persistent: true },
      }] : [],
    }));
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const path = String(url);
      if (path.endsWith("/pending") && !pendingServed) {
        pendingServed = true;
        return new Response(JSON.stringify({ attempt_id: "account-attempt" }));
      }
      if (path.endsWith("/attempts/account-attempt")) {
        connected = true;
        return new Response(JSON.stringify({ status: "connected", connection_id: "chatgpt-account", persistent: true }));
      }
      return new Response("{}");
    }));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
    await openOtherWays();
    fireEvent.change(await screen.findByTestId("runtime_connection.provider"), { target: { value: "chatgpt" } });
    await screen.findByRole("button", {name: "Use my Tutor"});
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(window.localStorage.getItem("vostavo.tutor.feedback-mode.v1")).not.toBe("openrouter");
  });

  it("preserves saved-secret clear confirmation and save flow for existing connections", async () => {
    stubLocalCloudSettings();
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "openrouter",
      model: "google/gemini-3.1-pro-preview",
      base_url: "https://openrouter.ai/api/v1",
      requires_api_key: true,
      has_api_key: true,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "conn-primary",
      connections: [
        {
          connection_id: "conn-primary",
          provider_key: "openrouter",
          provider_choice: "openrouter",
          provider_label: "OpenRouter",
          label: "Primary cloud",
          model: "google/gemini-3.1-pro-preview",
          base_url: "https://openrouter.ai/api/v1",
          is_default: true,
          is_local: false,
          requires_api_key: true,
          has_api_key: true,
          secret_state: "present",
          last_test_status: "passed",
          last_tested_at: "2026-04-30T12:00:00+00:00",
          openrouter_http_referer: "https://example.test/app",
          openrouter_app_title: "Vostavo Desktop",
          provider_metadata: {
            http_referer: "https://example.test/app",
            app_title: "Vostavo Desktop",
          },
        },
      ],
    });
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({
      provider: "openrouter",
      base_url: "https://openrouter.ai/api/v1",
      service_base_url: "https://openrouter.ai/api",
      health_endpoint: "https://openrouter.ai/api/v1/models",
      discovered_models: ["google/gemini-3.1-pro-preview"],
      tested_at: "2026-04-30T12:00:00+00:00",
      content_preview: "ok",
    });
    mockedPutRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "conn-primary",
      connections: [
        {
          connection_id: "conn-primary",
          provider_key: "openrouter",
          provider_choice: "openrouter",
          provider_label: "OpenRouter",
          label: "Primary cloud",
          model: "google/gemini-3.1-pro-preview",
          base_url: "https://openrouter.ai/api/v1",
          is_default: true,
          is_local: false,
          requires_api_key: true,
          has_api_key: false,
          secret_state: "missing",
          last_test_status: "passed",
          last_tested_at: "2026-04-30T12:00:00+00:00",
          openrouter_http_referer: "https://example.test/app",
          openrouter_app_title: "Vostavo Desktop",
          provider_metadata: {
            http_referer: "https://example.test/app",
            app_title: "Vostavo Desktop",
          },
        },
      ],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });
    await openOtherWays();

    const form = await screen.findByTestId("runtime_connection.form");
    expect(
      await within(form).findByText("A saved key is already available for this connection."),
    ).toBeVisible();
    expect(screen.queryByTestId("runtime_connection.api_key")).not.toBeInTheDocument();

    fireEvent.click(await screen.findByRole("button", { name: "Replace saved key" }));

    expect(screen.getByTestId("runtime_connection.api_key")).toBeVisible();

    // A passing test with the key field blank used the saved key; clearing that key must void it.
    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent("succeeded"));

    fireEvent.click(screen.getByTestId("runtime_connection.clear_saved_key"));
    expect(
      screen.getByText("Confirm that the saved key should be removed from this connection."),
    ).toBeVisible();

    fireEvent.click(screen.getByTestId("runtime_connection.clear_saved_key_confirm"));
    expect(screen.getByText("The saved key will be removed when you save this connection.")).toBeVisible();

    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));

    await waitFor(() => {
      expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          clear_saved_secret: true,
          connection: expect.objectContaining({
            connection_id: "conn-primary",
            provider_choice: "openrouter",
          }),
        }),
      );
    });
    // The test used the old key. A new one is needed before another test can run.
    await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status"))
      .toHaveTextContent(createTranslator("en")("first_run.readiness_credential_missing")));
    expect(screen.queryByTestId("runtime_connection.clear_saved_key_undo")).toBeNull();
  });

  for (const locale of ["en", "it"] as const) {
    it.each(["Setup", "Settings"])("names the active account after saving secondary ChatGPT from %s (" + locale + ")", async from => {
      const t = createTranslator(locale);
      const school = { connection_id: "school", provider_key: "chatgpt", provider_choice: "chatgpt",
        provider_label: "ChatGPT", label: "School", model: "test", base_url: "https://chatgpt.com",
        is_default: false, is_local: false, requires_api_key: true, has_api_key: true,
        secret_state: "present" as const, last_test_status: "passed", last_tested_at: "",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: { persistent: true } };
      const personal = { ...school, connection_id: "personal", is_default: true, label: from === "Settings" ? "School" : "Personal" };
      const settings = { ui_locale: locale, whisper_model: "small", active_connection_id: "personal", connections: [personal, school] };
      mockedGetRuntime.mockResolvedValue({ configured: true, provider: "chatgpt", model: school.model,
        base_url: school.base_url, requires_api_key: true, has_api_key: true });
      mockedGetRuntimeSettings.mockResolvedValue(settings);
      mockedPutRuntimeSettings.mockResolvedValue(settings);
      mockedPostRuntimeSettingsTestConnection.mockResolvedValue({ provider: "chatgpt", base_url: school.base_url,
        service_base_url: school.base_url, health_endpoint: "", discovered_models: ["test"], tested_at: "2026-12-27", content_preview: "ok" });
      vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings: { openrouter_modes: {} } })));
      const { store } = renderWithProviders(<AppFrame />, { locale, initialEntries: [{ pathname: "/runtime-setup",
        hash: "#runtime-setup-connection", state: { connectionId: "school", returnTo: from === "Settings" ? "/settings" : "/review" } }] });
      const account = within(await screen.findByRole("region", {name: "ChatGPT"}));
      fireEvent.click(account.getByRole("button", {name: t("settings.test_connection")}));
      const save = account.getByRole("button", {name: t("settings.save")});
      await waitFor(() => expect(save).toBeEnabled());
      fireEvent.click(save);
      const notice = from === "Settings" ? t("tutor_access.other_active_same_label") :
        t("tutor_access.other_active", { connected: "School", active: "Personal" });
      expect(await screen.findByText(notice)).toBeVisible();
      expect(screen.queryByText(t("runtime_setup.save_success"))).toBeNull();
      expect(store.getState().preferences.activeConnectionId).toBe("personal");
      expect(mockedPostRuntimeSettingsSetDefault).not.toHaveBeenCalled();
      const changed = { ...settings, active_connection_id: "school", connections: [
        { ...personal, is_default: false }, { ...school, is_default: true }] };
      mockedPostRuntimeSettingsSetDefault.mockImplementationOnce(async () => {
        mockedGetRuntimeSettings.mockResolvedValue(changed);
        return changed;
      });
      fireEvent.click(await screen.findByRole("button", { name: from === "Settings"
        ? t("settings.make_active_named", { name: "School" }) : t("tutor_access.use_account") }));
      await waitFor(() => expect(screen.queryByText(notice)).toBeNull());
      expect(mockedPostRuntimeSettingsSetDefault).toHaveBeenCalledWith("school");
    });
  }

  it("keeps an unchanged ready ChatGPT account working when optional fields are omitted", async () => {
    const settings = {
      ui_locale: "en", whisper_model: "small", active_connection_id: "chatgpt-1", asr_provider: "local",
      connections: [{
        connection_id: "chatgpt-1", provider_key: "chatgpt", provider_choice: "chatgpt",
        provider_label: "ChatGPT", label: "ChatGPT", model: "gpt-5.2", base_url: "https://chatgpt.com",
        is_default: true, is_local: false, requires_api_key: true, has_api_key: true,
        secret_state: "present", last_test_status: "passed", last_tested_at: "2026-04-30T12:00:00+00:00",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: { persistent: true,
          models: [{ slug: "gpt-5.2", display_name: "GPT 5.2" }] },
      }],
    } as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>;
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "chatgpt", model: "gpt-5.2",
      base_url: "https://chatgpt.com", requires_api_key: true, has_api_key: true });
    mockedGetRuntimeSettings.mockResolvedValue(settings);
    mockedPutRuntimeSettings.mockResolvedValue(settings);
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}")));
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { activeConnectionId: "chatgpt-1" } } });
    await openOtherWays();
    const account = await screen.findByRole("region", { name: "ChatGPT" });
    fireEvent.click(within(account).getByRole("button", { name: "Save settings" }));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledOnce());
    expect(mockedPutRuntimeSettings.mock.calls[0][0]).not.toHaveProperty("last_test_status");
    expect(await screen.findByText("Connection saved and set as active.")).toBeVisible();
    expect(screen.queryByText("Saved, but not working yet. Test the connection to finish setting up the AI tutor.")).not.toBeInTheDocument();
  });

  const stubLocalCloudSettings = () => vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (!url.endsWith("/v1/runtime/cloud")) throw new Error("Unexpected request");
    return Response.json({ settings: { openrouter_modes: {}, paid_fallback_enabled: false } });
  }));

  const startBlockedRecheck = (client: QueryClient) => {
    let fail!: () => void;
    mockedGetReadiness.mockImplementationOnce(() => new Promise((_, reject) => {
      fail = () => reject(new Error("offline"));
    }));
    act(() => { void client.invalidateQueries({ queryKey: queryKeys.readiness }); });
    return () => act(async () => fail());
  };

  for (const locale of ["en", "it"] as const) {
    it(`uses the current Tutor decision instead of an older runtime summary (${locale})`, async () => {
      mockedGetRuntime.mockResolvedValue({ configured: false, provider: "", model: "", base_url: "",
        requires_api_key: false, has_api_key: false });
      mockedGetReadiness.mockResolvedValue({ ...readyReadiness,
        tutor: { revision: 3, can_request: true, reason: "ready", action: "review_send" } });
      renderWithProviders(<AppFrame />, { locale, initialEntries: ["/"], appState: { preferences: { feedbackMode: "openrouter" } } });
      expect(await screen.findByRole("button", { name: createTranslator(locale)("home.start_new") })).toBeVisible();
    });

    it.each((["/", "/session-setup"] as const).flatMap(path => [
      { path, reason: "spending_limit", action: "review_limit", detail: "tutor_access.limit_blocked", label: "tutor_access.review_limit", section: "cloud" },
      { path, reason: "access_missing", action: "choose_access", detail: "tutor_access.missing_choice", label: "tutor_access.setup_feedback", section: "cloud" },
      { path, reason: "credential_missing", action: "edit_connection", detail: "first_run.readiness_credential_missing", label: "tutor_access.manual_key_action", section: "connection" },
    ] as const))(`shows the same Tutor repair for $reason in $path (${locale})`, async ({ path, reason, action, detail, label, section }) => {
      const t = createTranslator(locale);
      mockedGetReadiness.mockResolvedValue({ ...readinessWith("ai_tutor", reason === "access_missing" ? "not_configured" : reason),
        tutor: { revision: 3, can_request: false, reason, action } });
      const Target = () => <output data-testid="target">{useLocation().hash}</output>;
      renderWithProviders(<><AppFrame /><Target /></>, { locale, initialEntries: [path],
        appState: { preferences: { feedbackMode: "openrouter" } } });
      expect(await screen.findByText(t(detail))).toBeVisible();
      fireEvent.click(screen.getByRole(path === "/" ? "button" : "link", { name: t(label) }));
      await waitFor(() => expect(screen.getByTestId("target")).toHaveTextContent("#runtime-setup-" + section));
    });

    it(`keeps the Home setup card and missing Tutor during a pending and failed recheck (${locale})`, async () => {
      const t = createTranslator(locale);
      mockedGetRuntime.mockResolvedValue({ configured: true, provider: "openrouter", model: "vendor/model",
        base_url: "https://openrouter.ai/api/v1", requires_api_key: true, has_api_key: false });
      mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
      const { queryClient } = renderWithProviders(<AppFrame />, { locale, initialEntries: ["/"],
        queryClient: new QueryClient({ defaultOptions: { queries: { retry: false } } }),
        appState: { microphoneStatus: "ready", microphoneSetupPassed: true, preferences: { feedbackMode: "openrouter" } } });
      await screen.findByTestId("home.missing_checks");
      const failCheck = startBlockedRecheck(queryClient);
      for (const phase of ["fetching", "idle"]) {
        if (phase === "idle") await failCheck();
        await waitFor(() => expect(queryClient.getQueryState(queryKeys.readiness)?.fetchStatus).toBe(phase));
        expect(screen.getByText(t("first_run.local_path_title"))).toBeVisible();
        expect(screen.getByTestId("home.missing_checks")).toHaveTextContent(t("runtime_setup.setup_guide_ai_title"));
        expect(screen.getByRole("progressbar", { name: t("home.practice_meter_label") })).toHaveAttribute("aria-valuenow", "80");
        expect(screen.queryByText(t("home.checks_all_ready"))).toBeNull();
      }
    });

    it.each(["test_failed", "credential_missing", "spending_limit"] as const)(
      `keeps the Speak return blocker and its Setup repair (${locale}, %s)`, async reason => {
        stubLocalCloudSettings();
        const t = createTranslator(locale);
        mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", reason));
        const { queryClient } = renderWithProviders(<AppFrame />, { locale,
          initialEntries: [{ pathname: "/runtime-setup", state: { returnTo: "/speak" } }],
          queryClient: new QueryClient({ defaultOptions: { queries: { retry: false } } }),
          appState: { preferences: { feedbackMode: "openrouter" } } });
        const next = await screen.findByTestId("primary_setup.continue");
        await waitFor(() => expect(next).toBeEnabled());
        const failCheck = startBlockedRecheck(queryClient);
        await waitFor(() => expect(next).toBeDisabled());
        const blocker = t("first_run.speak_return_body", { check: t("runtime_setup.setup_guide_ai_title") });
        expect(screen.getByText(blocker)).toBeVisible();
        await failCheck();
        await waitFor(() => expect(next).toBeEnabled());
        expect(screen.getByText(blocker)).toBeVisible();
        expect(next).toHaveTextContent(t("primary_setup.continue"));
        const limit = reason === "spending_limit";
        const repair = screen.getByTestId("runtime_setup.setup_guide.ai_tutor.action");
        expect(repair).toHaveTextContent(t(limit ? "tutor_access.review_limit" : "runtime_setup.setup_guide_connect_ai"));
        const section = document.getElementById(limit ? "runtime-setup-cloud" : "runtime-setup-connection")!;
        section.scrollIntoView = vi.fn();
        fireEvent.click(repair);
        await waitFor(() => expect(section.scrollIntoView).toHaveBeenCalled());
        fireEvent.click(next);
        expect(await screen.findByText(t("tutor_access.choice_title"))).toBeVisible();
      });

    it.each(["ready", "failed"])("keeps Continue accurate during a Tutor recheck (" + locale + ", %s)", async result => {
      stubLocalCloudSettings();
      const t = createTranslator(locale);
      const { queryClient, store } = renderWithProviders(<AppFrame />, { locale, initialEntries: ["/runtime-setup"],
        queryClient: new QueryClient({ defaultOptions: { queries: { retry: false } } }),
        appState: { preferences: { feedbackMode: "openrouter" } } });
      const next = await screen.findByTestId("primary_setup.continue");
      await waitFor(() => expect(next).toBeEnabled());
      let finish!: () => void;
      mockedGetReadiness.mockImplementationOnce(() => new Promise((resolve, reject) => {
        finish = () => result === "ready" ? resolve(readyReadiness) : reject(new Error("offline"));
      }));
      act(() => { void queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });
      const row = screen.getByTestId("runtime_setup.setup_guide.ai_tutor");
      await waitFor(() => expect(row).toHaveAttribute("data-status", "loading"));
      expect(next).toBeDisabled();
      fireEvent.click(next);
      expect(screen.queryByText(t("tutor_access.choice_title"))).toBeNull();
      await act(async () => finish());
      await waitFor(() => expect(next).toBeEnabled());
      if (result === "failed") {
        expect(row).toHaveAttribute("data-status", "unavailable");
        const retry = screen.getByTestId("runtime_setup.setup_guide.ai_tutor.action");
        expect(retry).toHaveTextContent(t("first_run.check_readiness"));
        expect(screen.getByText(t("tutor_access.practice_only"))).toBeVisible();
        expect(next).toHaveTextContent(t("first_run.check_again"));
        mockedGetReadiness.mockClear().mockRejectedValueOnce(new Error("offline"));
        await act(async () => { fireEvent.click(next); });
        expect(mockedGetReadiness).toHaveBeenCalledOnce();
        expect(screen.queryByText(t("tutor_access.choice_title"))).toBeNull();
        await waitFor(() => expect(retry).toBeEnabled());
        fireEvent.click(retry);
        await waitFor(() => expect(row).toHaveAttribute("data-status", "ready"));
      }
      fireEvent.click(next);
      expect(await screen.findByTestId("setup.speaker_id")).toBeVisible();
      expect(store.getState().preferences.feedbackMode).toBe("openrouter");
    });
  }

  it("recovers a previously passed local connection after readiness returns", async () => {
    stubLocalCloudSettings();
    const settings = {
      ui_locale: "en", whisper_model: "small", active_connection_id: "local-1", asr_provider: "local",
      connections: [{
        connection_id: "local-1", provider_key: "ollama", provider_choice: "ollama_local",
        provider_label: "Ollama local", label: "Local tutor", model: "llama3.2:3b",
        base_url: "http://localhost:11434", is_default: true, is_local: true,
        requires_api_key: false, has_api_key: false, secret_state: "absent",
        last_test_status: "passed", last_tested_at: "2026-04-30T12:00:00+00:00",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    } as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>;
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "ollama", model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1", requires_api_key: false, has_api_key: false });
    mockedGetRuntimeSettings.mockResolvedValue(settings);
    mockedPutRuntimeSettings.mockResolvedValue(settings);
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "local_service_unreachable"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { activeConnectionId: "local-1" } } });
    await openOtherWays();

    const save = await screen.findByTestId("runtime_connection.save_connection");
    fireEvent.click(save);
    expect(await screen.findByText("Saved, but not working yet. Test the connection to finish setting up the AI tutor.")).toBeVisible();
    expect(screen.getByTestId("runtime_setup.setup_guide.ai_tutor")).toHaveAttribute("data-status", "setup");

    mockedGetReadiness.mockResolvedValue(readyReadiness);
    fireEvent.click(screen.getByRole("button", { name: "Check again" }));
    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.ai_tutor")).toHaveAttribute("data-status", "ready"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.save_connection")).toBeEnabled());
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(await screen.findByText("Connection saved and set as active.")).toBeVisible();
    expect(screen.queryByText(/Saved, but not working yet/)).toBeNull();
    expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(2);
    expect(mockedPutRuntimeSettings.mock.calls[1][0]).not.toHaveProperty("last_test_status");
    expect(mockedPostRuntimeSettingsTestConnection.mock.calls.every(([request]) => request.discover_only)).toBe(true);
  });

  it("does not reuse handoff readiness when saving an untested Tutor", async () => {
    stubLocalCloudSettings();
    const settings = {
      ui_locale: "en", whisper_model: "small", active_connection_id: "local-1", asr_provider: "local",
      connections: [{
        connection_id: "local-1", provider_key: "ollama", provider_choice: "ollama_local",
        provider_label: "Ollama local", label: "Local tutor", model: "llama3.2:3b",
        base_url: "http://localhost:11434", is_default: true, is_local: true,
        requires_api_key: false, has_api_key: false, secret_state: "absent",
        last_test_status: "", last_tested_at: "", openrouter_http_referer: "",
        openrouter_app_title: "", provider_metadata: {},
      }],
    } as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>;
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "ollama", model: "llama3.2:3b",
      base_url: "http://localhost:11434/v1", requires_api_key: false, has_api_key: false });
    mockedGetRuntimeSettings.mockResolvedValue(settings);
    mockedPutRuntimeSettings.mockResolvedValue(settings);
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { activeConnectionId: "local-1", feedbackMode: "chatgpt_handoff" } } });
    await openOtherWays();
    fireEvent.click(await screen.findByTestId("runtime_connection.save_connection"));
    expect(await screen.findByText("Saved, but not working yet. Test the connection to finish setting up the AI tutor.")).toBeVisible();
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(screen.queryByText("Connection saved and set as active.")).toBeNull();
  });

  it("does not reuse a saved-key test after replacing that key and saving again", async () => {
    stubLocalCloudSettings();
    let connection = {
      connection_id: "cloud-1", provider_key: "openrouter", provider_choice: "openrouter",
      provider_label: "OpenRouter", label: "Cloud", model: "vendor/model:free",
      base_url: "https://openrouter.ai/api/v1", is_default: true, is_local: false,
      requires_api_key: true, has_api_key: true, secret_state: "present",
      last_test_status: "passed", last_tested_at: "2026-04-30T12:00:00+00:00",
      openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
    } as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>["connections"][number];
    const settings = () => ({ ui_locale: "en", whisper_model: "small", active_connection_id: "cloud-1",
      asr_provider: "local", connections: [connection] } as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>);
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "openrouter", model: connection.model,
      base_url: connection.base_url, requires_api_key: true, has_api_key: true });
    mockedGetRuntimeSettings.mockImplementation(async () => settings());
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({ provider: "openrouter",
      base_url: connection.base_url, service_base_url: "https://openrouter.ai/api", health_endpoint: "https://openrouter.ai/api/v1/models",
      discovered_models: [connection.model], tested_at: "2026-05-01T12:00:00+00:00", content_preview: "ok" });
    mockedPutRuntimeSettings.mockImplementation(async (request) => {
      connection = { ...connection, last_test_status: request.last_test_status ?? "",
        last_tested_at: request.last_tested_at ?? "" };
      return settings();
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { activeConnectionId: "cloud-1" } } });
    fireEvent.click(await screen.findByRole("button", { name: "Replace saved key" }));
    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent("succeeded"));
    fireEvent.change(screen.getByTestId("runtime_connection.api_key"), { target: { value: "key-b" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(1));
    expect(mockedPutRuntimeSettings.mock.calls[0][0].last_test_status).toBe("");
    await waitFor(() => expect(screen.queryByTestId("runtime_connection.api_key")).not.toBeInTheDocument());
    await waitFor(() => expect(screen.getByTestId("runtime_connection.save_connection")).toBeEnabled());
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(2));
    expect(mockedPutRuntimeSettings.mock.calls[1][0].last_test_status).not.toBe("passed");
  });

  it("blocks invalid OpenRouter referers before saving", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false,
      provider: "",
      model: "",
      base_url: "",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "",
      connections: [],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"],
      locale: "en",
    });
    await openOtherWays();

    expect(await screen.findByTestId("runtime_connection.form")).toBeVisible();
    fireEvent.change(screen.getByLabelText("OpenRouter HTTP-Referer"), {
      target: { value: "test-referer" },
    });

    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));

    expect(
      await screen.findByText(
        "OpenRouter HTTP-Referer must be a full URL starting with http:// or https://.",
      ),
    ).toBeVisible();
    expect(mockedPutRuntimeSettings).not.toHaveBeenCalled();
  });

  it("explains a refused local tutor plainly and never reports an untested save as working", async () => {
    stubLocalCloudSettings();
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "", requires_api_key: false, has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "", connections: [],
    });
    mockedPostRuntimeSettingsTestConnection.mockRejectedValue(new Error("Network error: [Errno 61] Connection refused"));
    mockedPutRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "conn-ollama",
      connections: [{
        connection_id: "conn-ollama", provider_key: "ollama", provider_choice: "ollama_local", provider_label: "Ollama local",
        label: "Ollama local", model: "qwen3.5:4b", base_url: "http://localhost:11434", is_default: true, is_local: true,
        requires_api_key: false, has_api_key: false, secret_state: "absent", last_test_status: "", last_tested_at: "",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    });

    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    await openOtherWays();
    const plain = "Ollama is not running. Open the Ollama app, then try again.";

    fireEvent.change(await screen.findByTestId("runtime_connection.provider"), { target: { value: "ollama_local" } });

    fireEvent.click(await screen.findByTestId("runtime_setup.detect_local_models"));
    const detection = await screen.findByTestId("runtime_connection.detected_models_status");
    await waitFor(() => expect(detection).toHaveTextContent(plain));
    expect(detection).toHaveAttribute("role", "alert");
    expect(screen.queryByText(/Errno 61/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent(plain));
    expect(screen.getByTestId("runtime_connection.form_status")).toHaveAttribute("role", "alert");

    fireEvent.change(screen.getByTestId("runtime_connection.model"), { target: { value: "" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent("Enter a model name before saving.");
    expect(mockedPutRuntimeSettings).not.toHaveBeenCalled();

    fireEvent.change(screen.getByTestId("runtime_connection.model"), { target: { value: "qwen3.5:4b" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({
      connection: expect.objectContaining({ provider_choice: "ollama_local", model: "qwen3.5:4b" }),
    })));
    expect(await screen.findByText("Saved, but not working yet. Test the connection to finish setting up the AI tutor.")).toBeVisible();
    expect(screen.queryByText("Connection saved and set as active.")).not.toBeInTheDocument();
  });

  it("keeps model discovery abort details out of the setup screen", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "", requires_api_key: false, has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "small", active_connection_id: "", connections: [],
    });
    let manualChecks = 0;
    mockedPostRuntimeSettingsTestConnection.mockImplementation((_request, options) => {
      if (!options?.timeoutMs && ++manualChecks === 1) {
        return Promise.reject(new DOMException("signal is aborted without reason", "AbortError"));
      }
      return Promise.resolve({
        provider: "ollama", base_url: "http://localhost:11434/v1", service_base_url: "http://localhost:11434",
        health_endpoint: "http://localhost:11434/api/tags", discovered_models: ["qwen3.5:4b"],
        tested_at: "", content_preview: "",
      });
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    await openOtherWays();
    fireEvent.change(await screen.findByTestId("runtime_connection.provider"), { target: { value: "ollama_local" } });
    fireEvent.click(await screen.findByTestId("runtime_setup.detect_local_models"));
    const detection = await screen.findByTestId("runtime_connection.detected_models_status");
    await waitFor(() => expect(detection).toHaveAttribute("role", "alert"));
    expect(detection).not.toHaveTextContent("signal is aborted without reason");
    expect(mockedPostRuntimeSettingsTestConnection).toHaveBeenCalledWith(expect.objectContaining({ discover_only: true }));
    fireEvent.click(screen.getByTestId("runtime_setup.detect_local_models"));
    expect(await screen.findByRole("combobox", { name: "Detected local models" })).toBeVisible();
  });

  it("does not pull an Ollama model while the saved address has unsaved edits", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "qwen3.5:4b", base_url: "http://127.0.0.1:11555/v1",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "small", active_connection_id: "conn-ollama",
      connections: [{
        connection_id: "conn-ollama", provider_key: "ollama", provider_choice: "ollama_local", provider_label: "Ollama local",
        label: "Ollama local", model: "qwen3.5:4b", base_url: "http://127.0.0.1:11555/v1", is_default: true,
        is_local: true, requires_api_key: false, has_api_key: false, secret_state: "absent", last_test_status: "",
        last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    const pull = await screen.findByRole("button", { name: "Download recommended Ollama model" });
    await waitFor(() => expect(pull).toBeEnabled());
    fireEvent.change(screen.getByTestId("runtime_connection.base_url"), { target: { value: "http://127.0.0.1:11556/v1" } });
    expect(pull).toBeDisabled();
    fireEvent.click(pull);
    expect(apiClient.postOllamaModelPull).not.toHaveBeenCalled();
    expect(screen.getByText("Save the Ollama connection below before downloading its model.")).toBeVisible();
  });

  it("keeps the saved recommended Ollama model available to pull after passive discovery", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "qwen3.5:4b", base_url: "http://127.0.0.1:11555/v1",
      requires_api_key: false, has_api_key: false,
    });
    const savedSettings: Awaited<ReturnType<typeof apiClient.getRuntimeSettings>> = {
      ui_locale: "en", whisper_model: "small", active_connection_id: "conn-ollama", asr_provider: "local",
      connections: [{
        connection_id: "conn-ollama", provider_key: "ollama", provider_choice: "ollama_local", provider_label: "Ollama local",
        label: "Ollama local", model: "qwen3.5:4b", base_url: "http://127.0.0.1:11555/v1", is_default: true,
        is_local: true, requires_api_key: false, has_api_key: false, secret_state: "absent", last_test_status: "",
        last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    };
    let finishSettings: (value: typeof savedSettings) => void = () => undefined;
    mockedGetRuntimeSettings.mockImplementationOnce(() => new Promise(resolve => { finishSettings = resolve; }))
      .mockResolvedValue(savedSettings);
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({
      provider: "ollama", base_url: "http://127.0.0.1:11555/v1", service_base_url: "http://127.0.0.1:11555",
      health_endpoint: "http://127.0.0.1:11555/api/tags", discovered_models: ["llama3.2:3b"],
      tested_at: "", content_preview: "",
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    await openOtherWays();
    await act(async () => finishSettings(savedSettings));
    await screen.findByRole("button", { name: "Download recommended Ollama model" });
    await waitFor(() => expect(mockedPostRuntimeSettingsTestConnection.mock.calls.some(([request]) => request.discover_only)).toBe(true));
    expect(await screen.findByText("Ollama is running.")).toBeVisible();
    expect(await screen.findByRole("combobox", { name: "Detected local models" })).toBeVisible();
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("qwen3.5:4b");
    await waitFor(() => expect(screen.getByTestId("runtime_connection.base_url")).toHaveValue("http://127.0.0.1:11555/v1"));
    await waitFor(() => expect(apiClient.getOllamaModelPullStatus).toHaveBeenCalled());
    await waitFor(() => expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeEnabled());
  });

  it("keeps Home in setup mode while the saved AI tutor is not reachable", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "qwen3.5:4b", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "local_service_unreachable"));
    mockedGetDiagnostics.mockResolvedValue({ items: [] });

    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en" });

    // Let the runtime and readiness requests settle before judging the hero, so a
    // configured runtime would already have switched Home to its practice hero.
    await waitFor(() => {
      expect(mockedGetRuntime).toHaveBeenCalled();
      expect(mockedGetReadiness).toHaveBeenCalled();
    });
    for (let tick = 0; tick < 5; tick += 1) {
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    }
    expect(screen.getByTestId("home.runtime_setup_button")).toBeVisible();
    expect(screen.getByRole("heading", { name: "Get ready to speak on this Mac" })).toBeVisible();
    expect(screen.queryByTestId("home.start_new")).not.toBeInTheDocument();
  });

  it("counts an empty-model test as passed for the model the service answered with", async () => {
    stubLocalCloudSettings();
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "", requires_api_key: false, has_api_key: false,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "", connections: [],
    });
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({
      provider: "lmstudio", base_url: "http://localhost:1234/v1", service_base_url: "http://localhost:1234",
      health_endpoint: "http://localhost:1234/v1/models", discovered_models: ["qwen2.5-3b-instruct", "qwen3.5:4b"],
      tested_at: "2026-12-08T10:00:00+00:00", content_preview: "ok",
    });
    mockedPutRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "conn-lms",
      connections: [{
        connection_id: "conn-lms", provider_key: "lmstudio", provider_choice: "lmstudio_local", provider_label: "LM Studio local",
        label: "LM Studio local", model: "qwen2.5-3b-instruct", base_url: "http://localhost:1234/v1", is_default: true, is_local: true,
        requires_api_key: false, has_api_key: false, secret_state: "absent", last_test_status: "", last_tested_at: "",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    });

    renderWithProviders(<AppFrame />, { initialEntries: ["/runtime-setup"], locale: "en" });
    await openOtherWays();
    await screen.findByTestId("runtime_connection.provider");
    fireEvent.change(screen.getByTestId("runtime_connection.provider"), { target: { value: "lmstudio_local" } });
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("");

    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.model")).toHaveValue("qwen2.5-3b-instruct"));

    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({
      connection: expect.objectContaining({ provider_choice: "lmstudio_local", model: "qwen2.5-3b-instruct" }),
    })));
    expect(await screen.findByText("Connection saved and set as active.")).toBeVisible();
    expect(screen.queryByText(/Saved, but not working yet/)).not.toBeInTheDocument();
  });

  it("keeps resuming a stored review available while the tutor is unreachable", async () => {
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "ollama", model: "qwen3.5:4b", base_url: "http://localhost:11434/v1",
      requires_api_key: false, has_api_key: false,
    });
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "local_service_unreachable", "unavailable"));
    mockedGetDiagnostics.mockResolvedValue({ items: [] });

    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", appState: {
      draft: {
        speakerId: "learner", learningLanguage: "en", learningLanguageLabel: "English", cefrLevel: "B2",
        themeId: "work-home-b2", themeLabel: "Working from home", taskFamily: "opinion_monologue",
        durationSec: 120, promptId: "work-home-b2", promptText: "Give your opinion on working from home.",
      },
      review: { reportId: "stored-report", transcript: "", scoreOverall: 3.5, band: "4", summary: "", payload: {} },
    } });

    await waitFor(() => {
      expect(mockedGetRuntime).toHaveBeenCalled();
      expect(mockedGetReadiness).toHaveBeenCalled();
    });
    for (let tick = 0; tick < 5; tick += 1) {
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    }
    const resume = screen.getByTestId("home.resume");
    expect(resume).toBeEnabled();
    fireEvent.click(resume);
    // The stored review opens without a working tutor.
    expect(await screen.findByTestId("review-route")).toBeInTheDocument();
  });

  it("lets a failed test of the active cloud connection beat its ready readiness check", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ settings: {
      version: 1, asr_provider: "local", asr_connection_id: "", asr_model: "whisper-large-v3",
      paid_fallback_enabled: false, fallback_connection_id: "", openrouter_modes: {},
      monthly_budget_usd: 5, max_output_tokens: 4096,
    }, spending: {
      spent_usd: 0, reserved_usd: 0, unresolved_requests: [],
    } }), { status: 200, headers: { "Content-Type": "application/json" } })));
    let savedCloud = {
      connection_id: "conn-cloud", provider_key: "openrouter", provider_choice: "openrouter", provider_label: "OpenRouter",
      label: "Cloud tutor", model: "google/gemini-3.1-pro-preview", base_url: "https://openrouter.ai/api/v1",
      is_default: true, is_local: false, requires_api_key: true, has_api_key: true, secret_state: "present" as const,
      last_test_status: "", last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
    };
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "openrouter", model: savedCloud.model, base_url: savedCloud.base_url,
      requires_api_key: true, has_api_key: true,
    });
    mockedGetRuntimeSettings.mockImplementation(async () => ({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "conn-cloud", connections: [savedCloud],
    }));
    mockedPostRuntimeSettingsTestConnection.mockRejectedValue(new Error("HTTP 401: invalid api key"));
    mockedPutRuntimeSettings.mockImplementation(async (request) => {
      savedCloud = { ...savedCloud,
        last_test_status: request.last_test_status ?? savedCloud.last_test_status,
        last_tested_at: request.last_tested_at ?? savedCloud.last_tested_at };
      return { ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "conn-cloud", connections: [savedCloud] };
    });

    const first = renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { activeConnectionId: "conn-cloud" } },
    });
    await openOtherWays();
    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.ai_tutor")).toHaveAttribute("data-status", "ready"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.custom_model")).toHaveValue(savedCloud.model));
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("__custom__");

    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status"))
      .toHaveTextContent("OpenRouter did not accept the API key. Check the key, then try again."));

    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(1));
    expect(mockedPutRuntimeSettings.mock.calls[0][0].last_test_status).toBe("failed");
    expect(await screen.findByText("Saved, but not working yet. Test the connection to finish setting up the AI tutor.")).toBeVisible();
    expect(screen.queryByText("Connection saved and set as active.")).not.toBeInTheDocument();
    expect(first.store.getState().preferences.activeConnectionId).toBe("conn-cloud");

    await waitFor(() => expect(screen.getByTestId("runtime_connection.save_connection")).toBeEnabled());
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(2));
    expect(mockedPutRuntimeSettings.mock.calls[1][0].last_test_status).toBe("failed");
    expect(screen.queryByText("Connection saved and set as active.")).toBeNull();
    expect(await screen.findByText("Saved, but not working yet. Test the connection to finish setting up the AI tutor.")).toBeVisible();

    first.unmount();
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/runtime-setup"], locale: "en",
      appState: { preferences: { activeConnectionId: "conn-cloud" } },
    });
    await openOtherWays();
    await waitFor(() => expect(screen.getByTestId("runtime_connection.custom_model")).toHaveValue(savedCloud.model));
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("__custom__");
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(3));
    expect(await screen.findByText("Saved, but not working yet. Test the connection to finish setting up the AI tutor.")).toBeVisible();
    expect(screen.queryByText("Connection saved and set as active.")).toBeNull();
  });

  it.each(["cloud", "readiness"] as const)("keeps a saved connection and returns to Settings when the %s check fails", async failure => {
    const saved = {
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "signed-in", connections: [{
        connection_id: "signed-in", provider_key: "openrouter", provider_choice: "openrouter",
        provider_label: "OpenRouter", label: "OpenRouter", model: "google/gemini-4-hydrogen",
        base_url: "https://openrouter.ai/api/v1", is_default: true, is_local: false,
        requires_api_key: true, has_api_key: true, secret_state: "present" as const,
        last_test_status: "passed", last_tested_at: "2026-12-26", openrouter_http_referer: "",
        openrouter_app_title: "", provider_metadata: {auth:"openrouter-pkce", persistent:true},
      }],
    };
    let afterSave = false;
    mockedGetRuntime.mockResolvedValue({ configured:true, provider:"openrouter", model:"google/gemini-4-hydrogen",
      base_url:"https://openrouter.ai/api/v1", requires_api_key:true, has_api_key:true });
    mockedGetRuntimeSettings.mockResolvedValue(saved);
    mockedPutRuntimeSettings.mockImplementation(async () => { afterSave = true; return saved; });
    mockedGetReadiness.mockImplementation(async () => {
      if (afterSave && failure === "readiness") throw new Error("readiness offline");
      return readyReadiness;
    });
    vi.stubGlobal("fetch", vi.fn(async () => {
      if (afterSave && failure === "cloud") throw new Error("cloud settings offline");
      return new Response(JSON.stringify({ settings: {
        version:1, asr_provider:"local", asr_connection_id:"", asr_model:"whisper-large-v3",
        openrouter_modes:{"signed-in":"paid"}, fallback_connection_id:"", paid_fallback_enabled:false,
        monthly_budget_usd:5, max_output_tokens:4096,
      }, spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]} }));
    }));
    renderWithProviders(<AppFrame />, {
      initialEntries: [{pathname:"/runtime-setup", state:{returnTo:"/settings", connectionId:"signed-in"}}],
      locale:"en", appState:{preferences:{activeConnectionId:"signed-in"}},
    });
    fireEvent.click(await screen.findByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledOnce());
    expect(await screen.findByRole("heading", {name:"Saved connections"}, {timeout: 5000})).toBeVisible();
    expect(screen.getByText("Connection saved, but Tutor readiness could not be checked. Open Setup and choose Check again.")).toBeVisible();
    expect(screen.queryByText("Connection could not be saved.")).not.toBeInTheDocument();
    expect(screen.getByTestId("settings.connection_id")).toHaveValue("signed-in");
  });

  it("keeps a tested non-default connection verified without changing the active connection", async () => {
    const active = {connection_id:"active", provider_key:"openrouter", provider_choice:"openrouter", provider_label:"OpenRouter",
      label:"Active", model:"vendor/active:free", base_url:"https://openrouter.ai/api/v1", is_default:true, is_local:false,
      requires_api_key:true, has_api_key:true, secret_state:"present" as const, last_test_status:"", last_tested_at:"",
      openrouter_http_referer:"", openrouter_app_title:"", provider_metadata:{}};
    const edited = {...active, connection_id:"edited", label:"Edited", model:"vendor/edited:free", is_default:false};
    const original = {ui_locale:"en", whisper_model:"large-v3-turbo", active_connection_id:"active", connections:[active,edited]};
    mockedGetRuntime.mockResolvedValue({configured:true, provider:"openrouter", model:active.model, base_url:active.base_url,
      requires_api_key:true, has_api_key:true});
    mockedGetRuntimeSettings.mockResolvedValue(original);
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "not_configured"));
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({provider:"openrouter", base_url:edited.base_url,
      service_base_url:"https://openrouter.ai/api", health_endpoint:"https://openrouter.ai/api/v1/models",
      discovered_models:[edited.model], tested_at:"2026-12-26T12:00:00Z", content_preview:"ok"});
    mockedPutRuntimeSettings.mockResolvedValue(original);
    const {store} = renderWithProviders(<AppFrame />, {initialEntries:[{pathname:"/runtime-setup",
      state:{returnTo:"/settings", connectionId:"edited"}}], locale:"en",
      appState:{preferences:{activeConnectionId:"active"}}});
    fireEvent.click(await screen.findByTestId("runtime_connection.test_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent("succeeded"));
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({ keep_active: true })));
    expect(mockedPostRuntimeSettingsSetDefault).not.toHaveBeenCalled();
    expect(await screen.findByRole("heading", {name:"Saved connections"}, {timeout:5000})).toBeVisible();
    expect(screen.queryByText("Saved, but not working yet. Test the connection to finish setting up the AI tutor.")).not.toBeInTheDocument();
    expect(screen.queryByText(/Tutor readiness could not be checked/)).not.toBeInTheDocument();
    expect(store.getState().preferences.activeConnectionId).toBe("active");
  });
});

