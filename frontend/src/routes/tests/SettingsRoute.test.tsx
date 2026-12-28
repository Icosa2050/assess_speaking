import "@testing-library/jest-dom/vitest";

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { QueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";

import { renderWithProviders } from "@/test/renderWithProviders";
import { createTranslator } from "@/lib/i18n";
import { useTutorChoice } from "@/lib/setup/useTutorStatus";
import { useTakeGuard } from "@/lib/setup/useTakeGuard";
import { queryKeys } from "@/lib/query/queryClient";
import { readyReadiness, readinessWith } from "@/test/readinessFixtures";
import * as capabilities from "@/lib/setup/tutorCapabilities";

vi.mock("@/lib/api/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/api/client")>(),
  apiClient: {
    getSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getResumeSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    createSupportBundle: vi.fn(),
    deleteRuntimeSettingsConnection: vi.fn(),
    retryKeyCleanup: vi.fn(),
    downloadSupportBundle: vi.fn(),
    getDiagnostics: vi.fn(),
    getReadiness: vi.fn().mockResolvedValue({ ready: true, checks: [
      "speech_recognition", "ai_tutor", "media_decoder", "storage",
    ].map(key => ({ key, state: "available", blocking: true, reason: "available", detail_args: {} })) }),
    getMaintenanceStorage: vi.fn(),
    getRuntime: vi.fn(),
    getRuntimeSettings: vi.fn(),
    getWhisperModelStatus: vi.fn(),
    postMaintenanceCleanup: vi.fn(),
    postRuntimeSettingsSetDefault: vi.fn(),
    postRuntimeSettingsTestConnection: vi.fn(),
    postWhisperModelDownload: vi.fn(),
    patchRuntimePreferences: vi.fn(),
    putRuntimeSettings: vi.fn(),
  },
}));

// Poll the Whisper download status quickly so download tests stay fast.
vi.mock("@/lib/query/queryClient", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/query/queryClient")>();
  return { ...actual, pollingIntervals: { ...actual.pollingIntervals, liveMs: 20 } };
});
vi.mock("@/lib/rehearsal/maintenance", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/rehearsal/maintenance")>(),
  journalRecoveryStatus: vi.fn().mockResolvedValue({transaction: null, archived: [], completed: []}),
}));
vi.mock("@/lib/rehearsal/storage", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/rehearsal/storage")>(),
  listArchivedRehearsals: vi.fn().mockResolvedValue([]),
}));

import { apiClient, ApiClientError } from "@/lib/api/client";
import { AppFrame } from "@/App";
import type {
  RuntimeSettingsConnection,
  RuntimeSettingsResponse,
} from "@/lib/api/types";

const mockedGetRuntime = vi.mocked(apiClient.getRuntime);
const mockedGetDiagnostics = vi.mocked(apiClient.getDiagnostics);
const mockedGetReadiness = vi.mocked(apiClient.getReadiness);
const mockedGetMaintenanceStorage = vi.mocked(apiClient.getMaintenanceStorage);
const mockedPostMaintenanceCleanup = vi.mocked(apiClient.postMaintenanceCleanup);
const mockedCreateSupportBundle = vi.mocked(apiClient.createSupportBundle);
const mockedDownloadSupportBundle = vi.mocked(apiClient.downloadSupportBundle);
const mockedGetRuntimeSettings = vi.mocked(apiClient.getRuntimeSettings);
const mockedGetWhisperModelStatus = vi.mocked(apiClient.getWhisperModelStatus);
const mockedPostWhisperModelDownload = vi.mocked(apiClient.postWhisperModelDownload);
const mockedPostRuntimeSettingsSetDefault = vi.mocked(apiClient.postRuntimeSettingsSetDefault);
const mockedPostRuntimeSettingsTestConnection = vi.mocked(apiClient.postRuntimeSettingsTestConnection);
const mockedPutRuntimeSettings = vi.mocked(apiClient.putRuntimeSettings);
const mockedPatchRuntimePreferences = vi.mocked(apiClient.patchRuntimePreferences);
const mockedDeleteRuntimeSettingsConnection = vi.mocked(apiClient.deleteRuntimeSettingsConnection);

const alphaConnection: RuntimeSettingsConnection = {
  connection_id: "conn-alpha",
  provider_key: "ollama",
  provider_choice: "ollama_local",
  provider_label: "Ollama local",
  label: "Alpha runtime",
  model: "llama3.2:3b",
  base_url: "http://localhost:11434",
  is_default: false,
  is_local: true,
  requires_api_key: false,
  has_api_key: false,
  secret_state: "absent",
  last_test_status: "",
  last_tested_at: "",
  openrouter_http_referer: "",
  openrouter_app_title: "",
  provider_metadata: {},
};

const bravoConnection: RuntimeSettingsConnection = {
  connection_id: "conn-bravo",
  provider_key: "openrouter",
  provider_choice: "openrouter",
  provider_label: "OpenRouter",
  label: "Bravo runtime",
  model: "gpt-4.1-mini",
  base_url: "https://openrouter.ai/api/v1",
  is_default: true,
  is_local: false,
  requires_api_key: true,
  has_api_key: true,
  secret_state: "present",
  last_test_status: "passed",
  last_tested_at: "2026-04-27T18:00:00Z",
  openrouter_http_referer: "https://example.test/app",
  openrouter_app_title: "Vostavo Desktop",
  provider_metadata: {
    http_referer: "https://example.test/app",
    app_title: "Vostavo Desktop",
  },
};

const runtimeSettings = (
  overrides: Partial<RuntimeSettingsResponse> = {},
): RuntimeSettingsResponse => ({
  ui_locale: "en",
  whisper_model: "large-v3-turbo",
  active_connection_id: "conn-bravo",
  connections: [alphaConnection, bravoConnection],
  ...overrides,
});

const createDeferred = <T,>() => {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
};

describe("Settings route", () => {
  afterEach(() => vi.unstubAllGlobals());
  beforeEach(() => {
    vi.clearAllMocks();
    mockedGetReadiness.mockResolvedValue(readyReadiness);
    const currentLocalStorage = window.localStorage as
      | Storage
      | {
          clear?: () => void;
          getItem?: (key: string) => string | null;
          removeItem?: (key: string) => void;
          setItem?: (key: string, value: string) => void;
        }
      | undefined;
    if (
      !currentLocalStorage ||
      typeof currentLocalStorage.getItem !== "function" ||
      typeof currentLocalStorage.setItem !== "function" ||
      typeof currentLocalStorage.removeItem !== "function" ||
      typeof currentLocalStorage.clear !== "function"
    ) {
      const storage = new Map<string, string>();
      Object.defineProperty(window, "localStorage", {
        configurable: true,
        value: {
          clear: () => {
            storage.clear();
          },
          getItem: (key: string) => storage.get(key) ?? null,
          key: (index: number) => Array.from(storage.keys())[index] ?? null,
          get length() { return storage.size; },
          removeItem: (key: string) => {
            storage.delete(key);
          },
          setItem: (key: string, value: string) => {
            storage.set(key, value);
          },
        },
      });
    }
    window.localStorage.clear();
    window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    Object.defineProperty(window.URL, "createObjectURL", {
      configurable: true,
      value: vi.fn(() => "blob:settings-test"),
    });
    Object.defineProperty(window.URL, "revokeObjectURL", {
      configurable: true,
      value: vi.fn(),
    });

    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: true,
    });
    mockedGetDiagnostics.mockResolvedValue({
      items: [],
    });
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings());
    mockedGetWhisperModelStatus.mockResolvedValue({
      model: "large-v3-turbo",
      repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
      cached: true,
      cached_path: "/tmp/whisper/large-v3-turbo",
      recommended: true,
      recommendation_reason: "Scoring baseline",
    });
  });

  it.each(["en", "it"] as const)("keeps recording ready after a failed Tutor recheck (%s)", async locale => {
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ ui_locale: locale }));
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale,
      queryClient: new QueryClient({ defaultOptions: { queries: { retry: false } } }),
      appState: { preferences: { feedbackMode: "openrouter" } } });
    await screen.findByTestId("settings.open_setup");
    await waitFor(() => expect(queryClient.getQueryData(queryKeys.readiness)).toEqual(readyReadiness));
    mockedGetReadiness.mockRejectedValueOnce(new Error("offline"));
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: queryKeys.readiness });
      await new Promise(resolve => setTimeout(resolve, 0)); // Flush the batched error notification.
    });
    expect(queryClient.getQueryState(queryKeys.readiness)?.status).toBe("error");
    expect(screen.queryByText(createTranslator(locale)("settings.needs_setup_info"))).toBeNull();
  });

  it("keeps provider fields in Setup while saved settings load", async () => {
    const pending = createDeferred<RuntimeSettingsResponse>();
    mockedGetRuntimeSettings.mockReturnValue(pending.promise);
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    expect(await screen.findByTestId("settings.open_setup")).toBeVisible();
    expect(screen.queryByTestId("runtime_connection.provider")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("settings.open_setup"));
    expect(screen.queryByTestId("runtime_connection.provider")).not.toBeInTheDocument();
    await act(async () => pending.resolve(runtimeSettings()));
    expect(await screen.findByTestId("runtime_connection.provider")).toHaveValue("openrouter");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Set up a provider" })).toHaveFocus());
  });

  it.each([
    ["available", "", false],
    ["not_configured", "", false],
    ["available", "failed", false],
    ["available", "", true],
  ] as const)("separates current readiness, test result and save notice on return (%s, %s, %s)", async (reason, testStatus, warned) => {
    const t = createTranslator("en");
    const connectionNotice = warned ? t("runtime_setup.save_untested") : undefined;
    const signedIn = {...bravoConnection, last_test_status:testStatus,
      provider_metadata:{auth:"openrouter-pkce"}};
    mockedGetRuntime.mockResolvedValue({configured:true, provider:"openrouter", model:signedIn.model,
      base_url:signedIn.base_url, requires_api_key:true, has_api_key:true});
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({connections:[signedIn]}));
    mockedGetReadiness.mockResolvedValue(reason === "available" ? readyReadiness : readinessWith("ai_tutor", reason));
    renderWithProviders(<AppFrame />, {initialEntries:[{pathname:"/settings",
      state:{fromSetup:true, focusConnectionId:"conn-bravo", connectionNotice}}], locale:"en",
      appState:{preferences:{feedbackMode:"openrouter"}}});
    await screen.findByRole("heading", {name:"Saved connections"});
    const result = t(testStatus === "failed" ? "settings.status_test_failed" : "settings.status_not_tested");
    expect(await screen.findByText(text => text.includes(result))).toBeVisible();
    expect(Boolean(screen.queryByText(t("runtime_setup.save_untested")))).toBe(warned);
    expect(Boolean(screen.queryByText(t("settings.needs_setup_info")))).toBe(reason !== "available");
  });

  it("shows a ready typed key without inventing a test result", async () => {
    const typed = { ...bravoConnection, last_test_status: "", last_tested_at: "", provider_metadata: {} };
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({connections:[typed]}));
    mockedGetReadiness.mockResolvedValue(readyReadiness);
    renderWithProviders(<AppFrame />, {initialEntries:[{pathname:"/settings",
      state:{fromSetup:true, focusConnectionId:"conn-bravo"}}], locale:"en",
      appState:{preferences:{feedbackMode:"openrouter"}}});
    await screen.findByRole("heading", {name:"Saved connections"});
    await waitFor(() => expect(screen.getByTestId("settings.connection_id")).toHaveValue("conn-bravo"));
    expect(await screen.findByText(text => text.includes(createTranslator("en")("settings.status_not_tested")))).toBeVisible();
    expect(screen.queryByText(createTranslator("en")("settings.needs_setup_info"))).toBeNull();
  });

  it.each([
    ["en", "untested"], ["it", "untested"], ["en", "renamed"], ["it", "renamed"], ["en", "passed"], ["it", "passed"],
    ["en", "replaced"], ["it", "replaced"],
  ] as const)(
    "requires a passing test for a typed key on both saves (%s, %s)", async (locale, scenario) => {
      const t = createTranslator(locale);
      const tested = scenario === "passed";
      const replaced = scenario === "replaced";
      const account = { ...bravoConnection, last_test_status: "", last_tested_at: "",
        provider_metadata: replaced ? { auth: "openrouter-pkce" } : bravoConnection.provider_metadata };
      const initial = runtimeSettings({ ui_locale: locale, tutor_revision: 1,
        connections: [replaced ? { ...account } : { ...account, has_api_key: false, secret_state: "missing" }] });
      mockedGetRuntimeSettings.mockResolvedValue(initial);
      mockedGetReadiness.mockResolvedValue(replaced ? readyReadiness : readinessWith("ai_tutor", "credential_missing"));
      vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings: {
        openrouter_modes: { "conn-bravo": "paid" }, paid_fallback_enabled: false,
      } })));
      const persist: typeof apiClient.putRuntimeSettings = async ({ connection, last_test_status, last_tested_at }) => {
        account.last_test_status = last_test_status ?? account.last_test_status;
        account.last_tested_at = last_tested_at ?? account.last_tested_at;
        if (replaced && connection.api_key) account.provider_metadata = { ...account.provider_metadata, needs_test: true };
        const revision = connection.label === account.label && !(replaced && account.last_test_status) ? 2 : 3;
        const saved = { ...initial, tutor_revision: revision, connections: [{ ...account, label: connection.label }] };
        mockedGetRuntimeSettings.mockResolvedValue(saved);
        mockedGetReadiness.mockResolvedValue({ ...readyReadiness,
          tutor: { revision, reason: "ready", action: "review_send", can_request: true } });
        return saved;
      };
      mockedPutRuntimeSettings.mockImplementationOnce(persist).mockImplementationOnce(persist);
      if (replaced) mockedPutRuntimeSettings.mockImplementationOnce(persist).mockImplementationOnce(persist);
      renderWithProviders(<AppFrame />, { locale, initialEntries: ["/runtime-setup#runtime-setup-connection"],
        appState: { preferences: { feedbackMode: "openrouter" } } });
      if (replaced) fireEvent.click(await screen.findByTestId("runtime_connection.replace_saved_key"));
      fireEvent.change(await screen.findByTestId("runtime_connection.api_key"), { target: { value: "fixture" } });
      const save = () => screen.getByTestId("runtime_connection.save_connection");
      const passTest = async () => {
        mockedPostRuntimeSettingsTestConnection.mockResolvedValueOnce({
          provider: "openrouter", base_url: account.base_url, service_base_url: account.base_url,
          health_endpoint: account.base_url + "/models", discovered_models: [account.model],
          tested_at: bravoConnection.last_tested_at, content_preview: "ok",
        });
        fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
        await waitFor(() => expect(save()).toBeEnabled());
      };
      if (tested) await passTest();
      const message = t(tested ? "runtime_setup.save_success" : "runtime_setup.save_untested");
      fireEvent.click(save());
      expect(await screen.findByText(message)).toBeVisible();
      await waitFor(() => expect(screen.queryByTestId("runtime_connection.api_key")).toBeNull());
      if (scenario === "renamed") fireEvent.change(screen.getByTestId("runtime_connection.connection_label"), { target: { value: "Renamed" } });
      fireEvent.click(save());
      await waitFor(() => expect(save()).toBeEnabled());
      expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(2);
      expect(Boolean(mockedPutRuntimeSettings.mock.calls[1][0].connection.api_key)).toBe(false);
      expect(mockedPutRuntimeSettings.mock.calls[1][0].connection.label).toBe(scenario === "renamed" ? "Renamed" : account.label);
      expect(mockedPostRuntimeSettingsTestConnection).toHaveBeenCalledTimes(tested ? 1 : 0);
      expect(screen.getByText(message)).toBeVisible();
      expect(screen.queryByText(t(tested ? "runtime_setup.save_untested" : "runtime_setup.save_success"))).toBeNull();
      if (replaced) {
        await passTest();
        fireEvent.click(save());
        expect(await screen.findByText(t("runtime_setup.save_success"))).toBeVisible();
        fireEvent.click(save());
        await waitFor(() => expect(save()).toBeEnabled());
        expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(4);
        expect(screen.getByText(t("runtime_setup.save_success"))).toBeVisible();
      }
    });

  const chatAccount = {...bravoConnection, connection_id:"chatgpt-account", provider_key:"chatgpt",
    provider_choice:"chatgpt", provider_label:"ChatGPT", label:"Connected account", model:"gpt-5.2",
    base_url:"https://chatgpt.com", last_test_status:"", last_tested_at:"",
    openrouter_http_referer:"", openrouter_app_title:"",
    provider_metadata:{auth:"chatgpt-plan", persistent:true,
      models:[{slug:"gpt-5.2", display_name:"GPT 5.2"}]}} as RuntimeSettingsConnection;

  it("locks key edits during a pending save and sends the next replacement", async () => {
    const settings = runtimeSettings({ connections: [bravoConnection] });
    mockedGetRuntimeSettings.mockResolvedValue(settings);
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings: {
      openrouter_modes: { "conn-bravo": "paid" }, paid_fallback_enabled: false,
    } })));
    const first = createDeferred<RuntimeSettingsResponse>();
    const second = createDeferred<RuntimeSettingsResponse>();
    mockedPutRuntimeSettings.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    renderWithProviders(<AppFrame />, { locale: "en", initialEntries: ["/runtime-setup#runtime-setup-connection"] });
    const field = (name: string) => screen.getByTestId("runtime_connection." + name);
    await screen.findByTestId("runtime_connection.replace_saved_key");
    fireEvent.click(field("save_connection"));
    expect(field("replace_saved_key")).toBeDisabled();
    expect(field("clear_saved_key")).toBeDisabled();
    await act(async () => first.resolve(settings));
    await waitFor(() => expect(field("replace_saved_key")).toBeEnabled());
    expect(field("clear_saved_key")).toBeEnabled();
    fireEvent.click(field("replace_saved_key"));
    expect(field("api_key")).toBeEnabled();
    fireEvent.change(field("api_key"), { target: { value: "fixture" } });
    fireEvent.click(field("save_connection"));
    expect(field("api_key")).toBeDisabled();
    expect(field("clear_saved_key")).toBeDisabled();
    expect(mockedPutRuntimeSettings.mock.calls.map(([request]) => Boolean(request.connection.api_key))).toEqual([false, true]);
    await act(async () => second.resolve(settings));
    await waitFor(() => expect(field("replace_saved_key")).toBeEnabled());
  });

  it.each([
    ["xai", "xai", "https://api.x.ai/v1", "fixture-grok", true],
    ["groq", "groq", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b", true],
    ["ollama_cloud", "ollama", "https://ollama.com/api", "fixture-cloud", false],
    ["ollama_local", "ollama", alphaConnection.base_url, alphaConnection.model, false],
  ] as const)("explains a keyless save for %s", async (provider_choice, provider_key, base_url, model, requires_api_key) => {
    const local = provider_choice === "ollama_local";
    const account: RuntimeSettingsConnection = { ...alphaConnection, provider_choice, provider_key, base_url, model,
      requires_api_key, is_local: local, is_default: true, secret_state: requires_api_key ? "missing" : "absent" };
    const settings = runtimeSettings({ active_connection_id: account.connection_id, connections: [account] });
    mockedGetRuntimeSettings.mockResolvedValue(settings);
    mockedGetReadiness.mockResolvedValue(local ? readyReadiness : readinessWith("ai_tutor", "credential_missing"));
    mockedPutRuntimeSettings.mockResolvedValueOnce(settings);
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings: { openrouter_modes: {}, paid_fallback_enabled: false } })));
    renderWithProviders(<AppFrame />, { locale: "en", initialEntries: ["/runtime-setup#runtime-setup-connection"] });
    fireEvent.click(await screen.findByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(screen.getByTestId("runtime_connection.save_connection")).toBeEnabled());
    expect(mockedPutRuntimeSettings.mock.calls[0][0].connection.provider_choice).toBe(provider_choice);
    expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent(
      createTranslator("en")(local ? "runtime_setup.save_untested" : "first_run.readiness_credential_missing"));
  });

  // Only ChatGPT's live model picker and ordinary Save are available for this account.
  const edits = ["unchanged", "label", "model", "referer", "title", "endpoint", "replace", "clear", "clear-then-type"];
  const evidenceCases = ["signed", "tested", "untested", "chatgpt"].flatMap(kind =>
    (kind === "chatgpt" ? ["unchanged", "model", "model-failed"] : edits).flatMap(edit =>
      (kind === "signed" || kind === "chatgpt" && edit === "model" ? ["en", "it"] as const : ["en"] as const)
        .map(locale => ({ kind, edit, locale }))));
  it.each(evidenceCases)("save evidence $kind / $edit ($locale)", async ({ kind, edit, locale }) => {
    const t = createTranslator(locale);
    const chat = kind === "chatgpt";
    const signed = kind === "signed";
    const missing = edit === "clear" || edit === "endpoint";
    const changed = !["unchanged", "label"].includes(edit);
    let account: RuntimeSettingsConnection = chat ? { ...chatAccount, provider_metadata: {
      ...chatAccount.provider_metadata, models: [{ slug: "gpt-5.2", display_name: "First" }, { slug: "second", display_name: "Second" }],
    } } : { ...bravoConnection, last_test_status: kind === "tested" ? "passed" : "",
      last_tested_at: kind === "tested" ? bravoConnection.last_tested_at : "",
      provider_metadata: signed ? { auth: "openrouter-pkce" } : {} };
    let revision = 1;
    const publish = () => {
      const current = runtimeSettings({ ui_locale: locale, tutor_revision: revision,
        active_connection_id: account.connection_id, connections: [account] });
      mockedGetRuntimeSettings.mockResolvedValue(current);
      mockedGetReadiness.mockResolvedValue(account.has_api_key ? { ...readyReadiness,
        tutor: { revision, reason: "ready", action: "review_send", can_request: true } }
        : readinessWith("ai_tutor", "credential_missing"));
      return current;
    };
    publish();
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      if (String(url).endsWith("/model")) {
        account = { ...account, model: "second" };
        revision++;
        publish();
      }
      return Response.json({ settings: { openrouter_modes: { "conn-bravo": "paid" }, paid_fallback_enabled: false } });
    }));
    const payloads: { typed: boolean; clear: boolean }[] = [];
    mockedPutRuntimeSettings.mockImplementation(async ({ connection, last_test_status, last_tested_at, clear_saved_secret }) => {
      const { api_key, ...fields } = connection;
      payloads.push({ typed: Boolean(api_key), clear: Boolean(clear_saved_secret) });
      const present = Boolean(api_key) || (!clear_saved_secret && account.has_api_key && fields.base_url === account.base_url);
      if ((payloads.length === 1 && !chat && edit !== "unchanged") || api_key || last_test_status) revision++;
      account = { ...account, ...fields, has_api_key: present, secret_state: present ? "present" : "missing",
        last_test_status: last_test_status ?? account.last_test_status, last_tested_at: last_tested_at ?? account.last_tested_at,
        provider_metadata: signed && changed ? { auth: "openrouter-pkce", needs_test: true } : account.provider_metadata };
      return publish();
    });
    renderWithProviders(<AppFrame />, { locale, initialEntries: ["/runtime-setup#runtime-setup-connection"],
      appState: { preferences: { feedbackMode: "openrouter" } } });
    const field = (name: string) => screen.getByTestId("runtime_connection." + name);
    const change = (name: string, value: string) => fireEvent.change(field(name), { target: { value } });
    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.ai_tutor")).toHaveAttribute("data-status", "ready"));
    const region = chat ? within(await screen.findByRole("region", { name: "ChatGPT" })) : null;
    const saveButton = () => region?.getByRole("button", { name: t("settings.save") }) ?? field("save_connection");
    const testButton = () => region?.getByRole("button", { name: t("settings.test_connection") }) ?? field("test_connection");
    if (chat && changed) {
      const select = region!.getByRole("combobox");
      fireEvent.change(select, { target: { value: "second" } });
      await waitFor(() => expect(select).toHaveValue("second"));
      await waitFor(() => expect(saveButton()).toBeEnabled());
      if (edit === "model-failed") {
        mockedPostRuntimeSettingsTestConnection.mockRejectedValueOnce(new Error("offline"));
        fireEvent.click(testButton());
        await waitFor(() => expect(saveButton()).toBeEnabled());
      }
    }
    if (!chat && edit === "model") change("custom_model", "vendor/changed");
    if (edit === "label") change("connection_label", "Renamed");
    if (edit === "referer") change("openrouter_http_referer", "https://example.test/other");
    if (edit === "title") change("openrouter_app_title", "Other title");
    if (edit === "endpoint") change("base_url", "https://example.test/api/v1");
    const replace = edit === "replace" || edit === "clear-then-type";
    if (replace) fireEvent.click(field("replace_saved_key"));
    if (edit.startsWith("clear")) {
      fireEvent.click(field("clear_saved_key"));
      fireEvent.click(field("clear_saved_key_confirm"));
    }
    if (replace) change("api_key", "fixture");
    const save = async (message: string) => {
      const count = payloads.length;
      fireEvent.click(saveButton());
      await waitFor(() => expect(saveButton()).toBeEnabled());
      expect(payloads).toHaveLength(count + 1);
      const status = region?.getByRole("status") ?? field("form_status");
      expect.soft(status.textContent).toBe(t(message));
    };
    const works = chat ? edit !== "model-failed" : !changed && (signed || kind === "tested");
    const message = missing ? "first_run.readiness_credential_missing"
      : works ? "runtime_setup.save_success" : "runtime_setup.save_untested";
    await save(message);
    await save(message);
    expect(payloads).toEqual([{ typed: replace, clear: edit === "clear" }, { typed: false, clear: false }]);
    expect(account.has_api_key).toBe(!missing);
    if (missing) {
      change("api_key", "fixture");
      await save("runtime_setup.save_untested");
    }
    mockedPostRuntimeSettingsTestConnection.mockResolvedValueOnce({
      provider: account.provider_key, base_url: account.base_url, service_base_url: account.base_url,
      health_endpoint: account.base_url + "/models", discovered_models: [account.model],
      tested_at: bravoConnection.last_tested_at, content_preview: "ok",
    });
    fireEvent.click(testButton());
    await waitFor(() => expect(saveButton()).toBeEnabled());
    await save("runtime_setup.save_success");
    expect(account.last_test_status).toBe("passed");
    expect(account.has_api_key).toBe(true);
    mockedPutRuntimeSettings.mockReset();
  });

  const saves = ["confirmed", "refetching", "retrying", "failed", "blocked"].flatMap(before =>
    ["unchanged", "renamed"].flatMap(edit => ["success", "failure", "blocked"].flatMap(after =>
      (edit === "renamed" ? ["openrouter"] : ["openrouter", "chatgpt"]).map(provider =>
        ({ before, edit, after, provider, locale: "en" as const })))));
  it.each([...saves,
    ...(["en", "it"] as const).map(locale => ({
      before: "confirmed", edit: "unchanged", after: "success", provider: "openrouter-pkce", locale,
    })),
    { before: "confirmed", edit: "unchanged", after: "success", provider: "chatgpt", locale: "it" as const },
    { before: "confirmed", edit: "unchanged", after: "other account", provider: "chatgpt", locale: "en" as const },
    { before: "failed", edit: "renamed", after: "success", provider: "openrouter", locale: "it" as const }])(
    "verifies $provider $edit after $before then $after ($locale)", async ({ before, edit, after, provider, locale }) => {
      const t = createTranslator(locale);
      const chat = provider === "chatgpt";
      const account = chat ? chatAccount : provider === "openrouter-pkce"
        ? { ...bravoConnection, last_test_status: "", last_tested_at: "",
            provider_metadata: { ...bravoConnection.provider_metadata, auth: provider } } : bravoConnection;
      const settings = runtimeSettings({ ui_locale: locale, active_connection_id: account.connection_id,
        connections: [account], tutor_revision: 3 });
      const ready = (revision: number) => ({ ...readyReadiness,
        tutor: { revision, reason: "ready", action: "review_send", can_request: true } as const });
      const blocked = readinessWith("ai_tutor", "model_unavailable");
      const cloud = vi.fn(async () => Response.json({ settings: {
        openrouter_modes: { "conn-bravo": "paid" }, paid_fallback_enabled: false,
      } }));
      vi.stubGlobal("fetch", cloud);
      mockedGetRuntimeSettings.mockResolvedValue(settings);
      mockedGetReadiness.mockResolvedValue(before === "blocked" ? blocked : ready(3));
      mockedPutRuntimeSettings.mockImplementationOnce(async ({ connection }) => {
        const revision = edit === "renamed" ? 4 : 3;
        const saved = { ...settings, tutor_revision: revision, connections: [{ ...account, label: connection.label }] };
        mockedGetRuntimeSettings.mockResolvedValue(saved);
        if (after === "other account") {
          mockedGetRuntimeSettings.mockResolvedValue({ ...settings, tutor_revision: 4, active_connection_id: "other",
            connections: [account, { ...account, connection_id: "other" }] });
          mockedGetReadiness.mockResolvedValue(ready(4));
        } else if (after === "failure") mockedGetReadiness.mockRejectedValue(new Error("offline"));
        else mockedGetReadiness.mockResolvedValue(after === "blocked" ? blocked : ready(revision));
        return saved;
      });
      const { queryClient } = renderWithProviders(<AppFrame />, { locale,
        initialEntries: [{ pathname: "/runtime-setup", hash: "#runtime-setup-connection", state: { connectionId: account.connection_id } }],
        queryClient: new QueryClient({ defaultOptions: { queries: { retry: before === "retrying" ? 1 : false, retryDelay: 0 } } }),
        appState: { preferences: { feedbackMode: "openrouter" } } });
      const save = chat ? within(await screen.findByRole("region", { name: "ChatGPT" })).getByRole("button", { name: t("settings.save") })
        : await screen.findByTestId("runtime_connection.save_connection");
      if (edit === "renamed") fireEvent.change(screen.getByTestId("runtime_connection.connection_label"), { target: { value: "Renamed" } });
      const row = () => screen.getByTestId("runtime_setup.setup_guide.ai_tutor");
      await waitFor(() => expect(row()).toHaveAttribute("data-status", before === "blocked" ? "setup" : "ready"));
      const pending = createDeferred<typeof readyReadiness>();
      if (before === "failed") {
        mockedGetReadiness.mockRejectedValue(new Error("offline"));
        if (!chat) cloud.mockRejectedValueOnce(new Error("offline"));
        await act(async () => { await queryClient.invalidateQueries(); });
        await waitFor(() => expect(row()).toHaveAttribute("data-status", "unavailable"));
        if (!chat) expect(queryClient.getQueryState(["runtime", "cloud"])).toMatchObject({ status: "error", data: expect.anything() });
      } else if (before === "refetching" || before === "retrying") {
        if (before === "retrying") mockedGetReadiness.mockRejectedValueOnce(new Error("offline"));
        mockedGetReadiness.mockReturnValue(pending.promise);
        act(() => { void queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });
        await waitFor(() => expect(row()).toHaveAttribute("data-status", "loading"));
        if (before === "retrying") await waitFor(() => expect(queryClient.getQueryState(queryKeys.readiness)?.fetchFailureCount).toBe(1));
      }
      fireEvent.click(save);
      const verified = before !== "blocked" && after === "success";
      const message = verified ? "runtime_setup.save_success" : after === "failure" ? "runtime_setup.save_readiness_unavailable" : "runtime_setup.save_untested";
      await screen.findByText(t(message));
      if (verified) expect(screen.queryByText(t("runtime_setup.save_untested"))).toBeNull();
      expect(Boolean(screen.queryByText(t("runtime_setup.save_success")))).toBe(verified);
      expect(mockedPutRuntimeSettings.mock.calls[0][0].connection.label).toBe(edit === "renamed" ? "Renamed" : account.label);
      await act(async () => pending.resolve(ready(3)));
    });

  it.each(["unchanged", "failed", "cancelled", "access edited", "signed out", "old reply",
    "key replaced", "account switched", "model edited"] as const)(
    "rechecks a previously ready ChatGPT account saved during a pending check (%s)", async scenario => {
    const account = chatAccount;
    const settings = runtimeSettings({active_connection_id:"chatgpt-account", connections:[account], tutor_revision: 3});
    const ready = (revision: number) => ({ ...readyReadiness,
      tutor: { revision, reason: "ready", action: "review_send", can_request: true } as const });
    mockedGetReadiness.mockResolvedValue(ready(3));
    mockedGetRuntime.mockResolvedValue({configured:true, provider:"chatgpt", model:"gpt-5.2",
      base_url:"https://chatgpt.com", requires_api_key:true, has_api_key:true});
    mockedGetRuntimeSettings.mockResolvedValue(settings);
    mockedPutRuntimeSettings.mockImplementationOnce(async () => {
      const saved = scenario === "access edited" || scenario === "key replaced" ? { ...settings, tutor_revision: 4 } : settings;
      const newer = { ...settings, tutor_revision: 4 };
      mockedGetRuntimeSettings.mockResolvedValue(saved);
      if (scenario === "signed out") mockedGetRuntimeSettings.mockResolvedValue({ ...newer, active_connection_id: "", connections: [] });
      if (scenario === "account switched") mockedGetRuntimeSettings.mockResolvedValue({ ...newer, active_connection_id: "other",
        connections: [account, { ...account, connection_id: "other" }] });
      if (scenario === "model edited") mockedGetRuntimeSettings.mockResolvedValue({ ...newer, connections: [{ ...account, model: "another" }] });
      if (scenario === "failed") mockedGetReadiness.mockRejectedValue(new Error("offline"));
      else mockedGetReadiness.mockResolvedValue(ready(scenario === "old reply" ? 2 : saved.tutor_revision!));
      if (scenario === "cancelled") mockedGetReadiness.mockImplementationOnce(() => {
        queueMicrotask(() => void queryClient.cancelQueries({ queryKey: queryKeys.readiness }));
        return pending.promise;
      });
      return saved;
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}")));
    const {store, queryClient} = renderWithProviders(<AppFrame />, {initialEntries:[{pathname:"/settings",
      state:{fromSetup:true, focusConnectionId:"chatgpt-account"}}], locale:"en",
      appState:{preferences:{feedbackMode:"openrouter"}}});
    await screen.findByRole("heading", {name:"Saved connections"});
    await waitFor(() => expect(store.getState().preferences.activeConnectionId).toBe("chatgpt-account"));
    fireEvent.click(await screen.findByTestId("settings.connection_row_edit"));
    const panel = await screen.findByRole("region", {name:"ChatGPT"});
    const pending = createDeferred<typeof readyReadiness>();
    mockedGetReadiness.mockReturnValue(pending.promise);
    act(() => {
      // Another client replaced the key. Its presence is unchanged, only the revision moved.
      if (scenario === "key replaced") queryClient.setQueryData(["runtime", "settings"], { ...settings, tutor_revision: 4 });
      else void queryClient.invalidateQueries({ queryKey: queryKeys.readiness });
    });
    await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.ai_tutor")).toHaveAttribute("data-status", "loading"));
    fireEvent.click(within(panel).getByRole("button", {name:"Save settings"}));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledOnce());
    expect(mockedPutRuntimeSettings.mock.calls[0][0]).not.toHaveProperty("last_test_status");
    await screen.findByRole("heading", { name: "Saved connections" }, { timeout: 5000 });
    await act(async () => pending.resolve(ready(3)));
    expect(Boolean(screen.queryByText(/Saved, but not working yet|Tutor readiness could not be checked/))).toBe(scenario !== "unchanged");
  });

  it.each([["en", "paid"], ["it", "paid"], ["en", "free"], ["en", "late failure"]] as const)(
    "rechecks a renamed account at the saved revision (%s, %s)", async (locale, scenario) => {
      const t = createTranslator(locale);
      const settings = runtimeSettings({ ui_locale: locale, connections: [bravoConnection], tutor_revision: 3 });
      const ready = (revision: number) => ({ ...readyReadiness,
        tutor: { revision, reason: "ready", action: "review_send", can_request: true } as const });
      let access = "paid";
      const cloud = () => Response.json({ settings: {
        openrouter_modes: { "conn-bravo": access }, paid_fallback_enabled: false,
      } });
      const checking = createDeferred<void>();
      const reply = createDeferred<Response>();
      const fetchCloud = vi.fn(async () => cloud());
      vi.stubGlobal("fetch", fetchCloud);
      mockedGetRuntimeSettings.mockResolvedValue(settings);
      mockedGetReadiness.mockResolvedValue(ready(3));
      mockedPutRuntimeSettings.mockImplementationOnce(async ({ connection }) => {
        if (scenario === "free") access = "free";
        if (scenario === "late failure") {
          // Allow the invalidated query to refresh, then hold the save's access check.
          fetchCloud.mockResolvedValueOnce(cloud()).mockImplementationOnce(() => {
            checking.resolve();
            return reply.promise;
          });
        }
        const saved = { ...settings, tutor_revision: 4, connections: [{ ...bravoConnection, label: connection.label }] };
        mockedGetRuntimeSettings.mockResolvedValue(saved);
        mockedGetReadiness.mockResolvedValue(ready(4));
        return saved;
      });
      const { store, queryClient } = renderWithProviders(<AppFrame />, { locale,
        initialEntries: [{ pathname: "/runtime-setup", state: { returnTo: "/settings", connectionId: "conn-bravo" } }],
        queryClient: new QueryClient({ defaultOptions: { queries: { retry: false } } }),
        appState: { preferences: { feedbackMode: "openrouter" } } });
      fireEvent.change(await screen.findByTestId("runtime_connection.connection_label"), { target: { value: "Renamed" } });
      const pending = createDeferred<typeof readyReadiness>();
      mockedGetReadiness.mockReturnValue(pending.promise);
      act(() => { void queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });
      await waitFor(() => expect(screen.getByTestId("runtime_setup.setup_guide.ai_tutor")).toHaveAttribute("data-status", "loading"));
      fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
      if (scenario === "late failure") {
        await checking.promise;
        expect(queryClient.getQueryData(queryKeys.readiness)).toEqual(ready(4));
        mockedGetReadiness.mockRejectedValueOnce(new Error("offline"));
        await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });
        expect(queryClient.getQueryState(queryKeys.readiness)?.status).toBe("error");
        reply.resolve(cloud());
      }
      await screen.findByTestId("settings.connection_id");
      await act(async () => pending.resolve(ready(3)));
      expect(mockedPutRuntimeSettings.mock.calls[0][0].connection.label).toBe("Renamed");
      expect(mockedPutRuntimeSettings).toHaveBeenCalledOnce();
      expect(Boolean(screen.queryByText(t("runtime_setup.save_untested")))).toBe(scenario === "free");
      expect(Boolean(screen.queryByText(t("runtime_setup.save_readiness_unavailable")))).toBe(scenario === "late failure");
    });

  it("keeps the active typed key after cancelling an untested edit", async () => {
    const typed = {...bravoConnection, last_test_status:"", last_tested_at:"", provider_metadata:{}};
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({connections:[typed]}));
    renderWithProviders(<AppFrame />, {initialEntries:["/settings"], locale:"en",
      appState:{preferences:{feedbackMode:"openrouter"}}});
    fireEvent.click(await screen.findByTestId("settings.connection_row_edit"));
    fireEvent.click(await screen.findByTestId("runtime_setup.back_home"));
    await screen.findByRole("heading", {name:"Saved connections"});
    expect(screen.getByTestId("settings.connection_id")).toHaveValue("conn-bravo");
    expect(mockedPutRuntimeSettings).not.toHaveBeenCalled();
  });

  it("rebuilds a different active signed-in Tutor after a secondary save", async () => {
    const active = {...bravoConnection, last_test_status:"", provider_metadata:{auth:"openrouter-pkce"}};
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({connections:[active]}));
    mockedGetReadiness.mockResolvedValue(readyReadiness);
    const {store} = renderWithProviders(<AppFrame />, {initialEntries:[{pathname:"/settings",
      state:{fromSetup:true, focusConnectionId:"conn-old", connectionNotice:createTranslator("en")("runtime_setup.save_untested")}}], locale:"en",
      appState:{preferences:{feedbackMode:"openrouter"}}});
    await screen.findByRole("heading", {name:"Saved connections"});
    await waitFor(() => expect(screen.getByTestId("settings.connection_id")).toHaveValue(active.connection_id));
    expect(store.getState().preferences.activeConnectionId).toBe(active.connection_id);
  });

  it("does not apply an old failed save to a newly active connection", async () => {
    const old = {...bravoConnection, connection_id:"conn-old", label:"Old Tutor", is_default:true};
    const next = {...bravoConnection, is_default:false};
    const initial = runtimeSettings({active_connection_id:"conn-old", connections:[old,next]});
    const updated = runtimeSettings({active_connection_id:"conn-bravo", connections:[{...old,is_default:false},{...next,is_default:true}]});
    let activeChanged = false;
    mockedGetRuntimeSettings.mockImplementation(async () => activeChanged ? updated : initial);
    mockedGetReadiness.mockResolvedValue(readyReadiness);
    mockedPostRuntimeSettingsSetDefault.mockImplementation(async () => { activeChanged = true; return updated; });
    const {store} = renderWithProviders(<AppFrame />, {initialEntries:[{pathname:"/settings",
      state:{fromSetup:true, focusConnectionId:"conn-old", connectionNotice:createTranslator("en")("runtime_setup.save_untested")}}], locale:"en",
      appState:{preferences:{feedbackMode:"openrouter"}}});
    await screen.findByRole("heading", {name:"Saved connections"});
    await waitFor(() => expect(screen.getByTestId("settings.connection_id").querySelectorAll("option")).toHaveLength(2));
    fireEvent.change(screen.getByTestId("settings.connection_id"), {target:{value:"conn-bravo"}});
    expect(screen.getByTestId("settings.connection_id")).toHaveValue("conn-bravo");
    fireEvent.click(screen.getByTestId("settings.connection_row_set_default"));
    await waitFor(() => expect(store.getState().preferences.activeConnectionId).toBe("conn-bravo"));
    expect(screen.getByTestId("settings.connection_id")).toHaveValue("conn-bravo");
  });

  function missingKey(locale: "en" | "it", signedIn: boolean, others: RuntimeSettingsConnection[] = []) {
    const account: RuntimeSettingsConnection = {
      ...bravoConnection, has_api_key: false, secret_state: "missing",
      provider_metadata: signedIn ? { auth: "openrouter-pkce" } : {},
    };
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ ui_locale: locale, connections: [account, ...others] }));
    mockedGetRuntime.mockResolvedValue({ configured: true, base_url: account.base_url, model: account.model,
      provider: "openrouter", requires_api_key: true, has_api_key: false });
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "runtime_api_key", status: "error", title_key: "", detail_key: "", detail_args: {} },
    ] });
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings: {
      openrouter_modes: {}, asr_provider: "local", monthly_budget_usd: 5, paid_fallback_enabled: false,
    }, spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } })));
    return account;
  }

  it.each([
    ["en", true, "Your old key still works. Unlock your keychain and try again."],
    ["it", true, "La chiave precedente funziona ancora. Sblocca il portachiavi e riprova."],
    ["en", false, "Your key wasn’t saved. Unlock your keychain and try again."],
    ["it", false, "La chiave non è stata salvata. Sblocca il portachiavi e riprova."],
  ] as const)("explains a failed key save in the form (%s, existing key %s)", async (locale, existing, message) => {
    const account = existing ? bravoConnection : { ...bravoConnection, has_api_key: false, secret_state: "missing" as const };
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ ui_locale: locale, connections: [account] }));
    mockedPutRuntimeSettings.mockRejectedValueOnce(new ApiClientError(400, {
      code: "storage_error", detail: "Could not prepare secure storage.",
    }));
    renderWithProviders(<AppFrame />, { locale, initialEntries: ["/settings"] });
    fireEvent.click(await screen.findByTestId("settings.connection_row_edit"));
    fireEvent.change(await screen.findByTestId("runtime_connection.api_key"), { target: { value: "fixture" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledOnce());
    await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent(message));
  });

  it.each(["en", "it"] as const)("retries removal of an old key after account deletion (%s)", async locale => {
    const t = createTranslator(locale);
    const empty = runtimeSettings({ ui_locale: locale, connections: [], active_connection_id: "" });
    const pending = { ...empty, key_cleanup_pending: true };
    mockedGetRuntimeSettings.mockResolvedValue(pending);
    const retry = vi.mocked(apiClient.retryKeyCleanup).mockResolvedValueOnce(pending).mockResolvedValueOnce(empty);
    renderWithProviders(<AppFrame />, { locale, initialEntries: ["/settings"] });
    expect(await screen.findByText(t("settings.key_cleanup_pending"))).toBeVisible();
    const button = screen.getByRole("button", { name: t("settings.retry_key_cleanup") });
    fireEvent.click(button);
    await waitFor(() => expect(retry).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(button).toBeEnabled());
    mockedGetRuntimeSettings.mockResolvedValue(empty);
    fireEvent.click(button);
    await waitFor(() => expect(button).not.toBeInTheDocument());
    expect(retry).toHaveBeenCalledTimes(2);
  });

  it.each([
    ["en", "signed-in"], ["en", "typed-key"], ["it", "signed-in"], ["it", "typed-key"],
  ] as const)("keeps the %s Settings return path through %s missing-key diagnostics", async (locale, auth) => {
    const t = createTranslator(locale);
    const signedIn = auth === "signed-in";
    const account = missingKey(locale, signedIn);
    renderWithProviders(<AppFrame />, { locale, initialEntries: [{ pathname: "/settings", state: { from: "review" } }],
      appState: { draft: { learningLanguage: locale } } });
    fireEvent.click(await screen.findByTestId("settings.connection_row_edit"));
    fireEvent.click(await screen.findByText(t("runtime_setup.connection_diagnostics")));
    const repair = await screen.findByRole("link", {
      name: t(signedIn ? "tutor_access.setup_feedback" : "tutor_access.manual_key_action"),
    });
    repair.focus();
    fireEvent.click(repair);
    const target = signedIn ? "runtime-setup-cloud" : "runtime-setup-connection-heading";
    await waitFor(() => expect(document.getElementById(target)).toHaveFocus());
    fireEvent.click(screen.getByTestId("runtime_setup.back_home"));
    expect(await screen.findByTestId("settings.connection_id")).toHaveValue(account.connection_id);
    expect(document.getElementById("settings-connections-heading")).toHaveFocus();
    fireEvent.click(screen.getByTestId("settings.return"));
    expect(await screen.findByTestId("review-guard-missing-review")).toBeVisible();
  });

  for (const locale of ["en", "it"] as const) {
    it.each(["secondary", "add", "edited secondary", "edited add"])(`repairs only the active account from %s (${locale})`, async entry => {
      const t = createTranslator(locale);
      const secondary = { ...bravoConnection, connection_id: "second", label: "Healthy", is_default: false };
      const active = missingKey(locale, false, [secondary]);
      const updated = runtimeSettings({ ui_locale: locale, connections: [bravoConnection, secondary] });
      mockedPutRuntimeSettings.mockImplementationOnce(async () => {
        mockedGetRuntimeSettings.mockResolvedValue(updated);
        return updated;
      });
      renderWithProviders(<AppFrame />, { locale, initialEntries: [{ pathname: "/settings", state: { from: "review" } }],
        appState: { draft: { learningLanguage: locale } } });
      const adding = entry.endsWith("add");
      fireEvent.click(adding ? await screen.findByTestId("settings.open_setup") :
        await screen.findByRole("button", { name: t("settings.edit_connection_named", { name: secondary.label }) }));
      const label = await screen.findByTestId("runtime_connection.connection_label");
      expect(label).not.toHaveValue(active.label);
      const draftName = adding ? "New account" : secondary.label;
      if (entry === "secondary") {
        mockedPostRuntimeSettingsTestConnection.mockRejectedValueOnce(new Error("Secondary unavailable"));
        fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
        await waitFor(() => expect(screen.getByTestId("runtime_connection.form_status")).toHaveAttribute("role", "alert"));
      }
      if (entry.startsWith("edited")) {
        fireEvent.change(label, { target: { value: draftName + " draft" } });
      }
      fireEvent.click(await screen.findByText(t("runtime_setup.connection_diagnostics")));
      const link = await screen.findByRole("link", { name: t("tutor_access.manual_key_action") });
      fireEvent.click(link);
      if (entry.startsWith("edited")) {
        const dialog = await screen.findByRole("dialog");
        expect(dialog).toHaveTextContent(draftName);
        expect(dialog).toHaveTextContent(active.label);
        expect(within(dialog).getAllByRole("button").map(button => button.textContent)).toEqual([
          t("tutor_access.keep_editing"), t("tutor_access.discard_and_switch"),
        ]);
        expect(screen.getByTestId("local-confirm-cancel")).toHaveFocus();
        fireEvent.keyDown(dialog, { key: "Escape" });
        await waitFor(() => expect(link).toHaveFocus());
        expect(label).toHaveValue(draftName + " draft");
        fireEvent.click(link);
        fireEvent.click(await screen.findByTestId("local-confirm-cancel"));
        await waitFor(() => expect(link).toHaveFocus());
        expect(label).toHaveValue(draftName + " draft");
        expect(mockedPutRuntimeSettings).not.toHaveBeenCalled();
        fireEvent.click(link);
        fireEvent.click(await screen.findByTestId("local-confirm-accept"));
      }
      const target = await screen.findByDisplayValue(active.label);
      expect(target).toBeVisible();
      expect(screen.queryByTestId("runtime_connection.form_status")).toBeNull();
      await new Promise(requestAnimationFrame);
      expect(document.getElementById("runtime-setup-connection-heading")).toHaveFocus();
      expect(screen.getByTestId("runtime_connection.api_key")).toHaveValue("");
      fireEvent.change(screen.getByTestId("runtime_connection.api_key"), { target: { value: "fixture-repair" } });
      fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
      expect(await screen.findByTestId("settings.connection_id")).toHaveValue(active.connection_id);
      expect(mockedPutRuntimeSettings).toHaveBeenCalledTimes(1);
      expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({
        connection: expect.objectContaining({ connection_id: active.connection_id, label: active.label, api_key: "fixture-repair" }),
      }));
      expect(mockedPostRuntimeSettingsSetDefault).not.toHaveBeenCalled();
      fireEvent.click(screen.getByTestId("settings.return"));
      expect(await screen.findByTestId("review-guard-missing-review")).toBeVisible();
    });
  }

  it("focuses the active account form from missing-key help outside Settings", async () => {
    missingKey("en", false);
    renderWithProviders(<AppFrame />, { locale: "en", initialEntries: [{
      pathname: "/runtime-setup", hash: "#runtime-setup-connection", state: { returnTo: "/review" },
    }] });
    fireEvent.click(await screen.findByText(createTranslator("en")("runtime_setup.connection_diagnostics")));
    const link = await screen.findByRole("link", { name: "Enter a key in Connection details" });
    link.focus();
    fireEvent.click(link);
    await waitFor(() => expect(document.getElementById("runtime-setup-connection")).toHaveFocus());
    expect(screen.getByText(createTranslator("en")("tutor_access.return_review"))).toBeVisible();
  });

  it("focuses the requested model after loading the saved connection from Settings", async () => {
    renderWithProviders(<AppFrame />, { locale: "en", initialEntries: [{
      pathname: "/runtime-setup", hash: "#runtime-setup-model",
      state: { returnTo: "/settings", connectionId: "conn-alpha", settingsFrom: "review" },
    }] });
    expect(await screen.findByTestId("runtime_connection.model")).toHaveFocus();
    fireEvent.click(screen.getByTestId("runtime_setup.back_home"));
    expect(await screen.findByTestId("settings.connection_id")).toHaveValue("conn-alpha");
  });

  it("keeps the Settings editor through the old local Tutor notice", async () => {
    const disabled = vi.spyOn(capabilities, "LOCAL_TUTOR_ENABLED", "get").mockReturnValue(false);
    try {
      renderWithProviders(<AppFrame />, { locale: "en", initialEntries: ["/settings"] });
      fireEvent.click(await screen.findByTestId("settings.connection_row_edit"));
      await screen.findByTestId("runtime_connection.model");
      fireEvent.click(await screen.findByText(createTranslator("en")("primary_setup.cloud_tutor_option")));
      fireEvent.click(screen.getByTestId("runtime_setup.back_home"));
      expect(await screen.findByTestId("settings.connection_id")).toHaveValue("conn-bravo");
    } finally {
      disabled.mockRestore();
    }
  });

  it("keeps practice only through the Settings tab", async () => {
    mockedGetReadiness.mockResolvedValue({ ready: true, checks: readyReadiness.checks.map(check =>
      check.key === "ai_tutor" ? { ...check, state: "needs_setup", blocking: false, reason: "not_configured",
        detail_args: { provider: "chatgpt_handoff" } } : check) });
    const { store } = renderWithProviders(<AppFrame />, { locale: "en", initialEntries: ["/settings"],
      appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
    fireEvent.click(await screen.findByTestId("settings.open_setup"));
    await screen.findByTestId("runtime_connection.model");
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    await screen.findByTestId("settings.connection_id");
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(mockedPatchRuntimePreferences).not.toHaveBeenCalled();
  });

  it("offers a retry instead of a blank editor when a Review repair cannot load", async () => {
    mockedGetRuntimeSettings.mockRejectedValue(new Error("offline"));
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    renderWithProviders(<AppFrame />, { locale: "en", queryClient, initialEntries: [{ pathname: "/runtime-setup",
      hash: "#runtime-setup-connection", state: { returnTo: "/review", connectionId: "conn-alpha" } }] });
    const section = within(document.getElementById("runtime-setup-connection")!);
    await waitFor(() => expect(mockedGetRuntimeSettings).toHaveBeenCalled());
    expect(section.queryByTestId("runtime_connection.connection_label")).toBeNull();
    expect(await section.findByRole("alert")).toHaveTextContent("Could not load this connection");
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings());
    fireEvent.click(section.getByRole("button", { name: "Check again" }));
    expect(await section.findByDisplayValue(alphaConnection.label)).toBeVisible();
    expect(screen.getByText(createTranslator("en")("tutor_access.return_review"))).toBeVisible();
  });

  it("returns to the same connection and caller via the Settings tab", async () => {
    renderWithProviders(<AppFrame />, { locale: "en", initialEntries: [{ pathname: "/settings", state: { from: "review" } }] });
    fireEvent.click(await screen.findByRole("button", {
      name: createTranslator("en")("settings.edit_connection_named", { name: alphaConnection.label }),
    }));
    await screen.findByTestId("runtime_connection.model");
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    expect(await screen.findByTestId("settings.connection_id")).toHaveValue("conn-alpha");
    expect(document.getElementById("settings-connections-heading")).toHaveFocus();
    fireEvent.click(screen.getByTestId("settings.return"));
    expect(await screen.findByTestId("review-guard-missing-review")).toBeVisible();
  });

  it("keeps the secondary editor and focus when going Back within Setup", async () => {
    function HistoryBack() {
      const navigate = useNavigate();
      return <button onClick={() => navigate(-1)}>Browser Back</button>;
    }
    const t = createTranslator("en");
    renderWithProviders(<><HistoryBack /><AppFrame /></>, { locale: "en", initialEntries: ["/settings"] });
    fireEvent.click(await screen.findByRole("button", {
      name: t("settings.edit_connection_named", { name: alphaConnection.label }),
    }));
    fireEvent.click(await screen.findByRole("link", { name: t("home.runtime_setup_button") }));
    expect(await screen.findByTestId("runtime_connection.model")).toHaveValue(alphaConnection.model);
    fireEvent.click(screen.getByText("Browser Back"));
    expect(document.getElementById("runtime-setup-connection-heading")).toHaveFocus();
    fireEvent.click(screen.getByTestId("runtime_setup.back_home"));
    expect(await screen.findByTestId("settings.connection_id")).toHaveValue("conn-alpha");
  });

  it.each(["en", "it"] as const)("keeps %s Review and Speak return actions when reopening Setup", async locale => {
    const t = createTranslator(locale);
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ ui_locale: locale }));
    for (const returnTo of ["/review", "/speak"]) {
      const view = renderWithProviders(<AppFrame />, { locale,
        initialEntries: [{ pathname: "/runtime-setup", hash: "#runtime-setup-connection", state: { returnTo } }],
        appState: { draft: { learningLanguage: locale }, microphoneStatus: "ready", microphoneSetupPassed: true },
      });
      fireEvent.click(await screen.findByRole("link", { name: t("home.runtime_setup_button") }));
      const label = returnTo === "/review" ? "tutor_access.return_review" : "first_run.continue_to_speak_title";
      expect(await screen.findByText(t(label))).toBeVisible();
      view.unmount();
    }
  });

  it("saves the selected secondary connection after reopening Setup from the current step", async () => {
    const saved = runtimeSettings({ active_connection_id: "conn-alpha", connections: [
      { ...alphaConnection, is_default: true }, { ...bravoConnection, is_default: false },
    ] });
    mockedGetRuntimeSettings.mockResolvedValue(saved);
    mockedPutRuntimeSettings.mockResolvedValueOnce(saved);
    renderWithProviders(<AppFrame />, { locale: "en", initialEntries: ["/settings"] });
    fireEvent.click(await screen.findByRole("button", {
      name: createTranslator("en")("settings.edit_connection_named", { name: bravoConnection.label }),
    }));
    fireEvent.click(await screen.findByRole("link", { name: createTranslator("en")("home.runtime_setup_button") }));
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({
      connection: expect.objectContaining({ connection_id: "conn-bravo" }),
    })));
    expect(await screen.findByTestId("settings.connection_id")).toHaveValue("conn-bravo");
  });

  it("opens signed-in connection repair from Settings with the cloud controls visible", async () => {
    const signedIn = {...bravoConnection, model:"", last_test_status:"",
      provider_metadata:{auth:"openrouter-pkce"}};
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({connections:[signedIn]}));
    renderWithProviders(<AppFrame />, {initialEntries:["/settings"], locale:"en"});
    fireEvent.click(await screen.findByTestId("settings.connection_row_edit"));
    expect(await screen.findByRole("region", {name:"Cloud services"})).toBeVisible();
    const cloud = document.getElementById("runtime-setup-cloud");
    expect(cloud).toHaveFocus();
    expect(cloud?.closest("details")).toHaveAttribute("open");
  });

  it("returns to Settings after explicitly choosing an already ready Tutor", async () => {
    const signedIn = {...bravoConnection, provider_metadata:{auth:"openrouter-pkce"}};
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({connections:[signedIn], tutor_revision:7}));
    mockedPatchRuntimePreferences.mockResolvedValue({ui_locale:"en", whisper_model:"large-v3-turbo", tutor_intent:"tutor", tutor_revision:8});
    const {store} = renderWithProviders(<AppFrame />, {initialEntries:["/settings"], locale:"en",
      appState:{preferences:{feedbackMode:"chatgpt_handoff"}}});
    fireEvent.click(await screen.findByTestId("settings.connection_row_edit"));
    fireEvent.click(await screen.findByRole("button", {name:"Use my Tutor"}));
    expect(await screen.findByRole("heading", {name:"Saved connections"})).toBeVisible();
    expect(mockedPatchRuntimePreferences).toHaveBeenCalledWith({ tutor_intent: "tutor", expected_revision: 7 });
    expect(store.getState().preferences.feedbackMode).toBe("openrouter");
  });

  it("shows Whisper download progress, a localized failure, and a working retry", async () => {
    let attempt = 0;
    let server: "idle" | "running" | "failed" | "done" = "idle";
    let finishRunningJob = false;
    const base = { model: "large-v3-turbo", repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo", recommended: true, recommendation_reason: "",
      disk_available_bytes: 10_000_000_000, disk_download_bytes: 1_622_000_000, disk_required_bytes: 2_134_000_000 };
    const job = (status: "running" | "failed" | "completed") => ({
      status, stage: status === "running" ? "downloading" : status, downloaded_bytes: 400_000_000, total_bytes: 800_000_000,
      completed_files: 1, total_files: 4, progress: status === "completed" ? 1 : 0.5,
      error: status === "failed" ? { code: "runtime_error" as const, detail: "connection reset by peer" } : null,
      started_at: null, updated_at: null,
    });
    const currentStatus = () => {
      if (server === "running" && finishRunningJob) server = attempt === 1 ? "failed" : "done";
      if (server === "done") return { ...base, cached: true, cached_path: "/Users/tester/Library/Caches/Vostavo/whisper/snapshot", download: job("completed") };
      if (server === "running") return { ...base, cached: true, cached_path: "/tmp/whisper/partial", download: job("running") };
      return { ...base, cached: false, cached_path: "", download: server === "idle" ? null : job(server) };
    };
    mockedGetWhisperModelStatus.mockImplementation(async () => currentStatus());
    mockedPostWhisperModelDownload.mockImplementation(async () => {
      attempt += 1;
      server = "running";
      finishRunningJob = false;
      return currentStatus();
    });

    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    expect(await screen.findByText("The speech model needs a one-time 1.6 GB download.")).toBeVisible();
    expect(await screen.findByText(/Disk space: 10 GB free; 1.6 GB download needs 2.1 GB free/)).toBeVisible();
    expect(screen.queryByRole("combobox", { name: "Whisper model" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Download speech model (1.6 GB)" }));

    expect(await screen.findByRole("progressbar", { name: "Whisper model download progress" })).toHaveAttribute("value", "50");
    expect(screen.getByText("Downloading: 50% (400 MB of 800 MB).")).toBeVisible();
    expect(screen.getByText("Downloading the speech model…")).toBeVisible();
    expect(screen.queryByText(/ready at \/tmp\/whisper\/partial/i)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download speech model (1.6 GB)" })).toBeDisabled();

    finishRunningJob = true;
    expect(await screen.findByRole("alert")).toHaveTextContent("Speech model download failed. Check your connection and retry.");
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
    const retry = screen.getByRole("button", { name: "Retry download" });
    expect(retry).toBeEnabled();

    fireEvent.click(retry);
    await screen.findByRole("progressbar", { name: "Whisper model download progress" });
    finishRunningJob = true;
    expect(await screen.findByText("Whisper model is ready at ~/Library/Caches/Vostavo/whisper/snapshot.")).toBeVisible();
    expect(screen.queryByText(/tester/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download speech model (1.6 GB)" })).toBeDisabled();
    expect(mockedPostWhisperModelDownload).toHaveBeenCalledTimes(2);
    expect(mockedPostWhisperModelDownload).toHaveBeenCalledWith("large-v3-turbo");
  });

  it("shows release identity, licenses and provider privacy in Settings", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, text: async () => "VOSTAVO THIRD-PARTY NOTICES\nFFmpeg license" }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    expect(await screen.findByRole("heading", { name: "About Vostavo" })).toBeVisible();
    expect(screen.getByText("Version 0.1.0")).toBeVisible();
    const licenses = screen.getByRole("link", { name: "Third-party licenses" });
    expect(licenses).toHaveAttribute("href", "/THIRD_PARTY_NOTICES.txt");
    fireEvent.click(licenses);
    expect(await screen.findByText(/FFmpeg license/)).toBeVisible();
    expect(licenses).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText(/For provider processing, audio leaves the device only when you choose cloud transcription/)).toBeVisible();
  });

  it("shows load failure without exposing a Settings editor", async () => {
    mockedGetRuntimeSettings.mockRejectedValue(new Error("backend offline"));
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/settings"], locale: "en",
      queryClient: new QueryClient({ defaultOptions: { queries: { retry: false } } }),
    });
    expect(await screen.findByRole("alert")).toHaveTextContent("Saved settings could not be loaded");
    expect(screen.queryByTestId("runtime_connection.provider")).not.toBeInTheDocument();
    expect(screen.getByTestId("settings.open_setup")).toBeVisible();
  });

  it("opens a blank Setup editor and returns to Settings on cancel", async () => {
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({connections: [], active_connection_id: ""}));
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click(await screen.findByTestId("settings.open_setup"));
    expect(await screen.findByTestId("runtime_connection.provider")).toHaveValue("openrouter");
    fireEvent.click(screen.getByTestId("runtime_setup.back_home"));
    expect(await screen.findByTestId("settings.open_setup")).toBeVisible();
    expect(screen.queryByTestId("runtime_connection.provider")).not.toBeInTheDocument();
  });

  it("shows setup guidance when a saved connection is blocked by backend readiness", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    expect(await screen.findByText("Practice setup needs attention. Open Setup to resolve the failing check.")).toBeVisible();
  });

  it("returns to Review after opening Settings from the navigation", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/review"], locale: "en" });
    expect(await screen.findByTestId("review-guard-missing-review")).toBeVisible();
    fireEvent.click(screen.getByTestId("home.open_settings"));
    fireEvent.click(await screen.findByTestId("settings.return"));
    expect(await screen.findByTestId("review-guard-missing-review")).toBeVisible();
  });

  it("selects an active connection through Settings without changing practice only", async () => {
    const updated = runtimeSettings({active_connection_id: "conn-alpha", connections: [
      {...alphaConnection, is_default: true}, {...bravoConnection, is_default: false},
    ]});
    mockedGetRuntimeSettings.mockResolvedValueOnce(runtimeSettings()).mockResolvedValue(updated);
    mockedPostRuntimeSettingsSetDefault.mockResolvedValue(updated);
    const { store } = renderWithProviders(<AppFrame />, {initialEntries: ["/settings"], locale: "en",
      appState: { preferences: { feedbackMode: "chatgpt_handoff" } }});
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    await screen.findAllByText("Alpha runtime");
    fireEvent.change(screen.getByTestId("settings.connection_id"), {target: {value: "conn-alpha"}});
    expect(screen.getByTestId("settings.connection_row_set_default")).toHaveAccessibleName("Make default: Alpha runtime");
    fireEvent.click(screen.getByTestId("settings.connection_row_set_default"));
    await waitFor(() => expect(mockedPostRuntimeSettingsSetDefault).toHaveBeenCalledWith("conn-alpha"));
    await waitFor(() => expect(store.getState().preferences.activeConnectionId).toBe("conn-alpha"));
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(window.localStorage.getItem("vostavo.tutor.feedback-mode.v1")).not.toBe("openrouter");
    expect(screen.getByTestId("settings.connection_id")).toHaveValue("conn-alpha");
  });

  function Held() { useTakeGuard(false, true); return null; }

  it.each([
    ["idle", "en"], ["held", "en"], ["newer", "en"], ["newer", "it"],
    ["newer during refresh", "en"], ["newer during refresh", "it"],
  ] as const)("keeps the newest accepted access after failed settings reads (%s, %s)", async (scenario, locale) => {
    const t = createTranslator(locale);
    const newer = scenario.startsWith("newer");
    const key = ["runtime", "settings"];
    const account = { ...bravoConnection, provider_metadata: { auth: "openrouter-pkce" } };
    const initial = runtimeSettings({ ui_locale: locale, connections: [account], tutor_intent: "tutor", tutor_revision: 1 });
    mockedGetRuntimeSettings.mockResolvedValue(initial);
    mockedPatchRuntimePreferences.mockResolvedValue({ ...initial, tutor_intent: "local", tutor_revision: 2 });
    let finish!: () => void;
    const cloudModes: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      if (url.endsWith("/access")) {
        await new Promise<void>(resolve => { finish = resolve; });
        return Response.json({ ready: true, model: "updated", tutor_revision: 3, tutor_intent: "tutor" });
      }
      // The first cloud read can still reflect revision 3 while settings has already reached 4.
      const current = cloudModes.shift();
      return Response.json({ settings: { openrouter_modes: current ? { "conn-bravo": current } : {}, asr_provider: "local", monthly_budget_usd: 5,
        max_output_tokens: 4096, paid_fallback_enabled: false }, spending: { unresolved_requests: [] } });
    }));
    function Practice() {
      const choice = useTutorChoice(1);
      return <button onClick={() => choice.choose("local")}>Choose practice</button>;
    }
    const render = (held: boolean) => <><Practice />{held && <Held />}<AppFrame /></>;
    const { queryClient, store, rerender } = renderWithProviders(render(scenario === "held"), {
      initialEntries: ["/runtime-setup#runtime-setup-cloud"], locale,
    });
    const paid = await screen.findByText(t("tutor_access.use_paid"));
    mockedGetRuntimeSettings.mockRejectedValue(new Error("offline"));
    fireEvent.click(screen.getByText("Choose practice"));
    await waitFor(() => expect(queryClient.getQueryState(key)?.status).toBe("error"), { timeout: 3000 });
    await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff"));
    expect(queryClient.getQueryData(key)).toMatchObject({ tutor_revision: 2, acceptedChoice: true });
    fireEvent.click(paid);
    fireEvent.click(paid);
    await waitFor(() => expect(finish).toBeDefined());
    expect(vi.mocked(fetch).mock.calls.filter(([url]) => String(url).endsWith("/access"))).toHaveLength(1);
    const latest = { ...initial, tutor_intent: "local" as const, tutor_revision: 4 };
    if (scenario === "newer") act(() => { queryClient.setQueryData(key, latest); });
    if (scenario === "newer during refresh") mockedGetRuntimeSettings.mockResolvedValue(latest);
    if (scenario === "newer during refresh") cloudModes.push("paid");
    if (newer) cloudModes.push("free");
    await act(async () => finish());
    await waitFor(() => expect(queryClient.isFetching()).toBe(0), { timeout: 3000 });
    if (newer) {
      expect(await screen.findByText(t("tutor_access.choice_changed"))).toBeVisible();
      expect(screen.getByRole("combobox", { name: /Bravo runtime/ })).toHaveValue("free");
      expect(screen.queryByText(t("tutor_access.ready"))).toBeNull();
    }
    expect(store.getState().preferences.feedbackMode).toBe(scenario === "idle" ? "openrouter" : "chatgpt_handoff");
    expect(queryClient.getQueryData(key)).toMatchObject({ tutor_revision: newer ? 4 : 3, tutor_intent: newer ? "local" : "tutor" });
    if (scenario === "held") expect(screen.queryByText("Tutor feedback is ready.")).toBeNull();
    rerender(render(false));
    await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe(newer ? "chatgpt_handoff" : "openrouter"));
    if (scenario === "held") expect(await screen.findByText("Tutor feedback is ready.")).toBeVisible();
  });

  it.each(["/settings", "/runtime-setup"])("does not promise deferred feedback with a disabled local account on %s", async path => {
    const disabled = vi.spyOn(capabilities, "LOCAL_TUTOR_ENABLED", "get").mockReturnValue(false);
    try {
      mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ active_connection_id: alphaConnection.connection_id,
        tutor_revision: 7, tutor_intent: "tutor" }));
      const { store } = renderWithProviders(<><Held /><AppFrame /></>, { locale: "en", initialEntries: [path],
        appState: { preferences: { feedbackMode: "openrouter" } } });
      await screen.findByTestId(path === "/settings" ? "settings-feedback-mode" : "primary_setup.path");
      await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff"));
      expect(screen.queryByText(createTranslator("en")("tutor_access.tutor_after_take"))).toBeNull();
    } finally {
      disabled.mockRestore();
    }
  });

  for (const locale of ["en", "it"] as const) {
    it("does not offer the active Tutor while editing a secondary account (" + locale + ")", async () => {
      const t = createTranslator(locale);
      mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ tutor_revision: 7, tutor_intent: "local", ui_locale: locale }));
      mockedGetReadiness.mockResolvedValue({ ...readyReadiness,
        tutor: { revision: 7, can_request: true, reason: "ready", action: "review_send" } });
      const { queryClient } = renderWithProviders(<AppFrame />, { locale,
        initialEntries: [{ pathname: "/runtime-setup", hash: "#runtime-setup-connection",
          state: { connectionId: alphaConnection.connection_id, returnTo: "/settings" } }],
        appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
      expect(await screen.findByTestId("runtime_connection.connection_label")).toHaveValue(alphaConnection.label);
      await waitFor(() => expect(queryClient.getQueryState(queryKeys.readiness)?.status).toBe("success"));
      expect(screen.queryByText(t("settings.feedback_mode_use_tutor"))).toBeNull();
    });

    it.each((["/settings", "/runtime-setup"] as const).flatMap(path => [
      { path, reason: "test_failed", action: "test_connection", detail: "settings.status_test_failed" },
      { path, reason: "credential_missing", action: "edit_connection", detail: "first_run.readiness_credential_missing" },
    ] as const))("shows why a held Tutor choice is blocked on $path for $reason (" + locale + ")", async ({ path, reason, action, detail }) => {
      const t = createTranslator(locale);
      mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ tutor_revision: 7, tutor_intent: "tutor", ui_locale: locale }));
      mockedGetReadiness.mockImplementation(async (_, mode) => mode === "openrouter"
        ? { ...readinessWith("ai_tutor", reason), tutor: { revision: 7, can_request: false, reason, action } }
        : readyReadiness);
      renderWithProviders(<><Held /><AppFrame /></>, { locale,
        initialEntries: [path], appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
      await waitFor(() => expect(screen.getAllByRole("status").some(el => el.textContent === t(detail))).toBe(true));
      expect(screen.queryByText(t("tutor_access.tutor_after_take"))).toBeNull();
    });

    it.each(["/settings", "/runtime-setup"])("explains a deferred Tutor choice on %s (" + locale + ")", async path => {
      const t = createTranslator(locale);
      mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ tutor_revision: 7, tutor_intent: "local", ui_locale: locale }));
      mockedGetReadiness.mockResolvedValue({ ...readyReadiness,
        tutor: { revision: 7, can_request: true, reason: "ready", action: "review_send" } });
      mockedPatchRuntimePreferences.mockImplementationOnce(async () => {
        const accepted = runtimeSettings({ tutor_revision: 8, tutor_intent: "tutor", ui_locale: locale });
        mockedGetReadiness.mockResolvedValue({ ...readyReadiness,
          tutor: { revision: 8, can_request: true, reason: "ready", action: "review_send" } });
        mockedGetRuntimeSettings.mockResolvedValue(accepted);
        return accepted;
      });
      const { store, rerender } = renderWithProviders(<><Held /><AppFrame /></>, { locale,
        initialEntries: [path], appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
      const use = await screen.findByText(t("settings.feedback_mode_use_tutor"));
      await waitFor(() => expect(use).toBeEnabled());
      fireEvent.click(use);
      expect(await screen.findByText(t("tutor_access.tutor_after_take"))).toBeVisible();
      expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
      rerender(<>{null}<AppFrame /></>);
      await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("openrouter"));
      expect(screen.queryByText(t("tutor_access.tutor_after_take"))).toBeNull();
      expect(mockedPatchRuntimePreferences).toHaveBeenCalledOnce();
    });
  }

  it("shows and switches the feedback mode without changing the saved Tutor", async () => {
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ tutor_revision: 7 }));
    mockedPatchRuntimePreferences.mockResolvedValue({ui_locale:"en", whisper_model:"large-v3-turbo", tutor_intent:"tutor", tutor_revision:8});
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en",
      appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
    const mode = await screen.findByTestId("settings-feedback-mode");
    expect(within(mode).getByText("Current: Practice only (no Tutor feedback)")).toBeVisible();
    const useTutor = within(mode).getByTestId("settings-use-tutor");
    await waitFor(() => expect(useTutor).toBeEnabled());
    fireEvent.click(useTutor);
    await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("openrouter"));
    expect(mockedPatchRuntimePreferences).toHaveBeenCalledWith({ tutor_intent: "tutor", expected_revision: 7 });
    expect(within(mode).getByText("Current: Connected Tutor (OpenRouter)")).toBeVisible();
    expect(store.getState().preferences.activeConnectionId).toBe("conn-bravo");
    expect(within(mode).queryByTestId("settings-use-handoff")).not.toBeInTheDocument();
  });

  it.each([["en", 409], ["it", 409], ["en", 503], ["it", 503]] as const)(
    "waits for a deliberate retry after a rejected Tutor choice (%s, %i)", async (locale, responseStatus) => {
      const current = runtimeSettings({ ui_locale: locale, tutor_revision: 7, tutor_intent: "local" });
      mockedGetRuntimeSettings.mockResolvedValue(current);
      mockedPatchRuntimePreferences.mockImplementationOnce(async () => {
        mockedGetRuntimeSettings.mockResolvedValue({ ...current, tutor_revision: 8 });
        throw Object.assign(new Error("unavailable"), { responseStatus });
      }).mockImplementationOnce(async () => {
        mockedGetRuntimeSettings.mockResolvedValue({ ...current, tutor_revision: 9, tutor_intent: "tutor" });
        return { ui_locale: locale, whisper_model: current.whisper_model, tutor_intent: "tutor", tutor_revision: 9 };
      });
      const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale,
        appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
      const button = await screen.findByTestId("settings-use-tutor");
      await waitFor(() => expect(store.getState().preferences.activeConnectionId).toBe("conn-bravo"));
      fireEvent.click(button);
      await screen.findByText(createTranslator(locale)(responseStatus === 409 ? "tutor_access.choice_changed" : "tutor_access.choice_failed"));
      expect(mockedPatchRuntimePreferences).toHaveBeenCalledOnce();
      expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
      fireEvent.click(button);
      await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("openrouter"));
      expect(mockedPatchRuntimePreferences).toHaveBeenLastCalledWith({ tutor_intent: "tutor", expected_revision: responseStatus === 409 ? 8 : 7 });
    });


  it("shows how to set up a Tutor when only handoff is available", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: false, provider: "", model: "", base_url: "", requires_api_key: false, has_api_key: false });
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ active_connection_id: "", connections: [] }));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en",
      appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
    const mode = await screen.findByTestId("settings-feedback-mode");
    expect(within(mode).getByTestId("settings-use-tutor")).toBeDisabled();
    expect(within(mode).getByText("No Tutor connection is active. Set one up to use it for feedback.")).toBeVisible();
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(within(mode).getByRole("button", { name: "Set up a Tutor" })).toBeVisible();
  });

  it("surfaces active selection failures without changing the stored active connection", async () => {
    mockedPostRuntimeSettingsSetDefault.mockRejectedValue(new Error("backend offline"));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    await screen.findAllByText("Alpha runtime");
    fireEvent.change(screen.getByTestId("settings.connection_id"), { target: { value: "conn-alpha" } });
    fireEvent.click(screen.getByTestId("settings.connection_row_set_default"));
    expect(await screen.findByText("Default connection could not be changed: backend offline")).toBeVisible();
    expect(store.getState().preferences.activeConnectionId).not.toBe("conn-alpha");
  });

  it("refreshes credential diagnostics after selecting the local connection", async () => {
    let localActive = false;
    mockedGetReadiness.mockImplementation(async () => localActive ? readyReadiness : readinessWith("ai_tutor", "credential_missing"));
    const localSettings = runtimeSettings({ active_connection_id: "conn-alpha", connections: [
      { ...alphaConnection, is_default: true }, { ...bravoConnection, is_default: false },
    ] });
    const oldDiagnostics = { items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime_api_key", status: "error", title_key: "", detail_key: "", detail_args: {
        provider: "openrouter", model: "gpt-4.1-mini", base_url: "https://openrouter.ai/api/v1",
      } },
    ] };
    mockedGetRuntime.mockImplementation(async () => localActive
      ? { configured: true, provider: "ollama", model: "llama3.2:3b", base_url: "http://localhost:11434/v1", requires_api_key: false, has_api_key: false }
      : { configured: true, provider: "openrouter", model: "gpt-4.1-mini", base_url: "https://openrouter.ai/api/v1", requires_api_key: true, has_api_key: false });
    mockedGetRuntimeSettings.mockImplementation(async () => localActive ? localSettings : runtimeSettings());
    mockedGetDiagnostics.mockImplementation(async () => localActive
      ? { items: oldDiagnostics.items.filter((item) => item.key !== "runtime_api_key") }
      : oldDiagnostics);
    mockedPostRuntimeSettingsSetDefault.mockImplementation(async () => { localActive = true; return localSettings; });
    const queryClient = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: false } } });
    queryClient.setQueryData(queryKeys.diagnostics, oldDiagnostics);
    renderWithProviders(<AppFrame />, { initialEntries: [{ pathname: "/settings", state: { from: "home" } }], locale: "en", queryClient });
    await screen.findAllByText("Alpha runtime");
    fireEvent.change(screen.getByTestId("settings.connection_id"), { target: { value: "conn-alpha" } });
    fireEvent.click(screen.getByTestId("settings.connection_row_set_default"));
    await waitFor(() => expect(queryClient.getQueryState(queryKeys.diagnostics)?.isInvalidated).toBe(true));
    fireEvent.click(screen.getByTestId("settings.return"));
    fireEvent.click(await screen.findByTestId("home.setup_guide_button"));
    const tutor = await screen.findByTestId("runtime_setup.setup_guide.ai_tutor");
    await waitFor(() => expect(tutor).toHaveAttribute("data-status", "ready"));
  });

  it("activates an edited connection when there is no active account", async () => {
    const saved = runtimeSettings({ active_connection_id: "conn-alpha", connections: [{ ...alphaConnection, is_default: true }] });
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ active_connection_id: "", connections: [alphaConnection] }));
    mockedPutRuntimeSettings.mockImplementationOnce(async () => {
      mockedGetRuntimeSettings.mockResolvedValue(saved);
      return saved;
    });
    const { store } = renderWithProviders(<AppFrame />, { locale: "en", initialEntries: [{ pathname: "/runtime-setup",
      hash: "#runtime-setup-connection", state: { connectionId: "conn-alpha", returnTo: "/settings" } }] });
    await screen.findByDisplayValue(alphaConnection.label);
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledOnce());
    expect(mockedPutRuntimeSettings.mock.calls[0][0]).not.toHaveProperty("keep_active");
    await waitFor(() => expect(store.getState().preferences.activeConnectionId).toBe("conn-alpha"));
    expect(mockedPostRuntimeSettingsSetDefault).not.toHaveBeenCalled();
  });

  it("edits a chosen connection in Setup and returns to Settings after saving", async () => {
    const restored = runtimeSettings({connections: [{...alphaConnection, model: "new-local-model"}, bravoConnection]});
    mockedGetRuntimeSettings.mockResolvedValueOnce(runtimeSettings()).mockResolvedValue(restored);
    mockedPutRuntimeSettings.mockResolvedValue(restored);
    const { store } = renderWithProviders(<AppFrame />, {initialEntries: [{pathname: "/settings", state: {from: "home"}}], locale: "en"});
    const edit = await screen.findAllByTestId("settings.connection_row_edit");
    fireEvent.click(edit[1]);
    expect(await screen.findByTestId("runtime_connection.provider")).toHaveValue("ollama_local");
    await waitFor(() => expect(screen.getByRole("heading", {name: "Edit provider"})).toHaveFocus());
    fireEvent.change(screen.getByTestId("runtime_connection.model"), {target: {value: "new-local-model"}});
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({
      connection: expect.objectContaining({connection_id: "conn-alpha", model: "new-local-model"}),
    })));
    expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({ keep_active: true }));
    expect(mockedPostRuntimeSettingsSetDefault).not.toHaveBeenCalled();
    expect(store.getState().preferences.activeConnectionId).toBe("conn-bravo");
    await waitFor(() => expect(screen.getByTestId("settings.connection_id")).toHaveValue("conn-alpha"));
    await waitFor(() => expect(screen.getByRole("heading", {name: "Saved connections"})).toHaveFocus());
    expect(screen.queryByTestId("runtime_connection.provider")).not.toBeInTheDocument();
  });

  it("persists the successful test for the exact saved draft and shows it in Settings", async () => {
    const initial = runtimeSettings({ active_connection_id: "conn-alpha", connections: [
      { ...alphaConnection, is_default: true }, { ...bravoConnection, is_default: false },
    ] });
    const testedAt = "2026-04-30T12:00:00+00:00";
    const updated = runtimeSettings({ active_connection_id: "conn-alpha", connections: [
      { ...alphaConnection, is_default: true, last_test_status: "passed", last_tested_at: testedAt },
      { ...bravoConnection, is_default: false },
    ] });
    let saved = false;
    mockedGetRuntimeSettings.mockImplementation(async () => saved ? updated : initial);
    mockedPostRuntimeSettingsTestConnection.mockResolvedValue({
      provider: "ollama", base_url: "http://localhost:11434/v1",
      service_base_url: "http://localhost:11434", health_endpoint: "http://localhost:11434/api/tags",
      discovered_models: ["llama3.2:3b"], tested_at: testedAt, content_preview: "ok",
    });
    mockedPutRuntimeSettings.mockImplementation(async () => { saved = true; return updated; });
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click((await screen.findAllByTestId("settings.connection_row_edit"))[0]);
    fireEvent.click(await screen.findByTestId("runtime_connection.test_connection"));
    await screen.findByText(/Model llama3.2:3b responded/);
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({
      last_test_status: "passed", last_tested_at: testedAt,
      connection: expect.objectContaining({ connection_id: "conn-alpha", model: "llama3.2:3b" }),
    })));
    expect(await screen.findByText(/Ollama local.*Last test passed/)).toBeVisible();
    expect(screen.queryByText(/Not tested yet/)).not.toBeInTheDocument();
  });

  it("preserves the prior test result when an inactive connection is saved unchanged", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    const saved = runtimeSettings({ active_connection_id: "conn-alpha", connections: [
      { ...alphaConnection, is_default: true }, { ...bravoConnection, is_default: false },
    ] });
    mockedGetRuntimeSettings.mockResolvedValue(saved);
    mockedPutRuntimeSettings.mockResolvedValue(saved);
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click((await screen.findAllByTestId("settings.connection_row_edit"))[1]);
    expect(await screen.findByTestId("runtime_connection.model")).toHaveValue("__custom__");
    expect(screen.getByTestId("runtime_connection.custom_model")).toHaveValue("gpt-4.1-mini");
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalled());
    const request = mockedPutRuntimeSettings.mock.calls[0][0];
    expect(request).not.toHaveProperty("last_test_status");
    expect(request).not.toHaveProperty("last_tested_at");
  });

  it("clears stale test metadata when an edited connection changes its model", async () => {
    const saved = runtimeSettings({ active_connection_id: "conn-alpha", connections: [
      { ...alphaConnection, is_default: true }, { ...bravoConnection, is_default: false },
    ] });
    mockedGetRuntimeSettings.mockResolvedValue(saved);
    mockedPutRuntimeSettings.mockResolvedValue(saved);
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click((await screen.findAllByTestId("settings.connection_row_edit"))[1]);
    fireEvent.change(await screen.findByTestId("runtime_connection.model"), { target: { value: "google/gemini-4-hydrogen" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({
      last_test_status: "", last_tested_at: "",
    })));
  });

  it("does not undo a concurrent active account change while saving a secondary account", async () => {
    const changed = runtimeSettings({ active_connection_id: "conn-alpha", connections: [
      { ...alphaConnection, model: "new-local-model", is_default: true }, { ...bravoConnection, is_default: false },
    ] });
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings());
    mockedPutRuntimeSettings.mockImplementationOnce(async () => {
      mockedGetRuntimeSettings.mockResolvedValue(changed);
      return changed;
    });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click((await screen.findAllByTestId("settings.connection_row_edit"))[1]);
    fireEvent.change(await screen.findByTestId("runtime_connection.model"), { target: { value: "new-local-model" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    await waitFor(() => expect(screen.getByTestId("settings.connection_id")).toHaveValue("conn-alpha"));
    expect(mockedPutRuntimeSettings).toHaveBeenCalledWith(expect.objectContaining({ keep_active: true }));
    expect(store.getState().preferences.activeConnectionId).toBe("conn-alpha");
    expect(mockedPostRuntimeSettingsSetDefault).not.toHaveBeenCalled();
  });

  it("shows a session-only warning after returning from Setup", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ settings: {
      openrouter_modes: { "conn-bravo": "paid" }, paid_fallback_enabled: false,
    } }), { status: 200, headers: { "Content-Type": "application/json" } })));
    const sessionOnly = runtimeSettings({ connections: [alphaConnection, { ...bravoConnection, provider_metadata: { persistent: false } }] });
    mockedGetRuntimeSettings.mockResolvedValueOnce(runtimeSettings()).mockResolvedValue(sessionOnly);
    mockedPutRuntimeSettings.mockResolvedValue(sessionOnly);
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click((await screen.findAllByTestId("settings.connection_row_edit"))[0]);
    fireEvent.click(await screen.findByTestId("runtime_connection.save_connection"));
    expect(await screen.findByTestId("settings.connection_id")).toBeVisible();
    expect(screen.getAllByText(/credential is available for this session only/i)[0]).toBeVisible();
    expect(screen.queryByText("A saved key is already available for this connection.")).not.toBeInTheDocument();
  });

  it("keeps a failed provider save in Setup with its error", async () => {
    mockedPutRuntimeSettings.mockRejectedValue(new Error("disk full"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click((await screen.findAllByTestId("settings.connection_row_edit"))[0]);
    fireEvent.click(await screen.findByTestId("runtime_connection.save_connection"));
    expect(await screen.findByText(/disk full/)).toBeVisible();
    expect(screen.getByTestId("runtime_connection.provider")).toBeVisible();
    expect(screen.queryByTestId("settings.connection_id")).not.toBeInTheDocument();
  });

  it("requires confirmation before removing a connection", async () => {
    mockedDeleteRuntimeSettingsConnection.mockResolvedValue(runtimeSettings({
      active_connection_id: "conn-alpha", connections: [{...alphaConnection, is_default: true}],
    }));
    renderWithProviders(<AppFrame />, {initialEntries: ["/settings"], locale: "en"});
    const remove = await screen.findAllByTestId("settings.connection_row_delete");
    expect(remove[0]).toHaveAccessibleName("Delete Bravo runtime");
    fireEvent.click(remove[0]);
    expect(mockedDeleteRuntimeSettingsConnection).not.toHaveBeenCalled();
    const dialog = screen.getByRole("dialog");
    expect(dialog).toHaveAttribute("open");
    expect(remove[0]).toHaveAttribute("data-connection-id", "conn-bravo");
    expect(within(dialog).getByText(/Delete Bravo runtime/)).toBeVisible();
    expect(screen.getByTestId("settings.connection_row_delete_confirm")).toHaveAccessibleName("Delete Bravo runtime (confirm)");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(remove[0]).toHaveFocus());
    fireEvent.click(remove[0]);
    fireEvent.click(screen.getByTestId("settings.connection_row_delete_confirm"));
    await waitFor(() => expect(mockedDeleteRuntimeSettingsConnection).toHaveBeenCalledWith("conn-bravo"));
  });

  it("closes removal confirmation when its connection disappears", async () => {
    let exists = true;
    mockedGetRuntimeSettings.mockImplementation(async () => exists ? runtimeSettings() : runtimeSettings({
      active_connection_id: "conn-alpha", connections: [{ ...alphaConnection, is_default: true }],
    }));
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click((await screen.findAllByTestId("settings.connection_row_delete"))[0]);
    expect(screen.getByRole("dialog")).toBeVisible();
    exists = false;
    await act(async () => { await queryClient.invalidateQueries({ queryKey: ["runtime", "settings"] }); });
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(screen.getByRole("heading", { name: "Saved connections" })).toHaveFocus());
  });

  it("reports deletion failures and keeps the connection selected", async () => {
    mockedDeleteRuntimeSettingsConnection.mockRejectedValue(new Error("locked"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    fireEvent.click((await screen.findAllByTestId("settings.connection_row_delete"))[0]);
    fireEvent.click(screen.getByTestId("settings.connection_row_delete_confirm"));
    expect(await screen.findByText("Connection could not be deleted: locked")).toBeVisible();
    expect(screen.getByTestId("settings.connection_id")).toHaveValue("conn-bravo");
    expect(screen.getAllByText("Bravo runtime")).toHaveLength(2);
  });

  it("saves preferences before a provider is configured", async () => {
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ connections: [], active_connection_id: "" }));
    mockedPatchRuntimePreferences.mockResolvedValue({ ui_locale: "it", whisper_model: "large-v3-turbo" });
    renderWithProviders(<AppFrame />, { initialEntries: ["/settings"], locale: "en" });
    const save = await screen.findByTestId("settings.save_preferences");
    await waitFor(() => expect(save).toBeEnabled());
    fireEvent.change(screen.getByTestId("settings.ui_locale"), { target: { value: "it" } });
    fireEvent.click(save);
    await waitFor(() => expect(mockedPatchRuntimePreferences).toHaveBeenCalledWith({ ui_locale: "it" }));
    expect(await screen.findByText("Impostazioni salvate.")).toBeVisible();
    expect(screen.queryByText("Settings saved.")).not.toBeInTheDocument();
    expect(mockedPutRuntimeSettings).not.toHaveBeenCalled();
  });

  it("keeps UI language and appearance in Settings", async () => {
    mockedPatchRuntimePreferences.mockResolvedValue({ui_locale: "de", whisper_model: "large-v3-turbo"});
    const { store } = renderWithProviders(<AppFrame />, {initialEntries: ["/settings"], locale: "en"});
    await screen.findAllByText("Bravo runtime");
    const localeField = screen.getByTestId("settings.ui_locale");
    expect([...localeField.querySelectorAll("option")].map(option => option.textContent)).toEqual([
      "English", "Deutsch", "Español", "Français", "Italiano",
    ]);
    fireEvent.change(localeField, {target: {value: "de"}});
    fireEvent.click(screen.getByRole("button", {name: "Save preferences"}));
    await waitFor(() => expect(mockedPatchRuntimePreferences).toHaveBeenCalledWith({ui_locale: "de"}));
    await waitFor(() => expect(store.getState().preferences.uiLocale).toBe("de"));
    fireEvent.change(screen.getByTestId("settings.appearance"), {target: {value: "dark"}});
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe("dark"));
  });

  it("previews the translated palette immediately and resets it independently", async () => {
    mockedGetRuntimeSettings.mockResolvedValue(runtimeSettings({ ui_locale: "de" }));
    renderWithProviders(<AppFrame />, {initialEntries: ["/settings"], locale: "de"});
    const picker = within(await screen.findByRole("group", {name: "Farbschema"}));
    expect(picker.getAllByRole("radio")).toHaveLength(5);
    const option = picker.getByRole("radio", {name: "Hoher Kontrast"});
    fireEvent.click(option);
    expect(option).toBeChecked();
    expect(document.documentElement.dataset.palette).toBe("contrast");
    fireEvent.click(picker.getByRole("button", {name: "Zurück zum Standard"}));
    expect(picker.getByRole("radio", {name: "Indigo"})).toBeChecked();
    expect(document.documentElement.dataset.palette).toBe("indigo");
  });

  it("uses the support endpoints for storage, cleanup, and support bundles", async () => {
    mockedGetMaintenanceStorage.mockResolvedValue({
      app_data_root: "/tmp/vostavo-app",
      cache_root: "/tmp/vostavo-cache",
      areas: {
        tmp: {
          path: "/tmp/vostavo-app/tmp",
          size_bytes: 2048,
          file_count: 3,
        },
      },
    });
    mockedPostMaintenanceCleanup
      .mockResolvedValueOnce({
        target: "all_safe",
        dry_run: true,
        deleted_file_count: 4,
        freed_bytes: 4096,
        warnings: [],
      })
      .mockResolvedValueOnce({
        target: "all_safe",
        dry_run: false,
        deleted_file_count: 2,
        freed_bytes: 1024,
        warnings: ["rotated logs skipped"],
      });
    mockedCreateSupportBundle.mockResolvedValue({
      bundle_id: "bundle-123",
      filename: "support-bundle.zip",
      size_bytes: 8192,
      expires_at: "2026-04-28T08:30:00Z",
    });
    mockedDownloadSupportBundle.mockResolvedValue(
      new Blob(["bundle"], { type: "application/zip" }),
    );

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/settings"],
      locale: "en",
    });

    expect(await screen.findByRole("heading", { name: "Troubleshooting and support" })).toBeVisible();

    fireEvent.click(screen.getByTestId("settings.support_refresh_storage"));
    expect(await screen.findByText("/tmp/vostavo-app/tmp")).toBeVisible();

    fireEvent.click(screen.getByTestId("settings.support_cleanup_preview"));
    expect(
      await screen.findByText("Files that can be removed: 4. Space to be freed: 4.0 KB."),
    ).toBeVisible();

    fireEvent.click(screen.getByTestId("settings.support_cleanup_run"));
    fireEvent.click(screen.getByTestId("settings.support_cleanup_run_confirm"));
    expect(
      await screen.findByText("Files removed: 2. Space freed: 1.0 KB."),
    ).toBeVisible();
    expect(screen.getByText("Support warning: rotated logs skipped")).toBeVisible();

    fireEvent.click(screen.getByLabelText("Include saved reports"));
    fireEvent.click(screen.getByLabelText("Include live runtime health check"));
    fireEvent.click(screen.getByTestId("settings.support_create_bundle"));

    await waitFor(() => {
      expect(mockedCreateSupportBundle).toHaveBeenCalledWith(
        expect.objectContaining({
          include_reports: true,
          include_recordings: false,
          include_runtime_health: true,
          include_uploads: false,
        }),
      );
    });
    expect(mockedDownloadSupportBundle).toHaveBeenCalledWith("bundle-123");
  });
});
