import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "@/lib/api/client";
import type { RuntimeSettingsConnection, TutorStatus } from "@/lib/api/types";
import { createQueryClient, queryKeys } from "@/lib/query/queryClient";
import { useTakeGuard } from "@/lib/setup/useTakeGuard";
import { createTranslator } from "@/lib/i18n";
import { renderWithProviders } from "@/test/renderWithProviders";
import { CloudSettingsPanel } from "./CloudSettingsPanel";
import { TutorAccessCard } from "./TutorAccessCard";

vi.mock("@/lib/navigation", () => ({ INTERNAL_V5: true }));
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });
const account: RuntimeSettingsConnection = {
  connection_id: "private", provider_key: "openrouter", provider_choice: "openrouter", provider_label: "OpenRouter",
  model: "custom/model", label: "School", is_default: true, is_local: false, requires_api_key: true, has_api_key: true,
  base_url: "https://openrouter.ai/api/v1", secret_state: "present", last_test_status: "", last_tested_at: "",
  openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: { auth: "openrouter-pkce" },
};

for (const locale of ["en", "it"] as const) {
  const t = createTranslator(locale);
  it.each(["expired", "failed", "cancelled", "start error"])("can reconnect after %s " + locale, async status => {
    vi.stubGlobal("fetch", vi.fn(async (url: string) => status === "start error" && url.endsWith("sign-in")
      ? Response.json({ detail: "raw failure" }, { status: 503 }) : Response.json(url.endsWith("sign-in")
      ? { attempt_id: "test", authorization_url: "https://example.invalid" }
      : url.endsWith("/test") ? { status, detail: "raw failure" } : {})));
    renderWithProviders(<CloudSettingsPanel locale={locale} connections={[]} />);
    const connect = screen.getByRole("button", { name: /^(Connect|Collega) OpenRouter$/ });
    fireEvent.click(connect);
    expect(await screen.findByText(t("tutor_access.login_" + (status === "start error" ? "failed" : status)))).toBeVisible();
    expect(connect).toBeEnabled();
    expect(screen.queryByRole("link")).toBeNull();
    expect(screen.queryByText("raw failure")).toBeNull();
  });

  it.each(["waiting", "connected", "expired", "cancelled"])("handles a browser launch failure while %s " + locale, async status => {
    let finishLaunch!: (response: Response) => void;
    const launch = new Promise<Response>(resolve => { finishLaunch = resolve; });
    const signedIn = vi.fn();
    let polls = 0;
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      if (url.endsWith("/sign-in")) return Response.json({ attempt_id: "test", authorization_url: "https://example.invalid" });
      if (url.endsWith("/open-browser")) return launch;
      if (url.endsWith("/test")) return Response.json({ status: ++polls === 1 ? status : "connected", connection_id: "private" });
      return Response.json({});
    }));
    renderWithProviders(<CloudSettingsPanel locale={locale} connections={[]} onSignedIn={signedIn} />);
    const connect = screen.getByRole("button", { name: /^(Connect|Collega) OpenRouter$/ });
    fireEvent.click(connect);
    const success = status === "waiting" || status === "connected";
    const result = t(success ? "tutor_access.signed_in" : "tutor_access.login_" + status);
    const link = locale === "it" ? "Continua nel browser" : "Continue in your browser";
    if (status === "waiting") await screen.findByRole("link", { name: link });
    else await screen.findByText(result);
    await act(async () => finishLaunch(Response.json({ detail: "raw failure" }, { status: 400 })));
    expect(screen.queryByText(t("tutor_access.login_failed"))).toBeNull();
    if (status === "waiting") {
      expect(screen.getByText(t("tutor_access.browser_not_open"))).toBeVisible();
      expect(screen.getByRole("link", { name: link })).toHaveAttribute("href", "https://example.invalid");
      expect(connect).toBeDisabled();
      await screen.findByText(result, {}, { timeout: 3000 });
      expect(polls).toBe(2);
    }
    expect(screen.getByText(result)).toBeVisible();
    expect(screen.queryByRole("link", { name: link })).toBeNull();
    expect(screen.queryByText(t("tutor_access.browser_not_open"))).toBeNull();
    if (success) expect(signedIn).toHaveBeenCalledWith("private", undefined);
    else expect(signedIn).not.toHaveBeenCalled();
  });

  it.each([
    ["credential_missing", "edit_connection", "tutor_access.setup_feedback", "connection", "openrouter"],
    ["credential_missing", "edit_connection", "tutor_access.setup_feedback", "connection", "ollama_cloud"],
    ["credential_missing", "sign_in", "tutor_access.setup_feedback", "connection", "chatgpt"],
    ["test_failed", "test_connection", "runtime_setup.test_connection", "connection", "managed"],
    ["credential_missing", "sign_in", "tutor_access.setup_feedback", "cloud", "managed"],
    ["access_missing", "choose_access", "tutor_access.setup_feedback", "cloud", "managed"],
    ["spending_limit", "review_limit", "tutor_access.review_limit", "cloud", "managed"],
    ["route_disabled", "keep_practising", "tutor_access.setup_feedback", "cloud", "ollama_local"],
    ["local_service_not_running", "check_again", "first_run.check_again", null, "ollama_local"],
  ] as const)("repairs %s for the active account %# " + locale, async (reason, action, label, section, provider) => {
    const active: RuntimeSettingsConnection = provider === "managed" ? account : {
      ...account, provider_choice: provider, provider_label: provider, provider_metadata: {},
      provider_key: provider.startsWith("ollama_") ? "ollama" : provider,
      ...(provider === "ollama_local" && { is_local: true, base_url: "http://localhost:11434", requires_api_key: false,
        has_api_key: false, secret_state: "absent", model: "llama3" }),
    };
    const tutor: TutorStatus = { reason, action, can_request: false, revision: 5 };
    const readiness = vi.spyOn(apiClient, "getReadiness").mockResolvedValue({ ready: false, checks: [], tutor });
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings: { openrouter_modes: { private: "paid" } },
      spending: { status: "unreadable" } })));
    const queryClient = createQueryClient();
    queryClient.setQueryData(["runtime", "settings"], { active_connection_id: "private", tutor_revision: 5 });
    const repair = vi.fn();
    renderWithProviders(<TutorAccessCard locale={locale} active={active} revision={5} intent="local" repair={repair} />, { queryClient });
    const button = await screen.findByRole("button", { name: t(label) });
    readiness.mockClear();
    fireEvent.click(button);
    if (action === "check_again") {
      expect(screen.queryByRole("button", { name: t("tutor_access.setup_feedback") })).toBeNull();
      await waitFor(() => expect(readiness).toHaveBeenCalled());
      expect(repair).not.toHaveBeenCalled();
    } else {
      expect(repair).toHaveBeenCalledWith(section, reason === "route_disabled" ? "__new__" : "private");
    }
    expect(screen.getByRole("switch")).toHaveAccessibleDescription(/.+/);
    if (provider !== "managed" && provider !== "openrouter") {
      expect(screen.getByRole("heading")).toHaveTextContent(provider);
      expect(fetch).not.toHaveBeenCalled();
    }
    expect(screen.queryByText(/0[.,]00/)).toBeNull();
    expect(screen.queryByText(/Google/)).toBeNull();
  });

  it.each([
    [0.308753, 0.0001, /0[.,]69 .*1[.,]00/],
    [0.9, 0, /0[.,]10 .*1[.,]00/],
  ] as const)("keeps the held take local and rounds the app balance conservatively for %s " + locale, async (spent, reserved, balance) => {
    const queryClient = createQueryClient();
    const key = ["runtime", "settings"];
    queryClient.setQueryData(key, { active_connection_id: "private", tutor_revision: 5, tutor_intent: "local" });
    const patch = vi.spyOn(apiClient, "patchRuntimePreferences").mockResolvedValue({
      tutor_intent: "tutor", tutor_revision: 6, ui_locale: locale, whisper_model: "large-v3-turbo",
    });
    vi.spyOn(apiClient, "getReadiness")
      .mockResolvedValueOnce({ ready: true, checks: [], tutor: { reason: "ready", action: "review_send", revision: 5, can_request: true } })
      .mockResolvedValue({ ready: true, checks: [], tutor: { reason: "ready", action: "review_send", revision: 6, can_request: true } });
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings: { monthly_budget_usd: 1, openrouter_modes: { private: "paid" } },
      spending: { spent_usd: spent, reserved_usd: reserved } })));
    function Held() {
      useTakeGuard(false, true);
      const { data } = useQuery<{ tutor_intent: "local" | "tutor"; tutor_revision: number }>({ queryKey: key, enabled: false });
      return <TutorAccessCard locale={locale} active={account} revision={data?.tutor_revision} intent={data?.tutor_intent} repair={vi.fn()} />;
    }
    const { store } = renderWithProviders(<Held />, { queryClient, appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
    await screen.findByText(t("tutor_access.card_local"));
    fireEvent.click(screen.getByRole("switch"));
    expect(await screen.findByText(t("tutor_access.tutor_after_take"))).toBeVisible();
    expect(patch).toHaveBeenCalledWith({ tutor_intent: "tutor", expected_revision: 5 });
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(await screen.findByText(balance)).toBeVisible();
    if (reserved) expect(screen.getByText(/0[.,]31 /)).toHaveTextContent(t("tutor_access.below_cent"));
  });
}

it("never displays a different account’s readiness as a deferred choice", async () => {
  const queryClient = createQueryClient();
  queryClient.setQueryData(["runtime", "settings"], { active_connection_id: "other", tutor_revision: 5 });
  vi.spyOn(apiClient, "getReadiness").mockResolvedValue({ ready: true, checks: [],
    tutor: { reason: "ready", action: "review_send", revision: 5, can_request: true } });
  renderWithProviders(<TutorAccessCard locale="en" active={{ ...account, provider_key: "xai" }}
    revision={5} intent="local" repair={vi.fn()} />, { queryClient });
  expect(await screen.findByRole("button", { name: "Check again" })).toBeVisible();
  expect(screen.getByRole("switch")).toBeDisabled();
  expect(screen.queryByText(/next recording/)).toBeNull();
});

it.each(["en", "it"] as const)("offers setup without announcing an old ready reply when the account is gone %s", async locale => {
  const t = createTranslator(locale);
  const queryClient = createQueryClient();
  queryClient.setQueryData(queryKeys.readiness, { ready: true, checks: [],
    tutor: { reason: "ready", action: "review_send", revision: 5, can_request: true } });
  const repair = vi.fn();
  renderWithProviders(<TutorAccessCard locale={locale} active={null} revision={5} intent="unset" repair={repair} />, { queryClient });
  fireEvent.click(await screen.findByRole("button", { name: t("tutor_access.setup_feedback") }));
  expect(repair).toHaveBeenCalledWith("cloud", "__new__");
  expect(screen.queryByText(t("tutor_access.tutor_after_take"))).toBeNull();
});
