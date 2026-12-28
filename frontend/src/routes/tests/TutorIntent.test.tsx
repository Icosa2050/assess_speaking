import { act, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { useTakeGuard } from "@/lib/setup/useTakeGuard";
import { AppAgeGate, AppFrame } from "@/App";
import { apiClient } from "@/lib/api/client";
import { saveAgeBand } from "@/lib/setup/ageGate";
import { renderWithProviders } from "@/test/renderWithProviders";

vi.mock("@/lib/setup/tutorCapabilities", async original => ({
  ...await original<typeof import("@/lib/setup/tutorCapabilities")>(), LOCAL_TUTOR_ENABLED: false,
}));
vi.mock("@/lib/api/client", () => ({ apiClient: { getRuntimeSettings: vi.fn(), patchRuntimePreferences: vi.fn() } }));
vi.mock("@/routes/GuideRoute", () => ({ GuideRoute: () => null }));

const recovery = vi.hoisted(() => ({ hasUnsentTake: false }));
vi.mock("@/lib/state/DraftRecoveryProvider", () => ({ useDraftRecovery: () => recovery }));

const settings = { connections: [], active_connection_id: "", whisper_model: "small", ui_locale: "en", tutor_revision: 1 };
const storage = "vostavo.tutor.feedback-mode.v1";
beforeEach(() => { vi.clearAllMocks(); recovery.hasUnsentTake = false; saveAgeBand("18_plus"); });

for (const locale of ["en", "it"] as const) {
  it.each([
    ["unset", "openrouter", "openrouter"], ["unset", "chatgpt_handoff", "chatgpt_handoff"],
    ["local", "openrouter", "chatgpt_handoff"], ["tutor", "chatgpt_handoff", "openrouter"],
  ] as const)("syncs %s over %s only after the server answers (" + locale + ")", async (intent, mode, expected) => {
    let finish!: () => void;
    vi.mocked(apiClient.getRuntimeSettings).mockImplementation(() => new Promise(resolve => {
      finish = () => resolve({ ...settings, tutor_intent: intent });
    }));
    const { store, queryClient } = renderWithProviders(<AppFrame />, { locale, initialEntries: ["/guide"],
      appState: { preferences: { feedbackMode: mode } } });
    expect(store.getState().preferences.feedbackMode).toBe(mode);
    await act(async () => { finish(); });
    await waitFor(() => expect(queryClient.getQueryState(["runtime", "settings"])?.status).toBe("success"));
    await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe(expected));
    expect(apiClient.patchRuntimePreferences).not.toHaveBeenCalled();
  });

  it.each(["unset", "tutor", "local"] as const)("keeps %s after changing from disabled local to cloud (" + locale + ")", async intent => {
    const connections = [{ connection_id: "local", is_local: true }, { connection_id: "cloud", is_local: false }];
    const current = { ...settings, tutor_intent: intent, connections, active_connection_id: "local" };
    vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue(current as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>);
    const { store, queryClient } = renderWithProviders(<AppFrame />, { locale, initialEntries: ["/guide"] });
    if (intent === "local") localStorage.setItem(storage, "openrouter");
    await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff"));
    expect(localStorage.getItem(storage)).toBe(intent === "local" ? "openrouter" : null);
    await act(async () => { queryClient.setQueryData(["runtime","settings"], { ...current, active_connection_id: "cloud", tutor_revision: 2 }); });
    const expected = intent === "local" ? "chatgpt_handoff" : "openrouter";
    await waitFor(() => expect(localStorage.getItem(storage)).toBe(expected));
    expect(store.getState().preferences.feedbackMode).toBe(expected);
    expect(apiClient.patchRuntimePreferences).not.toHaveBeenCalled();
  });

  it("keeps the age gate ahead of Tutor intent and the local choice while offline (" + locale + ")", async () => {
    saveAgeBand("under_18");
    vi.mocked(apiClient.getRuntimeSettings).mockRejectedValue(new Error("offline"));
    const { store, queryClient } = renderWithProviders(<AppAgeGate><AppFrame /></AppAgeGate>, {
      locale, initialEntries: ["/guide"], appState: { preferences: { feedbackMode: "chatgpt_handoff" } } });
    expect(apiClient.getRuntimeSettings).not.toHaveBeenCalled();
    queryClient.setDefaultOptions({queries:{retry:false}});
    act(() => saveAgeBand("18_plus"));
    await waitFor(() => expect(queryClient.getQueryState(["runtime","settings"])?.status).toBe("error"));
    expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    expect(apiClient.patchRuntimePreferences).not.toHaveBeenCalled();
  });
}

it("applies only the latest answer when the route owning a take unmounts", async () => {
  function Recording() { useTakeGuard(true); return null; }
  vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue({ ...settings, tutor_intent: "tutor" });
  const { store, queryClient, rerender } = renderWithProviders(<><Recording /><AppFrame /></>, { locale: "en",
    initialEntries: ["/guide"], appState: {preferences: {feedbackMode: "chatgpt_handoff"}} });
  await waitFor(() => expect(queryClient.getQueryState(["runtime", "settings"])?.status).toBe("success"));
  await act(async () => {
    queryClient.setQueryData(["runtime", "settings"], { ...settings, tutor_intent: "local", tutor_revision: 2 });
    await new Promise(resolve => setTimeout(resolve, 0));
  });
  expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
  rerender(<>{null}<AppFrame /></>);
  expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
  act(() => { queryClient.setQueryData(["runtime", "settings"], { ...settings, tutor_intent: "tutor", tutor_revision: 3 }); });
  await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("openrouter"));
});

it.each(["unset", "tutor"] as const)("resumes with disabled local Tutor before applying %s after release", async intent => {
  recovery.hasUnsentTake = true;
  const current = { ...settings, tutor_intent: intent, active_connection_id: "local",
    connections: [{ connection_id: "local", is_local: true }, { connection_id: "cloud", is_local: false }] };
  vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue(current as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>);
  const { store, queryClient, rerender } = renderWithProviders(<AppFrame />, { locale: "en", initialEntries: ["/guide"] });
  await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff"));
  expect(localStorage.getItem(storage)).toBeNull();

  await act(async () => {
    queryClient.setQueryData(["runtime", "settings"], { ...current, active_connection_id: "cloud", tutor_revision: 2 });
    await new Promise(resolve => setTimeout(resolve, 0));
  });
  expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
  expect(localStorage.getItem(storage)).toBeNull();
  recovery.hasUnsentTake = false;
  rerender(<AppFrame />);
  await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("openrouter"));
  expect(apiClient.patchRuntimePreferences).not.toHaveBeenCalled();
});

it("waits for the recovery provider to release an unsent take on another screen", async () => {
  recovery.hasUnsentTake = true;
  vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue({ ...settings, tutor_intent: "local" });
  const { store, queryClient, rerender } = renderWithProviders(<AppFrame />, { locale: "en", initialEntries: ["/guide"] });
  await waitFor(() => expect(queryClient.getQueryState(["runtime", "settings"])?.status).toBe("success"));
  expect(store.getState().preferences.feedbackMode).toBe("openrouter");
  recovery.hasUnsentTake = false;
  rerender(<AppFrame />);
  await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff"));
});
