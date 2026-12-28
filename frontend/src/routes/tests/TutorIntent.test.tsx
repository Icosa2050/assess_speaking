import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { useTutorChoice } from "@/lib/setup/useTutorStatus";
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

const practice = "chatgpt_handoff";
const tutor = "openrouter";
// Expected effective modes for a saved local choice, a saved Tutor choice and disabled local access.
for (const [take, busy, held, unsent, localMode, tutorMode, disabledMode] of [
  ["none", false, false, false, practice, tutor, practice],
  ["recording", true, false, false, tutor, practice, tutor],
  ["analysing or running", true, true, false, tutor, practice, tutor],
  ["held in Speak", false, true, false, practice, practice, practice],
  ["held in Rehearsal", false, true, false, practice, practice, practice],
  ["unsent after restart", false, false, true, practice, practice, practice],
] as const) {
  it.each([["local", localMode], ["tutor", tutorMode], ["disabled", disabledMode]] as const)(
    "applies %s safely with " + take, async (change, expected) => {
      function Take() { useTakeGuard(busy, held); return null; }
      recovery.hasUnsentTake = unsent;
      const current = { ...settings, tutor_intent: change === "local" ? "local" : "tutor",
        active_connection_id: "one", connections: [{ connection_id: "one", is_local: change === "disabled" }] };
      vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue(current as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>);
      const { store, queryClient, rerender } = renderWithProviders(<><Take /><AppFrame /></>, {
        locale: "en", initialEntries: ["/guide"], appState: { preferences: { feedbackMode: change === "tutor" ? practice : tutor } },
      });
      await waitFor(() => expect(queryClient.getQueryState(["runtime", "settings"])?.status).toBe("success"));
      await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe(expected));
      expect(localStorage.getItem(storage)).toBe(change === "disabled" || busy || (change === "tutor" && (held || unsent)) ? null : expected);
      recovery.hasUnsentTake = false;
      rerender(<>{null}<AppFrame /></>);
      await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe(change === "tutor" ? tutor : practice));
      expect(apiClient.patchRuntimePreferences).not.toHaveBeenCalled();
    });
}

function Choice({ intent, recording }: { intent: "local" | "tutor"; recording: boolean }) {
  useTakeGuard(recording);
  const choice = useTutorChoice(1);
  return <button onClick={() => choice.choose(intent)}>Choose</button>;
}

it.each(["local", "tutor"] as const)("retains accepted %s through a failed refresh and take release", async intent => {
  const local = intent === "local";
  recovery.hasUnsentTake = !local;
  const previous = local ? tutor : practice;
  const current = { ...settings, active_connection_id: "selected", tutor_intent: local ? "tutor" : "local" } as const;
  const get = vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue(current);
  const patch = vi.mocked(apiClient.patchRuntimePreferences).mockResolvedValue({
    ui_locale: "it", whisper_model: "large", tutor_intent: intent, tutor_revision: 2,
  });
  const { queryClient, store, rerender } = renderWithProviders(<><Choice intent={intent} recording={local} /><AppFrame /></>,
    { locale: "en", initialEntries: ["/guide"], appState: { preferences: { feedbackMode: previous } } });
  const key = ["runtime", "settings"];
  await waitFor(() => expect(queryClient.getQueryData(key)).toEqual(current));
  get.mockRejectedValue(new Error("Settings unavailable"));
  const button = screen.getByText("Choose");
  fireEvent.click(button);
  fireEvent.click(button);
  await waitFor(() => expect(queryClient.getQueryState(key)?.status).toBe("error"), { timeout: 3000 });
  expect(patch).toHaveBeenCalledOnce();
  expect(patch).toHaveBeenCalledWith({ tutor_intent: intent, expected_revision: 1 });
  expect(store.getState().preferences.feedbackMode).toBe(previous);
  expect(queryClient.getQueryData(key)).toEqual({ ...current, tutor_intent: intent, tutor_revision: 2, acceptedChoice: true });
  recovery.hasUnsentTake = local; // Stopping leaves a file. Releasing a recovered take leaves none.
  rerender(<><Choice intent={intent} recording={false} /><AppFrame /></>);
  await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe(local ? practice : tutor));
});

it("keeps a disabled local account in practice while an accepted Tutor choice refreshes", async () => {
  const local = { ...settings, active_connection_id: "local", tutor_intent: "local",
    connections: [{ connection_id: "local", is_local: true }] };
  const get = vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue(local as Awaited<ReturnType<typeof apiClient.getRuntimeSettings>>);
  vi.mocked(apiClient.patchRuntimePreferences).mockResolvedValue({
    ui_locale: "en", whisper_model: "small", tutor_intent: "tutor", tutor_revision: 2,
  });
  const { queryClient, store } = renderWithProviders(<><Choice intent="tutor" recording={false} /><AppFrame /></>,
    { locale: "en", initialEntries: ["/guide"] });
  await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe(practice));
  const modes: string[] = [];
  const unsubscribe = store.subscribe(state => modes.push(state.preferences.feedbackMode));
  get.mockImplementation(() => new Promise(() => {}));
  fireEvent.click(screen.getByText("Choose"));
  await waitFor(() => expect(queryClient.getQueryData(["runtime", "settings"])).toMatchObject({ tutor_revision: 2 }));
  unsubscribe();
  expect(modes).not.toContain(tutor);
  expect(store.getState().preferences.feedbackMode).toBe(practice);
});

it("ignores an older Tutor PATCH after another window changed the account and chose practice only", async () => {
  const latest = { ...settings, active_connection_id: "other", tutor_revision: 3, tutor_intent: "local" as const };
  const get = vi.mocked(apiClient.getRuntimeSettings).mockResolvedValue({ ...settings, tutor_intent: "local" });
  let finish!: () => void;
  vi.mocked(apiClient.patchRuntimePreferences).mockImplementationOnce(() => new Promise(resolve => {
    finish = () => resolve({ ...settings, tutor_intent: "tutor", tutor_revision: 2 });
  }));
  const { queryClient, store } = renderWithProviders(<><Choice intent="tutor" recording={false} /><AppFrame /></>,
    { locale: "en", initialEntries: ["/guide"], appState: { preferences: { feedbackMode: practice } } });
  const key = ["runtime", "settings"];
  await waitFor(() => expect(queryClient.getQueryState(key)?.status).toBe("success"));
  fireEvent.click(screen.getByText("Choose"));
  await waitFor(() => expect(apiClient.patchRuntimePreferences).toHaveBeenCalledOnce());
  get.mockResolvedValue(latest);
  act(() => { queryClient.setQueryData(key, latest); });
  const changes: string[] = [];
  store.subscribe((state, last) => {
    if (state.preferences.feedbackMode !== last.preferences.feedbackMode) changes.push(state.preferences.feedbackMode);
  });
  await act(async () => finish());
  await waitFor(() => expect(queryClient.isMutating()).toBe(0));
  expect(queryClient.getQueryData(key)).toEqual(latest);
  expect(changes).toEqual([]);
});

it("uses the newer settings read instead of a deferred Tutor choice on release", async () => {
  recovery.hasUnsentTake = true;
  const latest = { ...settings, active_connection_id: "other", tutor_revision: 3, tutor_intent: "local" as const };
  vi.mocked(apiClient.getRuntimeSettings).mockResolvedValueOnce({ ...settings, tutor_intent: "local" }).mockResolvedValue(latest);
  vi.mocked(apiClient.patchRuntimePreferences).mockResolvedValue({ ...settings, tutor_intent: "tutor", tutor_revision: 2 });
  const { queryClient, store, rerender } = renderWithProviders(<><Choice intent="tutor" recording={false} /><AppFrame /></>,
    { locale: "en", initialEntries: ["/guide"], appState: { preferences: { feedbackMode: practice } } });
  const key = ["runtime", "settings"];
  await waitFor(() => expect(queryClient.getQueryState(key)?.status).toBe("success"));
  fireEvent.click(screen.getByText("Choose"));
  await waitFor(() => expect(queryClient.getQueryData(key)).toEqual(latest));
  recovery.hasUnsentTake = false;
  rerender(<>{null}<AppFrame /></>);
  expect(store.getState().preferences.feedbackMode).toBe(practice);
});
