import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import type { PropsWithChildren } from "react";
import { afterEach, expect, it, vi } from "vitest";

import { apiClient } from "@/lib/api/client";
import type { ReadinessResponse } from "@/lib/api/types";
import { AppStoreProvider, createAppStore } from "@/lib/state/appStore";
import { refreshTutor, useTutorStatus } from "./useTutorStatus";
import { readyReadiness } from "@/test/readinessFixtures";
import { buildSetupReadinessRows, canEnterSpeak } from "./readiness";
import { useReadiness } from "./useReadiness";

const context = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const store = createAppStore();
  const wrapper = ({ children }: PropsWithChildren) => <QueryClientProvider client={client}>
    <AppStoreProvider store={store}>{children}</AppStoreProvider>
  </QueryClientProvider>;
  return { client, wrapper, store };
};

const answer = (revision: number, ready = true): ReadinessResponse => ({
  ready, checks: [], tutor_intent: "tutor",
  tutor: { revision, can_request: ready, reason: ready ? "ready" : "credential_missing",
    action: ready ? "review_send" : "sign_in" },
});

function delayed() {
  let resolve!: (data: ReadinessResponse) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<ReadinessResponse>((accept, fail) => { resolve = accept; reject = fail; });
  return { promise, resolve, reject };
}

afterEach(() => { vi.restoreAllMocks(); });

it("hides a previous success while checking and after a failed refresh, then allows retry", async () => {
  const pending = delayed();
  vi.spyOn(apiClient, "getReadiness").mockResolvedValueOnce(answer(1)).mockReturnValueOnce(pending.promise)
    .mockResolvedValueOnce(answer(2, false));
  const { result } = renderHook(() => useTutorStatus({ feedbackMode: "openrouter" }), context());
  await waitFor(() => expect(result.current.data?.ready).toBe(true));
  act(() => { void result.current.refetch(); });
  await waitFor(() => expect(result.current.isPending).toBe(true));
  expect(result.current.data).toBeUndefined();
  pending.reject(new Error("offline"));
  await waitFor(() => expect(result.current.isError).toBe(true));
  expect(result.current.data).toBeUndefined();
  await act(async () => { await result.current.refetch(); });
  await waitFor(() => expect(result.current.data?.ready).toBe(false));
});

it.each(["initial", "refresh"])("sign-out supersedes a pending %s check even when the response ignores cancellation", async phase => {
  const { client, wrapper } = context();
  const old = delayed();
  const get = vi.spyOn(apiClient, "getReadiness");
  if (phase === "refresh") get.mockResolvedValueOnce(answer(1));
  get.mockReturnValueOnce(old.promise).mockResolvedValueOnce(answer(2, false));
  const { result } = renderHook(() => useTutorStatus(), { wrapper });
  if (phase === "refresh") {
    await waitFor(() => expect(result.current.tutor?.can_request).toBe(true));
    act(() => { void result.current.refetch(); });
  }
  const signal = get.mock.calls.at(-1)?.[0]?.signal;
  await act(async () => { await refreshTutor(client); });
  expect(signal?.aborted).toBe(true);
  await waitFor(() => expect(result.current.tutor?.action).toBe("sign_in"));
  await act(async () => old.resolve(answer(1)));
  expect(result.current.tutor?.revision).toBe(2);
});

it("keeps the active account distinct from an edited secondary and discards a late older revision", async () => {
  const first = delayed();
  const get = vi.spyOn(apiClient, "getReadiness").mockReturnValueOnce(first.promise).mockResolvedValueOnce(answer(4, false));
  const { result, rerender } = renderHook((revision: number) => useTutorStatus({
    settings: { active_connection_id: "main", tutor_revision: revision },
  }), { wrapper: context().wrapper, initialProps: 3 });
  rerender(4);
  await waitFor(() => expect(result.current.tutorFor("main")?.revision).toBe(4));
  await act(async () => first.resolve(answer(3)));
  expect(result.current.tutorFor("secondary")).toBeUndefined();
  expect(result.current.tutorFor("main")?.can_request).toBe(false);
  expect(get).toHaveBeenCalledTimes(2);
});

it("rejects an old success even when the server returns it on a new check", async () => {
  vi.spyOn(apiClient, "getReadiness").mockResolvedValueOnce(answer(5, false)).mockResolvedValueOnce(answer(4));
  const { result } = renderHook(() => useTutorStatus(), context());
  await waitFor(() => expect(result.current.tutor?.revision).toBe(5));
  await act(async () => { await result.current.refetch(); });
  await waitFor(() => expect(result.current.isError).toBe(true));
  expect(result.current.tutor).toBeUndefined();
  expect(result.current.data).toBeUndefined();
});

it("shares checks across languages and keeps saved intent separate from explicit previews", async () => {
  const { store, wrapper } = context();
  const get = vi.spyOn(apiClient, "getReadiness").mockImplementation(async (_, mode) =>
    mode === "openrouter" ? answer(7) : { ...answer(7, false), tutor_intent: "local",
      tutor: { revision: 7, can_request: false, reason: "practice_only", action: "use_tutor" } });
  const { result, rerender } = renderHook(() => ({
    saved: useTutorStatus(), local: useTutorStatus({ feedbackMode: "chatgpt_handoff" }),
    preview: useTutorStatus({ feedbackMode: "openrouter" }), other: useReadiness("openrouter"),
  }), { wrapper });
  await waitFor(() => expect(result.current.other.data?.ready).toBe(true));
  act(() => store.getState().setUiLocale("it"));
  rerender();
  expect(result.current.saved.tutor?.reason).toBe("practice_only");
  expect(result.current.local.tutor?.can_request).toBe(false);
  expect(result.current.preview.tutor?.can_request).toBe(true);
  expect(get.mock.calls.map(([, mode]) => mode)).toEqual([undefined, "chatgpt_handoff", "openrouter"]);
});

it("keeps legacy checks without inventing account status or exposing a disabled preview", async () => {
  const legacy = { ready: true, checks: [] };
  vi.spyOn(apiClient, "getReadiness").mockResolvedValue(legacy);
  const { result, rerender } = renderHook((enabled: boolean) => useTutorStatus({ enabled }),
    { initialProps: true, wrapper: context().wrapper });
  await waitFor(() => expect(result.current.data).toEqual(legacy));
  expect(result.current.tutor).toBeUndefined();
  rerender(false);
  expect(result.current.data).toBeUndefined();
});

it("preserves the recorder but removes Tutor success during a pending or failed recheck", async () => {
  const pending = delayed();
  vi.spyOn(apiClient, "getReadiness").mockResolvedValueOnce({ ...answer(1), checks: readyReadiness.checks })
    .mockReturnValueOnce(pending.promise);
  const { result } = renderHook(() => useReadiness("openrouter"), context());
  await waitFor(() => expect(result.current.data?.tutor?.can_request).toBe(true));
  act(() => { void result.current.refetch(); });
  for (const status of ["loading", "unavailable"]) {
    if (status === "unavailable") pending.reject(new Error("offline"));
    await waitFor(() => {
      const rows = buildSetupReadinessRows({ readiness: result.current.data });
      expect(rows.find(row => row.key === "ai_tutor")?.status).toBe(status);
      expect(canEnterSpeak(rows)).toBe(true);
      expect(result.current.data?.tutor).toBeUndefined();
    });
  }
});

it("never restores a cached success after Settings advances the revision", async () => {
  const { client, wrapper } = context();
  const next = delayed();
  vi.spyOn(apiClient, "getReadiness").mockResolvedValueOnce(answer(1)).mockReturnValueOnce(next.promise);
  const old = renderHook(() => useTutorStatus(), { wrapper });
  await waitFor(() => expect(old.result.current.tutor?.can_request).toBe(true));
  old.unmount();
  client.setQueryData(["runtime", "settings"], { tutor_revision: 2, active_connection_id: "new" });
  const { result } = renderHook(() => useTutorStatus(), { wrapper });
  expect(result.current.tutor).toBeUndefined();
  next.resolve(answer(2, false));
  await waitFor(() => expect(result.current.tutor?.action).toBe("sign_in"));
});

it("ignores both older replies when two saves finish in quick succession", async () => {
  const { client, wrapper } = context();
  const old = delayed();
  const settings = (tutor_revision: number) => ({ tutor_revision, active_connection_id: "main" });
  const read = vi.fn().mockResolvedValueOnce(settings(1))
    .mockReturnValueOnce(old.promise.then(() => settings(2))).mockResolvedValueOnce(settings(3));
  vi.spyOn(apiClient, "getReadiness").mockResolvedValueOnce(answer(1))
    .mockReturnValueOnce(old.promise).mockResolvedValueOnce(answer(3, false));
  const { result } = renderHook(() => ({
    account: useQuery({ queryKey: ["runtime", "settings"], queryFn: read }).data,
    status: useTutorStatus(),
  }), { wrapper });
  await waitFor(() => expect(result.current.status.tutor?.revision).toBe(1));
  act(() => { void refreshTutor(client); });
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2));
  await act(async () => { await refreshTutor(client); });
  await waitFor(() => expect(result.current.status.tutor?.revision).toBe(3));
  await act(async () => old.resolve(answer(2)));
  expect(result.current.account).toEqual(settings(3));
  expect(result.current.status.tutor?.action).toBe("sign_in");
});
