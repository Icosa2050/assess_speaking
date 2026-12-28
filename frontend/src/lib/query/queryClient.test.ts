import { focusManager, QueryObserver } from "@tanstack/react-query";
import { afterEach, expect, it, vi } from "vitest";

import { createQueryClient, queryKeys } from "./queryClient";

afterEach(() => vi.useRealTimers());

it("keeps the first readiness check pending across a transient startup failure", async () => {
  vi.useFakeTimers();
  const client = createQueryClient();
  const queryFn = vi.fn().mockRejectedValueOnce(new TypeError("Failed to fetch")).mockResolvedValue({ ready: true });
  const result = client.fetchQuery({ queryKey: queryKeys.readiness, queryFn });
  await vi.advanceTimersByTimeAsync(999);
  expect(client.getQueryState(queryKeys.readiness)).toMatchObject({ status: "pending", error: null });
  await vi.advanceTimersByTimeAsync(1);
  await expect(result).resolves.toEqual({ ready: true });
  expect(queryFn).toHaveBeenCalledTimes(2);
});

it.each([[400, 1], [409, 1], [503, 2]])("limits attempts for HTTP %i to %i", async (responseStatus, attempts) => {
  vi.useFakeTimers();
  const client = createQueryClient();
  const error = Object.assign(new Error("Request failed"), { responseStatus });
  const queryFn = vi.fn().mockRejectedValue(error);
  const result = client.fetchQuery({ queryKey: queryKeys.runtime, queryFn }).catch(reason => reason);
  await vi.advanceTimersByTimeAsync(8_000);
  expect(await result).toBe(error);
  expect(queryFn).toHaveBeenCalledTimes(attempts);
});

it("retains an accepted choice through an older read and accepts the next current settings", async () => {
  const client = createQueryClient();
  const queryKey = [...queryKeys.runtime, "settings"];
  const accepted = { tutor_revision: 8, tutor_intent: "local", acceptedChoice: true };
  client.setQueryData(queryKey, accepted);
  for (const revision of [7, 9]) {
    const next = { tutor_revision: revision, tutor_intent: "tutor" };
    await client.fetchQuery({ queryKey, queryFn: async () => next });
    expect(client.getQueryData(queryKey)).toEqual(revision < 8 ? accepted : next);
  }
});

it("refreshes mounted settings on return even when just loaded", async () => {
  const client = createQueryClient();
  const queryKey = [...queryKeys.runtime, "settings"];
  client.setQueryData(queryKey, { tutor_revision: 1 });
  const queryFn = vi.fn().mockResolvedValue({ tutor_revision: 2 });
  client.mount();
  const observer = new QueryObserver(client, { queryKey, queryFn });
  const unsubscribe = observer.subscribe(() => {});
  try {
    await vi.waitFor(() => expect(observer.getCurrentResult().isFetching).toBe(false));
    expect(queryFn).toHaveBeenCalledOnce();
    focusManager.setFocused(false);
    focusManager.setFocused(true);
    await vi.waitFor(() => expect(queryFn).toHaveBeenCalledTimes(2));
  } finally {
    unsubscribe();
    client.unmount();
    focusManager.setFocused(undefined);
  }
});
