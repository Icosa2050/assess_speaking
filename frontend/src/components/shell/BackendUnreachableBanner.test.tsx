import "@testing-library/jest-dom/vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClientProvider, type QueryClient } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/api/client", () => ({
  apiClient: { getHealth: vi.fn() },
}));

import { apiClient } from "@/lib/api/client";
import { createQueryClient } from "@/lib/query/queryClient";
import type { UiLocale } from "@/lib/state/sessionDraft";
import { AppShell } from "./AppShell";
import { HELPER_RECHECK_MS, isHelperUnreachableError } from "./BackendUnreachableBanner";

const getHealth = vi.mocked(apiClient.getHealth);
const healthy = { status: "ok" } as Awaited<ReturnType<typeof apiClient.getHealth>>;

const renderShell = (queryClient: QueryClient, path = "/history", locale: UiLocale = "en") => render(
  <QueryClientProvider client={queryClient}>
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route element={<AppShell locale={locale} appName="Vostavo" shellBody="Practice" navAriaLabel="Navigation" navGroups={[]} />}>
          <Route path="/history" element={<p>History page</p>} />
          <Route path="/settings" element={<p>Settings page</p>} />
        </Route>
      </Routes>
    </MemoryRouter>
  </QueryClientProvider>,
);

const failQuery = (queryClient: QueryClient, error: Error) => act(async () => {
  await queryClient.fetchQuery({ queryKey: ["page-data"], queryFn: () => Promise.reject(error), retry: false }).catch(() => undefined);
});

describe("isHelperUnreachableError", () => {
  it("treats transport failures as unreachable across browser engines", () => {
    expect(isHelperUnreachableError(new TypeError("Load failed"))).toBe(true);
    expect(isHelperUnreachableError(new TypeError("Failed to fetch"))).toBe(true);
    expect(isHelperUnreachableError(new TypeError("NetworkError when attempting to fetch resource."))).toBe(true);
    expect(isHelperUnreachableError(new DOMException("The operation was aborted.", "AbortError"))).toBe(true);
    expect(isHelperUnreachableError(new DOMException("Timed out", "TimeoutError"))).toBe(true);
  });

  it("does not treat HTTP errors or programming errors as an unreachable helper", () => {
    expect(isHelperUnreachableError(new Error("Request failed with status 500"))).toBe(false);
    expect(isHelperUnreachableError(new TypeError("apiClient.getHistory is not a function"))).toBe(false);
    expect(isHelperUnreachableError("Failed to fetch")).toBe(false);
    expect(isHelperUnreachableError(null)).toBe(false);
  });
});

describe("BackendUnreachableBanner in the app shell", () => {
  beforeEach(() => { getHealth.mockReset(); });
  afterEach(() => vi.useRealTimers());

  it("stays hidden while pages load normally", async () => {
    const queryClient = createQueryClient();
    renderShell(queryClient);
    await act(async () => { await queryClient.fetchQuery({ queryKey: ["page-data"], queryFn: () => Promise.resolve(1) }); });
    expect(screen.queryByTestId("shell.helper_unreachable")).not.toBeInTheDocument();
    expect(getHealth).not.toHaveBeenCalled();
  });

  it("shows on any page once a request cannot reach the helper and the health probe also fails", async () => {
    getHealth.mockRejectedValue(new TypeError("Load failed"));
    const queryClient = createQueryClient();
    renderShell(queryClient, "/settings");
    await failQuery(queryClient, new TypeError("Load failed"));

    const banner = await screen.findByRole("alert");
    expect(banner).toHaveTextContent("Cannot reach the local helper");
    expect(banner).toHaveTextContent("If you closed Vostavo or its Terminal window, start it again, then choose Retry.");
    expect(screen.getByRole("button", { name: "Retry" })).toBeEnabled();
    expect(screen.getByText("Settings page")).toBeVisible();
  });

  it("localizes the banner", async () => {
    getHealth.mockRejectedValue(new TypeError("Failed to fetch"));
    const queryClient = createQueryClient();
    renderShell(queryClient, "/history", "de");
    await failQuery(queryClient, new TypeError("Failed to fetch"));
    expect(await screen.findByText("Der lokale Helfer ist nicht erreichbar")).toBeVisible();
    expect(screen.getByRole("button", { name: "Erneut versuchen" })).toBeVisible();
  });

  it("does not probe for HTTP-level errors because the helper answered", async () => {
    const queryClient = createQueryClient();
    renderShell(queryClient);
    await failQuery(queryClient, new Error("Request failed with status 400"));
    expect(getHealth).not.toHaveBeenCalled();
    expect(screen.queryByTestId("shell.helper_unreachable")).not.toBeInTheDocument();
  });

  it("stays hidden when the health probe answers after a single failed request", async () => {
    getHealth.mockResolvedValue(healthy);
    const queryClient = createQueryClient();
    renderShell(queryClient);
    await failQuery(queryClient, new TypeError("Failed to fetch"));
    await waitFor(() => expect(getHealth).toHaveBeenCalledTimes(1));
    expect(screen.queryByTestId("shell.helper_unreachable")).not.toBeInTheDocument();
  });

  it("keeps the banner with a note when Retry still gets no answer", async () => {
    getHealth.mockRejectedValue(new TypeError("Load failed"));
    const queryClient = createQueryClient();
    renderShell(queryClient);
    await failQuery(queryClient, new TypeError("Load failed"));
    fireEvent.click(await screen.findByRole("button", { name: "Retry" }));
    expect(await screen.findByText("Still no answer. Vostavo keeps checking every few seconds.")).toBeVisible();
    expect(getHealth).toHaveBeenCalledTimes(2);
  });

  it("hides the banner and reloads page data when Retry reaches the helper", async () => {
    getHealth.mockRejectedValueOnce(new TypeError("Load failed")).mockResolvedValue(healthy);
    const queryClient = createQueryClient();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    renderShell(queryClient);
    await failQuery(queryClient, new TypeError("Load failed"));
    fireEvent.click(await screen.findByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.queryByTestId("shell.helper_unreachable")).not.toBeInTheDocument());
    expect(invalidate).toHaveBeenCalledTimes(1);
  });

  it("re-checks on its own while the helper is down", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    getHealth.mockRejectedValueOnce(new TypeError("Load failed")).mockResolvedValue(healthy);
    const queryClient = createQueryClient();
    renderShell(queryClient);
    await failQuery(queryClient, new TypeError("Load failed"));
    expect(await screen.findByTestId("shell.helper_unreachable")).toBeVisible();
    await act(async () => { await vi.advanceTimersByTimeAsync(HELPER_RECHECK_MS); });
    await waitFor(() => expect(screen.queryByTestId("shell.helper_unreachable")).not.toBeInTheDocument());
    expect(getHealth).toHaveBeenCalledTimes(2);
  });
});
