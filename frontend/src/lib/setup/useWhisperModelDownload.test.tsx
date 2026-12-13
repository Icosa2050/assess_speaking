import type { ReactNode } from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { apiClient } from "@/lib/api/client";
import type { WhisperModelDownloadState, WhisperModelStatusResponse } from "@/lib/api/types";
import { createQueryClient, queryKeys } from "@/lib/query/queryClient";
import {
  deriveWhisperDownloadView,
  displayWhisperCachePath,
  formatDownloadBytes,
  resetTrackedWhisperDownloads,
  useWhisperDownloadCompletion,
  useWhisperModelDownload,
  whisperModelQueryKey,
} from "./useWhisperModelDownload";

vi.mock("@/lib/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/client")>();
  return {
    ...actual,
    apiClient: {
      ...actual.apiClient,
      getWhisperModelStatus: vi.fn(),
      postWhisperModelDownload: vi.fn(),
    },
  };
});

vi.mock("@/lib/query/queryClient", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/query/queryClient")>();
  return { ...actual, pollingIntervals: { ...actual.pollingIntervals, liveMs: 10 } };
});

const mockedGetStatus = vi.mocked(apiClient.getWhisperModelStatus);
const mockedPostDownload = vi.mocked(apiClient.postWhisperModelDownload);

const download = (overrides: Partial<WhisperModelDownloadState>): WhisperModelDownloadState => ({
  status: "running",
  stage: "downloading",
  downloaded_bytes: 0,
  total_bytes: 0,
  completed_files: 0,
  total_files: 0,
  progress: null,
  error: null,
  started_at: "2026-12-07T10:00:00+00:00",
  updated_at: "2026-12-07T10:00:00+00:00",
  ...overrides,
});

const modelStatus = (overrides: Partial<WhisperModelStatusResponse> = {}): WhisperModelStatusResponse => ({
  model: "large-v3-turbo",
  repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
  cached: false,
  cached_path: "",
  recommended: true,
  recommendation_reason: "",
  download: null,
  ...overrides,
});

// Mounts the app-level completion owner (AppFrame in the app) separately from the route hook,
// so a test can unmount the route while the owner keeps running.
const renderWithCompletionOwner = () => {
  const queryClient = createQueryClient();
  const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
  renderHook(() => useWhisperDownloadCompletion(), { wrapper });
  return { queryClient, invalidateSpy, wrapper };
};

const renderDownloadHook = (modelSize = "large-v3-turbo") => {
  const { queryClient, invalidateSpy, wrapper } = renderWithCompletionOwner();
  const rendered = renderHook(() => useWhisperModelDownload(modelSize), { wrapper });
  return { ...rendered, queryClient, invalidateSpy };
};

describe("deriveWhisperDownloadView", () => {
  it("reports idle without a download job", () => {
    expect(deriveWhisperDownloadView(modelStatus()).phase).toBe("idle");
    expect(deriveWhisperDownloadView(undefined).phase).toBe("idle");
  });

  it("reports byte progress as a rounded percentage while running", () => {
    const view = deriveWhisperDownloadView(
      modelStatus({ download: download({ downloaded_bytes: 123, total_bytes: 400, progress: 0.3075 }) }),
    );
    expect(view).toMatchObject({ phase: "downloading", percent: 31, downloadedBytes: 123, totalBytes: 400 });
  });

  it("keeps an unknown total as an indeterminate download", () => {
    expect(deriveWhisperDownloadView(modelStatus({ download: download({ status: "queued" }) }))).toMatchObject({
      phase: "downloading",
      percent: null,
    });
  });

  it("surfaces the backend error detail for a failed job", () => {
    const view = deriveWhisperDownloadView(
      modelStatus({ download: download({ status: "failed", error: { code: "runtime_error", detail: "disk full" } }) }),
    );
    expect(view).toMatchObject({ phase: "failed", errorDetail: "disk full" });
  });

  it("only reports ready once the completed model is cached", () => {
    const completed = download({ status: "completed", progress: 1 });
    expect(deriveWhisperDownloadView(modelStatus({ cached: true, download: completed })).phase).toBe("ready");
    expect(deriveWhisperDownloadView(modelStatus({ cached: false, download: completed })).phase).toBe("idle");
  });

  it("lets a local start state override the server state", () => {
    expect(deriveWhisperDownloadView(modelStatus(), { starting: true }).phase).toBe("starting");
    expect(deriveWhisperDownloadView(modelStatus(), { startError: "offline" })).toMatchObject({
      phase: "failed",
      errorDetail: "offline",
    });
  });
});

describe("formatDownloadBytes", () => {
  it("formats megabytes and gigabytes", () => {
    expect(formatDownloadBytes(250_000_000, "en")).toBe("250 MB");
    expect(formatDownloadBytes(1_550_000_000, "en")).toBe("1.6 GB");
  });
});

it("keeps the home directory private in the displayed cache path", () => {
  expect(displayWhisperCachePath("/Users/private-user/Library/Caches/Vostavo/whisper/snapshot"))
    .toBe("~/Library/Caches/Vostavo/whisper/snapshot");
});

describe("useWhisperModelDownload", () => {
  beforeEach(() => {
    mockedGetStatus.mockReset();
    mockedPostDownload.mockReset();
    resetTrackedWhisperDownloads();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("polls a running download until it completes, then refreshes setup status", async () => {
    const statuses = [
      modelStatus(),
      modelStatus({ download: download({ downloaded_bytes: 200, total_bytes: 400, progress: 0.5 }) }),
      modelStatus({
        cached: true,
        cached_path: "/cache/large-v3-turbo",
        download: download({ status: "completed", stage: "ready", progress: 1 }),
      }),
    ];
    // Each poll advances one step; the last (completed) status repeats.
    mockedGetStatus.mockImplementation(async () => (statuses.length > 1 ? statuses.shift()! : statuses[0]));
    mockedPostDownload.mockResolvedValue(modelStatus({ download: download({ status: "queued", stage: "queued" }) }));

    const { result, invalidateSpy } = renderDownloadHook();
    await waitFor(() => expect(result.current.statusQuery.isSuccess).toBe(true));
    expect(result.current.view.phase).toBe("idle");

    await act(() => result.current.start());
    expect(mockedPostDownload).toHaveBeenCalledWith("large-v3-turbo");
    expect(result.current.isBusy).toBe(true);

    await waitFor(() => expect(result.current.view.phase).toBe("ready"));
    expect(result.current.isBusy).toBe(false);
    expect(result.current.statusQuery.data?.cached_path).toBe("/cache/large-v3-turbo");
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: queryKeys.diagnostics });
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: queryKeys.readiness });

    const pollsAfterCompletion = mockedGetStatus.mock.calls.length;
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(mockedGetStatus.mock.calls.length).toBe(pollsAfterCompletion);
  });

  it("refreshes readiness when a cached model returns without a download job", async () => {
    mockedGetStatus.mockResolvedValue(modelStatus());
    mockedPostDownload.mockResolvedValue(modelStatus({ cached: true, cached_path: "/cache/large-v3-turbo" }));
    const { result, invalidateSpy } = renderDownloadHook();
    await waitFor(() => expect(result.current.statusQuery.isSuccess).toBe(true));
    await act(() => result.current.start());
    expect(result.current.view.phase).toBe("ready");
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: queryKeys.readiness });
  });

  it("refreshes readiness when the first status response is already complete", async () => {
    mockedGetStatus.mockResolvedValue(modelStatus({ cached: true, cached_path: "/cache/large-v3-turbo",
      download: download({ status: "completed", progress: 1 }) }));
    const { result, invalidateSpy } = renderDownloadHook();
    await waitFor(() => expect(result.current.view.phase).toBe("ready"));
    await waitFor(() => expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: queryKeys.readiness }));
  });

  it("keeps polling a download that finishes after the old fetch timeout", async () => {
    let finished = false;
    mockedGetStatus.mockImplementation(async () =>
      finished
        ? modelStatus({ cached: true, cached_path: "/cache/large-v3-turbo", download: download({ status: "completed", progress: 1 }) })
        : modelStatus({ download: download({ status: "running", progress: 0.4, total_bytes: 10 }) }),
    );
    mockedPostDownload.mockResolvedValue(modelStatus({ download: download({ status: "queued", stage: "queued" }) }));

    const { result, invalidateSpy } = renderDownloadHook();
    await waitFor(() => expect(result.current.statusQuery.isSuccess).toBe(true));
    await act(() => result.current.start());
    const originalNow = Date.now();
    vi.spyOn(Date, "now").mockReturnValue(originalNow + 8 * 60_000);
    await waitFor(() => expect(mockedGetStatus.mock.calls.length).toBeGreaterThan(2));
    expect(result.current.view.phase).toBe("downloading");
    expect(mockedPostDownload).toHaveBeenCalledTimes(1);
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: queryKeys.readiness });
    const invalidationsBeforeCompletion = invalidateSpy.mock.calls.length;

    finished = true;
    await waitFor(() => expect(invalidateSpy.mock.calls.length).toBeGreaterThan(invalidationsBeforeCompletion));
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: queryKeys.diagnostics });
    expect(result.current.view.phase).toBe("ready");
  });

  it("refreshes setup status when a download finishes after its route unmounted", async () => {
    let finished = false;
    mockedGetStatus.mockImplementation(async () =>
      finished
        ? modelStatus({ cached: true, cached_path: "/cache/large-v3-turbo", download: download({ status: "completed", progress: 1 }) })
        : modelStatus({ download: download({ status: "running", progress: 0.4, total_bytes: 10 }) }),
    );
    mockedPostDownload.mockResolvedValue(modelStatus({ download: download({ status: "queued", stage: "queued" }) }));

    const { invalidateSpy, wrapper } = renderWithCompletionOwner();
    const route = renderHook(() => useWhisperModelDownload("large-v3-turbo"), { wrapper });
    await waitFor(() => expect(route.result.current.statusQuery.isSuccess).toBe(true));
    await act(() => route.result.current.start());
    route.unmount();

    finished = true;
    await waitFor(() => expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: queryKeys.readiness }));
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: queryKeys.diagnostics });
  });

  it("shows a failed job's real error and starts a new job on retry", async () => {
    let attempt = 0;
    mockedGetStatus.mockImplementation(async () =>
      attempt === 0
        ? modelStatus()
        : attempt === 1
          ? modelStatus({
              download: download({ status: "failed", error: { code: "runtime_error", detail: "connection reset" } }),
            })
          : modelStatus({ cached: true, cached_path: "/cache/large-v3-turbo", download: download({ status: "completed" }) }),
    );
    mockedPostDownload.mockImplementation(async () => {
      attempt += 1;
      return modelStatus({ download: download({ status: "running" }) });
    });

    const { result } = renderDownloadHook();
    await waitFor(() => expect(result.current.statusQuery.isSuccess).toBe(true));

    await act(() => result.current.start());
    await waitFor(() => expect(result.current.view.phase).toBe("failed"));
    expect(result.current.view.errorDetail).toBe("connection reset");
    expect(result.current.isBusy).toBe(false);

    await act(() => result.current.start());
    await waitFor(() => expect(result.current.view.phase).toBe("ready"));
    expect(mockedPostDownload).toHaveBeenCalledTimes(2);
  });

  it("reports a rejected start request as a failure", async () => {
    mockedGetStatus.mockResolvedValue(modelStatus());
    mockedPostDownload.mockRejectedValue(new Error("Backend unavailable"));

    const { result } = renderDownloadHook();
    await waitFor(() => expect(result.current.statusQuery.isSuccess).toBe(true));
    await act(() => result.current.start());

    expect(result.current.view).toMatchObject({ phase: "failed", errorDetail: "Backend unavailable" });
  });

  it("does not let a status fetch that started before the download erase the new job", async () => {
    let resolveStale: (value: WhisperModelStatusResponse) => void = () => undefined;
    mockedGetStatus
      .mockImplementationOnce(() => new Promise((resolve) => { resolveStale = resolve; }))
      .mockResolvedValue(modelStatus({ download: download({ status: "running", progress: 0.1, total_bytes: 10 }) }));
    mockedPostDownload.mockResolvedValue(modelStatus({ download: download({ status: "running" }) }));

    const { result, queryClient } = renderDownloadHook();
    await waitFor(() => expect(mockedGetStatus).toHaveBeenCalledTimes(1));
    await act(() => result.current.start());
    await act(async () => {
      resolveStale(modelStatus());
      await new Promise((resolve) => setTimeout(resolve, 30));
    });

    expect(queryClient.getQueryData(whisperModelQueryKey("large-v3-turbo"))).toMatchObject({
      download: { status: "running" },
    });
    expect(result.current.view.phase).toBe("downloading");
  });
});
