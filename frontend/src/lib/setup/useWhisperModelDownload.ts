import { useCallback, useEffect, useState } from "react";
import { queryOptions, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";

import { apiClient } from "@/lib/api/client";
import type { WhisperModelDownloadState, WhisperModelStatusResponse } from "@/lib/api/types";
import { pollingIntervals, queryKeys } from "@/lib/query/queryClient";

export type WhisperDownloadPhase = "idle" | "starting" | "downloading" | "ready" | "failed";

export interface WhisperDownloadView {
  phase: WhisperDownloadPhase;
  /** 0-100 when the backend knows the total size, otherwise null. */
  percent: number | null;
  downloadedBytes: number;
  totalBytes: number;
  errorDetail: string;
}

export const whisperModelQueryKey = (modelSize: string) => ["runtime", "whisper", modelSize] as const;

const isActiveDownload = (download: WhisperModelDownloadState | null | undefined): boolean =>
  download?.status === "queued" || download?.status === "running";

export const deriveWhisperDownloadView = (
  status: WhisperModelStatusResponse | undefined,
  { starting = false, startError = "" }: { starting?: boolean; startError?: string } = {},
): WhisperDownloadView => {
  const download = status?.download ?? null;
  const base = {
    percent: null,
    downloadedBytes: download?.downloaded_bytes ?? 0,
    totalBytes: download?.total_bytes ?? 0,
    errorDetail: "",
  };
  if (starting) {
    return { ...base, phase: "starting" };
  }
  if (startError) {
    return { ...base, phase: "failed", errorDetail: startError };
  }
  if (isActiveDownload(download)) {
    const percent =
      typeof download?.progress === "number" ? Math.min(100, Math.max(0, Math.round(download.progress * 100))) : null;
    return { ...base, phase: "downloading", percent };
  }
  if (download?.status === "failed") {
    return { ...base, phase: "failed", errorDetail: download.error?.detail || download.stage || "unknown error" };
  }
  if (download?.status === "completed" && status?.cached) {
    return { ...base, phase: "ready", percent: 100 };
  }
  return { ...base, phase: "idle" };
};

export const formatDownloadBytes = (bytes: number, locale?: string): string => {
  const gigabytes = bytes / 1_000_000_000;
  const formatter = new Intl.NumberFormat(locale, { maximumFractionDigits: 1 });
  return gigabytes >= 1 ? `${formatter.format(gigabytes)} GB` : `${formatter.format(bytes / 1_000_000)} MB`;
};

const whisperStatusQueryOptions = (modelSize: string, enabled: boolean) =>
  queryOptions({
    queryKey: whisperModelQueryKey(modelSize),
    queryFn: ({ signal }) => apiClient.getWhisperModelStatus(modelSize, { signal }),
    enabled: Boolean(modelSize) && enabled,
    refetchInterval: (query) => (isActiveDownload(query.state.data?.download) ? pollingIntervals.liveMs : false),
  });

/**
 * Starts a background Whisper model download and polls its status until it finishes.
 * The backend joins an already running download, so repeated starts never duplicate work.
 *
 * Every download seen running is tracked until it finishes, even after the selection moves
 * to another model, so its completion still refreshes setup readiness and diagnostics.
 */
export function useWhisperModelDownload(modelSize: string, { enabled = true }: { enabled?: boolean } = {}) {
  const queryClient = useQueryClient();
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState("");
  const [trackedModels, setTrackedModels] = useState<string[]>([]);

  const statusQuery = useQuery(whisperStatusQueryOptions(modelSize, enabled));
  // Shares cache entries (and requests) with statusQuery for the selected model.
  const trackedQueries = useQueries({
    queries: trackedModels.map((model) => whisperStatusQueryOptions(model, enabled)),
  });

  const track = useCallback((model: string) => {
    setTrackedModels((current) => (current.includes(model) ? current : [...current, model]));
  }, []);

  useEffect(() => {
    setStartError("");
  }, [modelSize]);

  const refreshSetupStatus = useCallback(
    // A freshly cached model changes setup readiness and the diagnostics checklist.
    () =>
      Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.diagnostics }),
        queryClient.invalidateQueries({ queryKey: queryKeys.readiness }),
      ]),
    [queryClient],
  );

  // A download already running when its model is selected (for example, started on another page).
  const selectedDownloadActive = isActiveDownload(statusQuery.data?.download);
  useEffect(() => {
    if (selectedDownloadActive && modelSize) {
      track(modelSize);
    }
  }, [selectedDownloadActive, modelSize, track]);

  const finishedDownloads = trackedModels.flatMap((model, index) => {
    const download = trackedQueries[index]?.data?.download;
    return download && !isActiveDownload(download) ? [{ model, completed: download.status === "completed" }] : [];
  });
  const finishedKey = finishedDownloads.map(({ model, completed }) => `${model}:${completed}`).join("|");
  useEffect(() => {
    if (finishedDownloads.length === 0) {
      return;
    }
    const finishedModels = finishedDownloads.map(({ model }) => model);
    setTrackedModels((current) => current.filter((model) => !finishedModels.includes(model)));
    if (finishedDownloads.some(({ completed }) => completed)) {
      void refreshSetupStatus();
    }
    // finishedKey captures every change to finishedDownloads.
  }, [finishedKey, refreshSetupStatus]);

  const start = useCallback(async () => {
    if (!modelSize) {
      return;
    }
    setStartError("");
    setStarting(true);
    try {
      const status = await apiClient.postWhisperModelDownload(modelSize);
      // A status fetch started before the POST would otherwise land afterwards and erase the new job.
      await queryClient.cancelQueries({ queryKey: whisperModelQueryKey(modelSize) });
      // Seeding the cache with the queued/running state switches the status query into polling.
      queryClient.setQueryData(whisperModelQueryKey(modelSize), status);
      if (isActiveDownload(status.download)) {
        track(modelSize);
      } else if (status.download?.status === "completed") {
        // Finished before the first poll (for example, the model was already cached).
        await refreshSetupStatus();
      }
    } catch (caught) {
      setStartError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setStarting(false);
    }
  }, [modelSize, queryClient, refreshSetupStatus, track]);

  const view = deriveWhisperDownloadView(statusQuery.data, { starting, startError });
  return {
    statusQuery,
    view,
    start,
    isBusy: view.phase === "starting" || view.phase === "downloading",
  };
}
