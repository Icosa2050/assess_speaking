import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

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

/**
 * Starts a background Whisper model download and polls its status until it finishes.
 * The backend joins an already running download, so repeated starts never duplicate work.
 */
export function useWhisperModelDownload(modelSize: string, { enabled = true }: { enabled?: boolean } = {}) {
  const queryClient = useQueryClient();
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState("");
  const previousStatus = useRef<string | undefined>(undefined);

  const statusQuery = useQuery({
    queryKey: whisperModelQueryKey(modelSize),
    queryFn: ({ signal }) => apiClient.getWhisperModelStatus(modelSize, { signal }),
    enabled: Boolean(modelSize) && enabled,
    refetchInterval: (query) => (isActiveDownload(query.state.data?.download) ? pollingIntervals.liveMs : false),
  });

  useEffect(() => {
    setStartError("");
    previousStatus.current = undefined;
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

  const downloadStatus = statusQuery.data?.download?.status;
  useEffect(() => {
    const wasActive = previousStatus.current === "queued" || previousStatus.current === "running";
    previousStatus.current = downloadStatus;
    if (wasActive && downloadStatus === "completed") {
      void refreshSetupStatus();
    }
  }, [downloadStatus, refreshSetupStatus]);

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
      const finishedAlready = status.download?.status === "completed";
      if (finishedAlready) {
        // Finished before the first poll (for example, the model was already cached).
        previousStatus.current = "completed";
      }
      // Seeding the cache with the queued/running state switches the status query into polling.
      queryClient.setQueryData(whisperModelQueryKey(modelSize), status);
      if (finishedAlready) {
        await refreshSetupStatus();
      }
    } catch (caught) {
      setStartError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setStarting(false);
    }
  }, [modelSize, queryClient, refreshSetupStatus]);

  const view = deriveWhisperDownloadView(statusQuery.data, { starting, startError });
  return {
    statusQuery,
    view,
    start,
    isBusy: view.phase === "starting" || view.phase === "downloading",
  };
}
