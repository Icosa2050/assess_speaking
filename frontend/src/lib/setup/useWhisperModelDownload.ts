import { useCallback, useEffect, useRef, useState } from "react";
import { queryOptions, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { useStore } from "zustand";
import { createStore } from "zustand/vanilla";

import { apiClient } from "@/lib/api/client";
import type { WhisperModelDownloadState, WhisperModelStatusResponse } from "@/lib/api/types";
import { pollingIntervals, queryKeys } from "@/lib/query/queryClient";

export type WhisperDownloadPhase = "idle" | "starting" | "downloading" | "ready" | "failed";
export const LOCAL_WHISPER_MODEL = "large-v3-turbo";

export interface WhisperDownloadView {
  phase: WhisperDownloadPhase;
  /** 0-100 when the backend knows the total size, otherwise null. */
  percent: number | null;
  downloadedBytes: number;
  totalBytes: number;
  startedAt: string | null;
  errorDetail: string;
  errorCode: string;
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
    startedAt: download?.started_at ?? null,
    errorDetail: "",
    errorCode: "",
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
    return { ...base, phase: "failed", errorDetail: download.error?.detail || download.stage || "unknown error", errorCode: download.error?.code || "" };
  }
  if (download?.status === "completed" && status?.cached) {
    return { ...base, phase: "ready", percent: 100 };
  }
  if (status?.cached && !download) {
    return { ...base, phase: "ready", percent: 100 };
  }
  return { ...base, phase: "idle" };
};

export const formatDownloadBytes = (bytes: number, locale?: string): string => {
  const gigabytes = bytes / 1_000_000_000;
  const formatter = new Intl.NumberFormat(locale, { maximumFractionDigits: 1 });
  return gigabytes >= 1 ? `${formatter.format(gigabytes)} GB` : `${formatter.format(bytes / 1_000_000)} MB`;
};

export const displayWhisperCachePath = (path: string): string =>
  path.replace(/^\/(?:Users|home)\/[^/]+(?=\/)/, "~");

export const whisperStatusQueryOptions = (modelSize: string, enabled = true) =>
  queryOptions({
    queryKey: whisperModelQueryKey(modelSize),
    queryFn: ({ signal }) => apiClient.getWhisperModelStatus(modelSize, { signal }),
    enabled: Boolean(modelSize) && enabled,
    refetchInterval: (query) => (isActiveDownload(query.state.data?.download) ? pollingIntervals.liveMs : false),
    refetchIntervalInBackground: true,
  });

// Models with a download in progress. Module-level so tracking outlives the route that started it.
const trackedDownloads = createStore<{ models: string[] }>(() => ({ models: [] }));

export const trackWhisperDownload = (modelSize: string): void => {
  trackedDownloads.setState((state) =>
    state.models.includes(modelSize) ? state : { models: [...state.models, modelSize] },
  );
};

export const resetTrackedWhisperDownloads = (): void => {
  trackedDownloads.setState({ models: [] });
};

const useRefreshSetupStatus = () => {
  const queryClient = useQueryClient();
  return useCallback(
    // A freshly cached model changes setup readiness and the diagnostics checklist.
    () =>
      Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.diagnostics }),
        queryClient.invalidateQueries({ queryKey: queryKeys.readiness }),
      ]),
    [queryClient],
  );
};

/**
 * Polls every tracked Whisper download until it finishes and refreshes setup status on completion.
 * Mount once at the app root (AppFrame) so this keeps working after Setup or Settings unmounts,
 * or after the selection moves to another model.
 */
export function useWhisperDownloadCompletion(): void {
  const refreshSetupStatus = useRefreshSetupStatus();
  const trackedModels = useStore(trackedDownloads, (state) => state.models);
  // Shares cache entries (and requests) with a mounted route's status query for the same model.
  const trackedQueries = useQueries({
    queries: trackedModels.map((model) => whisperStatusQueryOptions(model)),
  });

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
    trackedDownloads.setState((state) => ({ models: state.models.filter((model) => !finishedModels.includes(model)) }));
    if (finishedDownloads.some(({ completed }) => completed)) {
      void refreshSetupStatus();
    }
    // finishedKey captures every change to finishedDownloads.
  }, [finishedKey, refreshSetupStatus]);
}

/**
 * Starts a background Whisper model download and shows the selected model's progress.
 * The backend joins an already running download, so repeated starts never duplicate work.
 * Completion handling lives in useWhisperDownloadCompletion, which outlives this route.
 */
export function useWhisperModelDownload(modelSize: string, { enabled = true }: { enabled?: boolean } = {}) {
  const queryClient = useQueryClient();
  const refreshSetupStatus = useRefreshSetupStatus();
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState("");
  const observedActive = useRef(false);
  const refreshedInitialTerminal = useRef(false);

  const statusQuery = useQuery(whisperStatusQueryOptions(modelSize, enabled));

  useEffect(() => {
    setStartError("");
    observedActive.current = false;
    refreshedInitialTerminal.current = false;
  }, [modelSize]);

  // A download already running when its model is selected (for example, after an app reload).
  const selectedDownloadActive = isActiveDownload(statusQuery.data?.download);
  useEffect(() => {
    if (selectedDownloadActive && modelSize) {
      observedActive.current = true;
      trackWhisperDownload(modelSize);
      void refreshSetupStatus();
    }
  }, [selectedDownloadActive, modelSize, refreshSetupStatus]);

  useEffect(() => {
    const terminal = statusQuery.data?.cached || statusQuery.data?.download?.status === "completed";
    if (modelSize && terminal && !observedActive.current && !refreshedInitialTerminal.current) {
      refreshedInitialTerminal.current = true;
      void refreshSetupStatus();
    }
  }, [modelSize, statusQuery.data?.cached, statusQuery.data?.download?.status, refreshSetupStatus]);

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
      if (status.cached || status.download?.status === "completed") {
        refreshedInitialTerminal.current = true;
      }
      if (isActiveDownload(status.download)) {
        trackWhisperDownload(modelSize);
      } else if (status.cached || status.download?.status === "completed") {
        // Finished before the first poll (for example, the model was already cached).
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
