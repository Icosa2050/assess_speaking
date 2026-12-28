import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import { useMutation, useQuery, useQueryClient, type QueryClient } from "@tanstack/react-query";

import { apiClient } from "@/lib/api/client";
import type { FeedbackMode, ReadinessResponse, RuntimeSettingsConnection, RuntimeSettingsResponse } from "@/lib/api/types";
import { queryKeys } from "@/lib/query/queryClient";
import { useAppStore } from "@/lib/state/appStore";
import { LOCAL_TUTOR_ENABLED, isLocalTutorConnection } from "./tutorCapabilities";
import { applyModeWhenIdle, useTakeState } from "./useTakeGuard";
import { buildSetupReadinessRows, readinessRowDetail, type SetupReadinessInput } from "./readiness";

// Older backends expose only the checklist projection.
export const canRequestTutor = (response?: ReadinessResponse) => response?.tutor?.can_request ??
  Boolean(response?.checks.some(check => check.key === "ai_tutor" && check.state === "available"));

export function deferredTutorText(preview: Pick<ReturnType<typeof useTutorStatus>, "data" | "isError">,
  translate: Parameters<typeof readinessRowDetail>[1]) {
  if (preview.isError) return translate("first_run.readiness_backend_unavailable");
  if (canRequestTutor(preview.data)) return translate("tutor_access.tutor_after_take");
  const row = buildSetupReadinessRows({ readiness: preview.data, readinessPending: !preview.data })
    .find(check => check.key === "ai_tutor");
  return row ? readinessRowDetail(row, translate) : translate("runtime_setup.setup_guide_loading");
}

type Selection = Pick<RuntimeSettingsResponse, "active_connection_id" | "tutor_revision">;

// Invalidation alone can reuse a first request that started before the write.
// The runtime prefix includes settings, cloud access and sharing destinations.
export async function refreshTutor(client: QueryClient) {
  const keys = [queryKeys.readiness, queryKeys.runtime, queryKeys.diagnostics];
  await Promise.all(keys.map(queryKey => client.cancelQueries({ queryKey })));
  await Promise.all(keys.map(queryKey => client.invalidateQueries({ queryKey })));
}

type AcceptedChoice = Pick<RuntimeSettingsResponse, "tutor_revision" | "tutor_intent">;

export function useAcceptTutorChoice(revision?: number) {
  const client = useQueryClient();
  const setMode = useAppStore(state => state.setFeedbackMode);
  return (response: AcceptedChoice, intent: "local" | "tutor", access?: { id: string; model: string }) => {
    const key = ["runtime", "settings"];
    const saved = client.getQueryData<RuntimeSettingsResponse>(key);
    const accepted = response.tutor_revision;
    if ((saved?.tutor_revision ?? 0) > (accepted ?? revision ?? 0)) return;

    // Cancel pre-write reads first, since cancellation restores their old data.
    const refreshing = refreshTutor(client);
    if (saved && accepted !== undefined) {
      client.setQueryData(key, {
        ...saved, tutor_intent: response.tutor_intent ?? intent, tutor_revision: accepted, acceptedChoice: true,
        active_connection_id: access?.id ?? saved.active_connection_id,
        connections: access ? saved.connections.map(c => c.connection_id === access.id
          ? { ...c, is_default: true, model: access.model } : { ...c, is_default: false }) : saved.connections,
      });
    } else {
      // Older backends do not return a revision.
      applyModeWhenIdle(setMode, intent === "local" ? "chatgpt_handoff" : "openrouter");
    }
    return refreshing;
  };
}

export function useTutorChoice(revision?: number, savedIntent?: RuntimeSettingsResponse["tutor_intent"],
  active?: RuntimeSettingsConnection | null) {
  const practice = useAppStore(state => state.preferences.feedbackMode === "chatgpt_handoff");
  const deferred = useTakeState() !== "idle" && practice && savedIntent === "tutor" &&
    Boolean(active && (LOCAL_TUTOR_ENABLED || !isLocalTutorConnection(active)));
  const client = useQueryClient();
  const accept = useAcceptTutorChoice(revision);
  const submitting = useRef(false);
  const trigger = useRef<HTMLElement | null>(null);
  const mutation = useMutation({
    retry: false,
    onSettled: () => { submitting.current = false; },
    mutationFn: async (intent: "tutor" | "local") => {
      if (revision === undefined) throw new Error("Missing Tutor revision");
      return apiClient.patchRuntimePreferences({ tutor_intent: intent, expected_revision: revision });
    },
    onSuccess: (response, intent) => { accept(response, intent); },
    onError: async error => {
      if (revision === undefined || "responseStatus" in error && error.responseStatus === 409) await refreshTutor(client);
    },
  });
  const error = mutation.error;
  useEffect(() => {
    if (!mutation.isPending && error && document.activeElement === document.body) trigger.current?.focus();
  }, [mutation.isPending, error]);
  const choose: typeof mutation.mutate = (intent, options) => {
    if (submitting.current) return;
    submitting.current = true;
    trigger.current = document.activeElement as HTMLElement | null;
    mutation.mutate(intent, options);
  };
  return { choose, deferred, pending: mutation.isPending, message: error &&
    ("responseStatus" in error && error.responseStatus === 409 ? "tutor_access.choice_changed" : "tutor_access.choice_failed") };
}

export function useTutorStatus({ feedbackMode, enabled = true, settings }: {
  feedbackMode?: FeedbackMode;
  enabled?: boolean;
  settings?: Selection;
} = {}) {
  const client = useQueryClient();
  const savedRevision = () => client.getQueryData<Selection>(["runtime", "settings"])?.tutor_revision ?? 0;
  const subscribe = useCallback((notify: () => void) => client.getQueryCache().subscribe(({ type, query }) => {
    if ((type === "updated" || type === "removed") && query.queryKey[0] === "runtime" && query.queryKey[1] === "settings") notify();
  }), [client]);
  const latest = useSyncExternalStore(subscribe, savedRevision);
  const context = feedbackMode === "openrouter" ? queryKeys.readiness : [...queryKeys.readiness, feedbackMode ?? "saved"];
  const active = settings?.active_connection_id;
  const revision = settings?.tutor_revision;
  const key = settings ? [...context, active, revision] : context;
  const query = useQuery({
    queryKey: key,
    queryFn: async ({ signal }) => {
      const result = await apiClient.getReadiness({ signal }, feedbackMode);
      const previous = client.getQueryData<ReadinessResponse>(key)?.tutor?.revision;
      if (result.tutor && result.tutor.revision < Math.max(previous ?? 0, savedRevision(), revision ?? 0)) {
        throw new Error("Tutor settings changed");
      }
      return result;
    },
    enabled,
    staleTime: 60_000,
  });

  // React Query retains data on background refresh and on error. Neither
  // result is evidence that the current account can still receive a take.
  const outdated = query.data?.tutor !== undefined && query.data.tutor.revision < latest;
  const { refetch, isFetching, isError: failed } = query;
  useEffect(() => {
    if (enabled && outdated && !isFetching && !failed) void refetch({ cancelRefetch: false });
  }, [enabled, outdated, isFetching, failed, refetch]);
  const isPending = enabled && (query.isPending || isFetching || (outdated && !failed));
  const mismatch = revision !== undefined && query.data?.tutor && query.data.tutor.revision !== revision;
  const isError = enabled && !isPending && (failed || Boolean(mismatch));
  const data = enabled && !isPending && !isError ? query.data : undefined;
  // Hide old success during a recheck, but keep known blockers and their
  // repair actions consistent with the retained recording prerequisites.
  const recording = useMemo<SetupReadinessInput["readiness"]>(() => {
    if (!enabled || data || !query.data) return data;
    const { ready, checks } = query.data;
    if (!checks.some(check => check.key === "ai_tutor" && check.state === "available")) {
      return { ready, checks };
    }
    const tutorRefresh: "loading" | "unavailable" = isPending ? "loading" : "unavailable";
    return { ready, tutor: undefined, checks: checks.filter(check => check.key !== "ai_tutor"), tutorRefresh };
  }, [enabled, data, query.data, isPending]);
  return {
    recording, data, isPending, isError, refetch, tutor: data?.tutor,
    tutorFor: (id: string) => {
      const account = settings ?? client.getQueryData<Selection>(["runtime", "settings"]);
      return id && id === account?.active_connection_id && account.tutor_revision === data?.tutor?.revision
        ? data?.tutor : undefined;
    },
  };
}
