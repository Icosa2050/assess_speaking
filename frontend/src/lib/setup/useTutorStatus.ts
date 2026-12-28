import { useEffect, useMemo, useSyncExternalStore } from "react";
import { useQuery, useQueryClient, type QueryClient } from "@tanstack/react-query";

import { apiClient } from "@/lib/api/client";
import type { FeedbackMode, ReadinessResponse, RuntimeSettingsResponse } from "@/lib/api/types";
import { queryKeys } from "@/lib/query/queryClient";
import type { SetupReadinessInput } from "./readiness";

type Selection = Pick<RuntimeSettingsResponse, "active_connection_id" | "tutor_revision">;

// Invalidation alone can reuse a first request that started before the write.
// The runtime prefix includes settings, cloud access and sharing destinations.
export async function refreshTutor(client: QueryClient) {
  const keys = [queryKeys.readiness, queryKeys.runtime, queryKeys.diagnostics];
  await Promise.all(keys.map(queryKey => client.cancelQueries({ queryKey })));
  await Promise.all(keys.map(queryKey => client.invalidateQueries({ queryKey })));
}

export function useTutorStatus({ feedbackMode, enabled = true, settings }: {
  feedbackMode?: FeedbackMode;
  enabled?: boolean;
  settings?: Selection;
} = {}) {
  const client = useQueryClient();
  const savedRevision = () => client.getQueryData<Selection>(["runtime", "settings"])?.tutor_revision ?? 0;
  const latest = useSyncExternalStore(client.getQueryCache().subscribe, savedRevision);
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
    rechecking: enabled && query.isRefetching && !failed && !query.failureCount && !outdated && !mismatch &&
      (query.data?.tutor?.can_request ?? query.data?.checks.some(check => check.key === "ai_tutor" && check.state === "available")) === true,
    tutorFor: (id: string) => id && id === active ? data?.tutor : undefined,
  };
}
