import { useQuery } from "@tanstack/react-query";

import { apiClient } from "@/lib/api/client";
import { queryKeys } from "@/lib/query/queryClient";
import { useAppStore } from "@/lib/state/appStore";

export const useReadiness = (effectiveFeedbackMode?: "chatgpt_handoff" | "openrouter", enabled = true) => {
  const savedFeedbackMode = useAppStore((state) => state.preferences.feedbackMode);
  const feedbackMode = effectiveFeedbackMode ?? savedFeedbackMode;
  return useQuery({
    queryKey: feedbackMode === "chatgpt_handoff" ? [...queryKeys.readiness, feedbackMode] : queryKeys.readiness,
    queryFn: () => apiClient.getReadiness(undefined, feedbackMode),
    enabled,
    // The backend bounds local probes and never makes a paid cloud call. Sharing
    // this query also avoids probing again on every route render.
    staleTime: 60_000,
  });
};
