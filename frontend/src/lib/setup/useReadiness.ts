import type { FeedbackMode } from "@/lib/api/types";
import { useAppStore } from "@/lib/state/appStore";
import { useTutorStatus } from "./useTutorStatus";

export const useReadiness = (effectiveFeedbackMode?: FeedbackMode, enabled = true) => {
  const savedFeedbackMode = useAppStore((state) => state.preferences.feedbackMode);
  const status = useTutorStatus({ feedbackMode: effectiveFeedbackMode ?? savedFeedbackMode, enabled });
  return { ...status, data: status.recording, tutorPending: status.isPending, isPending: status.isPending && !status.recording };
};
