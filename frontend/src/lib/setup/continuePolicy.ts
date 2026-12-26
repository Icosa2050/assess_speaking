import type { AgeBand } from "@/lib/setup/ageGate";
import { LOCAL_TUTOR_ENABLED } from "@/lib/setup/tutorCapabilities";

type FeedbackMode = "openrouter" | "chatgpt_handoff";

export type SetupContinueInput = {
  ageBand: AgeBand | null;
  savedFeedbackMode: FeedbackMode | null;
  activeConnectionIsLocal: boolean;
  cloudSettingsPending: boolean;
  savedTutorReady: boolean;
  savedTutorPending: boolean;
  normalTutorReady: boolean;
  normalTutorPending: boolean;
  hasGatedFreeTutor: boolean;
  primaryConnected: boolean;
  connectIfNeeded: boolean;
  target: string;
};

export type SetupContinueDecision = {
  action: "wait" | "age_required" | "other_ways" | "sign_in" | "choose_feedback" | "navigate";
  feedbackMode: FeedbackMode | null;
  route: string | null;
  signIn: boolean;
};

const stay = (action: Exclude<SetupContinueDecision["action"], "navigate">): SetupContinueDecision => ({
  action, feedbackMode: null, route: null, signIn: action === "sign_in",
});

const navigate = (route: string, feedbackMode: FeedbackMode | null): SetupContinueDecision => ({
  action: "navigate", feedbackMode, route, signIn: false,
});

export const decideSetupContinue = (input: SetupContinueInput): SetupContinueDecision => {
  if (input.ageBand !== "18_plus") return stay("age_required");
  if (!LOCAL_TUTOR_ENABLED && input.activeConnectionIsLocal && input.savedFeedbackMode !== "chatgpt_handoff") return stay("choose_feedback");

  // A saved practice-only preference cannot establish whether a configured Tutor works.
  const needsNormalProbe = input.savedFeedbackMode === "chatgpt_handoff";
  const tutorReady = needsNormalProbe ? input.normalTutorReady : input.savedTutorReady;
  const tutorPending = needsNormalProbe ? input.normalTutorPending : input.savedTutorPending;

  // Navigation-only actions keep an adult's saved practice-only choice.
  if (!input.connectIfNeeded) return navigate(input.target, null);
  if (input.cloudSettingsPending || tutorPending) return stay("wait");
  if (input.savedFeedbackMode === "chatgpt_handoff") return navigate(input.target, "chatgpt_handoff");
  if (tutorReady || input.primaryConnected) return navigate(input.target, "openrouter");
  return stay("choose_feedback");
};
