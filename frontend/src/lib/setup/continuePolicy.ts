import type { AgeBand } from "@/lib/setup/ageGate";
import { LOCAL_TUTOR_ENABLED } from "@/lib/setup/tutorCapabilities";

type FeedbackMode = "openrouter" | "chatgpt_handoff";

export type SetupContinueInput = {
  ageBand: AgeBand | null;
  savedFeedbackMode: FeedbackMode | null;
  activeConnectionIsLocal: boolean;
  asrProvider: string | undefined;
  paidFallbackEnabled: boolean | undefined;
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
  action: "wait" | "age_required" | "under_16" | "other_ways" | "sign_in" | "navigate";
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
  if (!input.ageBand) return stay("age_required");
  if (input.ageBand === "under_16") return stay("under_16");

  if (!LOCAL_TUTOR_ENABLED && input.ageBand === "16_17") return navigate(input.target, "chatgpt_handoff");
  if (!LOCAL_TUTOR_ENABLED && input.activeConnectionIsLocal) return navigate(input.target, "chatgpt_handoff");

  // A saved practice-only preference cannot establish whether a configured Tutor works.
  const needsNormalProbe = input.savedFeedbackMode === "chatgpt_handoff" &&
    (input.ageBand === "18_plus" || input.activeConnectionIsLocal);
  const tutorReady = needsNormalProbe ? input.normalTutorReady : input.savedTutorReady;
  const tutorPending = needsNormalProbe ? input.normalTutorPending : input.savedTutorPending;

  if (input.ageBand === "16_17") {
    if (input.activeConnectionIsLocal && (input.cloudSettingsPending || tutorPending)) return stay("wait");
    const fullyLocal = input.activeConnectionIsLocal && tutorReady && input.asrProvider !== "groq" &&
      input.paidFallbackEnabled === false;
    return navigate(input.target, fullyLocal ? "openrouter" : "chatgpt_handoff");
  }

  // Navigation-only actions keep an adult's saved practice-only choice.
  if (!input.connectIfNeeded) return navigate(input.target, null);
  if (input.cloudSettingsPending || tutorPending) return stay("wait");
  if (tutorReady || input.primaryConnected) return navigate(input.target, "openrouter");
  if (!input.hasGatedFreeTutor) return navigate(input.target, "chatgpt_handoff");
  return stay("sign_in");
};
