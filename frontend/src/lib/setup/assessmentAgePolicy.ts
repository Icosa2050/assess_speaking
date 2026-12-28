import type { SharingRoute } from "@/lib/api/types";
import { readAgeBand, type AgeBand } from "@/lib/setup/ageGate";
import { readFeedbackMode, type AppPreferencesState } from "@/lib/state/sessionDraft";
import { LOCAL_TUTOR_ENABLED } from "@/lib/setup/tutorCapabilities";

export type AssessmentAgeMessageKey = "age_gate.blocked" | "age_gate.required" | "primary_setup.practice_only_tutor";

export class AssessmentAgeError extends Error {
  constructor(readonly messageKey: AssessmentAgeMessageKey) {
    super(messageKey);
    this.name = "AssessmentAgeError";
  }
}

export const routeUsesCloud = (route?: SharingRoute): boolean =>
  Boolean(route?.available && [route.audio, route.analysis, route.fallback].some(destination => destination && !destination.local));

export const assessmentAgeRestriction = (age: AgeBand | null, _route?: SharingRoute): AssessmentAgeMessageKey | null => {
  return age === "18_plus" ? null : age === "under_18" ? "age_gate.blocked" : "age_gate.required";
};

export const assessmentFeedbackRestriction = (age: AgeBand | null, route: SharingRoute | undefined,
  feedbackMode: AppPreferencesState["feedbackMode"]): AssessmentAgeMessageKey | null =>
  assessmentAgeRestriction(age, route) ||
  (!LOCAL_TUTOR_ENABLED && route?.analysis?.local && route.analysis.provider !== "chatgpt_handoff"
    ? "primary_setup.practice_only_tutor" : null) ||
  (feedbackMode === "chatgpt_handoff" && routeUsesCloud(route)
    ? "primary_setup.practice_only_tutor" : null);

export type ReadAssessmentMode = () => AppPreferencesState["feedbackMode"];

/** Final client boundary for every assessment-creating request, local or cloud. */
export const assertAssessmentAgeBeforeMutation = async (
  loadRoute: () => Promise<SharingRoute>, getFeedbackMode?: ReadAssessmentMode,
): Promise<void> => {
  const initialRestriction = assessmentAgeRestriction(readAgeBand());
  if (initialRestriction) throw new AssessmentAgeError(initialRestriction);
  // The screen can be more restrictive than storage (e.g. disabled local
  // accounts), and another window can also have saved practice only.
  const practice = readFeedbackMode() === "chatgpt_handoff" || getFeedbackMode?.() === "chatgpt_handoff";
  const route = practice ? await loadRoute() : undefined;
  const restriction = assessmentFeedbackRestriction(readAgeBand(), route, practice ? "chatgpt_handoff" : "openrouter");
  if (restriction) throw new AssessmentAgeError(restriction);
};
