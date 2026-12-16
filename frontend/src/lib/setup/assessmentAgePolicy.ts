import type { SharingRoute } from "@/lib/api/types";
import { readAgeBand, type AgeBand } from "@/lib/setup/ageGate";
import { readFeedbackMode, type AppPreferencesState } from "@/lib/state/sessionDraft";
import { LOCAL_TUTOR_ENABLED } from "@/lib/setup/tutorCapabilities";

export type AssessmentAgeMessageKey = "primary_setup.under_16_body" | "primary_setup.teen_no_tutor" | "primary_setup.age_required" | "primary_setup.practice_only_tutor";

export class AssessmentAgeError extends Error {
  constructor(readonly messageKey: AssessmentAgeMessageKey) {
    super(messageKey);
    this.name = "AssessmentAgeError";
  }
}

export const routeUsesCloud = (route?: SharingRoute): boolean =>
  Boolean(route?.available && [route.audio, route.analysis, route.fallback].some(destination => destination && !destination.local));

export const assessmentAgeRestriction = (age: AgeBand | null, route?: SharingRoute): AssessmentAgeMessageKey | null => {
  if (age === "under_16") return "primary_setup.under_16_body";
  if (!routeUsesCloud(route) || age === "18_plus") return null;
  return age === "16_17" ? "primary_setup.teen_no_tutor" : "primary_setup.age_required";
};

export const assessmentFeedbackRestriction = (age: AgeBand | null, route: SharingRoute | undefined,
  feedbackMode: AppPreferencesState["feedbackMode"]): AssessmentAgeMessageKey | null =>
  (!LOCAL_TUTOR_ENABLED && route?.analysis?.local && route.analysis.provider !== "chatgpt_handoff"
    ? "primary_setup.practice_only_tutor" : null) ||
  assessmentAgeRestriction(age, route) || (feedbackMode === "chatgpt_handoff" && routeUsesCloud(route)
    ? "primary_setup.practice_only_tutor" : null);

/** Final client boundary for every assessment-creating request. The route is
 * loaded for non-adults so a missing consent flag cannot bypass the age gate. */
export const assertAssessmentAgeBeforeMutation = async (loadRoute: () => Promise<SharingRoute>): Promise<void> => {
  const age = readAgeBand();
  if (age === "under_16") throw new AssessmentAgeError("primary_setup.under_16_body");
  if (age === "18_plus" && readFeedbackMode() !== "chatgpt_handoff") return;
  const route = await loadRoute();
  const restriction = assessmentFeedbackRestriction(readAgeBand(), route, readFeedbackMode());
  if (restriction) throw new AssessmentAgeError(restriction);
};
