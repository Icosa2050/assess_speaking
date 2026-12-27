import { describe, expect, it, vi } from "vitest";

import { decideSetupContinue, type SetupContinueInput } from "@/lib/setup/continuePolicy";

vi.mock("@/lib/setup/tutorCapabilities", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/setup/tutorCapabilities")>(), LOCAL_TUTOR_ENABLED: false,
}));

const input: SetupContinueInput = {
  ageBand: "18_plus", savedFeedbackMode: null, activeConnectionIsLocal: false,
  cloudSettingsPending: false,
  savedTutorReady: true, savedTutorPending: false, normalTutorReady: true,
  normalTutorPending: false, hasGatedFreeTutor: false, primaryConnected: false,
  connectIfNeeded: true, target: "/session-setup",
};

describe("Setup Continue", () => {
  it.each([
    [null, "not set up", "choose_feedback", null],
    [null, "incomplete", "choose_feedback", null],
    [null, "ready", "navigate", "openrouter"],
    ["chatgpt_handoff", "not set up", "navigate", "chatgpt_handoff"],
    ["chatgpt_handoff", "incomplete", "navigate", "chatgpt_handoff"],
    ["chatgpt_handoff", "ready", "navigate", "chatgpt_handoff"],
    ["openrouter", "not set up", "choose_feedback", null],
    ["openrouter", "incomplete", "choose_feedback", null],
    ["openrouter", "ready", "navigate", "openrouter"],
  ] as const)("keeps the explicit mode decision for %s preference and %s Tutor", (savedFeedbackMode, tutorState, action, feedbackMode) => {
    const ready = tutorState === "ready";
    const decision = decideSetupContinue({...input, savedFeedbackMode,
      savedTutorReady:ready, normalTutorReady:ready});
    expect(decision).toEqual({action, feedbackMode,
      route:action === "navigate" ? "/session-setup" : null, signIn:false});
  });
  it.each([null, "under_18"] as const)("blocks %s before any setup route", ageBand => {
    expect(decideSetupContinue({ ...input, ageBand })).toEqual({
      action: "age_required", feedbackMode: null, route: null, signIn: false,
    });
  });

  it("continues a ready adult", () => {
    expect(decideSetupContinue(input)).toEqual({
      action: "navigate", feedbackMode: "openrouter", route: "/session-setup", signIn: false,
    });
  });

  it("keeps an adult's saved practice-only choice on navigation", () => {
    expect(decideSetupContinue({ ...input, savedFeedbackMode: "chatgpt_handoff", connectIfNeeded: false }).feedbackMode).toBeNull();
  });

  it("asks before using practice only for a local connection when local Tutor is unavailable", () => {
    expect(decideSetupContinue({ ...input, activeConnectionIsLocal: true }).action).toBe("choose_feedback");
  });

  it.each(["en", "it"])("asks for a choice instead of silently dropping Tutor in %s practice", () => {
    expect(decideSetupContinue({ ...input, savedTutorReady: false, normalTutorReady: false,
      primaryConnected: false, savedFeedbackMode: "openrouter" })).toEqual({
      action: "choose_feedback", feedbackMode: null, route: null, signIn: false,
    });
  });

  it("respects a saved explicit practice-only choice", () => {
    expect(decideSetupContinue({ ...input, savedFeedbackMode: "chatgpt_handoff",
      savedTutorReady: false, normalTutorReady: false })).toEqual({
      action: "navigate", feedbackMode: "chatgpt_handoff", route: "/session-setup", signIn: false,
    });
  });
});
