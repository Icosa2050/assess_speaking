import { describe, expect, it } from "vitest";

import { createAppStore, selectCanSubmitAssessment } from "./appStore";

describe("app store recording jobs", () => {
  it.each([true, false])("starts a clean practice with preservePreferences=%s", (preservePreferences) => {
    const store = createAppStore({
      preferences: { activeConnectionId: "conn-primary", setupComplete: true },
      draft: {
        speakerId: "maria",
        themeId: "travel",
        promptText: "Describe a trip",
        retryOfSessionId: "prior-attempt",
      },
      recording: { audioPath: "/tmp/take.wav", durationSec: 40, inputMethod: "upload" },
      review: { reportId: "/tmp/report.json" },
    });
    const oldSessionId = store.getState().draft.sessionId;

    if (preservePreferences) {
      store.getState().beginNewSession();
    } else {
      store.getState().beginNewSession({ preservePreferences: false });
    }

    const state = store.getState();
    expect(state.draft.speakerId).toBe(preservePreferences ? "maria" : "");
    expect(state.preferences.activeConnectionId).toBe(preservePreferences ? "conn-primary" : "");
    expect(state.draft.sessionId).not.toBe(oldSessionId);
    expect(state.draft.promptText).toBe("");
    expect(state.draft.retryOfSessionId).toBe("");
    expect(state.recording.audioPath).toBe("");
    expect(state.review.reportId).toBe("");
  });

  it("links each retry to the saved report session, and clears the link for a new task", () => {
    const store = createAppStore({
      draft: { promptText: "Explain your choice", cefrLevel: "C1", labelInput: "Verona P3" },
      recording: { labelInput: "Verona P3" },
      review: { reportId: "/tmp/report.json", payload: { report: { session_id: "saved-first" } } },
    });
    const originalDraftId = store.getState().draft.sessionId;
    store.getState().clearAttempt({ keepSetup: true });
    expect(store.getState().draft.retryOfSessionId).toBe("saved-first");
    expect(store.getState().draft.sessionId).not.toBe(originalDraftId);
    expect(store.getState().draft.cefrLevel).toBe("C1");
    expect(store.getState().draft.promptText).toBe("Explain your choice");
    expect(store.getState().draft.labelInput).toBe("");
    expect(store.getState().recording.labelInput).toBe("");
    store.getState().updateReview({ payload: { report: { session_id: "saved-second" } } });
    store.getState().clearAttempt({ keepSetup: true });
    expect(store.getState().draft.retryOfSessionId).toBe("saved-second");
    store.getState().clearAttempt({ keepSetup: false });
    expect(store.getState().draft.retryOfSessionId).toBe("");
  });

  it.each([
    { speakerId: "another learner" },
    { learningLanguage: "en" },
    { themeId: "different-task" },
    { promptText: "Different prompt" },
    { taskFamily: "travel_narrative" as const },
    { cefrLevel: "C1" as const },
    { durationSec: 120 as const },
  ])("drops a carried goal when practice identity changes: %j", change => {
    const store = createAppStore({ draft: {
      speakerId: "learner", learningLanguage: "it", themeId: "trip", promptText: "Describe a trip",
      retryOfSessionId: "first", coachingGoal: "Add a closing sentence", retryGoalEligible: true,
    }, retryRestorePending: true });
    store.getState().updateDraft(change);
    expect(store.getState().draft).toMatchObject({ retryOfSessionId: "", coachingGoal: "", retryGoalEligible: false });
    expect(store.getState().retryRestorePending).toBe(false);
  });

  it.each(["upload", "assessment"])("allows retry after an %s failure without losing the recording", (phase) => {
    const store = createAppStore({
      draft: { speakerId: "learner", themeId: "travel", promptText: "Describe a trip", cefrLevel: "B1" },
      recording: { audioPath: "/tmp/take.wav", durationSec: 40, inputMethod: "upload" },
    });
    expect(selectCanSubmitAssessment(store.getState())).toBe(true);

    if (phase === "upload") {
      store.getState().setRecordingError("Connection dropped");
    } else {
      store.getState().setRecordingJob({ status: "failed", error: "Provider unavailable" });
    }

    expect(store.getState().recording.audioPath).toBe("/tmp/take.wav");
    expect(selectCanSubmitAssessment(store.getState())).toBe(true);
    store.getState().clearRecording();
    expect(selectCanSubmitAssessment(store.getState())).toBe(false);
  });

  it.each(["upload", "assessment"])("does not relabel a short take ready after an %s failure", phase => {
    const store = createAppStore({
      draft: { speakerId: "learner", themeId: "travel", promptText: "Describe a trip", cefrLevel: "B1" },
      recording: { audioPath: "/tmp/short.wav", durationSec: 1, inputMethod: "upload" },
    });
    if (phase === "upload") store.getState().setRecordingError("Upload failed");
    else store.getState().setRecordingJob({ status: "failed", error: "Assessment failed" });
    expect(store.getState().recording.status).toBe("idle");
    expect(selectCanSubmitAssessment(store.getState())).toBe(false);
  });

  const assessingSeed = (error = "") =>
    ({
      recording: {
        audioPath: "/tmp/audio.wav",
        inputDigest: "abc",
        inputMethod: "upload",
        status: "assessing",
        assessmentState: "running",
        error,
        job: {
          assessmentId: "asmt-1",
          status: "running",
          phase: "running",
          progress: 0.5,
          error: "",
          reportPath: "",
        },
      },
    }) as const;

  it("does not store undefined when a failed job omits an error", () => {
    const store = createAppStore(assessingSeed());

    store.getState().setRecordingJob({ status: "failed", error: undefined });

    expect(store.getState().recording.error).toBe("");
  });

  it("preserves the visible error when a partial failed job omits an error", () => {
    const store = createAppStore(assessingSeed("Connection dropped"));

    store.getState().setRecordingJob({ status: "failed", error: undefined });

    expect(store.getState().recording.error).toBe("Connection dropped");
  });

  it("preserves the visible error when a partial cancelled job omits an error", () => {
    const store = createAppStore(assessingSeed("Cancelled while offline"));

    store.getState().setRecordingJob({ status: "cancelled", error: undefined });

    expect(store.getState().recording.error).toBe("Cancelled while offline");
  });
});

describe("microphone calibration", () => {
  it("requires explicit calibration and preserves it across new practices", () => {
    const store = createAppStore();
    store.getState().setMicrophoneStatus("ready");
    expect(store.getState().microphoneSetupPassed).toBe(false);
    store.getState().setMicrophoneSetupPassed(true);
    store.getState().beginNewSession();
    expect(store.getState().microphoneSetupPassed).toBe(true);
  });
  it.each(["device", "processing", "permission", "capture error"])("invalidates calibration after %s changes", change => {
    const store = createAppStore({ microphoneStatus: "ready", microphoneSetupPassed: true });
    if (change === "device") store.getState().setMicrophoneDeviceId("another-mic");
    if (change === "processing") store.getState().setMicrophoneVoiceProcessing(false);
    if (change === "permission") store.getState().invalidateMicrophoneSetup();
    if (change === "capture error") store.getState().setMicrophoneStatus("missing");
    expect(store.getState().microphoneSetupPassed).toBe(false);
  });
});
