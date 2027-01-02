import { createContext, createElement, useContext, useEffect, useRef, type ReactNode } from "react";
import { useStore } from "zustand";
import { createStore, type StoreApi } from "zustand/vanilla";

import { INTERNAL_V5 } from "@/lib/navigation";
import type { MicrophoneStatus } from "@/lib/setup/microphone";
import {
  clearMicrophoneCheck,
  forgetInlineCheck,
  deviceChangeInvalidates,
  listAudioInputs,
  persistMicrophoneCheck,
  persistMicrophoneChoice,
  readMicrophoneCheck,
  readMicrophoneChoice,
  rememberedInputMissing,
} from "@/lib/setup/microphoneCheck";
import { persistAppearance, persistPalette, type Appearance, type Palette } from "./appearance";
import { desktopBridge } from "@/lib/runtime/desktopBridge";
import { clearRetryDraft, persistRetryDraft, readRetryDraft } from "./retryBriefStorage";

import { detectPreferredUiLocale, resolveUiLocale } from "@/lib/i18n";
import { isReviewableTake } from "@/lib/recordingPolicy";

import {
  buildAppPreferences,
  buildNavigationState,
  buildRecordingState,
  buildReviewState,
  buildSessionDraft,
  persistFeedbackMode,
  hasRecordingAttachment,
  hasSetupDraft,
  type AppPreferencesState,
  type AssessmentJobState,
  type NavigationState,
  type RecordingState,
  type ReviewState,
  type SessionDraft,
} from "./sessionDraft";

export interface AppStoreState {
  microphoneStatus: MicrophoneStatus;
  microphoneSetupPassed: boolean;
  microphoneDeviceId: string;
  microphoneVoiceProcessing: boolean;
  preferences: AppPreferencesState;
  draft: SessionDraft;
  recording: RecordingState;
  review: ReviewState;
  navigation: NavigationState;
  retryRestorePending: boolean;
}

export type AppStoreSeed = Partial<{
  microphoneStatus: MicrophoneStatus;
  microphoneSetupPassed: boolean;
  microphoneDeviceId: string;
  microphoneVoiceProcessing: boolean;
  preferences: Partial<AppPreferencesState>;
  draft: Partial<SessionDraft>;
  recording: Partial<RecordingState>;
  review: Partial<ReviewState>;
  navigation: Partial<NavigationState>;
  retryRestorePending: boolean;
}>;

export interface AppStoreActions {
  setMicrophoneStatus: (status: MicrophoneStatus) => void;
  setMicrophoneSetupPassed: (passed: boolean) => void;
  setMicrophoneDeviceId: (deviceId: string) => void;
  setMicrophoneVoiceProcessing: (enabled: boolean) => void;
  invalidateMicrophoneSetup: () => void;
  setUiLocale: (locale: string) => void;
  setAppearance: (appearance: Appearance) => void;
  setPalette: (palette: Palette) => void;
  setActiveConnectionId: (connectionId: string) => void;
  setFeedbackMode: (mode: AppPreferencesState["feedbackMode"]) => void;
  setCurrentPage: (pageId: string) => void;
  setReturnTo: (pageId: string) => void;
  beginNewSession: (options?: { preservePreferences?: boolean }) => void;
  updateDraft: (updates: Partial<SessionDraft>) => void;
  applySetup: (updates: Partial<SessionDraft>) => void;
  updateRecording: (updates: Partial<RecordingState>) => void;
  updateRecordingInputs: (labelInput: string, notesInput: string) => void;
  setRecordingError: (message: string) => void;
  setRecordingAssessing: (job?: Partial<AssessmentJobState>) => void;
  setRecordingJob: (job: Partial<AssessmentJobState>) => void;
  clearRecording: (options?: { preserveInputs?: boolean }) => void;
  updateReview: (updates: Partial<ReviewState>) => void;
  clearAttempt: (options?: { keepSetup?: boolean }) => void;
  confirmRetryRestore: () => void;
  discardRetryRestore: () => void;
}

export type AppStore = AppStoreState & AppStoreActions;
export type AppStoreApi = StoreApi<AppStore>;

const buildAppStoreState = (seed: AppStoreSeed = {}): AppStoreState => {
  const preferredLocale = resolveUiLocale(
    seed.preferences?.uiLocale ?? detectPreferredUiLocale(),
  );

  return {
    microphoneStatus: seed.microphoneStatus ?? "unknown",
    microphoneSetupPassed: seed.microphoneSetupPassed ?? false,
    microphoneDeviceId: seed.microphoneDeviceId ?? "",
    microphoneVoiceProcessing: seed.microphoneVoiceProcessing ?? true,
    preferences: buildAppPreferences({
      ...seed.preferences,
      uiLocale: preferredLocale,
    }),
    draft: buildSessionDraft(seed.draft),
    recording: buildRecordingState(seed.recording),
    review: buildReviewState(seed.review),
    navigation: buildNavigationState(seed.navigation),
    retryRestorePending: seed.retryRestorePending ?? false,
  };
};

const retryContextChanged = (draft: SessionDraft, updates: Partial<SessionDraft>): boolean =>
  Boolean(draft.retryOfSessionId) &&
  (["speakerId", "learningLanguage", "themeId", "promptId", "promptText", "taskFamily", "cefrLevel", "durationSec"] as const)
    .some(key => key in updates && (key === "speakerId"
      ? updates.speakerId?.trim().toLowerCase() !== draft.speakerId.trim().toLowerCase()
      : updates[key] !== draft[key]));

const hasReviewableAttachment = (recording: RecordingState): boolean =>
  hasRecordingAttachment(recording) &&
  isReviewableTake(recording.durationSec);

export const createAppStore = (seed: AppStoreSeed = {}): AppStoreApi => {
  const initialState = buildAppStoreState(seed);

  return createStore<AppStore>()((set) => ({
    ...initialState,
    setMicrophoneStatus: (microphoneStatus) => set(state => ({
      microphoneStatus,
      microphoneSetupPassed: ["unknown", "ready", "needs_review"].includes(microphoneStatus) ? state.microphoneSetupPassed : false,
    })),
    setMicrophoneSetupPassed: (microphoneSetupPassed) => set({ microphoneSetupPassed }),
    setMicrophoneDeviceId: (microphoneDeviceId) => set({ microphoneDeviceId, microphoneSetupPassed: false, microphoneStatus: "unknown" }),
    setMicrophoneVoiceProcessing: (microphoneVoiceProcessing) => set({ microphoneVoiceProcessing, microphoneSetupPassed: false, microphoneStatus: "unknown" }),
    invalidateMicrophoneSetup: () => set({ microphoneSetupPassed: false, microphoneStatus: "unknown" }),
    setUiLocale: (locale) =>
      set((state) => ({
        preferences: {
          ...state.preferences,
          uiLocale: resolveUiLocale(locale),
        },
      })),
    setPalette: (palette) => {
      persistPalette(palette);
      set((state) => ({ preferences: { ...state.preferences, palette } }));
    },
    setAppearance: (appearance) => {
      persistAppearance(appearance);
      set((state) => ({ preferences: { ...state.preferences, appearance } }));
    },
    setActiveConnectionId: (connectionId) =>
      set((state) => ({
        preferences: {
          ...state.preferences,
          activeConnectionId: String(connectionId || "").trim(),
        },
      })),
    setFeedbackMode: (mode) => {
      persistFeedbackMode(mode);
      set((state) => ({ preferences: { ...state.preferences, feedbackMode: mode } }));
    },
    setCurrentPage: (pageId) =>
      set((state) => ({
        navigation: {
          ...state.navigation,
          currentPage: pageId,
        },
      })),
    setReturnTo: (pageId) =>
      set((state) => ({
        navigation: {
          ...state.navigation,
          returnTo: pageId,
        },
      })),
    beginNewSession: ({ preservePreferences = true } = {}) =>
      set((state) => ({
        preferences: preservePreferences
          ? state.preferences
          : buildAppPreferences({
              uiLocale: resolveUiLocale(state.preferences.uiLocale),
            }),
        draft: buildSessionDraft({
          speakerId: preservePreferences ? state.draft.speakerId : "",
        }),
        recording: buildRecordingState(),
        review: buildReviewState(),
        navigation: buildNavigationState(),
        retryRestorePending: false,
      })),
    updateDraft: (updates) =>
      set((state) => ({
        draft: buildSessionDraft({
          ...state.draft,
          ...updates,
          ...(retryContextChanged(state.draft, updates)
            ? { retryOfSessionId: "", coachingGoal: "", retryGoalEligible: false } : {}),
        }),
        retryRestorePending: retryContextChanged(state.draft, updates) ? false : state.retryRestorePending,
      })),
    applySetup: (updates) =>
      set(() => {
        const nextDraft = buildSessionDraft(updates);
        const promptId =
          updates.promptId ??
          (nextDraft.themeId
            ? `${nextDraft.themeId}-${nextDraft.cefrLevel.toLowerCase()}`
            : nextDraft.promptId);

        return {
          draft: {
            ...nextDraft,
            promptId,
          },
          recording: buildRecordingState({ labelInput: nextDraft.labelInput }),
          review: buildReviewState(),
          retryRestorePending: false,
        };
      }),
    updateRecording: (updates) =>
      set((state) => ({
        recording: buildRecordingState({
          ...state.recording,
          ...updates,
        }),
      })),
    updateRecordingInputs: (labelInput, notesInput) =>
      set((state) => ({
        recording: buildRecordingState({
          ...state.recording,
          labelInput,
          notesInput,
        }),
      })),
    setRecordingError: (message) =>
      set((state) => ({
        recording: buildRecordingState({
          ...state.recording,
          status: hasReviewableAttachment(state.recording) ? "ready" : "idle",
          assessmentState: state.recording.job.status === "cancelled" ? "cancelled" : "failed",
          error: message,
          job: buildRecordingState().job,
        }),
      })),
    setRecordingAssessing: (job = {}) =>
      set((state) => ({
        recording: buildRecordingState({
          ...state.recording,
          status: "assessing",
          assessmentState: job.status === "queued" ? "queued" : "running",
          error: "",
          job: {
            ...state.recording.job,
            ...(job.assessmentId && job.assessmentId !== state.recording.job.assessmentId ? { tutorMayBill: undefined } : {}),
            ...job,
          },
        }),
      })),
    setRecordingJob: (job) =>
      set((state) => {
        const nextJob = {
          ...state.recording.job,
          ...(job.assessmentId && job.assessmentId !== state.recording.job.assessmentId ? { tutorMayBill: undefined } : {}),
          ...job,
        };

        let nextStatus = state.recording.status;
        let nextError = state.recording.error;
        let nextAssessmentState = state.recording.assessmentState;

        if (nextJob.status === "queued") {
          nextStatus = "assessing";
          nextError = "";
          nextAssessmentState = "queued";
        } else if (nextJob.status === "running") {
          nextStatus = "assessing";
          nextError = "";
          nextAssessmentState = "running";
        } else if (nextJob.status === "completed") {
          nextStatus = "submitted";
          nextError = "";
          nextAssessmentState = "completed";
        } else if (nextJob.status === "failed" || nextJob.status === "cancelled") {
          nextStatus = hasReviewableAttachment(state.recording) ? "ready" : "idle";
          nextError = nextJob.error ?? state.recording.error ?? "";
          nextAssessmentState = nextJob.status;
        }

        return {
          recording: buildRecordingState({
            ...state.recording,
            status: nextStatus,
            assessmentState: nextAssessmentState,
            error: nextError,
            job: nextJob,
          }),
        };
      }),
    clearRecording: ({ preserveInputs = true } = {}) =>
      set((state) => ({
        recording: buildRecordingState({
          labelInput: preserveInputs ? state.recording.labelInput : "",
          notesInput: preserveInputs ? state.recording.notesInput : "",
        }),
      })),
    updateReview: (updates) =>
      set((state) => ({
        review: buildReviewState({
          ...state.review,
          ...updates,
        }),
      })),
    clearAttempt: ({ keepSetup = true } = {}) =>
      set((state) => ({
        draft: keepSetup
          ? buildSessionDraft({
              ...state.draft,
              sessionId: undefined,
              labelInput: "",
              retryOfSessionId:
                typeof (state.review.payload.report as Record<string, unknown> | undefined)?.session_id === "string"
                  ? String((state.review.payload.report as Record<string, unknown>).session_id)
                  : "",
              coachingGoal: "",
              retryGoalEligible: false,
            })
          : buildSessionDraft({
              sessionId: state.draft.sessionId,
              speakerId: state.draft.speakerId,
              learningLanguage: state.draft.learningLanguage,
              learningLanguageLabel: state.draft.learningLanguageLabel,
            }),
        recording: buildRecordingState({
          labelInput: "",
          notesInput: keepSetup ? state.recording.notesInput : "",
        }),
        review: buildReviewState(),
        retryRestorePending: false,
      })),
    confirmRetryRestore: () => set({ retryRestorePending: false }),
    discardRetryRestore: () => {
      clearRetryDraft();
      set(() => ({
        draft: buildSessionDraft(),
        recording: buildRecordingState(),
        review: buildReviewState(),
        retryRestorePending: false,
      }));
    },
  }));
};

const AppStoreContext = createContext<AppStoreApi | null>(null);

export const AppStoreProvider = ({
  children,
  store,
}: {
  children: ReactNode;
  store?: AppStoreApi;
}) => {
  const storeRef = useRef<AppStoreApi | null>(store ?? null);

  if (storeRef.current === null) {
    const restored = desktopBridge.hasDraftStore() ? null : readRetryDraft();
    const microphoneCheck = readMicrophoneCheck();
    const microphoneChoice = microphoneCheck ? null : readMicrophoneChoice();
    storeRef.current = createAppStore({
      draft: restored ?? undefined,
      retryRestorePending: Boolean(restored?.retryOfSessionId && restored.retryGoalEligible),
      ...(microphoneChoice ? { microphoneDeviceId: microphoneChoice.deviceId, microphoneVoiceProcessing: microphoneChoice.voiceProcessing } : {}),
      ...(microphoneCheck ? {
        microphoneDeviceId: microphoneCheck.deviceId,
        microphoneVoiceProcessing: microphoneCheck.voiceProcessing,
        microphoneStatus: "ready" as const,
        microphoneSetupPassed: true,
      } : {}),
    });
  }

  useEffect(() => {
    const activeStore = storeRef.current!;
    // Only the latest device lookup may act, and only while the pass it judges is unchanged:
    // an older list can predate a reconnect and a newly confirmed sample.
    let latestCheck = 0;
    const unsubscribeDraft = activeStore.subscribe((state, previous) => {
      // A confirmed sample is remembered for its device and processing setting;
      // any invalidation (setting change, capture error, revocation) forgets it.
      if (state.microphoneSetupPassed !== previous.microphoneSetupPassed) {
        latestCheck += 1;
        if (state.microphoneSetupPassed) {
          persistMicrophoneCheck({ deviceId: state.microphoneDeviceId, voiceProcessing: state.microphoneVoiceProcessing, passedAt: Date.now() });
        } else {
          clearMicrophoneCheck();
        }
      }
      if (INTERNAL_V5 && state.microphoneStatus !== previous.microphoneStatus &&
          ["denied", "missing", "silent", "quiet", "clipping", "distorted"].includes(state.microphoneStatus)) forgetInlineCheck();
      if (state.microphoneDeviceId !== previous.microphoneDeviceId || state.microphoneVoiceProcessing !== previous.microphoneVoiceProcessing) {
        if (INTERNAL_V5) forgetInlineCheck();
        persistMicrophoneChoice({ deviceId: state.microphoneDeviceId, voiceProcessing: state.microphoneVoiceProcessing });
      }
      if (desktopBridge.hasDraftStore()) return;
      if (state.recording.assessmentState === "completed") {
        clearRetryDraft();
      } else if (state.draft !== previous.draft) {
        persistRetryDraft(state.draft);
      }
    });
    let disposed = false;
    let permission: PermissionStatus | undefined;
    // Only an explicit denial invalidates. WebKit reports "prompt" again on each
    // launch, which re-asks for access when recording, not for a new sample.
    const changed = () => {
      if (permission?.state === "denied") {
        if (INTERNAL_V5) forgetInlineCheck();
        activeStore.getState().invalidateMicrophoneSetup();
      }
    };
    const checkInputs = (invalidates: (deviceId: string, inputs: MediaDeviceInfo[] | undefined) => boolean, reset: boolean) => {
      const check = ++latestCheck;
      const deviceId = activeStore.getState().microphoneDeviceId;
      void listAudioInputs().then(inputs => {
        const current = activeStore.getState();
        if (disposed || check !== latestCheck || current.microphoneDeviceId !== deviceId || !invalidates(deviceId, inputs)) return;
        if (reset) current.setMicrophoneDeviceId("");
        else current.invalidateMicrophoneSetup();
      });
    };
    // Plugging in unrelated hardware keeps a pass for a specific, still-connected input.
    const deviceChanged = () => checkInputs(deviceChangeInvalidates, false);
    navigator.mediaDevices?.addEventListener?.("devicechange", deviceChanged);
    // A remembered input that is gone at launch falls back to the system default.
    if (activeStore.getState().microphoneSetupPassed || activeStore.getState().microphoneDeviceId) checkInputs(rememberedInputMissing, true);
    // Reading permission does not prompt; denial invalidates the required sample check.
    if (navigator.permissions?.query) {
      void navigator.permissions.query({ name: "microphone" as PermissionName }).then(result => {
        if (disposed) return;
        permission = result;
        permission.addEventListener("change", changed);
        changed();
      }).catch(() => undefined);
    }
    return () => {
      unsubscribeDraft();
      disposed = true;
      permission?.removeEventListener("change", changed);
      navigator.mediaDevices?.removeEventListener?.("devicechange", deviceChanged);
    };
  }, []);

  return createElement(
    AppStoreContext.Provider,
    { value: storeRef.current },
    children,
  );
};

export const useAppStore = <T,>(selector: (state: AppStore) => T): T => {
  const store = useContext(AppStoreContext);

  if (store === null) {
    throw new Error("useAppStore must be used inside an AppStoreProvider.");
  }

  return useStore(store, selector);
};

export const useAppStoreApi = (): AppStoreApi => {
  const store = useContext(AppStoreContext);
  if (store === null) throw new Error("useAppStoreApi must be used inside an AppStoreProvider.");
  return store;
};

// Never upgrade a practice-only take or ignore a switch to practice only
// while an upload, confirmation or retry is in progress.
export const useAssessmentMode = (practiceOnly: boolean) => {
  const store = useAppStoreApi();
  return () => practiceOnly ? "chatgpt_handoff" as const : store.getState().preferences.feedbackMode;
};

export const selectAssessmentLifecycleState = (
  state: Pick<AppStoreState, "recording">,
): RecordingState["assessmentState"] => state.recording.assessmentState;

export const selectCanSubmitAssessment = (
  state: Pick<AppStoreState, "draft" | "recording">,
): boolean => {
  const hasBlockingError =
    Boolean(state.recording.error) &&
    state.recording.assessmentState !== "cancelled" &&
    state.recording.assessmentState !== "failed";

  return (
    hasSetupDraft(state.draft) &&
    hasReviewableAttachment(state.recording) &&
    state.recording.assessmentState !== "queued" &&
    state.recording.assessmentState !== "running" &&
    !hasBlockingError
  );
};
