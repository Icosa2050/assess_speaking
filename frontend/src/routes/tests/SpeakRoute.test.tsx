import "@testing-library/jest-dom/vitest";
import { readFileSync } from "node:fs";

import { QueryClient } from "@tanstack/react-query";
import { createTranslator } from "@/lib/i18n";
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Route, Routes } from "react-router-dom";
import TaskRoute from "@/routes/TaskRoute";
import { SpeakRoute } from "@/routes/SpeakRoute";
import { LocalDraftConfirmation } from "@/components/ui/LocalDraftConfirmation";
import { rememberInlineCheck } from "@/lib/setup/microphoneCheck";
import { AppFrame } from "@/App";
import { renderWithProviders } from "@/test/renderWithProviders";
import { readyReadiness, readinessWith } from "@/test/readinessFixtures";
import { queryKeys } from "@/lib/query/queryClient";
import { draftAdapterFixture, savedDraftFixture } from "@/test/draftAdapterFixture";
import { desktopBridge, type SavedDraft } from "@/lib/runtime/desktopBridge";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { DraftStoreError } from "@/lib/state/draftStore";
import { sha256File } from "@/lib/state/sha256Stream";
import { persistRetryDraft, readRetryDraft, RETRY_DRAFT_STORAGE_KEY } from "@/lib/state/retryBriefStorage";
import { rememberRestoredRetryParents } from "@/lib/rehearsal/draftConflicts";
import * as capabilities from "@/lib/setup/tutorCapabilities";
import { useTutorChoice } from "@/lib/setup/useTutorStatus";
import { cloudConsentKey } from "@/lib/setup/sharing";
import { capturedAudioSeconds, trimRecordedTake } from "@/lib/setup/audioCapture";

const build = vi.hoisted(() => ({ v5: false }));
vi.mock("@/lib/navigation", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/navigation")>(), get INTERNAL_V5() { return build.v5; },
}));
afterEach(() => { build.v5 = false; });

vi.mock("@/lib/setup/audioCapture", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/lib/setup/audioCapture")>();
  const capturedAudioSeconds = vi.fn(async (file: Blob, fallback?: boolean) =>
    file instanceof File && ["attempt.wav", "retry.wav", "saved.wav"].includes(file.name)
      ? 40 : original.capturedAudioSeconds(file, fallback));
  return { ...original, capturedAudioSeconds,
    // The route tests use placeholder encoder bytes. Real trimming is tested
    // against decoded samples and through the WebKit recording journey.
    trimRecordedTake: vi.fn(async (file: File, postCueSeconds: number) => ({
      file: new File([file], file.name.replace(/\.[^.]+$/, "") + ".wav", { type: "audio/wav", lastModified: file.lastModified }),
      duration: (await capturedAudioSeconds(file)) ?? Math.max(0.01, postCueSeconds - 1),
      hasSignal: true,
      hasSpeech: true,
    })) };
});

vi.mock("@/lib/api/client", () => ({
  ApiClientError: class ApiClientError extends Error {
    code = "runtime_error";
    detail: string;
    responseStatus = 500;

    constructor(responseStatus: number, error: { detail: string; code?: string }) {
      super(error.detail);
      this.detail = error.detail;
      this.code = error.code || "runtime_error";
      this.responseStatus = responseStatus;
    }
  },
  apiClient: {
    getSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    getResumeSharingRoute: vi.fn().mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }),
    cancelAssessment: vi.fn(),
    createAssessment: vi.fn(),
    getAssessmentStatus: vi.fn(),
    getAssessmentByRequest: vi.fn(),
    getHistory: vi.fn().mockResolvedValue({ items: [] }),
    getHistoryDetail: vi.fn().mockResolvedValue({ payload: {} }),
    getUploadByRequest: vi.fn(),
    getRuntime: vi.fn(),
    getDiagnostics: vi.fn(),
    getReadiness: vi.fn().mockResolvedValue({ ready: true, checks: [
      "speech_recognition", "ai_tutor", "media_decoder", "storage",
    ].map(key => ({ key, state: "available", blocking: true, reason: "available", detail_args: {} })) }),
    getRuntimeSettings: vi.fn(),
    patchRuntimePreferences: vi.fn(),
    getWhisperModelStatus: vi.fn(),
    uploadAudio: vi.fn(),
    getUploadLimits: vi.fn(),
  },
}));

import { apiClient, ApiClientError } from "@/lib/api/client";

const mockedCancelAssessment = vi.mocked(apiClient.cancelAssessment);
const mockedCreateAssessment = vi.mocked(apiClient.createAssessment);
const mockedGetAssessmentStatus = vi.mocked(apiClient.getAssessmentStatus);
const mockedGetHistoryDetail = vi.mocked(apiClient.getHistoryDetail);
const mockedGetRuntime = vi.mocked(apiClient.getRuntime);
const mockedGetDiagnostics = vi.mocked(apiClient.getDiagnostics);
const mockedGetReadiness = vi.mocked(apiClient.getReadiness);
const mockedGetRuntimeSettings = vi.mocked(apiClient.getRuntimeSettings);
const mockedUploadAudio = vi.mocked(apiClient.uploadAudio);

type FakeRecorderEvent = {
  data: Blob;
};

class FakeMediaRecorder {
  static instances: FakeMediaRecorder[] = [];
  static isTypeSupported = vi.fn((mimeType: string) => mimeType === "audio/webm;codecs=opus");
  static reportedMimeType: string | null = null;

  mimeType: string;
  ondataavailable: ((event: FakeRecorderEvent) => void) | null = null;
  onerror: ((event: { error?: Error }) => void) | null = null;
  onstop: (() => void) | null = null;
  state: "inactive" | "recording" = "inactive";
  private frameTimer: ReturnType<typeof setInterval> | null = null;

  constructor(
    readonly stream: MediaStream,
    options: MediaRecorderOptions = {},
  ) {
    this.mimeType = FakeMediaRecorder.reportedMimeType ?? (options.mimeType || "audio/webm");
    FakeMediaRecorder.instances.push(this);
  }

  start() {
    this.state = "recording";
    this.ondataavailable?.({ data: new Blob(["first browser frame"], { type: this.mimeType }) });
    this.frameTimer = setInterval(() => {
      if (this.state === "recording") this.ondataavailable?.({ data: new Blob(["browser frame"], { type: this.mimeType }) });
    }, 1_000);
  }

  stop() {
    this.state = "inactive";
    if (this.frameTimer) clearInterval(this.frameTimer);
    this.frameTimer = null;
    this.ondataavailable?.({
      data: new Blob(["browser audio"], { type: this.mimeType }),
    });
    this.onstop?.();
  }
}

const validDraftState = {
  microphoneSetupPassed: true,
  // Most route cases exercise attachment and submission, not VPIO startup.
  // Keep the longer voice-processing warm-up in dedicated recorder tests.
  microphoneVoiceProcessing: false,
  draft: {
    speakerId: "bern",
    learningLanguage: "en",
    learningLanguageLabel: "English",
    cefrLevel: "B2" as const,
    themeId: "work-home-b2",
    themeLabel: "The pros and cons of working from home",
    taskFamily: "opinion_monologue" as const,
    durationSec: 120 as const,
    promptId: "work-home-b2",
    promptText: "Give your opinion on working from home.",
  },
  preferences: {
    activeConnectionId: "conn-primary",
  },
};

const uploadFile = new File(["audio"], "attempt.wav", {
  type: "audio/wav",
});

const expectDecorativeIcon = (element: HTMLElement) => {
  expect(element.querySelector('svg[aria-hidden="true"]')).toBeInTheDocument();
};

const acceptDraftConfirmation = async () => {
  fireEvent.click(await screen.findByTestId("local-confirm-accept"));
};

const cancelDraftConfirmation = async () => {
  fireEvent.click(await screen.findByTestId("local-confirm-cancel"));
};

const stopRecordedTake = async () => {
  await waitFor(() => expect(screen.getByTestId("speak.recording_timer")).toHaveAttribute("data-recording", "true"), { timeout: 6_000 });
  fireEvent.click(screen.getByTestId("speak.record_stop"));
};

describe("Speak route", () => {
  it.each(["local", "tutor"] as const)("applies %s to a held Speak take only when safe", async intent => {
    const previous = intent === "local" ? "openrouter" : "chatgpt_handoff";
    const current = { ui_locale: "en", whisper_model: "small", connections: [], active_connection_id: "conn-primary",
      tutor_intent: intent === "local" ? "tutor" as const : "local" as const, tutor_revision: 1 };
    mockedGetRuntimeSettings.mockResolvedValue(current);
    const { store, queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, preferences: { ...validDraftState.preferences, feedbackMode: intent === "local" ? "chatgpt_handoff" : "openrouter" } } });
    await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe(previous));
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    const remove = await screen.findByTestId("speak.remove_recording");
    const changes: string[] = [];
    store.subscribe((state, last) => {
      if (state.preferences.feedbackMode !== last.preferences.feedbackMode) changes.push(state.preferences.feedbackMode);
    });
    await act(async () => {
      queryClient.setQueryData(["runtime","settings"], { ...current, tutor_intent: intent, tutor_revision: 2 });
      await new Promise(resolve => setTimeout(resolve, 0));
    });
    expect(changes).toEqual(intent === "local" ? ["chatgpt_handoff"] : []);
    fireEvent.click(remove);
    await waitFor(() => expect(changes).toEqual([intent === "local" ? "chatgpt_handoff" : "openrouter"]));
  });

  afterEach(() => vi.unstubAllGlobals());

  it("rejects a 2.93-second selected upload before Submit and keeps Record incomplete", async () => {
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 2.93 }); });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "short.m4a", { type: "audio/mp4" })] } });
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds"));
    expect(store.getState().recording.status).toBe("idle");
    expect(screen.getByTestId("speak.status_rail_step_record")).not.toHaveAttribute("data-step-state", "complete");
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
  });

  it("ignores a pending duration check after Speak unmounts", async () => {
    let finishDecode!: (audio: { duration: number }) => void;
    const decode = vi.fn(() => new Promise<{ duration: number }>(resolve => { finishDecode = resolve; }));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = decode; });
    const { store, unmount } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), {
      target: { files: [new File(["audio"], "slow.m4a", { type: "audio/mp4" })] },
    });
    await waitFor(() => expect(decode).toHaveBeenCalledOnce());
    unmount();
    act(() => store.getState().updateRecording({ status: "ready", durationSec: 40,
      audioPath: "blob:new-take", inputDigest: "new-take", inputMethod: "upload" }));
    await act(async () => {
      finishDecode({ duration: 2.93 });
      await new Promise(resolve => setTimeout(resolve, 0));
    });
    expect(store.getState().recording).toMatchObject({ status: "ready", durationSec: 40,
      audioPath: "blob:new-take", inputDigest: "new-take" });
  });

  it("restores a saved take label and persists edits to its encrypted setup", async () => {
    const saved = savedDraftFixture();
    saved.setup.labelInput = "Verona P3";
    const adapter = draftAdapterFixture([saved]);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    expect(await screen.findByTestId("speak.label")).toHaveValue("Verona P3");
    fireEvent.change(screen.getByTestId("speak.label"), { target: { value: "Verona P3 revised" } });
    await waitFor(() => expect(adapter.saveSetup).toHaveBeenCalledWith(expect.objectContaining({ labelInput: "Verona P3 revised" }), expect.objectContaining({ draftId: saved.draftId })));
  });

  it("retains a saved take when changing mode and cancelling replacement", async () => {
    const saved = savedDraftFixture();
    const adapter = draftAdapterFixture([saved]);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac"));
    fireEvent.click(screen.getByRole("button", { name: "Record" }));
    await cancelDraftConfirmation();
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "saved.wav");
    fireEvent.click(screen.getByRole("button", { name: "Upload" }));
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac");
  });

  it("keeps a recovered short take below the shared review threshold", async () => {
    const saved = savedDraftFixture();
    saved.take = { ...saved.take!, durationSec: 1 };
    const adapter = draftAdapterFixture([saved]);
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await screen.findByTestId("speak.recording_status");
    await waitFor(() => expect(store.getState().recording.status).toBe("idle"));
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds");
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
    expect(screen.queryByTestId("speak.recording_ready_checkpoint")).not.toBeInTheDocument();
  });

  it("blocks Submit during a replacement recording while keeping Stop usable", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Record" }));
    await acceptDraftConfirmation();
    fireEvent.click(await screen.findByTestId("speak.record_start"));
    await acceptDraftConfirmation();
    expect(await screen.findByTestId("speak.record_stop")).toBeEnabled();
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(adapter.discard).not.toHaveBeenCalled();
  });

  it.each(["record", "upload"] as const)("keeps a recovered %s take usable until its retry parent is verified", async (method) => {
    const saved = savedDraftFixture();
    saved.take = { ...saved.take!, inputMethod: method };
    saved.setup = { ...saved.setup, retryOfSessionId: "prior-attempt", retryGoalEligible: true };
    const adapter = draftAdapterFixture([saved]);
    mockedGetHistoryDetail.mockRejectedValueOnce(new ApiClientError(503, { code: "runtime_error", detail: "Helper starting" }))
      .mockResolvedValueOnce({ payload: {} });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac"));
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "saved.wav");
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Retry history check" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ retry_of_session_id: "prior-attempt", input_method: method });
  });

  it.each(["record", "upload"] as const)("submits a recovered %s take without a restored parent after a missing-history check", async (method) => {
    const saved = savedDraftFixture();
    saved.take = { ...saved.take!, inputMethod: method };
    saved.setup = { ...saved.setup, retryOfSessionId: "imported-attempt", retryGoalEligible: true };
    const adapter = draftAdapterFixture([saved]);
    mockedGetHistoryDetail.mockRejectedValueOnce(new ApiClientError(503, { code: "runtime_error", detail: "Helper starting" }))
      .mockRejectedValueOnce(new ApiClientError(404, { code: "runtime_error", detail: "Missing" }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    rememberRestoredRetryParents([{ draftId: saved.draftId, parentId: "imported-attempt" }]);
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeDisabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Retry history check" }));
    await waitFor(() => expect(adapter.detachRetry).toHaveBeenCalledOnce());
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ retry_of_session_id: "", input_method: method });
  });

  it("blocks assessment Retry while a replacement recording is active", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    act(() => store.getState().setRecordingJob({ assessmentId: "asmt-1", status: "failed", error: "retry" }));
    expect(await screen.findByTestId("speak.retry_assessment")).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Record" }));
    await acceptDraftConfirmation();
    fireEvent.click(await screen.findByTestId("speak.record_start"));
    await acceptDraftConfirmation();
    await screen.findByTestId("speak.record_stop");
    expect(screen.getByTestId("speak.retry_assessment")).toBeDisabled();
    fireEvent.click(screen.getByTestId("speak.retry_assessment"));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(adapter.discard).not.toHaveBeenCalled();
  });

  it("keeps a queued assessment live when its local audio is reattached", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await screen.findByTestId("speak.recording_status");
    act(() => store.getState().setRecordingAssessing({ assessmentId: "asmt-1", status: "queued" }));
    fireEvent.click(screen.getByRole("link", { name: "Practice" }));
    fireEvent.click(screen.getByRole("link", { name: "Speak" }));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveAttribute("data-assessment-state", "running"));
    expect(screen.getByTestId("speak.cancel_assessment")).toBeVisible();
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
    expect(store.getState().recording.job.assessmentId).toBe("asmt-1");
  });

  it("releases a verified startup receipt after failed cleanup and resume", async () => {
    function RecoveryStatus() {
      const { hasUnsentTake, recoveredFile } = useDraftRecovery();
      return <output>{recoveredFile && (hasUnsentTake ? "unsent" : "finished")}</output>;
    }
    const drafts = ["one", "two"].map(id => ({
      ...savedDraftFixture(id, id), status: "assessing" as const, submission: {
        uploadRequestId: "upload-" + id, audioId: "audio-" + id, assessmentRequestId: id,
        assessmentId: id, requestFingerprint: "a".repeat(64), lastConfirmedPhase: "assessment" as const,
        frozenRequestBody: JSON.stringify({ audio_id: "audio-" + id, request_id: id, sharing_fingerprint: "a".repeat(64) }),
      },
    }));
    const adapter = draftAdapterFixture(drafts);
    adapter.discard.mockRejectedValue(new Error("Local storage unavailable"));
    vi.mocked(apiClient.getAssessmentByRequest).mockImplementation(async id => ({
      assessment_id: id, status: "completed", report_id: id,
    }));
    vi.mocked(apiClient.getHistoryDetail).mockImplementation(async id =>
      ({ payload: { report: { session_id: id } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>));
    renderWithProviders(<RecoveryStatus />, { initialEntries: ["/"], locale: "en", draftAdapter: adapter });
    await waitFor(() => expect(adapter.discard).toHaveBeenCalledTimes(2));
    fireEvent.click(screen.getAllByRole("button", { name: "Resume" })[0]);
    expect(await screen.findByText("finished")).toBeVisible();
  });

  it.each(["success", "failure", "lookup", "verification"])("releases the completed take after local duplicate cleanup (%s)", async cleanup => {
    const desktopStore = vi.spyOn(desktopBridge, "hasDraftStore").mockReturnValue(true);
    try {
      const saved = savedDraftFixture();
      saved.setup = { ...saved.setup, retryOfSessionId: "prior-attempt", coachingGoal: "Finish clearly", retryGoalEligible: true };
      saved.status = "assessing";
      saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "request-one",
        assessmentId: "asmt-1", requestFingerprint: "a".repeat(64),
        frozenRequestBody: JSON.stringify({ audio_id: "audio-1", request_id: "request-one", sharing_fingerprint: "a".repeat(64) }),
        lastConfirmedPhase: "assessment" };
      vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "asmt-1", status: "completed", report_id: "report-1" });
      vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValueOnce(new ApiClientError(404, { code: "validation_error", detail: "absent" }));
      vi.mocked(apiClient.getHistoryDetail).mockResolvedValue({ payload: { report: { session_id: "report-1" } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
      const adapter = draftAdapterFixture([saved]);
      if (cleanup === "failure") adapter.discard.mockRejectedValue(new Error("Local storage unavailable"));
      adapter.list.mockResolvedValueOnce({ drafts: [saved], unreadableIds: [] })
        .mockResolvedValueOnce({ drafts: [], unreadableIds: [] });
      const first = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
      fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
      await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac"));
      persistRetryDraft(saved.setup);
      expect(window.localStorage.getItem(RETRY_DRAFT_STORAGE_KEY)).not.toBeNull();
      act(() => first.store.getState().setRecordingJob({ assessmentId: "asmt-1", status: "queued" }));
      await waitFor(() => expect(mockedGetAssessmentStatus).toHaveBeenCalled());
      const unverified = cleanup === "lookup" || cleanup === "verification";
      if (unverified) {
        act(() => first.store.getState().setFeedbackMode("chatgpt_handoff"));
        if (cleanup === "lookup") vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValue(new Error("offline"));
        else vi.mocked(apiClient.getHistoryDetail).mockRejectedValue(new Error("offline"));
      }
      const settings = { ui_locale: "en", whisper_model: "small", connections: [], active_connection_id: "conn-primary",
        tutor_intent: unverified ? "tutor" as const : "local" as const, tutor_revision: 2 };
      mockedGetRuntimeSettings.mockResolvedValue(settings);
      await act(async () => { first.queryClient.setQueryData(["runtime","settings"], settings); });
      expect(first.store.getState().preferences.feedbackMode).toBe(unverified ? "chatgpt_handoff" : "openrouter");
      act(() => first.queryClient.setQueryData(queryKeys.assessment("asmt-1"), {
        assessment_id: "asmt-1", status: "completed", phase: "completed", progress: 1,
        error: null, report_path: "/private/tmp/report-1.json", summary: null,
        payload: { report: { session_id: "report-1" } },
      }));
      if (unverified) {
        await waitFor(() => expect(first.store.getState().review.reportId).toBe("report-1"));
        await waitFor(() => expect(first.store.getState().preferences.feedbackMode).toBe("openrouter"));
        expect(adapter.discard).not.toHaveBeenCalled();
        expect(window.localStorage.getItem(RETRY_DRAFT_STORAGE_KEY)).not.toBeNull();
        return;
      }
      await waitFor(() => expect(adapter.discard).toHaveBeenCalledWith(saved.draftId));
      expect(first.store.getState().review.reportId).toBe("report-1");
      await waitFor(() => expect(first.store.getState().preferences.feedbackMode).toBe("chatgpt_handoff"));
      if (cleanup === "failure") {
        expect(window.localStorage.getItem(RETRY_DRAFT_STORAGE_KEY)).not.toBeNull();
        return;
      }
      await waitFor(() => expect(window.localStorage.getItem(RETRY_DRAFT_STORAGE_KEY)).toBeNull());
      first.unmount();
      renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", appState: validDraftState, draftAdapter: adapter });
      await screen.findByTestId("home.resume");
      expect(screen.queryByTestId("draft.recovery")).not.toBeInTheDocument();
    } finally { desktopStore.mockRestore(); }
  });

  it("does not mark a second selected file saved while the first finish is pending", async () => {
    const adapter = draftAdapterFixture();
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 32 }); });
    let finish: (value: Awaited<ReturnType<typeof adapter.saveTake>>) => void = () => undefined;
    adapter.saveTake.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const audio = (name: string) => {
      const bytes = new Uint8Array(44 + 8000 * 32 * 2);
      const view = new DataView(bytes.buffer);
      bytes.set(new TextEncoder().encode("RIFF"), 0); view.setUint32(4, bytes.length - 8, true);
      bytes.set(new TextEncoder().encode("WAVEfmt "), 8); view.setUint32(16, 16, true);
      view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, 8000, true);
      view.setUint32(28, 16000, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
      bytes.set(new TextEncoder().encode("data"), 36); view.setUint32(40, bytes.length - 44, true);
      return new File([bytes], name, { type: "audio/wav" });
    };
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [audio("first.wav")] } });
    await waitFor(() => expect(adapter.saveTake).toHaveBeenCalledOnce());
    expect(screen.getByTestId("speak.recording_status")).not.toHaveTextContent("Saved on this Mac");
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [audio("second.wav")] } });
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "first.wav");
    const saved = adapter.saveTake.mock.calls[0][0];
    act(() => finish({ ...saved, revision: saved.revision + 1, status: "take_ready",
      take: { ...savedDraftFixture().take!, originalFilename: "first.wav" } }));
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac"));
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "first.wav");
  });

  it("does not save an old upload when its duration retry finishes after replacement", async () => {
    const adapter = draftAdapterFixture();
    const durationCheck = vi.mocked(capturedAudioSeconds);
    const defaultCheck = durationCheck.getMockImplementation()!;
    let checks = 0;
    let finishRetry: (duration: number) => void = () => undefined;
    durationCheck.mockImplementation((file, fallback) => {
      if (file instanceof File && file.name === "race.wav") {
        checks += 1;
        return checks === 1 ? Promise.resolve(undefined) : new Promise(resolve => { finishRetry = resolve; });
      }
      return defaultCheck(file, fallback);
    });
    try {
      const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState,
        draftAdapter: adapter });
      fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
      fireEvent.change(screen.getByTestId("speak.upload_input"), {
        target: { files: [new File(["audio"], "race.wav", { type: "audio/wav" })] },
      });
      const retry = await screen.findByRole("button", { name: "Try saving this recording again" });
      fireEvent.click(retry);
      await waitFor(() => expect(checks).toBe(2));
      expect(retry).toBeDisabled();
      fireEvent.change(screen.getByTestId("speak.upload_input"), {
        target: { files: [new File(["audio"], "attempt.wav", { type: "audio/wav" })] },
      });
      await acceptDraftConfirmation();
      await waitFor(() => expect(adapter.saveTake).toHaveBeenCalledOnce());
      await act(async () => { finishRetry(40); await Promise.resolve(); });
      expect(adapter.saveTake).toHaveBeenCalledOnce();
      expect(adapter.saveTake.mock.calls[0][1].name).toBe("attempt.wav");
      expect(store.getState().recording.inputDigest).toContain("attempt.wav");
      expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "attempt.wav");
    } finally { durationCheck.mockImplementation(defaultCheck); }
  });

  it("keeps the local audio download usable after a draft save fails", async () => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValue(new Error("Disk unavailable"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 32 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.local_recovery_notice")).toHaveTextContent("cannot be kept for recovery"));
    const download = screen.getByTestId("speak.download_recording");
    expect(download).toHaveAttribute("download", "attempt.wav");
    let allowed = false;
    download.addEventListener("click", event => { allowed = !event.defaultPrevented; event.preventDefault(); }, { once: true });
    const click = new MouseEvent("click", { bubbles: true, cancelable: true });
    download.dispatchEvent(click);
    expect(allowed).toBe(true);
    expect(screen.queryByRole("dialog", { name: "Confirm action" })).not.toBeInTheDocument();
  });

  it("keeps a saved take after an invalid replacement upload", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "saved.wav"));
    fireEvent.click(screen.getByRole("button", { name: "Upload" }));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File([], "empty.wav", { type: "audio/wav" })] } });
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "saved.wav");
    expect(adapter.discard).not.toHaveBeenCalled();
  });

  it("does not promise a saved copy when replacing an unkept CAF", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState,
      draftAdapter: draftAdapterFixture([]) });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["caf"], "take.caf")] } });
    expect(await screen.findByTestId("speak.local_recovery_notice")).toHaveTextContent("cannot be saved or assessed");
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["webm"], "new.webm", { type: "audio/webm" })] } });
    const dialog = await screen.findByRole("dialog", { name: "Confirm action" });
    expect(dialog).toHaveTextContent("Replace this selected CAF file?");
    expect(dialog).toHaveTextContent("It has no local recovery copy");
    expect(dialog).not.toHaveTextContent("saved take remains");
    fireEvent.click(screen.getByTestId("local-confirm-cancel"));
    expect(screen.getByTestId("speak.local_recovery_notice")).toHaveTextContent("cannot be saved or assessed");
  });

  it("keeps and reattaches the saved take after removing a failed unsaved replacement", async () => {
    const saved = savedDraftFixture();
    const adapter = draftAdapterFixture([saved]);
    adapter.saveTake.mockRejectedValue(new Error("disk unavailable"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 32 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "saved.wav"));
    fireEvent.click(screen.getByRole("button", { name: "Upload" }));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await acceptDraftConfirmation();
    await waitFor(() => expect(screen.getByTestId("speak.local_recovery_notice")).toHaveTextContent("cannot be kept for recovery"));
    fireEvent.click(screen.getByTestId("speak.remove_recording"));
    await waitFor(() => expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "saved.wav"));
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(adapter.loadTake).toHaveBeenCalledTimes(2);
  });

  it("records after a setup save fails and retries local storage after capture", async () => {
    const saved = savedDraftFixture();
    saved.take!.inputMethod = "record";
    const adapter = draftAdapterFixture([saved]);
    adapter.saveSetup.mockRejectedValueOnce(new Error("Mac storage is unavailable"))
      .mockRejectedValueOnce(new Error("Mac storage is still unavailable"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 32 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac"));
    fireEvent.click(screen.getByTestId("speak.remove_recording"));
    await acceptDraftConfirmation();
    await waitFor(() => expect(adapter.discard).toHaveBeenCalledWith(saved.draftId));
    await waitFor(() => expect(adapter.saveSetup).toHaveBeenCalledOnce());
    await waitFor(() => expect(screen.queryByTestId("speak.download_recording")).not.toBeInTheDocument());
    expect(screen.queryByTestId("speak.remove_recording")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Try saving this recording again" })).not.toBeInTheDocument();
    expect(adapter.saveTake).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("speak.record_start"));
    await waitFor(() => expect(adapter.saveSetup).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(getUserMedia).toHaveBeenCalledOnce());
    await stopRecordedTake();
    await waitFor(() => expect(adapter.saveSetup).toHaveBeenCalledTimes(3));
    await waitFor(() => expect(adapter.saveTake).toHaveBeenCalledOnce());
    const [createdSetup, recordedFile] = adapter.saveTake.mock.calls[0];
    expect(createdSetup).toMatchObject({ speakerId: "alex" });
    expect(recordedFile.lastModified).toBeGreaterThan(0);
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac");
  });

  it("retries saving the same finalized recording after a transient failure", async () => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValueOnce(new Error("disk unavailable"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 32 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.record_start"));
    await stopRecordedTake();
    const retry = await screen.findByRole("button", { name: "Try saving this recording again" });
    expect(screen.getByTestId("speak.recording_status")).not.toHaveTextContent("Saved on this Mac");
    fireEvent.click(screen.getByRole("button", { name: "Upload" }));
    const dialog = await screen.findByRole("dialog", { name: "Confirm action" });
    expect(dialog).toHaveTextContent("Replace this unsaved recording?");
    expect(dialog).toHaveTextContent("will be lost when you replace it");
    expect(dialog).not.toHaveTextContent("original file");
    fireEvent.click(screen.getByTestId("local-confirm-cancel"));
    fireEvent.click(retry);
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac"));
    expect(adapter.saveTake).toHaveBeenCalledTimes(2);
    expect(adapter.saveTake.mock.calls[0][1]).toBe(adapter.saveTake.mock.calls[1][1]);
  });

  it("does not persist or label a take shorter than the review minimum", async () => {
    const adapter = draftAdapterFixture();
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 1 }); });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.record_start"));
    await stopRecordedTake();
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds"));
    expect(adapter.saveTake).not.toHaveBeenCalled();
    expect(screen.getByTestId("speak.recording_status")).not.toHaveTextContent("Saved on this Mac");
    expect(store.getState().recording.status).toBe("idle");
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
  });

  it("shows an editable, clearable retry goal before recording", async () => {
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, draft: { ...validDraftState.draft,
        retryOfSessionId: "first", coachingGoal: "Add a clear ending", retryGoalEligible: true } } });
    const brief = await screen.findByTestId("speak-retry-brief");
    expect(brief).toHaveTextContent("Add a clear ending");
    expect(screen.queryByTestId("speak-retry-announcement")).not.toBeInTheDocument();
    await waitFor(() => expect(within(brief).getByRole("heading")).toHaveFocus());
    expect(screen.getByTestId("speak-retry-goal-text")).toHaveTextContent("Add a clear ending");
    expect(screen.getByTestId("speak.record_start")).toBeInTheDocument();
    fireEvent.change(screen.getByTestId("speak-retry-goal"), { target: { value: "Use one transition" } });
    expect(store.getState().draft.coachingGoal).toBe("Use one transition");
    fireEvent.click(within(brief).getByRole("button", { name: "Clear goal" }));
    expect(store.getState().draft.coachingGoal).toBe("");
  });
  it("does not refocus the brief on queued, running, or failed transitions", async () => {
    mockedGetAssessmentStatus.mockImplementation(() => new Promise(() => undefined));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, draft: { ...validDraftState.draft,
        retryOfSessionId: "first", coachingGoal: "Add a clear ending", retryGoalEligible: true } } });
    const heading = within(await screen.findByTestId("speak-retry-brief")).getByRole("heading");
    await waitFor(() => expect(heading).toHaveFocus());
    const historyLink = screen.getByTestId("home.open_history");
    historyLink.focus();
    for (const status of ["queued", "running", "failed"]) {
      act(() => store.getState().setRecordingJob({ status }));
      expect(historyLink).toHaveFocus();
      expect(heading).not.toHaveFocus();
    }
  });
  it("redirects a completed take before a retained goal can reappear", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: {
      ...validDraftState, draft: { ...validDraftState.draft,
        retryOfSessionId: "first", coachingGoal: "Retained goal", retryGoalEligible: true },
      recording: { job: { assessmentId: "asmt", status: "completed", phase: "", progress: 1,
        error: "", reportPath: "completed" }, assessmentState: "completed" },
      review: { reportId: "completed", payload: {} },
    } });
    await screen.findByTestId("review-action-try-again");
    expect(screen.queryByTestId("speak-retry-brief")).not.toBeInTheDocument();
  });
  it("shows a History fallback when assessment completes without a report", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: {
      ...validDraftState, draft: { ...validDraftState.draft,
        retryOfSessionId: "first", coachingGoal: "Retained goal", retryGoalEligible: true },
      recording: { assessmentState: "completed" },
    } });
    const status = await screen.findByTestId("speak-completed-no-report");
    expect(status).toHaveTextContent("Assessment completed.");
    expect(within(status).getByRole("link", { name: "Open history" })).toHaveAttribute("href", "/history");
    expect(screen.queryByTestId("speak-retry-brief")).not.toBeInTheDocument();
  });
  it("withholds the goal editor from a non-assessable parent", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, draft: { ...validDraftState.draft,
        retryOfSessionId: "invalid", coachingGoal: "Stale goal", retryGoalEligible: false } } });
    expect(await screen.findByTestId("speak.session_summary")).toBeVisible();
    expect(screen.queryByTestId("speak-retry-brief")).not.toBeInTheDocument();
  });
  it("asks who owns a restored retry before showing its goal", async () => {
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, retryRestorePending: true, draft: { ...validDraftState.draft,
        retryOfSessionId: "first", coachingGoal: "Add a clear ending", retryGoalEligible: true } } });
    expect(await screen.findByTestId("speak-retry-resume")).toHaveTextContent("bern");
    expect(screen.queryByTestId("speak-retry-brief")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Resume this retry" }));
    expect(store.getState().retryRestorePending).toBe(false);
    expect(await screen.findByTestId("speak-retry-brief")).toHaveTextContent("Add a clear ending");
  });
  it("keeps recording unavailable while checking runtime setup for a retry", async () => {
    mockedGetRuntime.mockImplementationOnce(() => new Promise(() => undefined));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, draft: { ...validDraftState.draft,
        retryOfSessionId: "first", coachingGoal: "Add a clear ending", retryGoalEligible: true } } });
    expect(await screen.findByTestId("speak-retry-runtime-check")).toHaveTextContent("Add a clear ending");
    expect(screen.queryByTestId("speak.record_start")).not.toBeInTheDocument();
  });
  it("locks the brief during an actual recording and unlocks it afterward", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, draft: { ...validDraftState.draft,
        retryOfSessionId: "first", coachingGoal: "Add a clear ending", retryGoalEligible: true } } });
    const brief = await screen.findByTestId("speak-retry-brief");
    const goalField = screen.getByTestId("speak-retry-goal");
    const clearGoal = within(brief).getByRole("button", { name: "Clear goal" });
    expect(goalField).toBeEnabled();
    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    await waitFor(() => expect(goalField).toBeDisabled());
    expect(clearGoal).toBeDisabled();
    await stopRecordedTake();
    await waitFor(() => expect(goalField).toBeEnabled());
    expect(clearGoal).toBeEnabled();
  });
  for (const locale of ["en", "it"] as const) {
    const renderMicRoute = (entries?: SavedDraft[]) => renderWithProviders(<>
      <LocalDraftConfirmation locale={locale} />
      <Routes>
        <Route path="/speak" element={<SpeakRoute />} />
        <Route path="/runtime-setup" element={<p>Settings</p>} />
      </Routes>
    </>, { initialEntries: ["/speak"], locale, appState: { ...validDraftState, microphoneSetupPassed: false },
      draftAdapter: entries && draftAdapterFixture(entries) });

    it.each(["short", "discarded"])("rechecks the microphone on Speak after a %s take (" + locale + ")", async kind => {
      build.v5 = true;
      // New recordings now open SaveTake. Older short drafts still resume on Speak.
      const saved = savedDraftFixture();
      saved.take = { ...saved.take!, inputMethod: "record", durationSec: 1 };
      saved.setup.learningLanguage = locale;
      const { store } = renderMicRoute([saved]);
      fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
      const remove = await screen.findByTestId("speak.remove_recording");
      expect(screen.getByTestId("speak.submit")).toBeDisabled();
      if (kind === "discarded") {
        fireEvent.click(remove);
        await acceptDraftConfirmation();
        await waitFor(() => expect(remove).not.toBeInTheDocument());
      }
      fireEvent.click(await screen.findByTestId("speak.microphone_setup"));
      expect(screen.getByTestId("mic.example")).toHaveAttribute("lang", locale);
      expect(store.getState().microphoneSetupPassed).toBe(false);
    });

    for (const storage of ["short", "failed", "saved"] as const) {
      const checks = ["checking", "interrupted", "problem", "denied"];
      const exits = [...checks, "preparing", "countdown"].map(step => ({ step, file: false }));
      if (storage !== "saved") exits.push(...checks.map(step => ({ step, file: true })));
      it.each(exits)(`preserves the original take on $step exit (file=$file, ${storage}, ${locale})`, async ({ step, file }) => {
        build.v5 = true;
        // Fresh recordings now open SaveTake. A replacement for a recovered draft
        // still lives on Speak, including a short take held only in memory.
        const saved = savedDraftFixture();
        saved.take!.inputMethod = "record";
        const adapter = draftAdapterFixture([saved]);
        let finishSave!: () => void;
        if (storage === "failed") adapter.saveTake.mockRejectedValue(new DraftStoreError("storage", "full"));
        if (storage === "saved") {
          const save = adapter.saveTake.getMockImplementation()!;
          adapter.saveTake.mockImplementationOnce(async (...args) => {
            await new Promise<void>(resolve => { finishSave = resolve; });
            return save(...args);
          });
        }
        const { store } = renderWithProviders(<>
          <LocalDraftConfirmation locale={locale} />
          <Routes><Route path="/speak" element={<SpeakRoute />} /><Route path="/" element={<p>Back</p>} /></Routes>
        </>, { initialEntries: ["/", "/speak"], locale, appState: validDraftState,
          draftAdapter: adapter });
        fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
        await screen.findByTestId("speak.remove_recording");
        const start = await screen.findByTestId("speak.record_start");
        const original = new File(["original"], "original.wav", { type: "audio/wav" });
        vi.mocked(trimRecordedTake).mockResolvedValueOnce({ file: original, duration: storage === "short" ? 2 : 40, hasSignal: true, hasSpeech: true });
        const revoke = vi.spyOn(URL, "revokeObjectURL");
        const tick = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
        vi.useFakeTimers();
        try {
          fireEvent.click(start);
          fireEvent.click(screen.getByTestId("local-confirm-accept"));
          await tick(2000);
          act(() => store.getState().setMicrophoneSetupPassed(false));
          fireEvent.click(screen.getByTestId("speak.record_stop"));
          await tick(50);
          const url = store.getState().recording.audioPath;
          expect(url).toBeTruthy();
          if (storage === "saved") {
            // The whole recorder is locked while saving. No check can interrupt the write.
            expect(screen.getByTestId("speak.record_start")).toBeDisabled();
            expect(screen.queryByTestId("mic.cancel")).toBeNull();
            await act(async () => finishSave());
            await tick(10);
          }
          if (storage === "failed") expect(screen.getByTestId("speak.local_recovery_notice")).toBeVisible();
          const automatic = step === "preparing" || step === "countdown";
          if (automatic) rememberInlineCheck({ deviceId: "mic", groupId: "", selectedId: store.getState().microphoneDeviceId,
            voiceProcessing: store.getState().microphoneVoiceProcessing, passedAt: Date.now() });
          else vi.stubGlobal("AudioContext", class { async resume() {} async close() {} });
          const track = { stop: vi.fn(), getSettings: () => ({ deviceId: "mic" }) };
          const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
          let late!: () => void;
          const rejected = step === "denied" || step === "problem";
          if (rejected) getUserMedia.mockRejectedValueOnce(new DOMException("blocked", step === "denied" ? "NotAllowedError" : "NotFoundError"));
          else if (step === "countdown") getUserMedia.mockResolvedValueOnce(stream);
          else getUserMedia.mockReturnValueOnce(new Promise(resolve => { late = () => resolve(stream); }));
          fireEvent.click(screen.getByTestId("speak.microphone_setup"));
          await tick(10);
          await tick(10);
          if (automatic) {
            // Even after confirming replacement the previous take survives until actual capture.
            fireEvent.click(screen.getByTestId("local-confirm-accept"));
            await tick(10);
          }
          if (step === "countdown") await tick(2000);
          if (step === "interrupted") act(() => { window.dispatchEvent(new Event("pagehide")); });
          expect(getUserMedia).toHaveBeenCalledTimes(2);
          const t = createTranslator(locale);
          if (automatic) {
            expect(screen.getByTestId("mic." + step)).toBeVisible();
            expect(screen.queryByTestId("mic.file")).toBeNull();
          } else expect(screen.getByTestId("mic.title")).toHaveTextContent(t(step === "checking" ? "task.check"
            : step === "interrupted" ? "task.interrupted" : step === "denied" ? "task.allow" : "task.adjust"));
          const exit = file ? screen.getByTestId("mic.file") : screen.queryByTestId("mic.cancel") ??
            screen.getByRole("button", { name: t("common.cancel") });
          fireEvent.click(exit);
          late?.();
          await tick(8000);
          if (file) {
            fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [] } });
            expect(screen.queryByRole("dialog")).toBeNull();
            fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
            await tick(0); // Finish the duration check before confirming replacement.
            fireEvent.click(screen.getByTestId("local-confirm-cancel"));
            await tick(1);
            fireEvent.click(screen.getByTestId("speak.input_mode_record"));
            expect(screen.queryByRole("dialog")).toBeNull();
            expect(screen.getByTestId("speak.microphone_setup")).toBeEnabled();
          }
          expect(screen.getByTestId("speak.remove_recording")).toBeVisible();
          expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", original.name);
          expect(document.querySelector("audio")).toHaveAttribute("src", url);
          expect(document.querySelector("audio")).toHaveAttribute("controls");
          expect(revoke).not.toHaveBeenCalledWith(url);
          expect(getUserMedia).toHaveBeenCalledTimes(2);
          if (!rejected) expect(track.stop).toHaveBeenCalled();
          expect(FakeMediaRecorder.instances.every(recorder => recorder.state === "inactive")).toBe(true);
          expect(adapter.saveTake).toHaveBeenCalledTimes(storage === "short" ? 0 : 1);
          if (storage !== "short") expect(adapter.saveTake.mock.calls[0][1]).toBe(original);
          expect(adapter.discard).not.toHaveBeenCalled();
        } finally {
          revoke.mockRestore();
          vi.useRealTimers();
        }
      });
    }

    it("keeps the public microphone check in runtime setup (" + locale + ")", async () => {
      renderMicRoute();
      fireEvent.click(await screen.findByTestId("speak.microphone_setup"));
      expect(screen.getByText("Settings")).toBeVisible();
    });
  }

  it.each(["en", "it"] as const)("returns to the saved take after cancelling automatic replacement (%s)", async locale => {
    build.v5 = true;
    const saved = savedDraftFixture();
    saved.take!.inputMethod = "record";
    const adapter = draftAdapterFixture([saved]);
    const { store } = renderWithProviders(<>
      <LocalDraftConfirmation locale={locale} />
      <Routes><Route path="/speak" element={<SpeakRoute />} /></Routes>
    </>, { initialEntries: ["/speak"], locale, draftAdapter: adapter,
      appState: { ...validDraftState, microphoneSetupPassed: false } });
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
    await screen.findByTestId("speak.remove_recording");
    rememberInlineCheck({ deviceId: "mic", groupId: "", selectedId: store.getState().microphoneDeviceId,
      voiceProcessing: store.getState().microphoneVoiceProcessing, passedAt: Date.now() });
    fireEvent.click(screen.getByTestId("speak.microphone_setup"));
    await screen.findByTestId("mic.preparing");
    await cancelDraftConfirmation();
    await waitFor(() => expect(screen.queryByTestId("mic.preparing")).not.toBeInTheDocument());
    expect(screen.getByTestId("speak.remove_recording")).toBeVisible();
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "saved.wav");
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(getUserMedia).not.toHaveBeenCalled();
  });

  it("keeps recording blocked without calibration while upload remains usable", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, microphoneSetupPassed: false } });
    expect(await screen.findByTestId("speak.record_start")).toBeDisabled();
    expect(screen.getByTestId("speak.microphone_setup")).toBeEnabled();
    expect(getUserMedia).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("speak.input_mode_upload"));
    expect(screen.getByTestId("speak.upload_input")).toBeEnabled();
  });

  it("redirects a direct Speak link when saved setup points to a missing runtime", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "not_configured"));
    mockedGetRuntime.mockResolvedValue({
      configured: false, provider: "", model: "", base_url: "",
      requires_api_key: false, has_api_key: false,
    });
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });

    expect(await screen.findByTestId("runtime_setup.screen")).toBeVisible();
    expect(screen.getByText("Finish setup to enter the recording step")).toBeVisible();
    expect(screen.getByText(/needs attention before you can continue/)).toBeVisible();
    expect(screen.queryByTestId("speak.record_start")).not.toBeInTheDocument();

    act(() => queryClient.setQueryData(queryKeys.readiness, readyReadiness));
    fireEvent.click(await screen.findByRole("button", { name: "Return to the recording step" }));
    expect(await screen.findByTestId("speak.recording_panel", {}, { timeout: 5_000 })).toBeVisible();
  });

  it("allows local speech when settings fetch fails without cached settings", async () => {
    mockedGetRuntimeSettings.mockRejectedValue(new Error("settings offline"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });

    expect(await screen.findByTestId("speak.recording_panel", {}, { timeout: 5_000 })).toBeVisible();
    expect(screen.queryByTestId("runtime_setup.screen")).not.toBeInTheDocument();
  });

  it("redirects a direct Speak link when a selected cloud tutor lacks its key", async () => {
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    mockedGetRuntime.mockResolvedValue({
      configured: true, provider: "openrouter", model: "vendor/model", base_url: "https://example.test",
      requires_api_key: true, has_api_key: false,
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });

    expect(await screen.findByTestId("runtime_setup.screen")).toBeVisible();
    expect(screen.queryByTestId("speak.record_start")).not.toBeInTheDocument();
  });

  it.each([
    ["media_decoder", "media_decoder_missing", "The media decoder is unavailable."],
    ["storage", "storage_not_writable", "Practice storage is not writable."],
  ] as const)("guards Speak when %s blocks readiness", async (key, reason, detail) => {
    mockedGetReadiness.mockResolvedValue(readinessWith(key, reason, "unavailable"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });

    expect(await screen.findByTestId("runtime_setup.screen")).toBeVisible();
    expect(screen.getByText(detail)).toBeVisible();
    expect(screen.queryByTestId("speak.record_start")).not.toBeInTheDocument();
  });
  const stopTrack = vi.fn();
  const getUserMedia = vi.fn();

  beforeEach(() => {
    window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    window.localStorage.removeItem("assess-speaking.first-take-recorded");
    vi.mocked(apiClient.getUploadLimits).mockResolvedValue({ max_bytes: 104857600, available_bytes: 104857600 });
    vi.clearAllMocks();
    mockedGetHistoryDetail.mockReset().mockResolvedValue({ payload: {} });
    vi.mocked(apiClient.getAssessmentByRequest).mockRejectedValue(new ApiClientError(404, { code: "validation_error", detail: "absent" }));
    vi.mocked(apiClient.getUploadByRequest).mockRejectedValue(new ApiClientError(404, { code: "validation_error", detail: "absent" }));
    mockedGetReadiness.mockResolvedValue(readyReadiness);
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64), audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null });
    stopTrack.mockClear();
    FakeMediaRecorder.instances = [];
    FakeMediaRecorder.reportedMimeType = null;
    FakeMediaRecorder.isTypeSupported.mockReset().mockImplementation(type => type === "audio/webm;codecs=opus");
    getUserMedia.mockResolvedValue({
      getTracks: () => [{ stop: stopTrack }],
    } as unknown as MediaStream);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia,
      },
    });
    vi.stubGlobal("MediaRecorder", FakeMediaRecorder);
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "ollama_local",
      model: "llama3.2:3b",
      base_url: "http://localhost:11434",
      requires_api_key: false,
      has_api_key: false,
    });
    mockedGetDiagnostics.mockResolvedValue({ items: [
      { key: "whisper", status: "ok", title_key: "", detail_key: "", detail_args: {} },
      { key: "runtime", status: "ok", title_key: "", detail_key: "", detail_args: {} },
    ] });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "conn-primary",
      connections: [],
    });
    mockedUploadAudio.mockResolvedValue({
      audio_id: "audio-1",
      stored_path: "/tmp/audio-1.wav",
      sha1: "sha1",
      original_name: "attempt.wav",
    });
    mockedCreateAssessment.mockResolvedValue({
      assessment_id: "asmt-1",
      status: "queued",
    });
    mockedCancelAssessment.mockResolvedValue({
      assessment_id: "asmt-1",
      status: "cancelled",
      phase: "cancelled",
      progress: 0,
      error: null,
      report_path: null,
      payload: null,
      summary: null,
    });
    mockedGetAssessmentStatus.mockResolvedValue({
      assessment_id: "asmt-1",
      status: "running",
      phase: "transcribing",
      progress: 0.35,
      error: null,
      report_path: null,
      payload: null,
      summary: null,
    });
  });

  it("shows one current Practice step and explains unavailable Review in AppFrame", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });

    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    expect(await screen.findByTestId("speak.input_mode_upload")).toBeVisible();
    expect(within(nav).getByRole("link", { name: "Session Setup" })).toHaveAttribute("href", "/session-setup");
    expect(within(nav).getByRole("link", { name: "Speak" })).toHaveAttribute("aria-current", "page");
    const review = within(nav).getByRole("link", { name: "Review" });
    expect(review).toHaveAttribute("aria-disabled", "true");
    expect(review).toHaveAttribute("href", "/review");
    expect(review).toHaveAttribute("tabindex", "0");
    expect(review).toHaveAccessibleDescription("Submit a speaking attempt before opening the review screen.");
    expect(nav.querySelectorAll('[aria-current="page"]')).toHaveLength(1);
  });

  it("describes keyless handoff instead of a saved OpenRouter runtime", async () => {
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "openrouter", model: "vendor/model",
      base_url: "https://openrouter.ai/api/v1", requires_api_key: true, has_api_key: false });
    mockedGetAssessmentStatus.mockResolvedValue({ assessment_id: "asmt-1", status: "queued", phase: "queued",
      progress: 0, error: null, report_path: null, payload: null, summary: null });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en",
      appState: { ...validDraftState, preferences: { ...validDraftState.preferences, feedbackMode: "chatgpt_handoff" } } });
    await screen.findByTestId("speak.input_mode_upload");
    act(() => store.getState().setRecordingAssessing({ assessmentId: "asmt-1", status: "queued" }));
    const panel = await screen.findByTestId("speak.status_panel");
    expect(panel).toHaveTextContent("Your assessment is queued.");
    expect(panel).not.toHaveTextContent("Review will use openrouter");
    expect(panel).not.toHaveTextContent("missing its API key");
    fireEvent.click(within(panel).getByText("Add optional context"));
    expect(within(panel).getByTestId("speak.runtime_detail")).toHaveTextContent("Practice only (no Tutor feedback) · local Whisper");
  });

  it("enables the Review navigation link when a report exists", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: { ...validDraftState, review: { reportId: "report-1" } },
    });

    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    expect(await screen.findByTestId("speak.input_mode_upload")).toBeVisible();
    const review = within(nav).getByRole("link", { name: "Review" });
    expect(review).toHaveAttribute("href", "/review");
    expect(review).not.toHaveAttribute("aria-disabled");
    expect(review).not.toHaveAccessibleDescription();
    expect(nav.querySelectorAll('[aria-current="page"]')).toHaveLength(1);
  });

  it("stops before uploading if the displayed sharing route changes", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    const displayed = await apiClient.getSharingRoute();
    if (!displayed.available) throw Error("Expected an available route before changing its destination");
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ ...displayed, fingerprint: "b".repeat(64), analysis: { ...displayed.analysis, host: "other.example", local: false } });
    fireEvent.click(screen.getByTestId("speak.submit"));
    await screen.findByText(/Sharing destinations changed/i);
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "attempt.wav");
  });

  it("drops the completed retry parent on reload and on the next Practice submission", async () => {
    const { store } = renderWithProviders(<Routes>
      <Route path="/" element={<TaskRoute />} /><Route path="*" element={<AppFrame />} />
    </Routes>, { appState: validDraftState });
    act(() => store.getState().applySetup({ ...store.getState().draft, retryOfSessionId: "A", retryGoalEligible: true }));
    expect(readRetryDraft()?.retryOfSessionId).toBe("A");
    act(() => store.getState().setRecordingJob({ assessmentId: "B", status: "completed" }));
    expect(readRetryDraft()).toBeNull();
    fireEvent.click(await screen.findByTestId("task.start"));
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "attempt.wav")] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0].retry_of_session_id).toBe("");
    expect(readRetryDraft()).toBeNull();
  });

  it("reuses a saved upload after a busy assessment response", async () => {
    mockedCreateAssessment.mockRejectedValueOnce(new ApiClientError(409, { code: "runtime_error", detail: "Another attempt is still being analysed." }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "retry.wav", { type: "audio/wav" })] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(1));
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ input_method: "upload" });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    expect(screen.getByTestId("speak.media_state")).toHaveTextContent("Audio uploaded and saved. Start the assessment to continue.");
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "retry.wav");
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    expect(mockedUploadAudio).toHaveBeenCalledTimes(1);
  });

  it("retries an upload with the same request ID after its response is lost", async () => {
    mockedUploadAudio.mockRejectedValueOnce(new DOMException("Upload connection lost.", "NetworkError"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Upload connection lost"));
    expect(screen.getByTestId("speak.media_state")).toHaveTextContent("Upload confirmation was lost");
    vi.mocked(apiClient.getUploadLimits).mockResolvedValueOnce({ max_bytes: 104857600, available_bytes: 0 });
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedUploadAudio).toHaveBeenCalledTimes(2));
    const first = mockedUploadAudio.mock.calls[0][1]?.requestId;
    expect(first).toBeTruthy();
    expect(mockedUploadAudio.mock.calls[1][1]?.requestId).toBe(first);
  });

  it.each([
    ["network replies are lost", () => new TypeError("Failed to fetch")],
    ["assessment replies time out", () => new DOMException("The assessment request timed out", "AbortError")],
  ])("keeps the prior job and request ID when %s", async (_scenario, makeError) => {
    mockedCreateAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "queued" })
      .mockRejectedValueOnce(makeError())
      .mockResolvedValueOnce({ assessment_id: "asmt-2", status: "queued" });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    fireEvent.click(await screen.findByTestId("speak.cancel_assessment"));
    fireEvent.click(await screen.findByTestId("speak.retry_assessment"));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Could not confirm the retry"));
    expect(screen.getByTestId("speak.status_panel")).not.toHaveTextContent("Upload cancelled");
    expect(store.getState().recording.job.assessmentId).toBe("asmt-1");
    expect(screen.getByTestId("speak.retry_assessment")).toBeVisible();
    fireEvent.click(screen.getByTestId("speak.retry_assessment"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(3));
    expect(mockedCreateAssessment.mock.calls[2][0]).toEqual(mockedCreateAssessment.mock.calls[1][0]);
    expect(mockedUploadAudio).toHaveBeenCalledTimes(1);
  });

  it("keeps upload percentages out of the live status and describes an aborted upload accurately", async () => {
    mockedUploadAudio.mockImplementationOnce((_file, options) => new Promise((_resolve, reject) => {
      options?.signal?.addEventListener("abort", () => reject(new DOMException("Upload cancelled", "AbortError")));
      options?.onProgress?.(12);
      options?.onProgress?.(38);
    }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    const panel = await screen.findByTestId("speak.status_panel");
    await waitFor(() => expect(panel).toHaveTextContent("38%"));
    expect(within(panel).queryByRole("status")).toBeNull();
    fireEvent.click(screen.getByTestId("speak.cancel_assessment"));
    await waitFor(() => expect(panel).toHaveTextContent("Upload cancelled"));
    expect(screen.getByTestId("speak.media_state")).not.toHaveTextContent("Upload confirmation was lost");
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
  });

  it("shows a failure returned by Cancel without calling it a cancellation", async () => {
    mockedCancelAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "failed", phase: "failed", last_phase: "scoring_rubric", progress: 1,
      error: { code: "runtime_error", detail: "Scoring failed" }, report_path: null, payload: null, summary: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await screen.findByTestId("speak.cancel_assessment");
    fireEvent.click(screen.getByTestId("speak.cancel_assessment"));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Assessment failed: The assessment service reported a problem (code: runtime_error)"));
    expect(screen.getByTestId("speak.status_panel")).not.toHaveTextContent("Scoring failed");
    expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Stopped during Scoring rubric.");
    expect(screen.getByTestId("speak.status_panel")).not.toHaveTextContent("Assessment failed: The assessment was cancelled");
    expect(screen.getByTestId("speak.retry_assessment")).toBeVisible();
    expect(screen.queryByTestId("speak.submit")).not.toBeInTheDocument();
  });

  it("shows a localized decoder failure from the assessment worker", async () => {
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await screen.findByTestId("speak.cancel_assessment");
    act(() => { queryClient.setQueryData(queryKeys.assessment("asmt-1"), {
      assessment_id: "asmt-1", status: "failed", phase: "failed", last_phase: "analyzing_audio", progress: 1,
      error: { code: "media_decode_error", detail: "English decoder exception" },
    }); });
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Impossibile decodificare questo file audio"));
    expect(screen.getByTestId("speak.status_panel")).not.toHaveTextContent("English decoder exception");
    expect(screen.getByTestId("speak.status_panel")).not.toHaveTextContent("backend non disponibile");
  });

  it("keeps a cancelled assessment resumable while its provider request finishes", async () => {
    mockedCreateAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "queued" })
      .mockRejectedValueOnce(new ApiClientError(409, { code: "runtime_error", detail: "A prior provider request is still finishing." }))
      .mockResolvedValueOnce({ assessment_id: "asmt-2", status: "queued" });
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    fireEvent.click(await screen.findByTestId("speak.cancel_assessment"));
    await screen.findByTestId("speak.retry_assessment");
    expect(screen.queryByTestId("speak.submit")).not.toBeInTheDocument();
    fireEvent.click(await screen.findByTestId("speak.retry_assessment"));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Retry is not ready yet"));
    expect(store.getState().recording.job.assessmentId).toBe("asmt-1");
    expect(screen.getByTestId("speak.retry_assessment")).toBeVisible();
    fireEvent.click(screen.getByTestId("speak.retry_assessment"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(3));
    expect(mockedCreateAssessment.mock.calls[2][0]).toMatchObject({ resume_assessment_id: "asmt-1", audio_id: "audio-1" });
    expect(mockedUploadAudio).toHaveBeenCalledTimes(1);
  });

  it("keeps Retry visible and disabled while a retained assessment is being resumed", async () => {
    let releaseRetry: () => void = () => { throw new Error("Retry was not requested"); };
    mockedCreateAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "queued" })
      .mockImplementationOnce(() => new Promise<Awaited<ReturnType<typeof apiClient.createAssessment>>>(resolve => {
        releaseRetry = () => resolve({ assessment_id: "asmt-2", status: "queued" });
      }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    fireEvent.click(await screen.findByTestId("speak.cancel_assessment"));
    fireEvent.click(await screen.findByTestId("speak.retry_assessment"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    expect(screen.getByTestId("speak.retry_assessment")).toBeDisabled();
    expect(screen.queryByTestId("speak.submit")).not.toBeInTheDocument();
    expect(screen.getByTestId("speak.retry_assessment")).toHaveAttribute("data-semantic-id", "speak.retry_assessment");
    act(() => releaseRetry());
    await waitFor(() => expect(screen.getByTestId("speak.cancel_assessment")).toBeVisible());
    expect(mockedCreateAssessment.mock.calls[1][0]).toMatchObject({ resume_assessment_id: "asmt-1" });
  });

  it("starts fresh after leaving an uncertain browser submission without its file", async () => {
    mockedCreateAssessment.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    const { store } = renderWithProviders(<Routes>
      <Route path="/" element={<TaskRoute />} /><Route path="*" element={<AppFrame />} />
    </Routes>, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    const original = store.getState().draft;
    act(() => store.getState().applySetup({ ...original, retryOfSessionId: "A", retryGoalEligible: true }));
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Could not confirm submission"));
    fireEvent.click(screen.getByRole("link", { name: "Practice" }));
    await acceptDraftConfirmation();
    expect(store.getState().recording.assessmentState).toBe("uncertain");
    fireEvent.click(await screen.findByTestId("task.start"));
    expect(await screen.findByTestId("speak.input_mode_upload")).toBeEnabled();
    expect(store.getState().draft.sessionId).not.toBe(original.sessionId);
    expect(store.getState().draft).toMatchObject({ promptText: original.promptText, retryOfSessionId: "" });
    expect(mockedCreateAssessment).toHaveBeenCalledOnce();
  });

  it("waits for a second explicit Submit after a lost response and reuses the submission ID", async () => {
    mockedCreateAssessment.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Could not confirm submission"));
    expect(store.getState().recording.assessmentState).toBe("uncertain");
    expect(mockedCreateAssessment).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    const first = mockedCreateAssessment.mock.calls[0][0];
    const recovered = mockedCreateAssessment.mock.calls[1][0];
    expect(first.request_id).toBeTruthy();
    expect(recovered).toEqual(first);
    expect(mockedUploadAudio).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Your assessment is running"));
  });

  it.each(["record", "upload"] as const)("keeps a saved %s take unchanged while submission is uncertain", async (method) => {
    const saved = savedDraftFixture();
    saved.take = { ...saved.take!, inputMethod: method };
    const adapter = draftAdapterFixture([saved]);
    mockedCreateAssessment.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    const { store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter,
    });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(store.getState().recording.assessmentState).toBe("uncertain"));
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ input_method: method });
    const frozenReceipt = adapter.markSubmission.mock.calls.find(([, status]) => status === "assessment_uncertain")?.[2];
    expect(JSON.parse(frozenReceipt!.frozenRequestBody)).toMatchObject({ input_method: method });
    expect(screen.getByTestId("speak.remove_recording")).toBeDisabled();
    expect(screen.getByTestId("speak.input_mode_record")).toBeDisabled();
    expect(screen.getByTestId("speak.input_mode_upload")).toBeDisabled();
    fireEvent.click(screen.getByTestId("speak.remove_recording"));
    if (method === "record") {
      expect(screen.getByTestId("speak.record_start")).toBeDisabled();
      fireEvent.click(screen.getByTestId("speak.record_start"));
      expect(getUserMedia).not.toHaveBeenCalled();
    } else {
      const input = screen.getByTestId("speak.upload_input");
      expect(input).toBeDisabled();
      fireEvent.change(input, { target: { files: [new File(["new audio"], "new.wav", { type: "audio/wav" })] } });
    }
    expect(adapter.discard).not.toHaveBeenCalled();
    expect(adapter.saveTake).not.toHaveBeenCalled();
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "saved.wav");
    expect(screen.getByTestId("speak.submit")).toBeEnabled();
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    expect(mockedCreateAssessment.mock.calls[1][0]).toEqual(mockedCreateAssessment.mock.calls[0][0]);
    expect(mockedUploadAudio).toHaveBeenCalledTimes(1);
  });

  it.each(["en", "it"] as const)("submits a resumed take for transcription with a disabled local Tutor (%s)", async locale => {
    const disabled = vi.spyOn(capabilities, "LOCAL_TUTOR_ENABLED", "get").mockReturnValue(false);
    try {
      mockedGetRuntimeSettings.mockResolvedValue({
        ui_locale: locale, whisper_model: "large-v3-turbo", active_connection_id: "local", tutor_intent: "unset",
        connections: [{ connection_id: "local", provider_key: "ollama", provider_choice: "ollama_local",
          provider_label: "Ollama", label: "Local Tutor", model: "llama3.2:3b", base_url: "http://localhost:11434",
          is_default: true, is_local: true, requires_api_key: false, has_api_key: false, secret_state: "absent",
          last_test_status: "", last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {} }],
      });
      vi.mocked(apiClient.getSharingRoute).mockImplementation(async selection => ({
        version: 1, available: selection?.provider === "chatgpt_handoff", fingerprint: "a".repeat(64),
        audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
        analysis: { provider: selection?.provider ?? "", model: "", connection_id: "", host: "", local: true, mode: "" },
        fallback: null,
      }));
      const adapter = draftAdapterFixture([savedDraftFixture()]);
      renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale, appState: validDraftState, draftAdapter: adapter });
      localStorage.setItem("vostavo.tutor.feedback-mode.v1", "openrouter");
      fireEvent.click(await screen.findByRole("button", { name: locale === "it" ? "Riprendi" : "Resume" }));
      await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
      fireEvent.click(screen.getByTestId("speak.submit"));
      await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledWith(expect.objectContaining({
        provider: "chatgpt_handoff", audio_id: "audio-1",
      }), { getFeedbackMode: expect.any(Function) }));
      expect(mockedCreateAssessment.mock.calls[0][1]?.getFeedbackMode?.()).toBe("chatgpt_handoff");
      expect(localStorage.getItem("vostavo.tutor.feedback-mode.v1")).toBe("openrouter");
    } finally { disabled.mockRestore(); localStorage.removeItem("vostavo.tutor.feedback-mode.v1"); }
  });

  it("commits the upload and assessment receipts before their POSTs", async () => {
    const saved = savedDraftFixture();
    const adapter = draftAdapterFixture([saved]);
    mockedUploadAudio.mockImplementation(async () => {
      expect(adapter.markSubmission).toHaveBeenCalledWith(expect.objectContaining({ draftId: saved.draftId }), "upload_uncertain", expect.objectContaining({ uploadRequestId: expect.any(String) }));
      return { audio_id: "audio-1", stored_path: "/tmp/audio-1.wav", sha1: "sha1", original_name: "saved.wav" };
    });
    mockedCreateAssessment.mockImplementation(async () => {
      expect(adapter.markSubmission).toHaveBeenCalledWith(expect.objectContaining({ draftId: saved.draftId }), "assessment_uncertain", expect.objectContaining({ assessmentRequestId: expect.any(String) }));
      return { assessment_id: "asmt-1", status: "queued" };
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledWith(expect.anything(), "assessing", expect.objectContaining({ assessmentId: "asmt-1" })));
    const rust = readFileSync("src-tauri/src/draft_store.rs", "utf8");
    const nativeSubmission = rust.match(/pub struct Submission \{([^}]+)\}/)?.[1];
    expect(nativeSubmission).toBeTruthy();
    const nativeKeys = [...nativeSubmission!.matchAll(/^\s*(\w+):/gm)]
      .map(([, field]) => field.replace(/_([a-z])/g, (_match, letter: string) => letter.toUpperCase())).sort();
    for (const [, , submission] of adapter.markSubmission.mock.calls) {
      expect(Object.keys(submission).sort()).toEqual(nativeKeys);
    }
  });

  it("does not post until a failed upload receipt can be committed on retry", async () => {
    const saved = savedDraftFixture();
    const adapter = draftAdapterFixture([saved]);
    let discarded = false;
    adapter.list.mockImplementation(async () => ({ drafts: discarded ? [] : [saved], unreadableIds: [] }));
    adapter.discard.mockImplementation(async () => { discarded = true; });
    adapter.markSubmission.mockRejectedValueOnce(new Error("disk full"));
    const first = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledOnce());
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    expect(screen.getByText(/The take is saved on this Mac, but submission progress could not be recorded/)).toBeVisible();
    expect(screen.queryByTestId("speak.local_recovery_notice")).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(screen.queryByText(/The take is saved on this Mac, but submission progress could not be recorded/)).not.toBeInTheDocument();
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "asmt-1", status: "completed", report_id: "report-1" });
    mockedGetHistoryDetail.mockResolvedValue({ payload: { report: { session_id: "report-1" } } } as Awaited<ReturnType<typeof apiClient.getHistoryDetail>>);
    act(() => first.queryClient.setQueryData(queryKeys.assessment("asmt-1"), {
      assessment_id: "asmt-1", status: "completed", phase: "completed", progress: 1,
      error: null, report_path: "/private/tmp/report-1.json", summary: null,
      payload: { report: { session_id: "report-1" } },
    }));
    await waitFor(() => expect(adapter.discard).toHaveBeenCalledWith(saved.draftId));
    first.unmount();
    renderWithProviders(<AppFrame />, { initialEntries: ["/"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    await screen.findByTestId("home.resume");
    expect(screen.queryByTestId("draft.recovery")).not.toBeInTheDocument();
    expect(mockedCreateAssessment).toHaveBeenCalledOnce();
  });

  it("never posts when a receipt write resolves without a saved draft", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    adapter.markSubmission.mockResolvedValueOnce(null as unknown as Awaited<ReturnType<typeof adapter.markSubmission>>);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledOnce());
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
  });

  it("stops before assessment POST when its receipt fails, then reuses the saved upload", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    let failAssessmentReceipt = true;
    adapter.markSubmission.mockImplementation(async (draft, status, submission) => {
      if (status === "assessment_uncertain" && failAssessmentReceipt) {
        failAssessmentReceipt = false;
        throw new Error("disk unavailable");
      }
      return { ...draft, status, submission, revision: draft.revision + 1 };
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledWith(expect.anything(), "assessment_uncertain", expect.anything()));
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ input_method: "upload" });
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
  });

  it("reconciles an uploaded receipt failure before assessment without uploading twice", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    let failUploaded = true;
    adapter.markSubmission.mockImplementation(async (draft, status, submission) => {
      if (status === "uploaded" && failUploaded) {
        failUploaded = false;
        throw new Error("disk unavailable");
      }
      if (status === "assessment_uncertain" && draft.status !== "uploaded") {
        throw new Error("Invalid submission transition");
      }
      if (status === "assessment_uncertain" && !submission.audioId) {
        throw new Error("Incomplete submission receipt");
      }
      return { ...draft, status, submission, revision: draft.revision + 1 };
    });
    vi.mocked(apiClient.getUploadByRequest).mockResolvedValueOnce({ audio_id: "audio-1" });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledWith(expect.anything(), "uploaded", expect.anything()));
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    const uploaded = adapter.markSubmission.mock.calls.filter(([, status]) => status === "uploaded");
    expect(uploaded).toHaveLength(2);
  });

  it("keeps the take and uses a new ID after a confirmed sharing-route rejection", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    const firstFingerprint = "a".repeat(64);
    const nextFingerprint = "b".repeat(64);
    let routeFingerprint = firstFingerprint;
    vi.mocked(apiClient.getSharingRoute).mockImplementation(async () => ({ version: 1, available: true,
      fingerprint: routeFingerprint, audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null }));
    mockedCreateAssessment.mockImplementationOnce(async () => {
      routeFingerprint = nextFingerprint;
      throw new ApiClientError(409, { code: "sharing_changed", detail: "Sharing route changed" });
    });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledWith(expect.anything(), "uploaded",
      expect.objectContaining({ assessmentRequestId: "", requestFingerprint: "", audioId: "audio-1" })));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    expect(mockedCreateAssessment).toHaveBeenCalledOnce();
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    expect(mockedCreateAssessment.mock.calls[1][0]).toMatchObject({ sharing_fingerprint: nextFingerprint, audio_id: "audio-1" });
    expect(mockedCreateAssessment.mock.calls[1][0].request_id).not.toBe(mockedCreateAssessment.mock.calls[0][0].request_id);
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
  });

  it("submits a persisted route-rejected take after restart without reuploading", async () => {
    const saved = savedDraftFixture();
    saved.status = "uploaded";
    saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "", assessmentId: "",
      requestFingerprint: "", frozenRequestBody: "", lastConfirmedPhase: "upload" };
    const adapter = draftAdapterFixture([saved]);
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "b".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ audio_id: "audio-1", sharing_fingerprint: "b".repeat(64) });
    expect(mockedUploadAudio).not.toHaveBeenCalled();
  });

  it("releases an absent frozen request after restart and a sharing-route change", async () => {
    const saved = savedDraftFixture();
    saved.status = "assessment_uncertain";
    saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "old-request",
      assessmentId: "", requestFingerprint: "a".repeat(64), lastConfirmedPhase: "upload",
      frozenRequestBody: JSON.stringify({ request_id: "old-request", audio_id: "audio-1", sharing_fingerprint: "a".repeat(64),
        speaker_id: saved.setup.speakerId, prompt_text: saved.setup.promptText, label: "Original label" }) };
    const adapter = draftAdapterFixture([saved]);
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "b".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null });
    mockedCreateAssessment.mockRejectedValueOnce(new ApiClientError(409, { code: "sharing_changed", detail: "Route changed" }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ request_id: "old-request",
      sharing_fingerprint: "a".repeat(64), label: "Original label" });
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledWith(expect.anything(), "uploaded",
      expect.objectContaining({ assessmentRequestId: "", audioId: "audio-1" })));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    expect(mockedCreateAssessment.mock.calls[1][0]).toMatchObject({ audio_id: "audio-1", sharing_fingerprint: "b".repeat(64) });
    expect(mockedCreateAssessment.mock.calls[1][0].request_id).not.toBe("old-request");
  });

  it("retains an uncertain assessment identity if a sharing conflict lookup finds a job", async () => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    mockedCreateAssessment.mockRejectedValueOnce(new ApiClientError(409, { code: "sharing_changed", detail: "Request ID conflict" }));
    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValueOnce({ assessment_id: "asmt-existing", status: "queued", report_id: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledOnce());
    expect(adapter.markSubmission.mock.calls.filter(([, status]) => status === "uploaded")).toHaveLength(1);
    expect(adapter.markSubmission.mock.calls.find(([, status]) => status === "assessment_uncertain")?.[2].assessmentRequestId).toBe(
      mockedCreateAssessment.mock.calls[0][0].request_id,
    );
    expect(mockedCreateAssessment).toHaveBeenCalledOnce();
  });

  it("does not write a receipt or POST after the submitting draft is left mid-upload check", async () => {
    const saved = savedDraftFixture();
    const adapter = draftAdapterFixture([saved]);
    let releaseLimits: (value: { max_bytes: number; available_bytes: number }) => void = () => undefined;
    vi.mocked(apiClient.getUploadLimits).mockImplementation(() => new Promise(resolve => { releaseLimits = resolve; }));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(apiClient.getUploadLimits).toHaveBeenCalledOnce());
    expect(screen.getByTestId("speak.label")).toBeDisabled();
    expect(screen.getByTestId("speak.notes")).toBeDisabled();
    const setupSaves = adapter.saveSetup.mock.calls.length;
    fireEvent.change(screen.getByTestId("speak.label"), { target: { value: "late label" } });
    expect(store.getState().recording.labelInput).toBe("");
    expect(adapter.saveSetup).toHaveBeenCalledTimes(setupSaves);
    fireEvent.click(screen.getByRole("link", { name: "Practice" }));
    fireEvent.click(await screen.findByTestId("home.start_new"));
    await acceptDraftConfirmation();
    await act(async () => releaseLimits({ max_bytes: 104857600, available_bytes: 104857600 }));
    expect(adapter.markSubmission).not.toHaveBeenCalled();
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
  });

  it("continues assessment when pre-submit local save fails", async () => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValueOnce(new Error("disk unavailable"));
    let finishAssessment!: (status: Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>) => void;
    mockedGetAssessmentStatus.mockImplementationOnce(() => new Promise(resolve => { finishAssessment = resolve; }));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.saveTake).toHaveBeenCalledOnce());
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    expect(apiClient.getUploadByRequest).not.toHaveBeenCalled();
    expect(adapter.saveTake).toHaveBeenCalledTimes(2);
    const player = document.querySelector("audio[src]") as HTMLAudioElement;
    fireEvent.play(player);
    await waitFor(() => expect(typeof finishAssessment).toBe("function"));
    await act(async () => finishAssessment({ assessment_id: "asmt-1", status: "completed", phase: "finalizing_report",
      progress: 1, error: null, report_path: "/tmp/report.json", payload: { metrics: { duration_sec: 40 },
        report: { session_id: "report-1", scores: { final: 3.5, band: 4, mode: "hybrid" },
          checks: { language_pass: true, topic_pass: true, content_validity_pass: true, duration_pass: true, min_words_pass: true },
          transcript: { text: "A recorded answer." }, coaching: { coach_summary: "Clear structure." } } },
      summary: { score_overall: 3.5, band: "4", next_focus: "Clear structure." } }));
    expect(await screen.findByTestId("speak.view_result")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Keep this selected file as the local take" })).not.toBeInTheDocument();
    expect(adapter.saveTake).toHaveBeenCalledTimes(2);
  });

  it("does not POST when a local save is uncertain and may already be resumable", async () => {
    const adapter = draftAdapterFixture();
    let published: SavedDraft | null = null;
    adapter.list.mockImplementation(async () => ({ drafts: published ? [published] : [], unreadableIds: [] }));
    adapter.saveTake.mockImplementationOnce(async (draft, file) => {
      published = { ...draft, revision: draft.revision + 1, status: "take_ready",
        take: { ...savedDraftFixture().take!, originalFilename: file.name, size: file.size } };
      throw new DraftStoreError("uncertain", "save may have published");
    });
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(adapter.saveTake).toHaveBeenCalledOnce());
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
    expect(screen.getByText(/local save may have completed/i)).toBeVisible();
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Manage saved drafts" }));
    fireEvent.click(await screen.findByRole("button", { name: "Try loading local drafts again" }));
    await waitFor(() => {
      expect(screen.getByTestId("draft.entry")).toHaveTextContent("Take saved on this Mac");
      expect(screen.getByRole("button", { name: "Resume" })).toBeEnabled();
    });
    fireEvent.click(screen.getByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Saved on this Mac");
    expect(mockedUploadAudio).not.toHaveBeenCalled();
  });

  it("reconciles a lost assessment response after reload when the take could not be saved", async () => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValue(new DraftStoreError("storage", "disk unavailable"));
    mockedCreateAssessment.mockRejectedValueOnce(new TypeError("response lost"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    const first = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    const requestId = mockedCreateAssessment.mock.calls[0][0].request_id;
    const pending = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index)!)
      .filter(key => key.startsWith("vostavo.pending-submission.v1."))
      .map(key => [key, window.localStorage.getItem(key)!] as const);
    expect(pending).toHaveLength(1);
    expect(pending[0][1]).toContain(requestId);
    first.unmount();

    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "asmt-existing", status: "queued", report_id: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    for (const [key, value] of pending) window.localStorage.setItem(key, value);
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith(requestId,
      expect.objectContaining({ audioId: "audio-1", speakerId: "bern" })));
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    expect(mockedCreateAssessment).toHaveBeenCalledOnce();
  });

  it("persists upload uncertainty before reconciling a lost upload response after storage recovers", async () => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValueOnce(new DraftStoreError("storage", "disk unavailable"))
      .mockRejectedValueOnce(new DraftStoreError("storage", "disk unavailable"))
      .mockImplementationOnce(async (draft, file) => ({ ...draft, revision: draft.revision + 1,
        status: "take_ready" as const, take: { ...savedDraftFixture().take!, originalFilename: file.name,
          size: file.size, sha256: await sha256File(file) } }));
    adapter.markSubmission.mockImplementation(async (draft, status, submission) => {
      const previous = { upload_uncertain: "take_ready", uploaded: "upload_uncertain",
        assessment_uncertain: "uploaded", assessing: "assessment_uncertain" } as const;
      if (status in previous && draft.status !== previous[status as keyof typeof previous]) {
        throw new Error(`Invalid native transition: ${draft.status} -> ${status}`);
      }
      return { ...draft, status, submission, revision: draft.revision + 1 };
    });
    mockedUploadAudio.mockRejectedValueOnce(new TypeError("upload response lost"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    const first = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedUploadAudio).toHaveBeenCalledOnce());
    const uploadId = mockedUploadAudio.mock.calls[0][1]?.requestId;
    const pending = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index)!)
      .filter(key => key.startsWith("vostavo.pending-submission.v1."))
      .map(key => [key, window.localStorage.getItem(key)!] as const);
    expect(pending).toHaveLength(1);
    first.unmount();

    vi.mocked(apiClient.getUploadByRequest).mockResolvedValueOnce({ audio_id: "audio-1" });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    for (const [key, value] of pending) window.localStorage.setItem(key, value);
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(vi.mocked(adapter.markSubmission).mock.calls.map(call => call[1])).toEqual([
      "upload_uncertain", "uploaded", "assessment_uncertain", "assessing",
    ]);
    expect(apiClient.getUploadByRequest).toHaveBeenCalledWith(uploadId,
      expect.objectContaining({ sha256: expect.any(String), originalName: uploadFile.name }));
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
  });

  it.each(["queued", "failed"] as const)("attaches a lost-response %s assessment to a take saved after storage recovers", async (status) => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValueOnce(new DraftStoreError("storage", "disk unavailable"))
      .mockRejectedValueOnce(new DraftStoreError("storage", "disk unavailable"))
      .mockImplementationOnce(async (draft, file) => ({ ...draft, revision: draft.revision + 1,
        status: "take_ready" as const, take: { ...savedDraftFixture().take!, originalFilename: file.name,
          size: file.size, sha256: await sha256File(file) } }));
    mockedCreateAssessment.mockRejectedValueOnce(new TypeError("response lost"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    const first = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    const requestId = mockedCreateAssessment.mock.calls[0][0].request_id;
    const pending = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index)!)
      .filter(key => key.startsWith("vostavo.pending-submission.v1."))
      .map(key => [key, window.localStorage.getItem(key)!] as const);
    expect(pending).toHaveLength(1);
    first.unmount();

    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "asmt-existing", status, report_id: null });
    if (status === "failed") mockedGetAssessmentStatus.mockResolvedValue({ assessment_id: "asmt-existing",
      status: "failed", phase: "failed", last_phase: "analyzing_audio", progress: 1,
      error: { code: "media_decode_error", detail: "raw decoder exception" }, report_path: null,
      payload: null, summary: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    for (const [key, value] of pending) window.localStorage.setItem(key, value);
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledTimes(4));
    expect(vi.mocked(adapter.markSubmission).mock.calls.map(call => call[1])).toEqual([
      "upload_uncertain", "uploaded", "assessment_uncertain", "assessing",
    ]);
    expect(vi.mocked(adapter.markSubmission).mock.calls[3][2]).toMatchObject(status === "failed" ? {
      assessmentId: "asmt-1", audioId: "audio-1",
    } : {
      assessmentRequestId: requestId, assessmentId: "asmt-existing", audioId: "audio-1",
    });
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    expect(mockedCreateAssessment).toHaveBeenCalledTimes(status === "failed" ? 2 : 1);
    expect(window.localStorage.getItem(pending[0][0])).toBeNull();
    if (status === "failed") {
      expect(mockedCreateAssessment.mock.calls[1][0]).toMatchObject({
        resume_assessment_id: "asmt-existing", audio_id: "audio-1",
      });
      expect(mockedCreateAssessment.mock.calls[1][0].request_id).not.toBe(requestId);
      expect(mockedUploadAudio).toHaveBeenCalledOnce();
    }
  });

  it.each(["uploaded", "assessment_uncertain"] as const)("reconciles a pending assessment after the adopted %s receipt fails once", async (failedReceipt) => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValueOnce(new DraftStoreError("storage", "disk unavailable"))
      .mockRejectedValueOnce(new DraftStoreError("storage", "disk unavailable"))
      .mockImplementationOnce(async (draft, file) => ({ ...draft, revision: draft.revision + 1,
        status: "take_ready" as const, take: { ...savedDraftFixture().take!, originalFilename: file.name,
          size: file.size, sha256: await sha256File(file) } }));
    let failOnce = true;
    adapter.markSubmission.mockImplementation(async (draft, status, submission) => {
      const previous = { upload_uncertain: "take_ready", uploaded: "upload_uncertain",
        assessment_uncertain: "uploaded", assessing: "assessment_uncertain" } as const;
      if (status in previous && draft.status !== previous[status as keyof typeof previous]) {
        throw new Error(`Invalid native transition: ${draft.status} -> ${status}`);
      }
      if (status === failedReceipt && failOnce) {
        failOnce = false;
        throw new Error("native receipt temporarily unavailable");
      }
      return { ...draft, status, submission, revision: draft.revision + 1 };
    });
    mockedCreateAssessment.mockRejectedValueOnce(new TypeError("assessment response lost"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    const first = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    const requestId = mockedCreateAssessment.mock.calls[0][0].request_id;
    const pending = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index)!)
      .filter(key => key.startsWith("vostavo.pending-submission.v1."))
      .map(key => [key, window.localStorage.getItem(key)!] as const);
    expect(pending).toHaveLength(1);
    first.unmount();

    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "asmt-existing", status: "queued", report_id: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    for (const [key, value] of pending) window.localStorage.setItem(key, value);
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledWith(expect.anything(), failedReceipt, expect.anything()));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    expect(window.localStorage.getItem(pending[0][0])).not.toBeNull();

    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledWith(expect.anything(), "assessing",
      expect.objectContaining({ assessmentRequestId: requestId, assessmentId: "asmt-existing" })));
    expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith(requestId,
      expect.objectContaining({ audioId: "audio-1", speakerId: "bern" }));
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    expect(mockedCreateAssessment).toHaveBeenCalledOnce();
    expect(window.localStorage.getItem(pending[0][0])).toBeNull();
  });

  it.each(["failed", "cancelled"] as const)("retries a %s assessment with no saved take using one new request ID", async (status) => {
    mockedCreateAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "queued" })
      .mockResolvedValueOnce({ assessment_id: "asmt-2", status: "queued" });
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await screen.findByTestId("speak.cancel_assessment");
    act(() => { queryClient.setQueryData(queryKeys.assessment("asmt-1"), {
      assessment_id: "asmt-1", status, phase: status, last_phase: "scoring_rubric", progress: 1,
      error: status === "failed" ? { code: "runtime_error", detail: "provider error" } : null,
      report_path: null, payload: null, summary: null,
    }); });
    await screen.findByTestId("speak.retry_assessment");
    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValueOnce({ assessment_id: "asmt-1", status, report_id: null });
    fireEvent.click(screen.getByTestId("speak.retry_assessment"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    expect(mockedCreateAssessment.mock.calls[1][0]).toMatchObject({ resume_assessment_id: "asmt-1", audio_id: "audio-1" });
    expect(mockedCreateAssessment.mock.calls[1][0].request_id).not.toBe(mockedCreateAssessment.mock.calls[0][0].request_id);
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
  });

  it.each((["en", "it"] as const).flatMap(locale => (["free-to-paid", "paid-to-free"] as const)
    .flatMap(change => (["scoring_rubric", "transcribing"] as const)
      .map(phase => [locale, change, phase] as const))))("keeps a cancelled job's original route and phase (%s, %s, %s)", async (locale, change, phase) => {
    const destination = (model: string, mode: string) => ({ provider: "openrouter", model, connection_id: mode,
      host: "openrouter.ai", local: false, mode });
    const route = (paid: boolean) => ({ version: 1 as const, available: true, fingerprint: (paid ? "p" : "f").repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: paid ? destination("vendor/paid", "paid") : destination("vendor/free:free", "free"), fallback: null });
    const initiallyPaid = change === "paid-to-free";
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route(initiallyPaid));
    mockedCreateAssessment.mockResolvedValue({ assessment_id: "asmt-original", status: "queued" });
    mockedGetAssessmentStatus.mockResolvedValue({ assessment_id: "asmt-original", status: "cancelled",
      phase: "cancelled", last_phase: phase, progress: 1,
      error: null, report_path: null, payload: null, summary: null });
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    await screen.findByTestId("speak.retry_assessment");
    act(() => queryClient.setQueriesData({ queryKey: ["runtime", "sharing"] }, route(!initiallyPaid)));
    await screen.findByText(initiallyPaid ? /vendor\/free:free/ : /vendor\/paid/);
    expect(screen.getByTestId("speak.assessment_status")).toHaveTextContent(
      createTranslator(locale)(initiallyPaid && phase === "scoring_rubric"
        ? "speak.job_status_cancelled_paid" : "speak.job_status_cancelled"));
  });

  it.each((["en", "it"] as const).flatMap(locale => (["known-paid", "pre-tutor", "older-unknown"] as const)
    .map(kind => [locale, kind] as const)))("restores the cancelled job's billing outcome (%s, %s)", async (locale, kind) => {
    const saved = savedDraftFixture();
    saved.status = "assessing";
    const submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "old-request",
      assessmentId: "asmt-old", requestFingerprint: "a".repeat(64), lastConfirmedPhase: "cancelled" as const,
      frozenRequestBody: JSON.stringify({ request_id: "old-request", sharing_fingerprint: "a".repeat(64),
        audio_id: "audio-1", speaker_id: "bern", ...(kind !== "older-unknown"
          ? { provider: "openrouter", llm_model: "vendor/paid", cloud_feedback_consent: true } : {}) }) };
    saved.submission = submission;
    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "asmt-old", status: "cancelled", report_id: null });
    vi.mocked(apiClient.getAssessmentStatus).mockResolvedValue({ assessment_id: "asmt-old", status: "cancelled",
      phase: "cancelled", progress: 1, last_phase: kind === "known-paid" ? "generating_coaching"
        : kind === "pre-tutor" ? "transcribing" : null });
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: kind === "known-paid" ? "vendor/free:free" : "vendor/paid",
        connection_id: "current", host: "openrouter.ai", local: false, mode: kind === "known-paid" ? "free" : "paid" }, fallback: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState,
      draftAdapter: draftAdapterFixture([saved]) });
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledOnce());
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
    await screen.findByTestId("speak.retry_assessment");
    expect(screen.getByTestId("speak.assessment_status")).toHaveTextContent(createTranslator(locale)(
      kind === "known-paid" ? "speak.job_status_cancelled_paid" : kind === "pre-tutor"
        ? "speak.job_status_cancelled" : "speak.job_status_cancelled_unknown"));
  });

  it.each(["en", "it"] as const)("keeps a failed job retry target and ignores remembered paid consent (%s)", async locale => {
    const route = { version: 1, available: true, fingerprint: "f".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "cloud",
        host: "openrouter.ai", local: false, mode: "paid" }, fallback: null } as const;
    window.localStorage.removeItem(cloudConsentKey(route));
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
    mockedCreateAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "queued" })
      .mockResolvedValueOnce({ assessment_id: "asmt-2", status: "queued" });
    mockedCancelAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "cancelled", phase: "cancelled",
      last_phase: "scoring_rubric", progress: 0.5, error: null, report_path: null, payload: null, summary: null });
    const saved = savedDraftFixture("bern");
    const adapter = draftAdapterFixture([saved]);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(adapter.markSubmission).toHaveBeenCalled();
    fireEvent.click(await screen.findByTestId("speak.cancel_assessment"));
    await screen.findByTestId("speak.retry_assessment");
    expect(screen.getByTestId("speak.assessment_status")).toHaveTextContent(
      createTranslator(locale)("speak.job_status_cancelled_paid"));
    window.localStorage.setItem(cloudConsentKey(route), "yes");
    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "asmt-1", status: "cancelled", report_id: null });

    fireEvent.click(screen.getByTestId("speak.retry_assessment"));
    expect(await screen.findByTestId("speak-cloud-tutor-consent")).toBeVisible();
    expect(mockedCreateAssessment).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    expect(mockedCreateAssessment.mock.calls[1][0]).toMatchObject({
      resume_assessment_id: "asmt-1", cloud_feedback_consent: true,
    });
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
  });

  it("asks again before a free OpenRouter submission with remembered paid-route consent", async () => {
    const fingerprint = "9".repeat(64);
    const route = { version: 1, available: true, fingerprint,
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/model:free", connection_id: "cloud",
        host: "openrouter.ai", local: false, mode: "paid" }, fallback: null } as const;
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.v2:${fingerprint}`, "yes");
    expect(window.localStorage.getItem(`vostavo.tutor.cloud-consent.v2:${fingerprint}`)).toBe("yes");
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(await screen.findByTestId("speak-cloud-tutor-consent")).toHaveTextContent(
      /may store, train on, and publish your transcript and Tutor response in public datasets/i);
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    window.localStorage.removeItem(`vostavo.tutor.cloud-consent.v2:${fingerprint}`);
  });

  it("asks again before a paid OpenRouter submission with old saved consent", async () => {
    const fingerprint = "8".repeat(64);
    const route = { version: 1, available: true, fingerprint,
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/model", connection_id: "cloud",
        host: "openrouter.ai", local: false, mode: "paid" }, fallback: null } as const;
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.v2:${fingerprint}`, "yes");
    expect(window.localStorage.getItem(`vostavo.tutor.cloud-consent.v2:${fingerprint}`)).toBe("yes");
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(await screen.findByTestId("speak-cloud-tutor-consent")).toHaveTextContent(/paid routes, a provider may keep your transcript/i);
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    window.localStorage.removeItem(`vostavo.tutor.cloud-consent.v2:${fingerprint}`);
  });

  it.each([
    ["en", "openrouter", "openrouter.ai", "vendor/paid", true],
    ["it", "openrouter", "openrouter.ai", "vendor/paid", true],
    ["en", "xai", "api.x.ai", "model", true],
    ["it", "xai", "api.x.ai", "model", true],
    ["en", "chatgpt", "api.openai.com", "gpt-test", false],
    ["it", "chatgpt", "api.openai.com", "gpt-test", false],
    ["en", "ollama", "ollama.com", "cloud-model", false],
    ["it", "ollama", "ollama.com", "cloud-model", false],
  ] as const)("uses a fresh yes for billed Tutor, remembered yes for plan (%s, %s)", async (locale, provider, host, model, billed) => {
    const route = { version: 1 as const, available: true, fingerprint: "s".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider, model, connection_id: "account", host, local: false, mode: "" }, fallback: null };
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState });
    window.localStorage.setItem(cloudConsentKey(route), "yes");
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    if (billed) {
      expect(await screen.findByTestId("speak-cloud-tutor-consent")).toBeVisible();
      expect(mockedCreateAssessment).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    }
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    if (billed) expect(window.localStorage.getItem(cloudConsentKey(route))).toBe("yes"); // Old value is ignored, not removed.
  });

  it.each(["en", "it"] as const)("reuses remembered Tutor consent for a free model with Groq speech (%s)", async locale => {
    const route = { version: 1 as const, available: true, fingerprint: "g".repeat(64),
      audio: { provider: "groq", model: "whisper-large-v3", connection_id: "speech", host: "api.groq.com", local: false, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/model:free", connection_id: "free", host: "openrouter.ai", local: false, mode: "free" },
      fallback: null };
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState });
    window.localStorage.setItem(cloudConsentKey(route), "yes");
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(screen.queryByTestId("speak-cloud-tutor-consent")).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("voids consent when the Tutor connection changes before the send (%s)", async locale => {
    const route = { version: 1 as const, available: true, fingerprint: "o".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "old", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
    const { queryClient, store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(await screen.findByTestId("speak-cloud-tutor-consent")).toBeVisible();
    const sharingKey = queryClient.getQueryCache().findAll({ queryKey: ["runtime", "sharing"] })
      .find(query => (query.state.data as { fingerprint?: string } | undefined)?.fingerprint === route.fingerprint)!.queryKey;
    act(() => queryClient.setQueryData(sharingKey, {
      ...route, fingerprint: "n".repeat(64), analysis: { ...route.analysis, connection_id: "new", model: "vendor/new-paid" },
    }));
    await screen.findByText(/vendor\/new-paid/);
    fireEvent.click(screen.getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    expect(store.getState().recording.error).toBe(createTranslator(locale)("sharing.changed"));
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent(createTranslator(locale)("sharing.changed"));
  });

  it("asks again when a free route has a paid fallback and old v3 consent", async () => {
    const fingerprint = "7".repeat(64);
    const route = { version: 1, available: true, fingerprint,
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/model:free", connection_id: "free",
        host: "openrouter.ai", local: false, mode: "free" },
      fallback: { provider: "openrouter", model: "vendor/model", connection_id: "paid",
        host: "openrouter.ai", local: false, mode: "paid" } } as const;
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    window.localStorage.setItem(`vostavo.tutor.cloud-consent.v3:${fingerprint}`, "yes");
    expect(window.localStorage.getItem(`vostavo.tutor.cloud-consent.v3:${fingerprint}`)).toBe("yes");
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(await screen.findByTestId("speak-cloud-tutor-consent")).toHaveTextContent(/paid fallback can charge your account/i);
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    window.localStorage.removeItem(`vostavo.tutor.cloud-consent.v3:${fingerprint}`);
  });

  it.each(["upload limits", "upload receipt"])("reports cancellation during %s as upload cancellation", async (phase) => {
    const adapter = draftAdapterFixture([savedDraftFixture()]);
    if (phase === "upload limits") vi.mocked(apiClient.getUploadLimits).mockRejectedValueOnce(new DOMException("cancelled", "AbortError"));
    else adapter.markSubmission.mockRejectedValueOnce(new DOMException("cancelled", "AbortError"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Upload cancelled"));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
  });

  it("keeps unexpected submit exceptions out of the localized UI", async () => {
    mockedUploadAudio.mockRejectedValueOnce(new Error("RAW INTERNAL EXCEPTION"));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Si è verificato un errore"));
    expect(screen.queryByText("RAW INTERNAL EXCEPTION")).not.toBeInTheDocument();
  });

  it("shows a localized diagnostic code without exposing backend detail", async () => {
    mockedUploadAudio.mockRejectedValueOnce(new ApiClientError(507, { code: "storage_error", detail: "/Users/private/path: secret backend detail" }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("codice: storage_error"));
    expect(screen.getByTestId("speak.recording_status")).not.toHaveTextContent("/Users/private/path");
  });

  it.each([
    ["audio.mp4", "video/mp4"], ["audio.m4a", "audio/x-m4a"],
    ["audio.m4a", 'audio/mp4; codecs="mp4a.40.2"'], ["audio.wav", "audio/x-wav"],
    ["audio.aiff", "audio/x-aiff"], ["audio.m4a", ""],
  ])("submits a selected %s reported as %s even without a recovery receipt", async (name, type) => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValue(new DraftStoreError("storage", "raw draft error"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], name, { type })] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    expect(screen.queryByText("raw draft error")).not.toBeInTheDocument();
    expect(screen.getByTestId("speak.local_recovery_notice")).toHaveTextContent("La valutazione può continuare");
  });

  it("disables Submit for CAF and gives conversion guidance", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "take.caf")] } });
    expect(screen.getByTestId("speak.local_recovery_notice")).toHaveTextContent("Convertilo in WAV");
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Convertilo in WAV");
    expect(screen.queryByRole("button", { name: "Conserva questo file come registrazione locale" })).not.toBeInTheDocument();
    expect(screen.getByTestId("speak.recording_panel").querySelector("audio")).toBeNull();
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    const home = document.querySelector<HTMLAnchorElement>('a[href="/"]');
    expect(home).not.toBeNull();
    fireEvent.click(home!);
    expect(await screen.findByTestId("local-confirm-cancel")).toBeVisible();
    expect(screen.getByRole("dialog")).toHaveTextContent("Convertilo in WAV");
    expect(screen.getByRole("dialog")).not.toHaveTextContent("La valutazione può continuare");
  });

  it("submits a trimmed WebKit MP4 recording when local recovery fails", async () => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValue(new DraftStoreError("format", "raw recording MIME error"));
    FakeMediaRecorder.isTypeSupported.mockImplementation(type => type === "audio/mp4");
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.record_start"));
    await stopRecordedTake();
    await waitFor(() => expect(screen.getByTestId("speak.local_recovery_notice")).toBeVisible());
    expect(FakeMediaRecorder.instances[0].mimeType).toBe("audio/mp4");
    expect(vi.mocked(trimRecordedTake)).toHaveBeenCalledWith(
      expect.objectContaining({ type: "audio/mp4" }), expect.any(Number), 0.05, 0.15, expect.any(Number),
    );
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ input_method: "record" });
    expect(mockedUploadAudio).toHaveBeenCalledOnce();
    expect(screen.queryByText("raw recording MIME error")).not.toBeInTheDocument();
  });

  it.each([
    ["audio/webm;codecs=opus", "audio/webm"],
    ["video/webm", "audio/webm"],
    ['audio/mp4;codecs="mp4a.40.2"', "audio/mp4"],
    ["", "audio/mp4"],
  ])("canonicalizes WebKit recorder MIME %s before trimming and assessing", async (reported, canonical) => {
    const adapter = draftAdapterFixture();
    FakeMediaRecorder.isTypeSupported.mockImplementation(type => type === "audio/mp4");
    FakeMediaRecorder.reportedMimeType = reported;
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.record_start"));
    await stopRecordedTake();
    await waitFor(() => expect(adapter.saveTake).toHaveBeenCalledOnce());
    expect(vi.mocked(trimRecordedTake)).toHaveBeenCalledWith(
      expect.objectContaining({ type: canonical }), expect.any(Number), 0.05, 0.15, expect.any(Number),
    );
    expect(vi.mocked(adapter.saveTake).mock.calls[0][1].type).toBe("audio/wav");
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
  });

  it("clears a stale CAF recovery warning as soon as a new file is selected", async () => {
    const adapter = draftAdapterFixture();
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "take.caf")] } });
    expect(screen.getByTestId("speak.local_recovery_notice")).toHaveTextContent("Convertilo in WAV");
    expect(adapter.saveTake).not.toHaveBeenCalled();
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "take.wav", { type: "audio/x-wav" })] } });
    await acceptDraftConfirmation();
    await waitFor(() => expect(screen.queryByTestId("speak.local_recovery_notice")).not.toBeInTheDocument());
    expect(screen.queryByText(/Convertilo in WAV/)).not.toBeInTheDocument();
  });

  it("clears a recovery warning when the file is removed", async () => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValue(new DraftStoreError("storage", "raw draft error"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 40 }); });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "take.wav", { type: "audio/x-wav" })] } });
    await waitFor(() => expect(screen.getByTestId("speak.local_recovery_notice")).toBeVisible());
    fireEvent.click(screen.getByTestId("speak.remove_recording"));
    await waitFor(() => expect(screen.queryByTestId("speak.local_recovery_notice")).not.toBeInTheDocument());
  });

  it("warns before leaving with a selected upload that has no recovery copy", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    const leaving = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(leaving);
    expect(leaving.defaultPrevented).toBe(true);
  });

  it("arms and clears the native close warning for an unsaved take", async () => {
    const setUnsavedTake = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("__VOSTAVO_DESKTOP__", { setUnsavedTake });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "it", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(setUnsavedTake).toHaveBeenCalledWith(expect.stringContaining("andrà persa")));
    fireEvent.click(screen.getByRole("button", { name: "Rimuovi registrazione" }));
    await waitFor(() => expect(setUnsavedTake).toHaveBeenLastCalledWith(null));
  });

  it.each([
    ["take.webm", "audio/webm"],
    ["take.m4a", "audio/x-m4a"],
  ])("arms the native quit warning for selected unkept %s", async (name, type) => {
    const setUnsavedTake = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("__VOSTAVO_DESKTOP__", { setUnsavedTake });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], name, { type })] } });
    await waitFor(() => expect(setUnsavedTake).toHaveBeenCalledWith(expect.stringContaining("no local recovery copy")));
  });

  it("gives conversion guidance in the native close warning for CAF", async () => {
    const setUnsavedTake = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("__VOSTAVO_DESKTOP__", { setUnsavedTake });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "take.caf")] } });
    await waitFor(() => expect(setUnsavedTake).toHaveBeenCalledWith(expect.stringContaining("Convert it to WAV or M4A")));
    expect(setUnsavedTake).toHaveBeenLastCalledWith(expect.stringContaining("Closing Vostavo loses the unsaved take"));
  });

  it.each(["record", "upload"] as const)("replays frozen %s source, label, notes, model and retry origin after restart", async (method) => {
    const saved = savedDraftFixture();
    saved.take = { ...saved.take!, inputMethod: method };
    saved.status = "assessment_uncertain";
    saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "assessment-one",
      assessmentId: "", requestFingerprint: "a".repeat(64), lastConfirmedPhase: "upload",
      frozenRequestBody: JSON.stringify({ request_id: "assessment-one", sharing_fingerprint: "a".repeat(64),
        audio_id: "audio-1", input_method: method, whisper: "large-v3-turbo", provider: "ollama_local", llm_model: "old-model",
        expected_language: "en", feedback_language: "de", speaker_id: "bern", task_family: "opinion_monologue",
        theme: "The pros and cons of working from home", target_duration_sec: 120,
        prompt_id: "work-home-b2", prompt_text: "Give your opinion on working from home.",
        retry_of_session_id: "", resume_assessment_id: "asmt-failed", label: "Original label", notes: "Original notes" }),
    };
    const adapter = draftAdapterFixture([saved]);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter });
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0]).toEqual(expect.objectContaining({ request_id: "assessment-one", input_method: method,
      resume_assessment_id: "asmt-failed", label: "Original label", notes: "Original notes", llm_model: "old-model", feedback_language: "de" }));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
  });



  it.each((["en", "it"] as const).flatMap(locale => (["paid", "free-to-paid", "free", "chatgpt"] as const).map(kind => [locale, kind] as const)))("normal submit resumes a failed job after restart (%s, %s)", async (locale, kind) => {
    const saved = savedDraftFixture();
    saved.status = "failed" as typeof saved.status;
    saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "old-request",
      assessmentId: "asmt-old", requestFingerprint: "a".repeat(64), lastConfirmedPhase: "failed",
      frozenRequestBody: JSON.stringify({ request_id: "old-request", sharing_fingerprint: "a".repeat(64), audio_id: "audio-1", speaker_id: "bern" }) };
    const dest = (model: string, mode: string, id: string) => ({ provider: "openrouter", model, connection_id: id, host: "openrouter.ai", local: false, mode });
    const route = { version: 1 as const, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: kind === "chatgpt" ? { provider: "chatgpt", model: "gpt-test", connection_id: "c", host: "api.openai.com", local: false, mode: "" }
        : kind === "paid" ? dest("vendor/paid", "paid", "p") : dest("vendor/m:free", "free", "f"),
      fallback: kind === "free-to-paid" ? dest("vendor/paid", "paid", "p") : null };
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue(route);
    let finishStartupLookup!: (value: Awaited<ReturnType<typeof apiClient.getAssessmentByRequest>>) => void;
    vi.mocked(apiClient.getAssessmentByRequest)
      .mockImplementationOnce(() => new Promise(resolve => { finishStartupLookup = resolve; }))
      .mockResolvedValue({ assessment_id: "asmt-old", status: "failed", report_id: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState,
      draftAdapter: draftAdapterFixture([saved]) });
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledOnce());
    await act(async () => finishStartupLookup({ assessment_id: "asmt-old", status: "failed", report_id: null }));
    for (const v of ["v2", "v3", "v4"]) window.localStorage.setItem(`vostavo.tutor.cloud-consent.${v}:${route.fingerprint}`, "yes");
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
    // This row waits for startup recovery to finish: Retry is already visible.
    // The deferred-lookup rows below exercise the opposite ordering.
    const go = await screen.findByTestId("speak.retry_assessment");
    await waitFor(() => expect(go).toBeEnabled());
    fireEvent.click(go); fireEvent.click(go);
    if (kind === "paid" || kind === "free-to-paid") {
      expect(await screen.findByTestId("speak-cloud-tutor-consent")).toBeVisible();
      await new Promise(r => setTimeout(r, 150));
      expect(mockedCreateAssessment).not.toHaveBeenCalled();
      const yes = screen.getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") });
      fireEvent.click(yes); fireEvent.click(yes);
    }
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    await new Promise(r => setTimeout(r, 150));
    expect(mockedCreateAssessment).toHaveBeenCalledOnce();
    expect(screen.queryByTestId("speak-cloud-tutor-consent")).not.toBeInTheDocument();
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ resume_assessment_id: "asmt-old", cloud_feedback_consent: true });
    expect(mockedUploadAudio).not.toHaveBeenCalled();
  });

  it.each((["en", "it"] as const).flatMap(locale => (["paid", "free-to-paid", "free", "chatgpt"] as const).flatMap(kind =>
    (["failed", "cancelled"] as const).map(status => [locale, kind, status] as const))))("one Submit press resumes a terminal saved job while lookup finishes (%s, %s, %s)", async (locale, kind, status) => {
    const saved = savedDraftFixture();
    saved.status = status as typeof saved.status;
    saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "old-request",
      assessmentId: "asmt-old", requestFingerprint: "a".repeat(64), lastConfirmedPhase: status,
      frozenRequestBody: JSON.stringify({ request_id: "old-request", sharing_fingerprint: "a".repeat(64), audio_id: "audio-1", speaker_id: "bern" }) };
    const destination = (model: string, mode: string, id: string) => ({ provider: "openrouter", model, connection_id: id, host: "openrouter.ai", local: false, mode });
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: kind === "chatgpt" ? { provider: "chatgpt", model: "gpt-test", connection_id: "c", host: "api.openai.com", local: false, mode: "" }
        : kind === "paid" ? destination("vendor/paid", "paid", "p") : destination("vendor/m:free", "free", "f"),
      fallback: kind === "free-to-paid" ? destination("vendor/paid", "paid", "p") : null });
    let finishLookup!: (value: Awaited<ReturnType<typeof apiClient.getAssessmentByRequest>>) => void;
    vi.mocked(apiClient.getAssessmentByRequest)
      .mockRejectedValueOnce(new ApiClientError(404, { code: "validation_error", detail: "not found during startup" }))
      .mockImplementation(() => new Promise(resolve => { finishLookup = resolve; }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState,
      draftAdapter: draftAdapterFixture([saved]) });
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledOnce());
    for (const version of ["v2", "v3", "v4"])
      window.localStorage.setItem(`vostavo.tutor.cloud-consent.${version}:` + "a".repeat(64), "yes");
    const resume = await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") });
    await waitFor(() => expect(resume).toBeEnabled());
    fireEvent.click(resume);
    const submit = await screen.findByTestId("speak.submit");
    await waitFor(() => expect(submit).toBeEnabled());
    fireEvent.click(submit); fireEvent.click(submit);
    if (kind === "paid" || kind === "free-to-paid") {
      expect(await screen.findByTestId("speak-cloud-tutor-consent")).toBeVisible();
      expect(apiClient.getAssessmentByRequest).toHaveBeenCalledOnce();
      expect(mockedCreateAssessment).not.toHaveBeenCalled();
      const yes = screen.getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") });
      fireEvent.click(yes); fireEvent.click(yes);
    } else {
      expect(screen.queryByTestId("speak-cloud-tutor-consent")).not.toBeInTheDocument();
    }
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledTimes(2));
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    await act(async () => finishLookup({ assessment_id: "asmt-old", status, report_id: null }));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({ resume_assessment_id: "asmt-old", cloud_feedback_consent: true });
    expect(mockedUploadAudio).not.toHaveBeenCalled();
  });

  it.each(["en", "it"] as const)("does not send after the route changes during saved-job lookup (%s)", async locale => {
    const saved = savedDraftFixture();
    saved.status = "failed" as typeof saved.status;
    saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "old-request",
      assessmentId: "asmt-old", requestFingerprint: "a".repeat(64), lastConfirmedPhase: "failed",
      frozenRequestBody: JSON.stringify({ request_id: "old-request", sharing_fingerprint: "a".repeat(64), audio_id: "audio-1", speaker_id: "bern" }) };
    const route = { version: 1 as const, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "chatgpt", model: "gpt-test", connection_id: "c", host: "api.openai.com", local: false, mode: "" }, fallback: null };
    let activeRoute = route;
    vi.mocked(apiClient.getSharingRoute).mockImplementation(async () => activeRoute);
    let finishLookup!: (value: Awaited<ReturnType<typeof apiClient.getAssessmentByRequest>>) => void;
    vi.mocked(apiClient.getAssessmentByRequest)
      .mockRejectedValueOnce(new ApiClientError(404, { code: "validation_error", detail: "not found during startup" }))
      .mockImplementation(() => new Promise(resolve => { finishLookup = resolve; }));
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState,
      draftAdapter: draftAdapterFixture([saved]) });
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledOnce());
    for (const version of ["v2", "v3", "v4"])
      window.localStorage.setItem(`vostavo.tutor.cloud-consent.${version}:` + route.fingerprint, "yes");
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
    const submit = await screen.findByTestId("speak.submit");
    await waitFor(() => expect(submit).toBeEnabled());
    fireEvent.click(submit);
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledTimes(2));
    activeRoute = { ...route, fingerprint: "b".repeat(64) };
    await act(async () => finishLookup({ assessment_id: "asmt-old", status: "failed", report_id: null }));
    expect(await screen.findByTestId("speak.recording_status")).toHaveTextContent(createTranslator(locale)("sharing.changed"));
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
  });

  it.each(["en", "it"] as const)("asks again for a saved paid request the server no longer has (%s)", async locale => {
    const saved = savedDraftFixture();
    saved.status = "assessment_uncertain";
    saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "legacy-request",
      assessmentId: "", requestFingerprint: "a".repeat(64), lastConfirmedPhase: "upload",
      frozenRequestBody: JSON.stringify({ request_id: "legacy-request", sharing_fingerprint: "a".repeat(64),
        audio_id: "audio-1", whisper: "large-v3-turbo", provider: "openrouter", llm_model: "google/gemini-3.8-flash",
        expected_language: "en", feedback_language: "en", speaker_id: "bern", task_family: "opinion_monologue",
        theme: "The pros and cons of working from home", target_duration_sec: 120,
        prompt_id: "work-home-b2", prompt_text: "Give your opinion on working from home." }),
    };
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "openrouter", model: "google/gemini-3.8-flash",
      base_url: "https://openrouter.ai/api/v1", requires_api_key: true, has_api_key: true });
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "cloud", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null });
    const adapter = draftAdapterFixture([saved]);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState, draftAdapter: adapter });
    window.localStorage.setItem("vostavo.tutor.cloud-consent.v4:" + "a".repeat(64), "yes");
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(await screen.findByTestId("speak-cloud-tutor-consent")).toBeVisible();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: createTranslator(locale)("tutor.consent_confirm") }));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledWith(expect.objectContaining({
      request_id: "legacy-request", cloud_feedback_consent: true,
    }), { getFeedbackMode: expect.any(Function) }));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
  });

  it.each(["en", "it"] as const)("finds a running saved paid request without a second send (%s)", async locale => {
    const saved = savedDraftFixture();
    saved.status = "assessment_uncertain";
    saved.submission = { uploadRequestId: "upload-one", audioId: "audio-1", assessmentRequestId: "running-request",
      assessmentId: "", requestFingerprint: "a".repeat(64), lastConfirmedPhase: "upload",
      frozenRequestBody: JSON.stringify({ request_id: "running-request", sharing_fingerprint: "a".repeat(64),
        audio_id: "audio-1", whisper: "large-v3-turbo", provider: "openrouter", llm_model: "google/gemini-3.8-flash",
        expected_language: "en", feedback_language: "en", speaker_id: "bern", task_family: "opinion_monologue",
        theme: "The pros and cons of working from home", target_duration_sec: 120,
        prompt_id: "work-home-b2", prompt_text: "Give your opinion on working from home." }),
    };
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "cloud", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null });
    vi.mocked(apiClient.getAssessmentByRequest).mockResolvedValue({ assessment_id: "running-job", status: "running", report_id: null });
    const adapter = draftAdapterFixture([saved]);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale, appState: validDraftState, draftAdapter: adapter });
    window.localStorage.setItem("vostavo.tutor.cloud-consent.v4:" + "a".repeat(64), "yes");
    fireEvent.click(await screen.findByRole("button", { name: createTranslator(locale)("draft.resume_action") }));
    await waitFor(() => expect(apiClient.getAssessmentByRequest).toHaveBeenCalledWith("running-request", expect.anything()));
    await waitFor(() => expect(adapter.markSubmission).toHaveBeenCalledWith(expect.anything(), "assessing",
      expect.objectContaining({ assessmentId: "running-job" })));
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    expect(mockedUploadAudio).not.toHaveBeenCalled();
  });

  it("explains a stall and retries only after cancellation with retained audio", async () => {
    mockedGetAssessmentStatus.mockResolvedValue({ assessment_id: "asmt-1", status: "running",
      phase: "scoring_rubric", progress: 0, created_at: new Date(Date.now() - 240_000).toISOString(),
      updated_at: new Date(Date.now() - 240_000).toISOString(),
      phase_started_at: new Date(Date.now() - 240_000).toISOString(),
      worker_seen_at: new Date().toISOString(), quiet_warning_after_sec: 210 });
    mockedCreateAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "queued" })
      .mockResolvedValueOnce({ assessment_id: "asmt-2", status: "queued" });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(screen.getByTestId("speak.assessment_progress")).toHaveAttribute("data-stalled", "true"));
    expect(screen.queryByTestId("speak.retry_assessment")).not.toBeInTheDocument();
    expect(screen.getByTestId("speak.media_state")).toHaveTextContent("Audio uploaded and retained");
    fireEvent.click(screen.getByTestId("speak.cancel_assessment"));
    const retry = await screen.findByTestId("speak.retry_assessment");
    fireEvent.click(retry);
    fireEvent.click(retry);
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledTimes(2));
    expect(mockedCancelAssessment).toHaveBeenCalledTimes(1);
    expect(mockedUploadAudio).toHaveBeenCalledTimes(1);
    expect(mockedCreateAssessment.mock.calls[1][0]).toMatchObject({
      audio_id: "audio-1", resume_assessment_id: "asmt-1",
    });
    expect(mockedCreateAssessment.mock.calls[1][0].request_id).not.toBe(mockedCreateAssessment.mock.calls[0][0].request_id);
  });

  it("keeps monitoring a stalled job when cancellation fails", async () => {
    mockedGetAssessmentStatus.mockResolvedValue({ assessment_id: "asmt-1", status: "running",
      phase: "scoring_rubric", progress: 0, created_at: new Date(Date.now() - 240_000).toISOString(),
      updated_at: new Date(Date.now() - 240_000).toISOString(),
      worker_seen_at: new Date().toISOString(), quiet_warning_after_sec: 210 });
    mockedCancelAssessment.mockRejectedValueOnce(new ApiClientError(503, { code: "runtime_error", detail: "Connection lost" }));
    const { store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(screen.getByTestId("speak.assessment_progress")).toHaveAttribute("data-stalled", "true"));
    expect(screen.queryByTestId("speak.retry_assessment")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("speak.cancel_assessment"));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Cancellation did not finish: The assessment service reported a problem (code: runtime_error)"));
    expect(screen.getByTestId("speak.status_panel")).not.toHaveTextContent("Connection lost");
    expect(store.getState().recording.job.assessmentId).toBe("asmt-1");
    expect(screen.getByTestId("speak.cancel_assessment")).toBeVisible();
    expect(screen.getByTestId("speak.assessment_progress")).toHaveAttribute("data-stalled", "true");
    expect(mockedCreateAssessment).toHaveBeenCalledTimes(1);
  });

  it("replaces a failed cancellation message when the worker later fails", async () => {
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    mockedCancelAssessment.mockRejectedValueOnce(new ApiClientError(503, { code: "runtime_error", detail: "Connection lost" }));
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    fireEvent.click(await screen.findByTestId("speak.cancel_assessment"));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Cancellation did not finish"));
    act(() => { queryClient.setQueryData(queryKeys.assessment("asmt-1"), {
      assessment_id: "asmt-1", status: "failed", phase: "failed", last_phase: "scoring_rubric", progress: 1,
      error: { code: "runtime_error", detail: "Scoring failed" },
    }); });
    const panel = screen.getByTestId("speak.status_panel");
    await waitFor(() => expect(panel).toHaveTextContent("code: runtime_error"));
    expect(panel).not.toHaveTextContent("Cancellation did not finish");
    expect(within(panel).getByRole("status")).not.toHaveTextContent("Scoring failed");
  });

  it("clears a polling error after an unchanged status response recovers", async () => {
    const { queryClient } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedGetAssessmentStatus).toHaveBeenCalled());
    const originalStatus = await mockedGetAssessmentStatus.mock.results[0].value;
    mockedGetAssessmentStatus.mockRejectedValue(new ApiClientError(503, { code: "runtime_error", detail: "Poll unavailable" }));
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.assessment("asmt-1") }); });
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("Could not refresh progress: The assessment service reported a problem (code: runtime_error)"));
    expect(screen.getByTestId("speak.status_panel")).not.toHaveTextContent("Poll unavailable");
    mockedGetAssessmentStatus.mockResolvedValue(originalStatus);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.assessment("asmt-1") }); });
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).not.toHaveTextContent("Could not refresh progress"));
  });

  it.each([
    ["network failure", new TypeError("Failed to fetch"), "Could not reach the assessment service"],
    ["request timeout", new DOMException("The request timed out", "AbortError"), "The assessment request timed out"],
  ])("reports a %s while retaining the active job and Cancel", async (_scenario, error, detail) => {
    const { queryClient, store } = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedGetAssessmentStatus).toHaveBeenCalled());
    mockedGetAssessmentStatus.mockRejectedValue(error);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.assessment("asmt-1") }); });
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent(`Could not refresh progress: ${detail}`));
    expect(store.getState().recording.job.assessmentId).toBe("asmt-1");
    expect(screen.getByTestId("speak.cancel_assessment")).toBeVisible();
    expect(screen.getByTestId("speak.assessment_progress")).toBeVisible();
  });

  it("rejects a file when current disk space is insufficient, retaining a backup link", async () => {
    vi.mocked(apiClient.getUploadLimits).mockResolvedValueOnce({ max_bytes: 104857600, available_bytes: 1 });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["audio"], "saved.wav", { type: "audio/wav" })] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(screen.getByTestId("speak.status_panel")).toHaveTextContent("not enough free disk space"));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(screen.getByTestId("speak.download_recording")).toBeVisible();
  });

  it("redirects to Session Setup when the learner draft is missing", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: {
        preferences: {
          activeConnectionId: "conn-primary",
        },
      },
    });

    expect(await screen.findByRole("heading", { name: "Set up today's speaking practice" })).toBeVisible();
  });

  it("keeps the speaking brief and recording action dominant with compact metadata", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });

    expect(await screen.findByRole("heading", { name: "Speaking brief" })).toBeVisible();
    expect(screen.getByTestId("speak.session_summary")).toHaveTextContent(
      "English · B2 · 120 s · Speaker bern",
    );
    expect(screen.getByTestId("speak.status_rail")).toBeVisible();
    expect(screen.getByTestId("speak.status_rail_step_brief")).toHaveAttribute(
      "data-step-state",
      "complete",
    );
    expect(screen.getByTestId("speak.status_rail_step_record")).toHaveAttribute(
      "data-step-state",
      "active",
    );
    expect(screen.getByTestId("speak.status_rail_step_submit")).toHaveAttribute(
      "data-step-state",
      "upcoming",
    );
    expect(screen.getByTestId("speak.recording_panel")).toBeVisible();

    const statusPanel = screen.getByTestId("speak.status_panel");
    expect(await screen.findByTestId("speak.runtime_detail")).toHaveTextContent(
      "Runtime: ollama_local · llama3.2:3b · Whisper large-v3-turbo",
    );
    // Runtime details, label and notes wait behind one closed disclosure.
    expect(screen.getByTestId("speak.runtime_detail")).not.toBeVisible();
    expect(within(statusPanel).getByTestId("speak.optional_context")).not.toHaveAttribute("open");
    expect(within(statusPanel).getByText("Add optional context")).toBeVisible();
    expect(within(statusPanel).getByTestId("speak.label")).not.toBeVisible();
    expect(within(statusPanel).getByTestId("speak.notes")).not.toBeVisible();
    // One status line: the recorder states the missing take; the panel does not repeat it.
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("No recording is attached yet.");
    expect(screen.getAllByText("No recording is attached yet.")).toHaveLength(1);
    expect(within(statusPanel).queryByTestId("speak.handoff_hint")).not.toBeInTheDocument();
    expect(within(statusPanel).queryByTestId("speak.submit_disabled_help")).not.toBeInTheDocument();
    expect(statusPanel).not.toHaveTextContent("Record or upload");
    expect(screen.queryByTestId("speak.recording_ready_checkpoint")).not.toBeInTheDocument();
    expect(screen.getByTestId("speak.submit")).toHaveAttribute("aria-describedby", "speak-recording-status");
    expect(screen.getByTestId("speak.recording_status")).toHaveAttribute("id", "speak-recording-status");
    // The rules are a short hint under the recorder, without the encoding detail.
    const recorder = screen.getByTestId("speak.recording_panel");
    expect(within(recorder).getByTestId("speak.minimum_duration")).toHaveTextContent(
      "Use connected sentences about the topic. You need at least 30 s for feedback.",
    );
    expect(document.body).not.toHaveTextContent("encoding");
    // Prompt and recorder share the first row; the step rail follows them.
    const workspace = screen.getByTestId("speak.workspace");
    expect(within(screen.getByTestId("speak.prompt_column")).getByRole("heading", { name: "Speaking brief" })).toBeVisible();
    expect(within(screen.getByTestId("speak.recorder_column")).getByTestId("speak.recording_panel")).toBe(recorder);
    expect(workspace.compareDocumentPosition(screen.getByTestId("speak.status_rail")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // The timer measures the take against the minimum and the 120 s goal.
    expect(within(recorder).getByRole("timer", { name: "Recording time" })).toHaveTextContent("0:00");
    expect(within(recorder).getByTestId("speak.recording_timer")).toHaveTextContent("/ 2:00");
    expect(within(recorder).getByTestId("speak.recording_timer_caption")).toHaveTextContent("At least 30 s · aim for 120 s");
    const recordModeButton = screen.getByRole("button", { name: "Record" });
    const uploadModeButton = screen.getByRole("button", { name: "Upload" });
    const startButton = screen.getByRole("button", { name: "Start recording" });
    expect(recordModeButton).toHaveAttribute("data-semantic-id", "speak.input_mode_record");
    expect(uploadModeButton).toHaveAttribute("data-semantic-id", "speak.input_mode_upload");
    expect(startButton).toHaveAttribute("data-semantic-id", "speak.record_start");
    expectDecorativeIcon(recordModeButton);
    expectDecorativeIcon(uploadModeButton);
    expectDecorativeIcon(startButton);
    expect(screen.queryByText("Target CEFR level")).not.toBeInTheDocument();
    expect(screen.queryByText("Target duration (seconds)")).not.toBeInTheDocument();
  });

  it("exposes a stable accessible recording visualizer while idle", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });

    expect(await screen.findByRole("heading", { name: "Speaking brief" })).toBeVisible();

    const visualizer = screen.getByTestId("speak.recording_visualizer");
    expect(visualizer).toHaveAttribute("data-semantic-id", "speak.recording_visualizer");
    expect(visualizer).toHaveAttribute("data-recording-state", "idle");
    expect(screen.getByRole("img", { name: "No recording is attached yet." })).toBe(visualizer);
  });

  it("updates the recording visualizer when browser recording is active", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });

    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));

    const visualizer = screen.getByTestId("speak.recording_visualizer");
    await waitFor(() => expect(visualizer).toHaveAttribute("data-recording-state", "recording"), { timeout: 6_000 });
    expect(visualizer).toHaveAccessibleName("Speak now — recording has started.");
    const stopButton = screen.getByRole("button", { name: "Stop recording" });
    expect(stopButton).toHaveAttribute("data-semantic-id", "speak.record_stop");
    expectDecorativeIcon(stopButton);
    expect(stopButton).toBeVisible();
  });

  it.each(["local", "tutor"] as const)("keeps the same take local when a late %s choice crosses capture", async intent => {
    function Choice() {
      const choice = useTutorChoice(1);
      return <button onClick={() => choice.choose(intent)}>Choose feedback</button>;
    }
    const settings = { ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "primary", connections: [] };
    const accepted = { ...settings, tutor_revision: 2, tutor_intent: intent };
    let finish!: () => void;
    vi.mocked(apiClient.patchRuntimePreferences).mockImplementationOnce(() => new Promise(resolve => {
      finish = () => resolve(accepted);
    }));
    mockedGetRuntimeSettings.mockResolvedValue({ ...settings, tutor_revision: 1, tutor_intent: intent === "local" ? "tutor" : "local" });
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "openrouter", model: "vendor/model",
      base_url: "https://openrouter.ai/api/v1", requires_api_key: true, has_api_key: true });
    let local = intent === "tutor";
    vi.mocked(apiClient.getSharingRoute).mockImplementation(async selection => {
      const handoff = selection?.provider === "chatgpt_handoff";
      return { version: 1, available: handoff || !local, fingerprint: handoff ? "b".repeat(64) : local ? "" : "a".repeat(64),
        audio: { provider: "local", model: settings.whisper_model, connection_id: "", host: "", local: true, mode: "" },
        analysis: { provider: selection?.provider ?? "", model: selection?.llm_model ?? "", local: handoff,
          connection_id: handoff ? "" : "primary", host: handoff ? "" : "openrouter.ai", mode: "" },
        fallback: null, tutor: local && !handoff ? { action: "use_tutor" } : undefined };
    });
    const file = new File(["answer"], "answer.wav", { type: "audio/wav" });
    vi.mocked(trimRecordedTake).mockResolvedValueOnce({ file, duration: 40, hasSignal: true, hasSpeech: true });
    const { store, queryClient, rerender } = renderWithProviders(<><Choice /><AppFrame /></>, {
      initialEntries: ["/speak"], locale: "en", appState: { ...validDraftState, preferences: {
        ...validDraftState.preferences, feedbackMode: local ? "chatgpt_handoff" : "openrouter",
      } },
    });
    fireEvent.click(screen.getByText("Choose feedback"));
    await waitFor(() => expect(apiClient.patchRuntimePreferences).toHaveBeenCalledOnce());
    rerender(<>{null}<AppFrame /></>);
    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    await screen.findByRole("button", { name: "Stop recording" });
    local = intent === "local";
    mockedGetRuntimeSettings.mockResolvedValue(accepted);
    await act(async () => finish());
    await waitFor(() => expect(queryClient.getQueryData(["runtime", "settings"])).toEqual(accepted));
    expect(store.getState().preferences.feedbackMode).toBe(intent === "local" ? "openrouter" : "chatgpt_handoff");
    expect(FakeMediaRecorder.instances.at(-1)?.state).toBe("recording");
    await stopRecordedTake();
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    expect(screen.getByTestId("sharing-summary")).toHaveTextContent(createTranslator("en")("sharing.text_practice_only"));
    fireEvent.click(screen.getByTestId("speak.submit"));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledOnce());
    expect(mockedUploadAudio.mock.calls[0][0]).toBe(file);
    expect(mockedCreateAssessment.mock.calls[0][0]).toMatchObject({
      provider: "chatgpt_handoff", cloud_feedback_consent: false, sharing_fingerprint: "b".repeat(64),
    });
  });

  it("keeps the active recorder mounted during a cloud-settings refresh", async () => {
    const cloudResponse = {
      settings: { asr_provider: "groq", asr_connection_id: "groq-1" },
    };
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(cloudResponse), {
      status: 200, headers: { "Content-Type": "application/json" },
    })));
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "conn-primary", asr_provider: "groq",
      connections: [{
        connection_id: "groq-1", provider_key: "groq", provider_choice: "groq", provider_label: "Groq",
        label: "Speech", model: "whisper-large-v3", base_url: "https://api.groq.com", is_default: false,
        is_local: false, requires_api_key: true, has_api_key: true, secret_state: "present",
        last_test_status: "", last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }],
    });
    const { queryClient } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"], locale: "en", appState: validDraftState,
    });
    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    const panel = screen.getByTestId("speak.recording_panel");
    await screen.findByRole("button", { name: "Stop recording" });
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));

    mockedGetReadiness.mockImplementation(() => new Promise(() => undefined));
    act(() => { void queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });
    await waitFor(() => expect(queryClient.getQueryState(queryKeys.readiness)?.fetchStatus).toBe("fetching"));
    expect(screen.getByTestId("speak.recording_panel")).toBe(panel);
    expect(screen.getByRole("button", { name: "Stop recording" })).toBeVisible();
    expect(FakeMediaRecorder.instances.at(-1)?.state).toBe("recording");
  });


  it("keeps the active recorder mounted when cached readiness refreshes fail", async () => {
    const { queryClient } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"], locale: "en", appState: validDraftState,
    });
    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    const panel = screen.getByTestId("speak.recording_panel");
    await screen.findByRole("button", { name: "Stop recording" });
    mockedGetReadiness.mockRejectedValue(new Error("offline"));

    act(() => {
      void Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.readiness }),
      ]);
    });
    await waitFor(() => {
      expect(queryClient.getQueryState(queryKeys.readiness)?.status).toBe("error");
    }, { timeout: 5_000 });
    expect(screen.getByTestId("speak.recording_panel")).toBe(panel);
    expect(screen.getByRole("button", { name: "Stop recording" })).toBeVisible();
    expect(FakeMediaRecorder.instances.at(-1)?.state).toBe("recording");
  });

  it("keeps recording when a successful readiness refresh reports an unreachable tutor", async () => {
    const { queryClient } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"], locale: "en", appState: validDraftState,
    });
    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    const panel = screen.getByTestId("speak.recording_panel");
    await screen.findByRole("button", { name: "Stop recording" });
    expect(FakeMediaRecorder.instances.at(-1)?.state).toBe("recording");

    const failedReadiness = readinessWith("ai_tutor", "local_service_unreachable", "unavailable");
    failedReadiness.checks[1] = { ...failedReadiness.checks[1], detail_args: { provider: "ollama", address: "localhost:11434", connection_scope: "local" } };
    mockedGetReadiness.mockResolvedValue(failedReadiness);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });

    expect(queryClient.getQueryState(queryKeys.readiness)?.status).toBe("success");
    expect(screen.getByTestId("speak.recording_panel")).toBe(panel);
    expect(screen.getByRole("button", { name: "Stop recording" })).toBeVisible();
    expect(FakeMediaRecorder.instances.at(-1)?.state).toBe("recording");
    expect(await screen.findByTestId("speak.readiness_changed")).toHaveTextContent("Ollama isn't running at localhost:11434.");
    expect(screen.getByTestId("speak.readiness_changed")).not.toHaveTextContent("Make sure the app service is running");
    expect(screen.getByTestId("speak.readiness_changed")).toHaveTextContent("your take is preserved");
    const chooseProvider = screen.getByRole("button", { name: "Choose another provider" });
    expect(chooseProvider).toBeDisabled();
    fireEvent.click(chooseProvider);
    expect(screen.getByTestId("speak.recording_panel")).toBe(panel);
    expect(FakeMediaRecorder.instances.at(-1)?.state).toBe("recording");
  });

  it("confirms before leaving a take that failed to save locally", async () => {
    const adapter = draftAdapterFixture();
    adapter.saveTake.mockRejectedValue(new Error("Disk unavailable"));
    vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = async () => ({ duration: 32 }); });
    const { queryClient } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"], locale: "en", appState: validDraftState, draftAdapter: adapter,
    });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.local_recovery_notice")).toHaveTextContent("cannot be kept for recovery"));

    const failedReadiness = readinessWith("ai_tutor", "local_service_unreachable", "unavailable");
    failedReadiness.checks[1] = { ...failedReadiness.checks[1], detail_args: { provider: "ollama", address: "localhost:11434", connection_scope: "local" } };
    mockedGetReadiness.mockResolvedValue(failedReadiness);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });

    const chooseProvider = await screen.findByRole("button", { name: "Choose another provider" });
    expect(chooseProvider).toBeEnabled();
    fireEvent.click(chooseProvider);
    expect(await screen.findByTestId("local-confirm-cancel")).toBeVisible();
    expect(screen.getByTestId("speak.download_recording")).toHaveAttribute("download", "attempt.wav");
    fireEvent.click(screen.getByTestId("local-confirm-cancel"));
    fireEvent.click(chooseProvider);
    fireEvent.click(await screen.findByTestId("local-confirm-accept"));
    await waitFor(() => expect(screen.queryByTestId("speak.recording_panel")).not.toBeInTheDocument());
    expect(screen.getByTestId("runtime_setup.local_path")).toBeVisible();
  });

  it.each(["en", "it"] as const)("keeps the specific Tutor blocker with the take after a failed recheck (%s)", async locale => {
    const t = createTranslator(locale);
    const { queryClient } = renderWithProviders(<AppFrame />, { locale, initialEntries: ["/speak"], appState: validDraftState,
      queryClient: new QueryClient({ defaultOptions: { queries: { retry: false } } }) });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    const panel = screen.getByTestId("speak.recording_panel");
    mockedGetReadiness.mockResolvedValue(readinessWith("ai_tutor", "credential_missing"));
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });
    await screen.findByTestId("speak.readiness_changed");
    mockedGetReadiness.mockRejectedValue(new Error("offline"));
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });
    await waitFor(() => expect(queryClient.getQueryState(queryKeys.readiness)?.status).toBe("error"));
    expect(screen.getByTestId("speak.readiness_changed")).toHaveTextContent(t("first_run.readiness_credential_missing"));
    expect(screen.getByTestId("speak.readiness_changed")).not.toHaveTextContent(t("first_run.readiness_backend_unavailable"));
    expect(screen.getByTestId("speak.recording_panel")).toBe(panel);
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
  });

  it("preserves an attached take and blocks submission until readiness recovers", async () => {
    const { queryClient } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"], locale: "en", appState: validDraftState,
    });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    const panel = screen.getByTestId("speak.recording_panel");

    const failedReadiness = readinessWith("ai_tutor", "local_service_unreachable", "unavailable");
    failedReadiness.checks[0] = { ...failedReadiness.checks[0], state: "needs_setup", reason: "model_not_cached", blocking: false };
    mockedGetReadiness.mockResolvedValue(failedReadiness);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });

    expect(queryClient.getQueryState(queryKeys.readiness)?.status).toBe("success");
    expect(screen.getByTestId("speak.recording_panel")).toBe(panel);
    expect(screen.getByRole("button", { name: "Remove recording" })).toBeVisible();
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeDisabled());
    expect(screen.getByTestId("speak.readiness_changed")).toHaveTextContent("Start the selected provider app");
    expect(screen.getByTestId("speak.readiness_changed")).not.toHaveTextContent("The selected speech model is not cached.");

    mockedGetReadiness.mockResolvedValue(readyReadiness);
    await act(async () => { await queryClient.invalidateQueries({ queryKey: queryKeys.readiness }); });
    await waitFor(() => expect(screen.queryByTestId("speak.readiness_changed")).not.toBeInTheDocument());
    expect(screen.getByTestId("speak.recording_panel")).toBe(panel);
    expect(screen.getByTestId("speak.submit")).toBeEnabled();
  });

  it("clears the previous attachment when switching between record and upload modes", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });

    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    await stopRecordedTake();
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds before requesting a review."));

    const statusPanel = await screen.findByTestId("speak.status_panel");
    expect(screen.queryByTestId("speak.first_take_milestone")).not.toBeInTheDocument();
    expect(window.localStorage.getItem("assess-speaking.first-take-recorded")).toBeNull();
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds before requesting a review.");
    expect(statusPanel).not.toHaveTextContent("Record at least 30 seconds");
    expect(statusPanel).not.toHaveTextContent("A recording is attached and ready for assessment.");
    expect(screen.getByRole("button", { name: "Remove recording" })).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Upload" }));

    await waitFor(() => {
      expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("No recording is attached yet.");
    });
    expect(screen.queryByTestId("speak.recording_timer")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Remove recording" })).not.toBeInTheDocument();
    const uploadInput = screen.getByTestId("speak.upload_input");
    expect(uploadInput).toBeInTheDocument();
    expect(uploadInput).not.toBeVisible();
    expect(uploadInput.closest("label")?.className).toContain("uploadControl");
    expectDecorativeIcon(screen.getByText("Choose audio file"));
  });

  it("does not repeat the first-take banner for a later recording", async () => {
    const { rerender } = renderWithProviders(<></>, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    window.localStorage.setItem("assess-speaking.first-take-recorded", "1");
    rerender(<AppFrame />);

    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    await stopRecordedTake();

    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds"));
    expect(screen.queryByTestId("speak.first_take_milestone")).not.toBeInTheDocument();
  });

  it("does not mark short recordings as completed takes", async () => {
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });

    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    await stopRecordedTake();
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds"));
    expect(screen.queryByTestId("speak.first_take_milestone")).not.toBeInTheDocument();
    expect(window.localStorage.getItem("assess-speaking.first-take-recorded")).toBeNull();

    fireEvent.click(await screen.findByRole("button", { name: "Remove recording" }));
    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    await stopRecordedTake();
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds"));
    expect(screen.queryByTestId("speak.first_take_milestone")).not.toBeInTheDocument();
  }, 15_000);

  it("removes an uploaded recording and returns to the idle state", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });

    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), {
      target: { files: [uploadFile] },
    });

    const statusPanel = await screen.findByTestId("speak.status_panel");
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent(
      "A recording is attached and ready for assessment.",
    ));
    expect(screen.getAllByText("A recording is attached and ready for assessment.")).toHaveLength(1);
    expect(screen.getByTestId("speak.status_rail_step_submit")).toHaveAttribute(
      "data-step-state",
      "active",
    );
    expect(screen.queryByTestId("speak.recording_ready_checkpoint")).not.toBeInTheDocument();
    expect(within(statusPanel).queryByTestId("speak.handoff_hint")).not.toBeInTheDocument();
    expect(within(statusPanel).getByTestId("speak.submit")).toBeEnabled();
    expect(within(statusPanel).getByTestId("speak.optional_context")).toBeInTheDocument();
    expect(within(statusPanel).queryByTestId("speak.assessment_progress")).not.toBeInTheDocument();
    expect(within(statusPanel).getByText("Add optional context")).toBeVisible();
    expect(within(statusPanel).getByTestId("speak.optional_context")).not.toHaveAttribute(
      "open",
      "",
    );
    expect(within(statusPanel).getByTestId("speak.label")).toBeInTheDocument();
    expect(within(statusPanel).getByTestId("speak.notes")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("speak.remove_recording"));

    await waitFor(() => {
      expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("No recording is attached yet.");
    });
    expect(screen.queryByTestId("speak.remove_recording")).not.toBeInTheDocument();
    expect(within(statusPanel).getByTestId("speak.optional_context")).not.toHaveAttribute("open");
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
  });

  it("requires reattaching a local file after Speak unmounts", async () => {
    const { queryClient, store } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });

    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), {
      target: { files: [uploadFile] },
    });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());

    fireEvent.click(screen.getByRole("link", { name: "How scores work" }));
    await acceptDraftConfirmation();
    expect(await screen.findByRole("heading", { name: "Understand your feedback" })).toBeVisible();
    fireEvent.click(screen.getByRole("link", { name: "Practice" }));
    fireEvent.click(await screen.findByTestId("home.resume"));

    const statusPanel = await screen.findByTestId("speak.status_panel");
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent(
      "A recording was selected earlier, but the audio file is no longer available.",
    );
    expect(within(statusPanel).getByTestId("speak.submit")).toBeDisabled();
    expect(screen.queryByTestId("speak.recording_ready_checkpoint")).not.toBeInTheDocument();

    fireEvent.click(within(statusPanel).getByTestId("speak.submit"));
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    act(() => queryClient.setQueryData(["runtime","settings"], { connections: [], tutor_intent: "local", tutor_revision: 2 }));
    await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff"));
  });

  it.each([29, 30, 31])("uses the trimmed duration to block a short recorded take (wall estimate: %s)", async (duration) => {
    vi.mocked(trimRecordedTake).mockResolvedValueOnce({
      file: new File(["answer"], "answer.wav", { type: "audio/wav" }),
      duration: duration - 1,
      hasSignal: true,
      hasSpeech: true,
    });
    const {store} = renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));
    await screen.findByRole("button", { name: "Stop recording" });
    await stopRecordedTake();
    if (duration < 31) {
      await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds"));
    } else {
      await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    }
    await waitFor(() => expect(store.getState().recording.status).toBe(duration < 31 ? "idle" : "ready"));
    const submit = screen.getByTestId("speak.submit");
    if (duration < 31) expect(submit).toBeDisabled();
    else await waitFor(() => expect(submit).toBeEnabled());
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
  });

  it("keeps short browser audio for playback while blocking assessment", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: { ...validDraftState, microphoneVoiceProcessing: true },
    });

    fireEvent.click(await screen.findByRole("button", { name: "Start recording" }));

    await waitFor(() => expect(getUserMedia).toHaveBeenCalledWith({ audio: { autoGainControl: false, echoCancellation: true, noiseSuppression: true } }));
    expect(await screen.findByRole("button", { name: "Stop recording" })).toBeVisible();

    await stopRecordedTake();
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds before requesting a review."));

    expect(stopTrack).toHaveBeenCalled();
    expect(FakeMediaRecorder.instances[0]?.mimeType).toBe("audio/webm;codecs=opus");
    const statusPanel = await screen.findByTestId("speak.status_panel");
    // The too-short notice appears once, on the recorder's status line.
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Record at least 30 seconds before requesting a review.");
    expect(screen.getAllByText(/Record at least 30 seconds/)).toHaveLength(1);
    expect(statusPanel).not.toHaveTextContent("A recording is attached and ready for assessment.");
    expect(within(statusPanel).queryByTestId("speak.handoff_hint")).not.toBeInTheDocument();
    expect(within(statusPanel).getByTestId("speak.submit")).toBeDisabled();
    expect(within(statusPanel).getByTestId("speak.submit")).toHaveAttribute("aria-describedby", "speak-recording-status");
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    expect(screen.queryByTestId("speak.recording_ready_checkpoint")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Remove recording" })).toBeVisible();
  }, 12_000);

  it("surfaces a stuck microphone permission request and leaves upload available", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });
    const startButton = await screen.findByRole("button", { name: "Start recording" });
    getUserMedia.mockReturnValueOnce(new Promise(() => undefined));

    vi.useFakeTimers();
    try {
      fireEvent.click(startButton);

      expect(screen.getByText("Asking for microphone access...")).toBeVisible();

      await act(async () => {
        await vi.advanceTimersByTimeAsync(8_000);
      });

      expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("The microphone did not respond in time.");
      expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("turn off Voice processing");

      fireEvent.click(screen.getByRole("button", { name: "Upload" }));

      expect(screen.getByTestId("speak.upload_input")).toBeInTheDocument();
      expect(screen.getByTestId("speak.upload_input")).not.toBeVisible();
    } finally {
      vi.useRealTimers();
    }
  });

  it("clears pending microphone status when switching to upload", async () => {
    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });
    const startButton = await screen.findByRole("button", { name: "Start recording" });
    getUserMedia.mockReturnValueOnce(new Promise(() => undefined));

    vi.useFakeTimers();
    try {
      fireEvent.click(startButton);

      expect(screen.getByText("Asking for microphone access...")).toBeVisible();

      fireEvent.click(screen.getByRole("button", { name: "Upload" }));

      expect(screen.queryByText("Asking for microphone access...")).not.toBeInTheDocument();
      expect(screen.getByTestId("speak.upload_input")).toBeInTheDocument();
      expect(screen.getByTestId("speak.upload_input")).not.toBeVisible();

      await act(async () => {
        await vi.advanceTimersByTimeAsync(8_000);
      });

      expect(
        screen.queryByText(
          "Microphone access is still pending. Check the permission prompt in your browser or upload an audio file.",
        ),
      ).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("runs the cloud provider lifecycle and acknowledges cancel", async () => {
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true, fingerprint: "c".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "google/gemini-3.1-pro-preview", connection_id: "conn-openrouter", host: "openrouter.ai", local: false, mode: "paid" }, fallback: null });
    mockedGetRuntime.mockResolvedValue({
      configured: true,
      provider: "OpenRouter",
      model: "google/gemini-3.1-pro-preview",
      base_url: "https://openrouter.ai/api/v1",
      requires_api_key: true,
      has_api_key: true,
    });
    mockedGetRuntimeSettings.mockResolvedValue({
      ui_locale: "en",
      whisper_model: "large-v3-turbo",
      active_connection_id: "conn-openrouter",
      connections: [
        {
          connection_id: "conn-openrouter",
          provider_key: "openrouter",
          provider_choice: "openrouter",
          provider_label: "OpenRouter",
          label: "OpenRouter review",
          model: "google/gemini-3.1-pro-preview",
          base_url: "https://openrouter.ai/api/v1",
          is_default: true,
          is_local: false,
          requires_api_key: true,
          has_api_key: true,
          secret_state: "present",
          last_test_status: "",
          last_tested_at: "",
          openrouter_http_referer: "https://example.test/assess-speaking",
          openrouter_app_title: "Vostavo Review",
          provider_metadata: {},
        },
      ],
    });

    renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: validDraftState,
    });

    fireEvent.click(await screen.findByRole("button", { name: "Upload" }));
    fireEvent.change(screen.getByLabelText("Or upload an audio file"), {
      target: { files: [uploadFile] },
    });
    fireEvent.change(screen.getByLabelText("Label (optional)"), {
      target: { value: "Morning run" },
    });
    fireEvent.change(screen.getByLabelText("Notes (optional)"), {
      target: { value: "Mention two concrete examples." },
    });

    const statusPanel = await screen.findByTestId("speak.status_panel");

    expect(screen.queryByText(/this saved connection is missing its API key/)).not.toBeInTheDocument();

    await waitFor(() => expect(screen.getByRole("button", { name: "Submit for review" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Submit for review" }));

    expect(await screen.findByTestId("speak-cloud-tutor-consent")).toHaveTextContent("OpenRouter (openrouter.ai), which sends them to Google");
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Agree and get Tutor feedback" }));
    await waitFor(() => expect(mockedCreateAssessment).toHaveBeenCalledWith(expect.objectContaining({ cloud_feedback_consent: true }), { getFeedbackMode: expect.any(Function) }));

    expect(
      await within(statusPanel).findByText(
        "Your assessment is running via OpenRouter with model google/gemini-3.1-pro-preview.",
      ),
    ).toBeVisible();
    expect(within(statusPanel).getByTestId("speak.handoff_hint")).toHaveTextContent(
      "Your review is being prepared.",
    );
    expect(screen.queryByTestId("speak.recording_ready_checkpoint")).not.toBeInTheDocument();
    expect(screen.getByTestId("speak.status_rail_step_review")).toHaveAttribute(
      "data-step-state",
      "active",
    );
    expect(within(statusPanel).getByText("Current step: Transcribing recording.")).toBeVisible();
    expect(await within(statusPanel).findByRole("list", { name: "Assessment phases" })).toBeVisible();
    expect(
      within(statusPanel).queryByText("This status refreshes automatically every few seconds."),
    ).not.toBeInTheDocument();
    expect(
      within(statusPanel).queryByText(
        "This can take several minutes. Keep this page open; the review will appear automatically when it is ready.",
      ),
    ).not.toBeInTheDocument();
    await waitFor(() => {
      expect(mockedCreateAssessment).toHaveBeenCalledWith(
        expect.objectContaining({
          openrouter_app_title: "Vostavo Review",
          openrouter_http_referer: "https://example.test/assess-speaking",
          whisper: "large-v3-turbo",
        }),
        { getFeedbackMode: expect.any(Function) },
      );
    });
    expect(within(statusPanel).getByTestId("speak.runtime_detail")).toHaveTextContent("Runtime: OpenRouter · google/gemini-3.1-pro-preview · Whisper large-v3-turbo");
    fireEvent.click(within(statusPanel).getByText("Add optional context"));
    expect(within(statusPanel).getByText("Runtime: OpenRouter · google/gemini-3.1-pro-preview · Whisper large-v3-turbo")).toBeVisible();

    mockedCancelAssessment.mockResolvedValueOnce({ assessment_id: "asmt-1", status: "cancelled",
      phase: "cancelled", last_phase: "transcribing", progress: 1, error: null,
      report_path: null, payload: null, summary: null });
    fireEvent.click(screen.getByRole("button", { name: "Cancel assessment" }));

    expect(
      await within(statusPanel).findByText(
        createTranslator("en")("speak.job_status_cancelled"),
      ),
    ).toBeVisible();
    expect(within(statusPanel).getByTestId("speak.handoff_hint")).toHaveTextContent(
      "Assessment cancelled. Adjust the take or submit again when ready.",
    );
    expect(screen.queryByTestId("speak.recording_ready_checkpoint")).not.toBeInTheDocument();
    expect(within(statusPanel).getByTestId("speak.optional_context")).toBeInTheDocument();
    expect(screen.getByDisplayValue("Morning run")).toBeInTheDocument();
    expect(screen.getByDisplayValue("Mention two concrete examples.")).toBeInTheDocument();
  });



  it("asks for an age before submitting a direct cloud Speak visit", async () => {
    window.localStorage.removeItem("vostavo.setup.age-band.v1");
    mockedGetRuntime.mockResolvedValue({ configured: true, provider: "openrouter",
      model: "meta/muse-ember-1.1:free", base_url: "https://openrouter.ai/api/v1",
      requires_api_key: true, has_api_key: true });
    vi.mocked(apiClient.getSharingRoute).mockResolvedValue({ version: 1, available: true,
      fingerprint: "b".repeat(64), audio: { provider: "local", model: "large-v3-turbo",
        connection_id: "", host: "", local: true, mode: "" }, analysis: { provider: "openrouter",
        model: "meta/muse-ember-1.1:free", connection_id: "cloud", host: "openrouter.ai",
        local: false, mode: "free" }, fallback: null });
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(await screen.findByTestId("primary_setup.path")).toBeVisible();
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
  });

  it.each(["16_17", "under_16"] as const)("blocks a cloud submission if age changes to %s during the route refresh", async (nextAge) => {
    const cloudRoute: Awaited<ReturnType<typeof apiClient.getSharingRoute>> = {
      version: 1, available: true, fingerprint: "b".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "cloud",
        host: "openrouter.ai", local: false, mode: "paid" }, fallback: null,
    };
    vi.mocked(apiClient.getSharingRoute).mockReset().mockResolvedValue(cloudRoute);
    renderWithProviders(<AppFrame />, { initialEntries: ["/speak"], locale: "en", appState: validDraftState });
    fireEvent.click(await screen.findByTestId("speak.input_mode_upload"));
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [uploadFile] } });
    await waitFor(() => expect(screen.getByTestId("speak.submit")).toBeEnabled());

    let finishRefresh!: (route: typeof cloudRoute) => void;
    fireEvent.click(screen.getByTestId("speak.submit"));
    const agree = await screen.findByRole("button", { name: "Agree and get Tutor feedback" });
    vi.mocked(apiClient.getSharingRoute).mockImplementationOnce(() =>
      new Promise(resolve => { finishRefresh = resolve; }));
    fireEvent.click(agree);
    await waitFor(() => expect(finishRefresh).toBeTypeOf("function"));
    window.localStorage.setItem("vostavo.setup.age-band.v1", nextAge);
    await act(async () => {
      finishRefresh(cloudRoute);
      await new Promise(resolve => setTimeout(resolve, 0));
    });

    expect(await screen.findByTestId("primary_setup.path")).toBeVisible();
    expect(mockedUploadAudio).not.toHaveBeenCalled();
    expect(mockedCreateAssessment).not.toHaveBeenCalled();
  });

  it("shows explicit failure handling and automatically hands completed work to Review", async () => {
    let finishAssessment!: (status: Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>) => void;
    mockedCreateAssessment
      .mockResolvedValueOnce({
        assessment_id: "asmt-1",
        status: "queued",
      })
      .mockResolvedValueOnce({
        assessment_id: "asmt-2",
        status: "queued",
      });
    mockedGetAssessmentStatus
      .mockResolvedValueOnce({
        assessment_id: "asmt-1",
        status: "failed",
        phase: "failed",
        progress: 1,
        error: {
          code: "runtime_error",
          detail: "boom",
        },
        report_path: null,
        payload: null,
        summary: null,
      })
      .mockImplementationOnce(() => new Promise(resolve => { finishAssessment = resolve; }));
    const completedStatus = {
        assessment_id: "asmt-2",
        status: "completed",
        phase: "finalizing_report",
        progress: 1,
        error: null,
        report_path: "/tmp/report.json",
        payload: {
          metrics: { duration_sec: 120 },
          report: {
            scores: { final: 3.5, band: 4, mode: "hybrid" },
            checks: { language_pass: true, topic_pass: true, content_validity_pass: true,
              duration_pass: true, min_words_pass: true },
            transcript: {
              text: "Transcript text",
            },
            coaching: {
              coach_summary: "Focus on connectors.",
            },
          },
        },
        summary: {
          score_overall: 3.5,
          band: "4",
          next_focus: "Focus on connectors.",
        },
      } as Awaited<ReturnType<typeof apiClient.getAssessmentStatus>>;

    const { rerender, store, queryClient } = renderWithProviders(<AppFrame />, {
      initialEntries: ["/speak"],
      locale: "en",
      appState: { ...validDraftState, draft: { ...validDraftState.draft,
        retryOfSessionId: "first", coachingGoal: "Keep the ending clear", retryGoalEligible: true } },
    });

    fireEvent.click(await screen.findByRole("button", { name: "Upload" }));
    fireEvent.change(screen.getByLabelText("Or upload an audio file"), {
      target: { files: [uploadFile] },
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "Submit for review" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Submit for review" }));

    const statusPanel = await screen.findByTestId("speak.status_panel");
    expect(await within(statusPanel).findByText(/Assessment failed: The assessment service reported a problem \(code: runtime_error\)/)).toBeVisible();
    expect(statusPanel).not.toHaveTextContent("boom");
    expect(within(statusPanel).getByTestId("speak.handoff_hint")).toHaveTextContent(
      "Assessment stopped. Check the error and try again; you can keep this take.",
    );
    expect(screen.queryByTestId("speak.recording_ready_checkpoint")).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Or upload an audio file"), {
      target: { files: [uploadFile] },
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "Submit for review" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Submit for review" }));

    rerender(<AppFrame />);

    const player = document.querySelector("audio[src]") as HTMLAudioElement;
    fireEvent.play(player);
    await waitFor(() => expect(typeof finishAssessment).toBe("function"), { timeout: 5_000 });
    const pendingKeys = () => Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index)!)
      .filter(key => key.startsWith("vostavo.pending-submission.v1."));
    expect(pendingKeys()).toHaveLength(1);
    act(() => queryClient.setQueryData(["runtime","settings"], { connections: [], tutor_intent: "local", tutor_revision: 2 }));
    await act(async () => finishAssessment(completedStatus));
    await waitFor(() => expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff"));
    expect(await screen.findByText("Your result is ready")).toBeVisible();
    expect(screen.getByTestId("speak.view_result")).toHaveTextContent("View result");
    expect(screen.queryByTestId("review-summary")).not.toBeInTheDocument();
    expect(player).toHaveAttribute("controls");
    expect(screen.getByTestId("speak.input_mode_record")).toBeDisabled();
    expect(screen.getByTestId("speak.input_mode_upload")).toBeDisabled();
    expect(screen.getByTestId("speak.upload_input")).toBeDisabled();
    expect(screen.getByTestId("speak.remove_recording")).toBeDisabled();
    expect(screen.getByTestId("speak.submit")).toBeDisabled();
    const brief = screen.getByTestId("speak-retry-brief");
    expect(screen.getByTestId("speak-retry-goal")).toBeDisabled();
    expect(within(brief).getByRole("button", { name: "Clear goal" })).toBeDisabled();
    fireEvent.change(screen.getByTestId("speak-retry-goal"), { target: { value: "Overwrite goal" } });
    fireEvent.click(within(brief).getByRole("button", { name: "Clear goal" }));
    expect(store.getState().draft.coachingGoal).toBe("Keep the ending clear");
    expect(pendingKeys()).toHaveLength(0);
    fireEvent.click(screen.getByTestId("speak.submit"));
    expect(mockedCreateAssessment).toHaveBeenCalledTimes(2);
    fireEvent.ended(player);

    expect(await screen.findByTestId("review-summary")).toBeVisible();
    expect(screen.getByTestId("review-estimate-text")).toHaveTextContent("3.5/5");
  });
});
