import "@testing-library/jest-dom/vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { renderWithProviders } from "@/test/renderWithProviders";
import { createTranslator } from "@/lib/i18n";
import controlStyles from "@/components/ui/controls.module.css";
import { AppStoreProvider, createAppStore } from "@/lib/state/appStore";
import { MicrophoneTestPanel, useMicrophoneTest } from "./MicrophoneTestPanel";
import { TaskMicrophone } from "@/components/speak/TaskMicrophone";
import * as capture from "@/lib/setup/audioCapture";
import { persistMicrophoneChoice } from "@/lib/setup/microphoneCheck";
import { clearMicrophoneCaptures, readMicrophoneCaptures } from "@/lib/setup/microphoneDiagnostics";

const getUserMedia = vi.fn();
const build = vi.hoisted(() => ({ v5: false }));
vi.mock("@/lib/navigation", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/navigation")>(), get INTERNAL_V5() { return build.v5; },
}));
const track = { label: "Test Mic", stop: vi.fn(), addEventListener: vi.fn(), removeEventListener: vi.fn(), getSettings: () => ({ deviceId: "tested-mic" }) };
const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
const close = vi.fn().mockResolvedValue(undefined);
const disconnectNode = vi.fn();
const revoke = vi.fn();
let amplitude = 0;
let encoderStalled = false;
let firstChunkDelay = 100;
let firstChunkDelays: number[] = [];
let recorderStarts = 0;
let emptyAttempts = new Set<number>();
let resumeGate: Promise<void> | undefined;
/** Voice processing (on by default) settles for this long before the five-second sample. */
const SETTLE = 1_500;
const Test = () => <MicrophoneTestPanel test={useMicrophoneTest()} translate={(key, vars) =>
  key === "runtime_setup.microphone_test_countdown" ? String(vars?.seconds) : key} />;
const click = () => fireEvent.click(screen.getByTestId("microphone-test-start"));
const tick = async (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const primaries = () => Array.from(document.getElementsByClassName(controlStyles.primary)).map(button => button.getAttribute("data-testid"));
const startLabel = () => screen.getByTestId("microphone-test-start").textContent;
const confirm = () => {
  fireEvent.ended(screen.getByTestId("microphone-test-playback"));
  fireEvent.click(screen.getByTestId("microphone-test-confirm"));
};

beforeEach(() => {
  vi.useFakeTimers(); vi.clearAllMocks(); amplitude = 0; encoderStalled = false; firstChunkDelay = 100;
  firstChunkDelays = []; recorderStarts = 0; emptyAttempts = new Set(); resumeGate = undefined;
  clearMicrophoneCaptures();
  close.mockReset().mockResolvedValue(undefined);
  vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(5);
  // jsdom cannot decode audio: the cut sample keeps the recorded file and the mocked length.
  vi.spyOn(capture, "trimRecordedTake").mockImplementation(async file =>
    ({ file, duration: (await capture.capturedAudioSeconds(file, true)) ?? 0, hasSignal: true, hasSpeech: true }));
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
  Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:test-sample") });
  Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: revoke });
  getUserMedia.mockResolvedValue(stream);
  vi.stubGlobal("AudioContext", class {
    state = "running";
    get currentTime() { return Date.now() / 1000; }
    close = close;
    resume = vi.fn(() => resumeGate ?? Promise.resolve());
    destination = {};
    createGain = () => ({ gain: { value: 1 }, connect: vi.fn(), disconnect: disconnectNode });
    createMediaStreamSource = () => ({ connect: vi.fn(), disconnect: disconnectNode });
    createAnalyser = () => ({ connect: vi.fn(), disconnect: disconnectNode, fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(amplitude) });
  });
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    private attempt = -1;
    onstop?: () => void; onerror?: () => void; ondataavailable?: (event: { data: Blob }) => void;
    start() {
      this.state = "recording";
      this.attempt = recorderStarts++;
      const delay = firstChunkDelays[this.attempt] ?? firstChunkDelay;
      if (!emptyAttempts.has(this.attempt)) window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["first synthetic frame"]) }), delay);
    }
    stop() {
      this.state = "inactive";
      if (encoderStalled) return;
      if (!emptyAttempts.has(this.attempt)) this.ondataavailable?.({ data: new Blob(["synthetic sample"]) });
      this.onstop?.();
    }
  });
});
afterEach(() => {
  build.v5 = false;
  delete (window as Window & { __VOSTAVO_OCCLUDED__?: boolean }).__VOSTAVO_OCCLUDED__;
  delete (window as Window & { __VOSTAVO_DESKTOP__?: unknown }).__VOSTAVO_DESKTOP__;
  vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks();
});

it("requires a five-second sample, full playback and explicit confirmation, retaining readiness after navigation", async () => {
  const { store, unmount } = renderWithProviders(<Test />);
  expect(getUserMedia).not.toHaveBeenCalled(); amplitude = 0.04;
  expect(primaries()).toEqual(["microphone-test-start"]);
  expect(startLabel()).toBe("runtime_setup.setup_guide_check_microphone");
  click(); await tick(4900 + SETTLE);
  expect(getUserMedia).toHaveBeenCalledWith({ audio: { autoGainControl: false, echoCancellation: true, noiseSuppression: true } });
  expect(store.getState().microphoneSetupPassed).toBe(false);
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
  await tick(200);
  expect(store.getState().microphoneStatus).toBe("needs_review");
  expect(screen.getByTestId("microphone-test-confirm")).toBeDisabled();
  // The disabled confirmation explains itself, and only it is a filled button.
  expect(screen.getByTestId("microphone-confirm-hint")).toHaveTextContent("runtime_setup.microphone_confirm_hint");
  expect(screen.getByTestId("microphone-test-confirm")).toHaveAttribute("aria-describedby", "microphone-confirm-hint");
  expect(primaries()).toEqual(["microphone-test-confirm"]);
  expect(startLabel()).toBe("runtime_setup.microphone_test_again");
  expect(track.stop).toHaveBeenCalledOnce(); expect(close).toHaveBeenCalledOnce();
  fireEvent.ended(screen.getByTestId("microphone-test-playback"));
  expect(screen.getByTestId("microphone-test-confirm")).toBeEnabled();
  expect(screen.queryByTestId("microphone-confirm-hint")).not.toBeInTheDocument();
  fireEvent.click(screen.getByTestId("microphone-test-confirm"));
  expect(store.getState().microphoneSetupPassed).toBe(true);
  expect(primaries()).toEqual([]);
  expect(screen.getByTestId("microphone-test-help")).toHaveTextContent("runtime_setup.microphone_test_remembered");
  // The system default stays selected; the panel names the input it opened.
  expect(store.getState().microphoneDeviceId).toBe("");
  unmount(); expect(revoke).toHaveBeenCalledWith("blob:test-sample");
  store.getState().beginNewSession(); renderWithProviders(<Test />, { store });
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("microphone_test_ready");
  expect(getUserMedia).toHaveBeenCalledOnce();
});

it("starts the five-second clock once the input settles after the first audio frame, updates the live meter and retains its peak", async () => {
  firstChunkDelay = 6_000;
  const { store } = renderWithProviders(<Test />);
  click(); await tick(5_900);
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("microphone_test_warming");
  expect(screen.queryByTestId("microphone-test-countdown")).not.toBeInTheDocument();
  amplitude = 0.04;
  await tick(100);
  // The gain ramp after the first frame is not part of the sample.
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("microphone_test_warming");
  await tick(SETTLE);
  expect(screen.getByTestId("microphone-test-countdown")).toHaveTextContent("5");
  expect((document.querySelector("#microphone-input-level") as HTMLMeterElement).value).toBe(20);
  await tick(4_000);
  expect(screen.getByTestId("microphone-test-countdown")).toHaveTextContent("1");
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
  await tick(1_000);
  expect(store.getState().microphoneStatus).toBe("needs_review");
  expect((document.querySelector("#microphone-input-level") as HTMLMeterElement).value).toBe(20);
});

it("waits for the audio graph to resume before starting the voice-processed recorder", async () => {
  let resume!: () => void;
  resumeGate = new Promise(resolve => { resume = resolve; });
  renderWithProviders(<Test />);
  click(); await tick(100);
  expect(getUserMedia).toHaveBeenCalledOnce();
  expect(recorderStarts).toBe(0);
  await act(async () => resume());
  expect(recorderStarts).toBe(1);
});

it("reopens an empty capture once and accepts frames that arrive after the retry warms up", async () => {
  firstChunkDelays = [20_000, 3_000];
  const { store } = renderWithProviders(<Test />);
  click(); await tick(8_000);
  expect(getUserMedia).toHaveBeenCalledTimes(2);
  expect(track.stop).toHaveBeenCalledOnce();
  expect(close).toHaveBeenCalledOnce();
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("microphone_test_warming");
  await tick(3_000 + SETTLE);
  expect(screen.getByTestId("microphone-test-countdown")).toHaveTextContent("5");
  amplitude = 0.04;
  await tick(5_000);
  expect(store.getState().microphoneStatus).toBe("needs_review");
  expect(getUserMedia).toHaveBeenCalledTimes(2);
});

it("retries when the meter has a signal but the encoder produces no bytes", async () => {
  amplitude = 0.04;
  emptyAttempts.add(0);
  const { store } = renderWithProviders(<Test />);
  click(); await tick(100 + SETTLE);
  expect(screen.getByTestId("microphone-test-countdown")).toHaveTextContent("5");
  await tick(5_000);
  expect(getUserMedia).toHaveBeenCalledTimes(2);
  expect(recorderStarts).toBe(2);
  expect(store.getState().microphoneStatus).toBe("unknown");
  await tick(5_100 + SETTLE);
  expect(store.getState().microphoneStatus).toBe("needs_review");
});

it("explains voice-processing recovery when both capture attempts produce no data", async () => {
  firstChunkDelay = 20_000;
  const { store } = renderWithProviders(<Test />);
  click(); await tick(16_000);
  expect(getUserMedia).toHaveBeenCalledTimes(2);
  expect(store.getState().microphoneStatus).toBe("no_data");
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("microphone_test_no_data");
  expect(startLabel()).toBe("runtime_setup.microphone_test_retry");
});

it("rejects a decoded sample shorter than 4.5 seconds and holds Play through capture teardown", async () => {
  amplitude = 0.04;
  vi.mocked(capture.capturedAudioSeconds).mockResolvedValueOnce(3).mockResolvedValueOnce(4.5);
  const { store } = renderWithProviders(<Test />);
  click(); await tick(5_100 + SETTLE);
  expect(store.getState().microphoneStatus).toBe("short");
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
  click(); await tick(5_100 + SETTLE);
  expect(store.getState().microphoneStatus).toBe("needs_review");
  expect(screen.getByTestId("microphone-test-playback")).not.toHaveAttribute("controls");
  await tick(3_499);
  expect(screen.getByTestId("microphone-test-playback")).not.toHaveAttribute("controls");
  await tick(1);
  expect(screen.getByTestId("microphone-test-playback")).toHaveAttribute("controls");
});

it("does not enable the next sample from the previous close callback", async () => {
  const finishClose: Array<() => void> = [];
  close.mockImplementation(() => new Promise<void>(resolve => { finishClose.push(resolve); }));
  amplitude = 0.04;
  renderWithProviders(<Test />);
  click(); await tick(5_100 + SETTLE);
  expect(finishClose).toHaveLength(1);
  click();
  await act(async () => finishClose[0]());
  await tick(3_500);
  await tick(1_600 + SETTLE);
  expect(finishClose).toHaveLength(2);
  expect(screen.getByTestId("microphone-test-playback")).not.toHaveAttribute("controls");
  await act(async () => finishClose[1]());
  await tick(3_500);
  expect(screen.getByTestId("microphone-test-playback")).toHaveAttribute("controls");
});

it("waits for the previous capture graph to close before reacquiring the mic", async () => {
  let finishClose!: () => void;
  close.mockImplementationOnce(() => new Promise<void>(resolve => { finishClose = resolve; }))
    .mockResolvedValue(undefined);
  amplitude = 0.04;
  renderWithProviders(<Test />);
  click(); await tick(5_100 + SETTLE);
  expect(getUserMedia).toHaveBeenCalledOnce();
  click(); await tick(100);
  expect(getUserMedia).toHaveBeenCalledOnce();
  await act(async () => finishClose());
  expect(getUserMedia).toHaveBeenCalledTimes(2);
});

it("unlocks sample playback and permits a retest after a hung graph close", async () => {
  close.mockImplementation(() => new Promise<void>(() => undefined));
  amplitude = 0.04;
  renderWithProviders(<Test />);
  click(); await tick(5_100 + SETTLE);
  const playback = screen.getByTestId("microphone-test-playback");
  expect(playback).not.toHaveAttribute("controls");
  await tick(7_999);
  expect(playback).not.toHaveAttribute("controls");
  await tick(1);
  await tick(3_500);
  expect(playback).toHaveAttribute("controls");
  click(); await tick(100);
  expect(getUserMedia).toHaveBeenCalledTimes(2);
});

it("releases meter nodes, tracks and listeners over forty mic-test cycles", async () => {
  amplitude = 0.04;
  renderWithProviders(<Test />);
  for (let cycle = 0; cycle < 40; cycle += 1) {
    click(); await tick(5_100 + SETTLE);
    expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("microphone_test_needs_review");
  }
  expect(getUserMedia).toHaveBeenCalledTimes(40);
  expect(track.stop).toHaveBeenCalledTimes(40);
  expect(close).toHaveBeenCalledTimes(40);
  expect(disconnectNode).toHaveBeenCalledTimes(120);
  expect(track.removeEventListener).toHaveBeenCalledTimes(40);
});

it.each([[0, "silent"], [0.003, "quiet"], [0.99, "clipping"]])("rejects unsuitable input %s as %s even after playback", async (input, status) => {
  amplitude = input as number;
  const { store } = renderWithProviders(<Test />); click(); await tick(5100 + SETTLE);
  expect(store.getState().microphoneStatus).toBe(status);
  fireEvent.ended(screen.getByTestId("microphone-test-playback"));
  expect(screen.queryByTestId("microphone-test-confirm")).not.toBeInTheDocument();
  expect(store.getState().microphoneSetupPassed).toBe(false);
  expect(primaries()).toEqual(["microphone-test-start"]);
  expect(startLabel()).toBe("runtime_setup.microphone_test_again");
});

it("allows the user to reject crackling that a level meter cannot detect", async () => {
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />); click(); await tick(5100 + SETTLE);
  fireEvent.click(screen.getByTestId("microphone-test-reject"));
  expect(store.getState().microphoneStatus).toBe("distorted");
  expect(screen.queryByTestId("microphone-test-confirm")).not.toBeInTheDocument();
  expect(store.getState().microphoneSetupPassed).toBe(false);
  expect(primaries()).toEqual(["microphone-test-start"]);
});

it("invalidates confirmation and uses the changed processing setting for the next sample", async () => {
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />); click(); await tick(5100 + SETTLE); confirm();
  fireEvent.click(screen.getByTestId("microphone-processing"));
  expect(store.getState().microphoneSetupPassed).toBe(false);
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
  expect(revoke).toHaveBeenCalledOnce();
  click(); await tick(0);
  expect(getUserMedia).toHaveBeenLastCalledWith({ audio: { autoGainControl: false, echoCancellation: false, noiseSuppression: false } });
});

it("does not cancel the current sample when permission exposes device labels", async () => {
  const devices = Object.assign(new EventTarget(), { getUserMedia });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: devices });
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />); click(); await tick(100);
  act(() => devices.dispatchEvent(new Event("devicechange")));
  await tick(5000 + SETTLE);
  expect(store.getState().microphoneStatus).toBe("needs_review");
  confirm(); expect(store.getState().microphoneSetupPassed).toBe(true);
});

it("does not misreport a stalled audio engine as silence", async () => {
  vi.spyOn(AudioContext.prototype, "currentTime", "get").mockReturnValue(0);
  const { store } = renderWithProviders(<Test />); click(); await tick(5100 + SETTLE);
  expect(store.getState().microphoneStatus).toBe("error"); expect(track.stop).toHaveBeenCalledOnce();
});
it("bounds an encoder that never returns a final sample", async () => {
  encoderStalled = true; amplitude = 0.04;
  const { store } = renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } }); click(); await tick(7100);
  expect(store.getState().microphoneStatus).toBe("error"); expect(track.stop).toHaveBeenCalledOnce();
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("runtime_setup.microphone_test_error");
  expect(screen.queryByTestId("microphone-enable-processing")).not.toBeInTheDocument();
});

it("keeps a generic microphone opening error on the ordinary retry path", async () => {
  getUserMedia.mockRejectedValueOnce(new DOMException("test", "AbortError"));
  const { store } = renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } });
  click(); await tick(0);
  expect(store.getState().microphoneStatus).toBe("error");
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("runtime_setup.microphone_test_error");
  expect(screen.queryByTestId("microphone-enable-processing")).not.toBeInTheDocument();
  expect(screen.queryByTestId("microphone-capture-details")).not.toBeInTheDocument();
});

it.each([["NotAllowedError", "denied"], ["NotFoundError", "missing"], ["NotReadableError", "busy"]])(
  "reports %s and allows a complete retry", async (name, result) => {
    getUserMedia.mockRejectedValueOnce(new DOMException("test", name));
    const { store } = renderWithProviders(<Test />); click(); await tick(0);
    expect(store.getState().microphoneStatus).toBe(result);
    amplitude = 0.04; click(); await tick(5100 + SETTLE); confirm();
    expect(store.getState().microphoneSetupPassed).toBe(true);
  },
);
it.each(["cancel", "unmount", "timeout"])("releases a late permission grant after %s", async action => {
  let resolve!: (value: typeof stream) => void;
  getUserMedia.mockImplementationOnce(() => new Promise(r => { resolve = r; }));
  const { store, unmount } = renderWithProviders(<Test />); click(); await tick(0);
  if (action === "cancel") click();
  if (action === "unmount") unmount();
  if (action === "timeout") await tick(15_000);
  await act(async () => { resolve(stream); });
  expect(track.stop).toHaveBeenCalledOnce(); expect(close).toHaveBeenCalledOnce();
  expect(store.getState().microphoneStatus).toBe(action === "timeout" ? "timeout" : "unknown");
});
it("stops listening when leaving setup", async () => {
  const { unmount } = renderWithProviders(<Test />); click(); await tick(0); unmount();
  expect(track.stop).toHaveBeenCalledOnce(); expect(close).toHaveBeenCalledOnce();
});
it("provides an actionable result when browser capture is unsupported", async () => {
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: undefined });
  const { store } = renderWithProviders(<Test />); click(); await tick(0);
  expect(store.getState().microphoneStatus).toBe("unsupported"); expect(getUserMedia).not.toHaveBeenCalled();
});
it("invalidates a previous check when permission is revoked or the input device changes", async () => {
  const permission = Object.assign(new EventTarget(), { state: "granted" });
  const devices = Object.assign(new EventTarget(), { getUserMedia });
  vi.stubGlobal("navigator", { mediaDevices: devices, permissions: { query: vi.fn().mockResolvedValue(permission) } });
  const { store, unmount } = renderWithProviders(<Test />, { appState: { microphoneStatus: "ready", microphoneSetupPassed: true } });
  await tick(0); expect(store.getState().microphoneSetupPassed).toBe(true);
  act(() => { permission.state = "denied"; permission.dispatchEvent(new Event("change")); });
  expect(store.getState().microphoneSetupPassed).toBe(false);
  await act(async () => { store.getState().setMicrophoneSetupPassed(true); devices.dispatchEvent(new Event("devicechange")); await vi.advanceTimersByTimeAsync(0); });
  expect(store.getState().microphoneSetupPassed).toBe(false);
  unmount(); store.getState().setMicrophoneSetupPassed(true); devices.dispatchEvent(new Event("devicechange"));
  expect(store.getState().microphoneSetupPassed).toBe(true);
});

it("guides the learner while the permission prompt is pending and offers a retry after a timeout", async () => {
  getUserMedia.mockImplementationOnce(() => new Promise(() => undefined));
  const { store } = renderWithProviders(<Test />); click(); await tick(0);
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("runtime_setup.microphone_test_requesting");
  expect(screen.getByTestId("microphone-test-help")).toHaveTextContent("runtime_setup.microphone_permission_waiting_help");
  expect(startLabel()).toBe("runtime_setup.microphone_test_stop"); expect(primaries()).toEqual([]);
  await tick(15_000);
  expect(store.getState().microphoneStatus).toBe("timeout");
  expect(screen.getByTestId("microphone-test-help")).toHaveTextContent("runtime_setup.microphone_permission_blocked_help");
  expect(startLabel()).toBe("runtime_setup.microphone_test_retry"); expect(primaries()).toEqual(["microphone-test-start"]);
  amplitude = 0.04; click(); await tick(5100 + SETTLE); confirm();
  expect(store.getState().microphoneSetupPassed).toBe(true);
});

it("pauses an unanswered mic test while the native window is covered, then continues on reveal", async () => {
  let grant!: (stream: MediaStream) => void;
  getUserMedia.mockImplementationOnce(() => new Promise<MediaStream>(resolve => { grant = resolve; }));
  const { store } = renderWithProviders(<Test />);
  click(); await tick(1_000);
  await act(async () => {
    (window as Window & { __VOSTAVO_OCCLUDED__?: boolean }).__VOSTAVO_OCCLUDED__ = true;
    window.dispatchEvent(new Event("vostavo:occlusionchange"));
  });
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("runtime_setup.microphone_test_covered");
  expect(screen.getByTestId("microphone-test-help")).toHaveTextContent("runtime_setup.microphone_window_covered");
  await tick(20_000);
  expect(store.getState().microphoneStatus).toBe("unknown");
  await act(async () => {
    (window as Window & { __VOSTAVO_OCCLUDED__?: boolean }).__VOSTAVO_OCCLUDED__ = false;
    window.dispatchEvent(new Event("vostavo:occlusionchange"));
    grant(stream as unknown as MediaStream);
  });
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("runtime_setup.microphone_test_warming");
  expect(getUserMedia).toHaveBeenCalledOnce();
});

it("explains how to allow a blocked microphone", async () => {
  getUserMedia.mockRejectedValueOnce(new DOMException("blocked", "NotAllowedError"));
  renderWithProviders(<Test />); click(); await tick(0);
  expect(screen.getByTestId("microphone-test-help")).toHaveTextContent("runtime_setup.microphone_permission_blocked_help");
  expect(startLabel()).toBe("runtime_setup.microphone_test_retry");
});

it("shows a remembered pass without demanding a new sample", () => {
  renderWithProviders(<Test />, { appState: { microphoneStatus: "ready", microphoneSetupPassed: true, microphoneDeviceId: "usb-mic" } });
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("runtime_setup.microphone_test_ready");
  expect(screen.getByTestId("microphone-test-help")).toHaveTextContent("runtime_setup.microphone_test_remembered");
  expect(startLabel()).toBe("runtime_setup.microphone_test_again"); expect(primaries()).toEqual([]);
  expect(getUserMedia).not.toHaveBeenCalled();
});

it("keeps a pass for a still-connected microphone when other hardware changes", async () => {
  let inputs = [{ deviceId: "tested-mic", kind: "audioinput", label: "USB" }];
  const devices = Object.assign(new EventTarget(), { getUserMedia, enumerateDevices: vi.fn(async () => inputs) });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: devices });
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />, { appState: { microphoneDeviceId: "tested-mic" } });
  click(); await tick(5100 + SETTLE); confirm();
  await act(async () => { devices.dispatchEvent(new Event("devicechange")); await vi.advanceTimersByTimeAsync(0); });
  expect(store.getState().microphoneSetupPassed).toBe(true);
  inputs = [{ deviceId: "built-in", kind: "audioinput", label: "Built-in" }];
  await act(async () => { devices.dispatchEvent(new Event("devicechange")); await vi.advanceTimersByTimeAsync(0); });
  expect(store.getState().microphoneSetupPassed).toBe(false);
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
});

it("falls back to the system default when a remembered microphone no longer exists", async () => {
  getUserMedia.mockRejectedValueOnce(new DOMException("gone", "OverconstrainedError"));
  const { store } = renderWithProviders(<Test />, { appState: { microphoneDeviceId: "unplugged-mic" } });
  click(); await tick(0);
  expect(store.getState()).toMatchObject({ microphoneStatus: "missing", microphoneDeviceId: "" });
  expect(startLabel()).toBe("runtime_setup.microphone_test_retry");
  amplitude = 0.04; click(); await tick(0);
  expect(getUserMedia).toHaveBeenLastCalledWith({ audio: { autoGainControl: false, echoCancellation: true, noiseSuppression: true } });
});

it("ignores a late device list that was requested before a newer test passed", async () => {
  const pending: ((inputs: unknown[]) => void)[] = [];
  const devices = Object.assign(new EventTarget(), {
    getUserMedia, enumerateDevices: vi.fn(() => new Promise<unknown[]>(resolve => { pending.push(resolve); })),
  });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: devices });
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />, { store: createAppStore({ microphoneDeviceId: "tested-mic" }) });
  const lateList = pending.length;
  act(() => { devices.dispatchEvent(new Event("devicechange")); });
  click(); await tick(5100 + SETTLE); confirm();
  expect(store.getState().microphoneSetupPassed).toBe(true);
  // Resolve every outstanding lookup with a list that lacks the tested input; the stale one must not act.
  await act(async () => { pending.slice(lateList).forEach(resolve => resolve([])); await vi.advanceTimersByTimeAsync(0); });
  expect(store.getState().microphoneSetupPassed).toBe(true);
  expect(screen.getByTestId("microphone-test-playback")).toBeInTheDocument();
});

const statusText = () => screen.getByTestId("microphone-test-status").textContent;
const desktop = (bridge: Record<string, unknown>) => {
  (window as Window & { __VOSTAVO_DESKTOP__?: unknown }).__VOSTAVO_DESKTOP__ = bridge;
};

const inlineKey = "vostavo.inline-microphone-check.v1";
const inlinePass = () => ({ version: 1, deviceId: "tested-mic", groupId: "usb-group",
  selectedId: "", voiceProcessing: true, passedAt: Date.now() });

it.each(["fr", "es"])("uses a %s example and remembers only the automatic check", async language => {
  build.v5 = true;
  amplitude = 0.04;
  const { store } = renderWithProviders(<TaskMicrophone initial="check" onReady={vi.fn()} onFile={vi.fn()} />,
    { appState: { draft: { learningLanguage: language }, microphoneSetupPassed: true } });
  const old = JSON.stringify({ version: 1, deviceId: "", voiceProcessing: true, passedAt: Date.now() });
  localStorage.setItem("vostavo.microphone-check.v1", old);
  const example = screen.getByTestId("mic.example");
  expect(example).toHaveAttribute("lang", language);
  expect(example).toHaveTextContent(language === "fr" ? "je vais au parc" : "voy a pasear por el parque");
  await tick(0); await tick(7000);
  expect(JSON.parse(localStorage.getItem(inlineKey)!)).toMatchObject({ deviceId: "tested-mic", selectedId: "", voiceProcessing: true });
  expect(store.getState().microphoneSetupPassed).toBe(true);
  expect(localStorage.getItem("vostavo.microphone-check.v1")).toBe(old);
});

it.each(["prompt", "unsupported", "missing", "denied", "expired", "future", "device", "processing", "recheck"])(
  "uses a separate 30-day inline pass with %s", async condition => {
    build.v5 = true;
    const ready = vi.fn();
    const permissions = condition === "unsupported" ? undefined : {
      query: async () => Object.assign(new EventTarget(), { state: condition === "denied" ? "denied" : "prompt" }),
    };
    vi.stubGlobal("navigator", { permissions, mediaDevices: { getUserMedia, enumerateDevices: async () =>
      [{ kind: "audioinput", deviceId: condition === "missing" ? "another" : "tested-mic" }] } });
    renderWithProviders(<TaskMicrophone initial={condition === "recheck" ? "recheck" : "check"} onReady={ready} onFile={vi.fn()} />);
    const saved = inlinePass();
    if (condition === "expired") saved.passedAt -= 31 * 86400000;
    if (condition === "future") saved.passedAt += 2 * 86400000;
    if (condition === "device") saved.selectedId = "other";
    if (condition === "processing") saved.voiceProcessing = false;
    localStorage.setItem(inlineKey, JSON.stringify(saved));
    await tick(10);
    if (["prompt", "unsupported"].includes(condition)) {
      expect(ready).toHaveBeenCalledWith(expect.objectContaining({ deviceId: "tested-mic", groupId: "usb-group", remembered: true }));
      expect(getUserMedia).not.toHaveBeenCalled();
    } else {
      expect(ready).not.toHaveBeenCalled();
      expect(localStorage.getItem(inlineKey)).toBeNull();
      if (condition === "denied") {
        expect(screen.getByText(/Privacy & Security/)).toBeVisible();
        expect(getUserMedia).not.toHaveBeenCalled();
      } else expect(getUserMedia).toHaveBeenCalledOnce();
    }
  });

it("accepts a good anonymous input for this exercise only", async () => {
  build.v5 = true;
  amplitude = 0.04;
  vi.spyOn(track, "getSettings").mockReturnValue({ deviceId: "" });
  const ready = vi.fn();
  renderWithProviders(<TaskMicrophone initial="check" onReady={ready} onFile={vi.fn()} />);
  await tick(0); await tick(7000);
  expect(ready).toHaveBeenCalledOnce();
  expect(localStorage.getItem(inlineKey)).toBeNull();
});

it("checks the default without an error when the saved selected microphone is missing", async () => {
  build.v5 = true;
  const { store } = renderWithProviders(<TaskMicrophone initial="check" onReady={vi.fn()} onFile={vi.fn()} />);
  act(() => store.getState().setMicrophoneDeviceId("tested-mic"));
  Object.assign(navigator.mediaDevices, { enumerateDevices: async () => [{ kind: "audioinput", deviceId: "another" }] });
  localStorage.setItem(inlineKey, JSON.stringify({ ...inlinePass(), selectedId: "tested-mic" }));
  await tick(1); await tick(1);
  expect(getUserMedia).toHaveBeenCalledOnce();
  expect(getUserMedia.mock.calls[0][0].audio.deviceId).toBeUndefined();
  expect(screen.getByTestId("mic.example")).toBeVisible();
  expect(localStorage.getItem(inlineKey)).toBeNull();
});

it.each(["quiet", "clipping", "silent", "denied", "device", "processing"] as const)(
  "invalidates an inline pass after %s", async reason => {
    build.v5 = true;
    const { store } = renderWithProviders(<Test />);
    localStorage.setItem(inlineKey, JSON.stringify(inlinePass()));
    act(() => {
      if (reason === "device") store.getState().setMicrophoneDeviceId("another");
      else if (reason === "processing") store.getState().setMicrophoneVoiceProcessing(false);
      else store.getState().setMicrophoneStatus(reason);
    });
    expect(localStorage.getItem(inlineKey)).toBeNull();
  });

it.each(["hide", "sleep", "denied", "quiet"])("inline check stops safely and can restart after %s", async reason => {
  build.v5 = true;
  const open = vi.fn(), ready = vi.fn();
  desktop({ openMicrophonePrivacy: open });
  if (reason === "denied") getUserMedia.mockRejectedValueOnce(new DOMException("blocked", "NotAllowedError"));
  amplitude = reason === "quiet" ? 0.003 : 0.04;
  const { store } = renderWithProviders(<TaskMicrophone initial="check" onReady={ready} onFile={vi.fn()} />);
  await tick(500);
  if (reason === "hide") {
    Object.assign(window, { __VOSTAVO_OCCLUDED__: true });
    act(() => { window.dispatchEvent(new Event("vostavo:occlusionchange")); });
    Object.assign(window, { __VOSTAVO_OCCLUDED__: false });
  }
  if (reason === "sleep") vi.setSystemTime(Date.now() + 60_000);
  await tick(9000);
  expect(ready).not.toHaveBeenCalled();
  if (reason === "denied") {
    fireEvent.click(screen.getByRole("button", { name: "Open System Settings" }));
    expect(open).toHaveBeenCalledOnce();
  } else expect(track.stop).toHaveBeenCalledOnce();
  amplitude = 0.04;
  fireEvent.click(screen.getByTestId("mic.retry"));
  await tick(0); await tick(7000);
  expect(ready).toHaveBeenCalledOnce();
  expect(revoke).toHaveBeenCalledWith("blob:test-sample");
  expect(store.getState().microphoneSetupPassed).toBe(false);
});

it("keeps waiting for a v5 permission reply and releases a late grant after Stop", async () => {
  build.v5 = true;
  let grant!: (value: typeof stream) => void;
  getUserMedia.mockImplementationOnce(() => new Promise(resolve => { grant = resolve; }));
  renderWithProviders(<Test />);
  click(); await tick(90_000);
  expect(startLabel()).toBe("runtime_setup.microphone_test_stop");
  expect(screen.getByTestId("microphone-test-help")).toHaveTextContent("microphone_permission_waiting_help");
  click();
  await act(async () => grant(stream));
  expect(track.stop).toHaveBeenCalledOnce();
  expect(recorderStarts).toBe(0);
});

for (const language of ["en", "it"] as const) {
  const Panel = () => <MicrophoneTestPanel test={useMicrophoneTest()} translate={createTranslator(language)} />;
  const steps = language === "en" ? /Privacy & Security › Microphone/ : /Privacy e sicurezza › Microfono/;
  const label = language === "en" ? "Open System Settings" : "Apri Impostazioni di Sistema";
  it("shows inline permission steps without repeating a denied request (" + language + ")", async () => {
    build.v5 = true;
    const permission = Object.assign(new EventTarget(), { state: "denied" });
    vi.stubGlobal("navigator", { permissions: { query: async () => permission }, mediaDevices: { getUserMedia } });
    desktop({ openMicrophonePrivacy: vi.fn() });
    renderWithProviders(<TaskMicrophone initial="check" onReady={vi.fn()} onFile={vi.fn()} />, { locale: language });
    localStorage.setItem(inlineKey, JSON.stringify(inlinePass()));
    await tick(1);
    expect(screen.getByText(steps)).toBeVisible();
    expect(screen.getByRole("button", { name: label })).toBeVisible();
    expect(getUserMedia).not.toHaveBeenCalled();
    expect(localStorage.getItem(inlineKey)).toBeNull();
  });

  it.each(["absent", "fails", "opens"])("v5 denial keeps manual steps and retry when shortcut %s (" + language + ")", async mode => {
    build.v5 = true;
    const open = vi.fn(async () => { if (mode === "fails") throw Error("unavailable"); });
    desktop({ openMicrophonePrivacy: mode === "absent" ? undefined : open, openSoundInputSettings: vi.fn() });
    getUserMedia.mockRejectedValueOnce(new DOMException("blocked", "NotAllowedError"));
    renderWithProviders(<Panel />);
    click(); await tick(0);
    expect(screen.queryByTestId("microphone-open-sound-settings")).toBeNull();
    expect(open).not.toHaveBeenCalled();
    const shortcut = screen.queryByRole("button", { name: label });
    if (mode === "absent") expect(shortcut).toBeNull();
    else {
      fireEvent.click(shortcut!); await tick(0);
      expect(open).toHaveBeenCalledOnce();
      if (mode === "fails") expect(screen.queryByRole("button", { name: label })).toBeNull();
    }
    expect(screen.getByTestId("microphone-test-help")).toHaveTextContent(steps);
    click(); await tick(0);
    expect(getUserMedia).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole("button", { name: label })).toBeNull();
  });

  it("explains how to correct quiet and distorted sound in v5 (" + language + ")", async () => {
    build.v5 = true;
    const { store } = renderWithProviders(<Panel />);
    for (const status of ["quiet", "distorted", "clipping"] as const) {
      act(() => store.getState().setMicrophoneStatus(status));
      expect(screen.getByTestId("microphone-level-guidance")).toHaveTextContent(language === "en"
        ? /closer.*farther away/i : /avvicinati.*allontanati/i);
    }
  });
}

it("judges only the settled input, not the voice-processing gain ramp", async () => {
  // Quiet while VPIO's gain converges, normal speech afterwards: the ramp must not fail the sample.
  const startedAt = Date.now();
  vi.stubGlobal("AudioContext", class extends (globalThis.AudioContext as unknown as { new(): object }) {
    createAnalyser = () => ({ connect: vi.fn(), disconnect: disconnectNode, fftSize: 2048,
      getFloatTimeDomainData: (samples: Float32Array) => samples.fill(Date.now() - startedAt < 1_400 ? 0.002 : 0.04) });
  });
  const { store } = renderWithProviders(<Test />); click(); await tick(5_100 + SETTLE + 400);
  expect(store.getState().microphoneStatus).toBe("needs_review");
});

it("does not let a loud ramp hide a quiet settled input", async () => {
  const startedAt = Date.now();
  vi.stubGlobal("AudioContext", class extends (globalThis.AudioContext as unknown as { new(): object }) {
    createAnalyser = () => ({ connect: vi.fn(), disconnect: disconnectNode, fftSize: 2048,
      getFloatTimeDomainData: (samples: Float32Array) => samples.fill(Date.now() - startedAt < 1_000 ? 0.2 : 0.003) });
  });
  const { store } = renderWithProviders(<Test />); click(); await tick(5_100 + SETTLE + 400);
  expect(store.getState().microphoneStatus).toBe("quiet");
});

it("plays back only the settled five seconds", async () => {
  amplitude = 0.04;
  const trimmed = new File(["settled sample"], "microphone-test.wav", { type: "audio/wav" });
  const trim = vi.spyOn(capture, "trimRecordedTake").mockResolvedValue({ file: trimmed, duration: 5, hasSignal: true, hasSpeech: true });
  const { store } = renderWithProviders(<Test />); click(); await tick(5_100 + SETTLE);
  expect(store.getState().microphoneStatus).toBe("needs_review");
  expect(trim).toHaveBeenCalledOnce();
  expect(trim.mock.calls[0][1]).toBeCloseTo(5, 0);
  expect(URL.createObjectURL).toHaveBeenCalledWith(trimmed);
  expect(capture.capturedAudioSeconds).not.toHaveBeenCalled();
});

it("fails the test instead of playing the warm-up when the sample cannot be cut", async () => {
  amplitude = 0.04;
  vi.mocked(capture.trimRecordedTake).mockRejectedValueOnce(new Error("decode failed"));
  const { store } = renderWithProviders(<Test />); click(); await tick(5_100 + SETTLE);
  expect(store.getState()).toMatchObject({ microphoneStatus: "error", microphoneSetupPassed: false });
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
  expect(URL.createObjectURL).not.toHaveBeenCalled();
});

it("keeps a full PCM preview but blocks readiness when WebKit cannot decode the recorder file", async () => {
  amplitude = 0.04;
  const pcm = new File(["full PCM sample"], "microphone-test.wav", { type: "audio/wav" });
  vi.spyOn(capture, "createMicrophonePcmCapture").mockReturnValue({
    begin: vi.fn(), finish: () => ({ file: pcm, seconds: 5 }), disconnect: vi.fn(),
  });
  vi.mocked(capture.trimRecordedTake).mockRejectedValueOnce(new Error("decode failed"));
  const { store } = renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } });
  click(); await tick(5_100);
  expect(store.getState()).toMatchObject({ microphoneStatus: "error", microphoneSetupPassed: false });
  expect(URL.createObjectURL).toHaveBeenCalledWith(pcm);
  expect(screen.getByTestId("microphone-test-playback")).toBeInTheDocument();
  expect(screen.queryByTestId("microphone-test-confirm")).not.toBeInTheDocument();
  expect(screen.getByTestId("microphone-enable-processing")).toBeInTheDocument();
  expect(readMicrophoneCaptures().at(-1)).toMatchObject({ outcome: "pcm", pcmSeconds: 5, wallSeconds: 5,
    blobBytes: expect.any(Number), mimeType: "audio/webm", chunkCount: 2 });
});

it("blocks readiness with no MediaRecorder chunks even when the PCM preview is complete", async () => {
  amplitude = 0.04; emptyAttempts.add(0);
  const pcm = new File(["full PCM sample"], "microphone-test.wav", { type: "audio/wav" });
  vi.spyOn(capture, "createMicrophonePcmCapture").mockReturnValue({
    begin: vi.fn(), finish: () => ({ file: pcm, seconds: 5 }), disconnect: vi.fn(),
  });
  const { store } = renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } });
  click(); await tick(5_100);
  expect(store.getState()).toMatchObject({ microphoneStatus: "error", microphoneSetupPassed: false });
  expect(URL.createObjectURL).toHaveBeenCalledWith(pcm);
  expect(screen.queryByTestId("microphone-test-confirm")).not.toBeInTheDocument();
  expect(readMicrophoneCaptures().at(-1)).toMatchObject({ outcome: "pcm", chunkCount: 0 });
});

it("allows a full PCM sample when the encoded test file decoded but was short", async () => {
  amplitude = 0.04;
  const pcm = new File(["full PCM sample"], "microphone-test.wav", { type: "audio/wav" });
  vi.spyOn(capture, "createMicrophonePcmCapture").mockReturnValue({
    begin: vi.fn(), finish: () => ({ file: pcm, seconds: 5 }), disconnect: vi.fn(),
  });
  vi.mocked(capture.trimRecordedTake).mockResolvedValueOnce({ file: new File(["short"], "short.wav"), duration: 3, hasSignal: true, hasSpeech: true });
  const { store } = renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } });
  click(); await tick(5_100);
  expect(store.getState().microphoneStatus).toBe("needs_review");
  expect(URL.createObjectURL).toHaveBeenCalledWith(pcm);
});

it("does not publish a PCM fallback after a canceled decode fails", async () => {
  amplitude = 0.04;
  let rejectDecode!: (error: Error) => void;
  vi.mocked(capture.trimRecordedTake).mockImplementationOnce(() => new Promise((_, reject) => { rejectDecode = reject; }));
  vi.spyOn(capture, "createMicrophonePcmCapture").mockReturnValue({
    begin: vi.fn(), finish: () => ({ file: new File(["full"], "sample.wav"), seconds: 5 }), disconnect: vi.fn(),
  });
  const { store } = renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } });
  click(); await tick(5_100);
  expect(capture.trimRecordedTake).toHaveBeenCalledOnce();
  click();
  await act(async () => { rejectDecode(new Error("decode failed")); await Promise.resolve(); });
  expect(store.getState().microphoneStatus).toBe("unknown");
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
  expect(URL.createObjectURL).not.toHaveBeenCalled();
});

it("keeps a fully decoded sample when WebKit's separate PCM tap misses callbacks", async () => {
  amplitude = 0.04;
  vi.spyOn(capture, "createMicrophonePcmCapture").mockReturnValue({
    begin: vi.fn(), finish: () => ({ file: new File(["short"], "short.wav"), seconds: 4.01 }), disconnect: vi.fn(),
  });
  const { store } = renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } });
  click(); await tick(5_100);
  expect(store.getState().microphoneStatus).toBe("needs_review");
  expect(readMicrophoneCaptures().at(-1)).toMatchObject({ outcome: "encoded", pcmSeconds: 4.01, wallSeconds: 5 });
  expect(screen.getByTestId("microphone-test-playback")).toBeInTheDocument();
});

it("rejects a short live PCM capture when the recorder cannot be decoded", async () => {
  amplitude = 0.04;
  vi.mocked(capture.trimRecordedTake).mockRejectedValueOnce(new Error("decode failed"));
  vi.spyOn(capture, "createMicrophonePcmCapture").mockReturnValue({
    begin: vi.fn(), finish: () => ({ file: new File(["short"], "short.wav"), seconds: 3 }), disconnect: vi.fn(),
  });
  const { store } = renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } });
  click(); await tick(5_100);
  expect(store.getState().microphoneStatus).toBe("short");
  expect(screen.getByTestId("microphone-test-status")).toHaveTextContent("runtime_setup.microphone_test_recover_processing");
  expect(screen.getByTestId("microphone-capture-details")).toHaveTextContent('"pcmSeconds": 3');
  expect(screen.getByTestId("microphone-enable-processing")).toBeInTheDocument();
  fireEvent.click(screen.getByTestId("microphone-enable-processing"));
  expect(store.getState().microphoneVoiceProcessing).toBe(true);
  expect(screen.queryByTestId("microphone-capture-details")).not.toBeInTheDocument();
});

it("shows the saved microphone and its level before the first test when WebKit hides device IDs", async () => {
  persistMicrophoneChoice({ deviceId: "tested-mic", voiceProcessing: false, label: "Studio Display XDR Microphone" });
  const read = vi.fn(async () => ({ volume: 0.7, device: "Studio Display XDR Microphone" }));
  desktop({ microphoneInputVolume: read });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
    getUserMedia, enumerateDevices: vi.fn(async () => [{ kind: "audioinput", deviceId: "", label: "" }]),
  } });
  render(<AppStoreProvider store={createAppStore({ microphoneDeviceId: "tested-mic", microphoneVoiceProcessing: false })}><Test /></AppStoreProvider>);
  await tick(0);
  expect((screen.getByTestId("microphone-device") as HTMLSelectElement).value).toBe("tested-mic");
  expect(screen.getByTestId("microphone-device")).toHaveTextContent("Studio Display XDR Microphone");
  expect(read).toHaveBeenCalledWith("Studio Display XDR Microphone");
  expect((screen.getByTestId("microphone-input-volume") as HTMLInputElement).value).toBe("70");
});

it("starts the sample at once without voice processing, which has no gain ramp", async () => {
  amplitude = 0.04;
  renderWithProviders(<Test />, { appState: { microphoneVoiceProcessing: false } });
  click(); await tick(200);
  expect(screen.getByTestId("microphone-test-countdown")).toHaveTextContent("5");
});

it("keeps the learner's microphone pick and names the input in use", async () => {
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />, { appState: { microphoneDeviceId: "tested-mic" } });
  click(); await tick(5_100 + SETTLE);
  expect(store.getState().microphoneDeviceId).toBe("tested-mic");
  expect(screen.getByTestId("microphone-in-use")).toHaveTextContent("runtime_setup.microphone_in_use");
});

it("follows and announces the input in use when the pick is unavailable", async () => {
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />, { appState: { microphoneDeviceId: "unplugged-mic" } });
  click(); await tick(100);
  expect(store.getState().microphoneDeviceId).toBe("tested-mic");
  expect(screen.getByTestId("microphone-in-use")).toHaveTextContent("runtime_setup.microphone_pick_unavailable");
});

it("shows the selected input's macOS level and changes it only on the learner's own move", async () => {
  const read = vi.fn(async () => ({ volume: 0.4, device: "MacBook Pro Microphone" }));
  const write = vi.fn(async (_label: string | null, volume: number) => ({ volume, device: "MacBook Pro Microphone" }));
  const open = vi.fn(async () => undefined);
  desktop({ microphoneInputVolume: read, setMicrophoneInputVolume: write, openSoundInputSettings: open });
  amplitude = 0.003;
  renderWithProviders(<Test />); await tick(0);
  expect(read).toHaveBeenCalledWith(null);
  const slider = screen.getByTestId("microphone-input-volume") as HTMLInputElement;
  expect(slider.value).toBe("40");
  expect(screen.getByTestId("microphone-input-volume-value")).toHaveTextContent("40%");
  // A whole test, including a too-quiet verdict, never writes the level.
  click(); await tick(5_100 + SETTLE);
  expect(statusText()).toBe("runtime_setup.microphone_test_quiet");
  expect(write).not.toHaveBeenCalled();
  // Too quiet is actionable: the slider, Sound settings as a fallback, and Test again.
  expect(screen.getByTestId("microphone-open-sound-settings")).toBeInTheDocument();
  expect(startLabel()).toBe("runtime_setup.microphone_test_again");
  fireEvent.click(screen.getByTestId("microphone-open-sound-settings"));
  expect(open).toHaveBeenCalledOnce();
  fireEvent.change(screen.getByTestId("microphone-input-volume"), { target: { value: "70" } });
  await tick(0);
  expect(write).toHaveBeenCalledExactlyOnceWith(null, 0.7);
  expect((screen.getByTestId("microphone-input-volume") as HTMLInputElement).value).toBe("70");
  // The quiet result belonged to the old level; a new sample is needed.
  expect(statusText()).toBe("runtime_setup.microphone_test_unknown");
});

it("invalidates a passed check and its sample when the learner changes the level", async () => {
  const write = vi.fn(async (_label: string | null, volume: number) => ({ volume, device: "MacBook Pro Microphone" }));
  desktop({ microphoneInputVolume: vi.fn(async () => ({ volume: 0.5, device: "MacBook Pro Microphone" })), setMicrophoneInputVolume: write });
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />); await tick(0);
  click(); await tick(5_100 + SETTLE); confirm();
  expect(store.getState().microphoneSetupPassed).toBe(true);
  fireEvent.change(screen.getByTestId("microphone-input-volume"), { target: { value: "10" } });
  await tick(0);
  expect(write).toHaveBeenCalledExactlyOnceWith(null, 0.1);
  expect(store.getState()).toMatchObject({ microphoneSetupPassed: false, microphoneStatus: "unknown" });
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
  expect((screen.getByTestId("microphone-input-volume") as HTMLInputElement).value).toBe("10");
});

it("writes fast slider moves in order so the last move sets the final level", async () => {
  const pending: Array<() => void> = [];
  const order: number[] = [];
  const write = vi.fn((_label: string | null, volume: number) => new Promise<{ volume: number; device: string }>(resolve => {
    pending.push(() => { order.push(volume); resolve({ volume, device: "Mic" }); });
  }));
  desktop({ microphoneInputVolume: vi.fn(async () => ({ volume: 0.5, device: "Mic" })), setMicrophoneInputVolume: write });
  renderWithProviders(<Test />); await tick(0);
  const slider = () => screen.getByTestId("microphone-input-volume") as HTMLInputElement;
  fireEvent.change(slider(), { target: { value: "60" } });
  fireEvent.change(slider(), { target: { value: "65" } });
  fireEvent.change(slider(), { target: { value: "70" } });
  await tick(0);
  // One write in flight; the moves behind it collapse to the newest value.
  expect(write).toHaveBeenCalledOnce();
  expect(slider().value).toBe("70");
  pending.shift()!(); await tick(0);
  expect(write).toHaveBeenCalledTimes(2);
  expect(write).toHaveBeenLastCalledWith(null, 0.7);
  // The older write's readback must not move the slider back.
  expect(slider().value).toBe("70");
  pending.shift()!(); await tick(0);
  expect(order).toEqual([0.6, 0.7]);
  expect(slider().value).toBe("70");
});

it("hides the previous input's level after a new pick until that input's own level arrives", async () => {
  const inputs = [{ deviceId: "mic-a", kind: "audioinput", label: "Mic A" }, { deviceId: "mic-b", kind: "audioinput", label: "Mic B" }];
  Object.defineProperty(navigator, "mediaDevices", { configurable: true,
    value: Object.assign(new EventTarget(), { getUserMedia, enumerateDevices: vi.fn(async () => inputs) }) });
  let answerB: ((volume: { volume: number; device: string }) => void) | undefined;
  const read = vi.fn((label: string | null) => label === "Mic B"
    ? new Promise<{ volume: number; device: string }>(resolve => { answerB = resolve; })
    : Promise.resolve({ volume: 0.4, device: "Mic A" }));
  const write = vi.fn(async (_label: string | null, volume: number) => ({ volume, device: "Mic B" }));
  desktop({ microphoneInputVolume: read, setMicrophoneInputVolume: write });
  renderWithProviders(<Test />, { appState: { microphoneDeviceId: "mic-a" } }); await tick(0);
  expect((screen.getByTestId("microphone-input-volume") as HTMLInputElement).value).toBe("40");
  fireEvent.change(screen.getByTestId("microphone-device"), { target: { value: "mic-b" } });
  await tick(0);
  // Mic A's level must not stay on screen as a control for Mic B.
  expect(screen.queryByTestId("microphone-input-volume")).not.toBeInTheDocument();
  expect(write).not.toHaveBeenCalled();
  await act(async () => { answerB!({ volume: 0.9, device: "Mic B" }); });
  expect((screen.getByTestId("microphone-input-volume") as HTMLInputElement).value).toBe("90");
});

it("cancels a running sample when the level changes mid-test", async () => {
  desktop({ microphoneInputVolume: vi.fn(async () => ({ volume: 0.5, device: "Mic" })),
    setMicrophoneInputVolume: vi.fn(async (_label: string | null, volume: number) => ({ volume, device: "Mic" })) });
  amplitude = 0.04;
  const { store } = renderWithProviders(<Test />); await tick(0);
  click(); await tick(SETTLE + 1_000);
  expect(screen.getByTestId("microphone-test-countdown")).toBeInTheDocument();
  fireEvent.change(screen.getByTestId("microphone-input-volume"), { target: { value: "80" } });
  await tick(6_000);
  expect(track.stop).toHaveBeenCalledOnce();
  expect(store.getState().microphoneStatus).toBe("unknown");
  expect(screen.queryByTestId("microphone-test-playback")).not.toBeInTheDocument();
});

it("asks for the level of a picked input by its name", async () => {
  const inputs = [{ deviceId: "tested-mic", kind: "audioinput", label: "USB Mic" }];
  Object.defineProperty(navigator, "mediaDevices", { configurable: true,
    value: Object.assign(new EventTarget(), { getUserMedia, enumerateDevices: vi.fn(async () => inputs) }) });
  const read = vi.fn(async () => ({ volume: 0.5, device: "USB Mic" }));
  desktop({ microphoneInputVolume: read, setMicrophoneInputVolume: vi.fn() });
  renderWithProviders(<Test />, { appState: { microphoneDeviceId: "tested-mic" } }); await tick(0);
  expect(read).toHaveBeenLastCalledWith("USB Mic");
  expect(document.getElementById("microphone-input-volume-device")).toHaveTextContent("runtime_setup.microphone_input_volume_device");
});

it("re-reads the level when the system default input changes", async () => {
  const devices = Object.assign(new EventTarget(), { getUserMedia, enumerateDevices: vi.fn(async () => [{ deviceId: "a", kind: "audioinput", label: "A" }]) });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: devices });
  let current: { volume: number; device: string } | null = null;
  const read = vi.fn(async () => current);
  desktop({ microphoneInputVolume: read, setMicrophoneInputVolume: vi.fn(), openSoundInputSettings: vi.fn() });
  renderWithProviders(<Test />); await tick(0);
  expect(screen.queryByTestId("microphone-input-volume")).not.toBeInTheDocument();
  // The new default has a settable level; the label stays null ("System default").
  current = { volume: 0.6, device: "MacBook Pro Microphone" };
  await act(async () => { devices.dispatchEvent(new Event("devicechange")); await vi.advanceTimersByTimeAsync(0); });
  expect(read).toHaveBeenLastCalledWith(null);
  expect((screen.getByTestId("microphone-input-volume") as HTMLInputElement).value).toBe("60");
  expect(document.getElementById("microphone-input-volume-device")).toHaveTextContent("runtime_setup.microphone_input_volume_device");
  current = { volume: 0.2, device: "USB Mic" };
  await act(async () => { devices.dispatchEvent(new Event("devicechange")); await vi.advanceTimersByTimeAsync(0); });
  expect((screen.getByTestId("microphone-input-volume") as HTMLInputElement).value).toBe("20");
});

it("hides the slider and points to Sound settings when the input has no settable level", async () => {
  const open = vi.fn(async () => undefined);
  desktop({ microphoneInputVolume: vi.fn(async () => null), setMicrophoneInputVolume: vi.fn(), openSoundInputSettings: open });
  amplitude = 0.003;
  renderWithProviders(<Test />); await tick(0);
  expect(screen.queryByTestId("microphone-input-volume")).not.toBeInTheDocument();
  expect(screen.getByTestId("microphone-open-sound-settings")).toBeInTheDocument();
  click(); await tick(5_100 + SETTLE);
  expect(statusText()).toBe("runtime_setup.microphone_test_quiet_settings");
  fireEvent.click(screen.getByTestId("microphone-open-sound-settings"));
  expect(open).toHaveBeenCalledOnce();
});

it("offers no level control outside the desktop app", async () => {
  renderWithProviders(<Test />); await tick(0);
  expect(screen.queryByTestId("microphone-input-volume")).not.toBeInTheDocument();
  expect(screen.queryByTestId("microphone-open-sound-settings")).not.toBeInTheDocument();
});
