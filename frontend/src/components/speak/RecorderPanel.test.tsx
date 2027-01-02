import "@testing-library/jest-dom/vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useState } from "react";
import { createTranslator } from "@/lib/i18n";
import type { RecordingInputMethod } from "@/lib/state/sessionDraft";
import * as capture from "@/lib/setup/audioCapture";
import { RecorderPanel } from "./RecorderPanel";

const build = vi.hoisted(() => ({ v5: false }));
vi.mock("@/lib/navigation", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/navigation")>(), get INTERNAL_V5() { return build.v5; },
}));

const props = { microphoneSetupPassed: true, microphoneVoiceProcessing: false, canRemove: false, inputMode: "record" as const, onInputModeChange: vi.fn(), onRemove: vi.fn(),
  previewUrl: "", showReadyCheckpoint: false, statusMessage: "ready", statusTone: "info" as const, translate: (key: string) => key };
beforeEach(() => {
  // Recorder tests use synthetic, non-decodable MediaRecorder bytes. The real
  // decoder and trim are covered separately in audioCapture and WebKit tests.
  vi.spyOn(capture, "trimRecordedTake").mockImplementation(async (file, postCueSeconds) => ({
    file, duration: (await capture.capturedAudioSeconds(file)) ?? postCueSeconds, hasSignal: true, hasSpeech: true,
  }));
});
afterEach(() => {
  localStorage.removeItem("vostavo.stop-on-silence.v1");
  localStorage.removeItem("vostavo.inline-microphone-check.v1");
  build.v5 = false;
  delete (window as Window & { __VOSTAVO_OCCLUDED__?: boolean }).__VOSTAVO_OCCLUDED__;
  vi.unstubAllGlobals(); vi.useRealTimers(); vi.restoreAllMocks();
});
it("shows a finalized short take as ready in memory while retaining its warning", () => {
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} previewUrl="blob:short-take"
    statusMessage="Too short to submit" statusTone="warning" />);
  expect(screen.getByTestId("speak.recording_visualizer")).toHaveAttribute("data-recording-state", "ready");
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Too short to submit");
});
it("clears playing state when a preview source changes", () => {
  const onPlaybackChange = vi.fn();
  const selected = vi.fn();
  const { rerender } = render(<RecorderPanel {...props} onFileSelected={selected} onPlaybackChange={onPlaybackChange} previewUrl="blob:first" />);
  fireEvent.play(document.querySelector("audio") as HTMLAudioElement);
  onPlaybackChange.mockClear();
  rerender(<RecorderPanel {...props} onFileSelected={selected} onPlaybackChange={onPlaybackChange} previewUrl="blob:second" />);
  expect(onPlaybackChange).toHaveBeenCalledWith(false);
});
it("clears playback hold on a terminal player error, but not while buffering", () => {
  const onPlaybackChange = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onPlaybackChange={onPlaybackChange} previewUrl="blob:take" />);
  const player = document.querySelector("audio") as HTMLAudioElement;
  fireEvent.play(player);
  expect(onPlaybackChange).toHaveBeenLastCalledWith(true);
  fireEvent.waiting(player);
  expect(onPlaybackChange).toHaveBeenLastCalledWith(true);
  fireEvent.error(player);
  expect(onPlaybackChange).toHaveBeenLastCalledWith(false);
});
it("releases playback handoff when WebKit reaches the end without pause or ended", async () => {
  vi.useFakeTimers();
  const onPlaybackChange = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onPlaybackChange={onPlaybackChange} previewUrl="blob:take" />);
  const player = document.querySelector("audio") as HTMLAudioElement;
  Object.defineProperty(player, "duration", { configurable: true, value: 3 });
  Object.defineProperty(player, "currentTime", { configurable: true, writable: true, value: 1 });
  fireEvent.play(player);
  onPlaybackChange.mockClear();
  await act(async () => { await vi.advanceTimersByTimeAsync(250); });
  expect(onPlaybackChange).not.toHaveBeenCalled();
  player.currentTime = 3;
  await act(async () => { await vi.advanceTimersByTimeAsync(250); });
  expect(onPlaybackChange).toHaveBeenCalledWith(false);
});
it("pauses an attached preview before replacement capture hides its controls", async () => {
  microphone();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    start() { this.state = "recording"; }
    stop() { this.state = "inactive"; }
  });
  const onPlaybackChange = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onPlaybackChange={onPlaybackChange} previewUrl="blob:retained" />);
  const audio = document.querySelector("audio") as HTMLAudioElement;
  Object.defineProperty(audio, "paused", { configurable: true, value: false });
  const pause = vi.spyOn(audio, "pause").mockImplementation(() => undefined);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await waitFor(() => expect(pause).toHaveBeenCalledOnce());
  expect(onPlaybackChange).toHaveBeenCalledWith(false);
  expect(audio).not.toHaveAttribute("controls");
});
it("shows disabled Play for a first take and keeps it locked until the original context closes", async () => {
  vi.useFakeTimers();
  let finishTrim: (seconds: number) => void = () => undefined;
  const probe = vi.spyOn(capture, "capturedAudioSeconds").mockImplementation(() =>
    new Promise<number | undefined>(resolve => { finishTrim = resolve; }));
  let finishClose: () => void = () => undefined;
  const close = vi.fn(() => new Promise<void>(resolve => { finishClose = resolve; }));
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = close;
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  microphone();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    onstop?: () => void; ondataavailable?: (event: { data: Blob }) => void;
    start() { this.state = "recording"; this.ondataavailable?.({ data: new Blob(["first audio"]) }); }
    requestData() { this.ondataavailable?.({ data: new Blob(["audio"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  });
  try {
    const selected = vi.fn();
    const { rerender } = render(<RecorderPanel {...props} onFileSelected={selected} />);
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(1_500); });
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent(/speak\.recording_(speak_now|live)/);
    fireEvent.click(screen.getByTestId("speak.record_stop"));
    expect(close).toHaveBeenCalledOnce();
    expect(document.querySelector("audio")).toBeNull();
    expect(screen.getByTestId("speak.playback_waiting")).toBeDisabled();
    expect(screen.getByText("speak.playback_preparing")).toBeVisible();
    await act(async () => { finishTrim(35); await Promise.resolve(); });
    rerender(<RecorderPanel {...props} inputMode="upload" previewUrl="blob:retained" onFileSelected={selected} />);
    const audio = document.querySelector("audio") as HTMLAudioElement;
    await act(async () => { await vi.advanceTimersByTimeAsync(3_500); });
    expect(audio).not.toHaveAttribute("controls");
    expect(audio).toHaveStyle({ display: "none" });
    expect(screen.getByTestId("speak.playback_waiting")).toBeDisabled();
    expect(screen.getByTestId("speak.playback_waiting")).toHaveTextContent("speak.playback_play");
    expect(screen.getByText("speak.playback_preparing")).toBeVisible();
    await act(async () => { finishClose(); await Promise.resolve(); await vi.advanceTimersByTimeAsync(0); });
    expect(audio).toHaveAttribute("controls");
    expect(audio).not.toHaveStyle({ display: "none" });
    expect(screen.queryByTestId("speak.playback_waiting")).not.toBeInTheDocument();
  } finally { probe.mockRestore(); }
});

function safetyCapture(level: () => number, meterState: () => "running" | "suspended" = () => "running") {
  vi.useFakeTimers();
  vi.setSystemTime(100_000);
  microphone();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    get state() { return meterState(); } destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(level()) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  class FakeRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    private interval = 0;
    constructor() { instances.push(this); }
    pause() { this.state = "paused"; }
    resume() { this.state = "recording"; }
    emit() { if (this.state === "paused") return; this.ondataavailable?.({ data: new Blob(["encoded audio"]) }); }
    start() { this.state = "recording"; this.interval = window.setInterval(() => this.emit(), 1_000); }
    requestData() { this.emit(); }
    stop() { this.state = "inactive"; window.clearInterval(this.interval); this.onstop?.(); }
  }
  const instances: FakeRecorder[] = [];
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  return instances;
}

async function advanceSafety(ms: number) {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms); });
}

const exercise = { prompt: "Parla della tua giornata", language: "it", goal: "Use a past tense", number: 2 };
it.each(["en", "it"] as const)("shows one live task and stops once in the first second (%s)", async locale => {
  build.v5 = true;
  safetyCapture(() => 0.03);
  const selected = vi.fn();
  vi.mocked(capture.trimRecordedTake).mockImplementationOnce(async file =>
    ({ file, duration: 0.05, hasSignal: true, hasSpeech: false }));
  render(<RecorderPanel {...props} task={exercise} goalSeconds={90} translate={createTranslator(locale)}
    onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(2000);
  expect(screen.getByText(exercise.prompt)).toHaveAttribute("lang", "it");
  expect(screen.getByText(exercise.goal)).toBeVisible();
  expect(screen.getByRole("timer")).toHaveAttribute("aria-live", "off");
  expect(screen.getByRole("progressbar")).toHaveAttribute("max", "90");
  expect(screen.getByRole("meter")).toBeVisible();
  expect(screen.getByRole("status")).toHaveTextContent(locale === "it" ? "Parla ora" : "Speak now");
  const stop = screen.getByTestId("speak.record_stop");
  expect(screen.getByTestId("record.area")).toHaveFocus();
  await act(async () => { stop.click(); stop.click(); });
  expect(selected).toHaveBeenCalledOnce();
  expect(selected.mock.calls[0][1]).toBeLessThan(1);
});

it("keeps the final audio once when Stop and the capture limit coincide", async () => {
  build.v5 = true;
  const recorders = safetyCapture(() => 0.03), selected = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(2000);
  const stop = screen.getByTestId("speak.record_stop");
  const recorder = recorders[0];
  const finalBytes = new Blob(["final syllable"]);
  const finish = recorder.stop.bind(recorder);
  recorder.stop = () => {
    recorder.ondataavailable?.({ data: finalBytes });
    finish();
  };
  await act(async () => { vi.advanceTimersByTime(298000); stop.click(); });
  expect(selected).toHaveBeenCalledOnce();
  expect(selected.mock.calls[0][0].size).toBe(300 * "encoded audio".length + finalBytes.size);
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_limit_reached");
});

it.each(["unplug", "switch", "denied", "sleep", "hidden"] as const)("keeps audio on %s during a task", async event => {
  build.v5 = true;
  const recorders = safetyCapture(() => 0.03), input = microphoneWithTrack();
  const permission = Object.assign(new EventTarget(), { state: "granted" });
  vi.stubGlobal("navigator", { mediaDevices: navigator.mediaDevices, permissions: { query: async () => permission } });
  let id = "usb";
  Object.assign(input.track, { getSettings: () => ({ deviceId: id }) });
  const selected = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(6000);
  act(() => {
    if (event === "unplug") input.end();
    if (event === "switch") id = "other";
    if (event === "denied") { permission.state = "denied"; permission.dispatchEvent(new Event("change")); }
    if (event === "sleep") vi.setSystemTime(Date.now() + 60_000);
    if (event === "hidden") Object.assign(window, { __VOSTAVO_OCCLUDED__: true });
  });
  await advanceSafety(8000);
  if (event === "hidden") {
    expect(recorders[0].state).toBe("recording");
    await act(async () => screen.getByTestId("speak.record_stop").click());
  } else {
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent(
      event === "sleep" ? "task.interrupted_take" : event === "denied" ? "task.withdrawn" : "recording_input_lost_saved");
  }
  expect(selected).toHaveBeenCalledOnce();
  expect(selected.mock.calls[0][1]).toBeLessThan(14);
  expect(input.track.stop).toHaveBeenCalled();
});

it.each(["cancel", "empty", "large", "bad", "unreadable"])("retains the earlier take on import (%s)", async kind => {
  build.v5 = true;
  const replace = vi.fn(() => true), selected = vi.fn();
  const file = new File([kind === "empty" ? "" : "bad"], kind === "bad" ? "example.txt" : "example.wav");
  if (kind === "large") Object.defineProperty(file, "size", { value: 101 * 1024 * 1024 });
  vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(undefined);
  render(<RecorderPanel {...props} task={exercise} inputMode="upload" previewUrl="blob:earlier"
    onBeforeReplace={replace} onFileSelected={selected} />);
  await act(async () => { fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: kind === "cancel" ? [] : [file] } }); });
  expect(replace).not.toHaveBeenCalled();
  expect(selected).not.toHaveBeenCalled();
  if (kind !== "cancel") expect(screen.getByRole("alert")).toHaveTextContent(/upload_size_error|format_error|upload_duration_unknown/);
});

it.each(["replace", "unreadable", "mode", "newer"])("rechecks the current selection after measuring an import (%s)", async path => {
  build.v5 = true;
  const first = new File(["frames"], "first.wav"), next = new File(["frames"], "next.wav");
  let finish!: (duration?: number) => void;
  vi.spyOn(capture, "capturedAudioSeconds").mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }))
    .mockResolvedValueOnce(8);
  const stale = vi.fn(), confirm = vi.fn(() => true), selected = vi.fn();
  const panel = <RecorderPanel {...props} task={exercise} inputMode="upload" onBeforeReplace={stale} onFileSelected={stale} />;
  const { rerender } = render(panel);
  const choose = (file: File) => fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [file] } });
  choose(first);
  expect(screen.getByText("speak.upload_duration_checking")).toBeVisible();
  rerender(<RecorderPanel {...props} task={exercise} inputMode={path === "mode" ? "record" : "upload"}
    previewUrl="blob:current" onBeforeReplace={confirm} onFileSelected={selected} />);
  if (path === "mode") rerender(panel);
  if (path === "newer") await act(async () => { choose(next); });
  await act(async () => finish(path === "unreadable" ? undefined : 12));
  expect(stale).not.toHaveBeenCalled();
  if (path === "replace" || path === "newer") {
    expect(confirm).toHaveBeenCalledOnce();
    expect(selected).toHaveBeenCalledOnce();
    expect(selected.mock.calls[0]).toEqual(path === "replace" ? [first, 12] : [next, 8]);
  } else {
    expect(confirm).not.toHaveBeenCalled();
    expect(selected).not.toHaveBeenCalled();
    if (path === "unreadable") expect(screen.getByRole("alert")).toHaveTextContent("speak.upload_duration_unknown");
  }
  expect(screen.queryByText("speak.upload_duration_checking")).toBeNull();
});

it("clears the import error when switching to Record and back", () => {
  build.v5 = true;
  const panel = <RecorderPanel {...props} task={exercise} inputMode="upload" onFileSelected={vi.fn()} />;
  const { rerender } = render(panel);
  fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [new File(["bad"], "bad.txt")] } });
  expect(screen.getByRole("alert")).toHaveTextContent("draft.format_error");
  rerender(<RecorderPanel {...props} task={exercise} onFileSelected={vi.fn()} />);
  rerender(panel);
  expect(screen.queryByRole("alert")).toBeNull();
  expect(screen.getByText("speak.upload_choose")).toBeVisible();
});

it("lets local storage decode a new take when the webview cannot measure it", async () => {
  build.v5 = true;
  const file = new File(["frames"], "fragment.wav");
  const selected = vi.fn();
  vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(undefined);
  render(<RecorderPanel {...props} task={exercise} inputMode="upload" previewUrl="" canRemove={false} onFileSelected={selected} />);
  await act(async () => { fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [file] } }); });
  expect(selected).toHaveBeenCalledWith(file, undefined);
});

it("accepts a playable replacement after a failed import", async () => {
  build.v5 = true;
  const selected = vi.fn(), good = new File(["voice"], "ok.wav");
  vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValueOnce(undefined).mockResolvedValueOnce(12);
  render(<RecorderPanel {...props} task={exercise} inputMode="upload" previewUrl="blob:earlier" onFileSelected={selected} />);
  const choose = (file: File) => act(async () => {
    fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files: [file] } });
  });
  await choose(new File(["broken"], "bad.wav"));
  expect(screen.getByText("task.another")).toBeVisible();
  await choose(good);
  expect(screen.queryByRole("alert")).toBeNull();
  expect(selected).toHaveBeenCalledWith(good, 12);
});

it.each(["upload", "cancel file", "invalid file", "device change", "unplug", "denied", "public"])(
  "keeps one way to record after a silent take and %s", async path => {
    build.v5 = path !== "public";
    safetyCapture(() => 0);
    const input = microphoneWithTrack();
    const devices = Object.assign(new EventTarget(), navigator.mediaDevices);
    const permission = Object.assign(new EventTarget(), { state: "granted" });
    vi.stubGlobal("navigator", { mediaDevices: devices, permissions: { query: async () => permission } });
    vi.mocked(capture.trimRecordedTake).mockImplementationOnce(async (file, duration) =>
      ({ file, duration, hasSignal: false, hasSpeech: false }));
    const setup = vi.fn(), selected = vi.fn();
    function Panel({ passed }: { passed: boolean }) {
      const [mode, change] = useState<RecordingInputMethod>("record");
      return <RecorderPanel {...props} inputMode={mode} onInputModeChange={change}
        task={build.v5 ? exercise : undefined} microphoneSetupPassed={passed} onSetupMicrophone={setup} onFileSelected={selected} />;
    }
    const view = render(<Panel passed />);
    fireEvent.click(screen.getByTestId("speak.record_start"));
    await advanceSafety(3000);
    await act(async () => screen.getByTestId("speak.record_stop").click());
    expect(screen.getByTestId("speak.try_again")).toBeEnabled();
    // Inline readiness lasts only for capture. The public flow retains its own pass.
    view.rerender(<Panel passed={!build.v5} />);
    expect(screen.queryByTestId("speak.microphone_setup")).toBeNull();
    expect(screen.getByTestId("speak.test_microphone")).toBeEnabled();
    if (path === "device change" || path === "unplug" || path === "denied") {
      act(() => {
        if (path === "unplug") input.end();
        if (path === "denied") { permission.state = "denied"; permission.dispatchEvent(new Event("change")); }
        else devices.dispatchEvent(new Event("devicechange"));
      });
      view.rerender(<Panel passed={false} />);
      expect(screen.queryByTestId("speak.microphone_setup")).toBeNull();
      fireEvent.click(screen.getByTestId("speak.try_again"));
      expect(setup).toHaveBeenCalledOnce();
    } else {
      fireEvent.click(screen.getByTestId("speak.input_mode_upload"));
      if (path === "cancel file" || path === "invalid file") {
        const files = path === "cancel file" ? [] : [new File(["bad"], "bad.txt")];
        fireEvent.change(screen.getByTestId("speak.upload_input"), { target: { files } });
        if (files.length) expect(screen.getByRole("alert")).toHaveTextContent("draft.format_error");
      }
      fireEvent.click(screen.getByTestId("speak.input_mode_record"));
      expect(screen.queryByTestId("speak.try_again")).toBeNull();
      if (path === "public") expect(screen.getByTestId("speak.record_start")).toBeEnabled();
      else {
        expect(screen.getByTestId("speak.microphone_setup")).toBeEnabled();
        fireEvent.click(screen.getByTestId("speak.microphone_setup"));
        expect(setup).toHaveBeenCalledOnce();
      }
    }
    expect(selected).not.toHaveBeenCalled();
  });

const silenceKey = "vostavo.stop-on-silence.v1";
it.each(["speech", "keep", "empty", "limit", "public"])("counts the five-second warning inside fifteen seconds (%s)", async mode => {
  build.v5 = mode !== "public";
  let level = 0;
  safetyCapture(() => level);
  const selected = vi.fn();
  const key = "vostavo.inline-microphone-check.v1";
  localStorage.setItem(key, "checked");
  if (mode === "empty") vi.mocked(capture.trimRecordedTake).mockImplementationOnce(async (file, duration) =>
    ({ file, duration, hasSignal: false, hasSpeech: false }));
  if (mode === "limit" || mode === "public") localStorage.setItem(silenceKey, "off");
  render(<RecorderPanel {...props} task={build.v5 ? exercise : undefined} onFileSelected={selected} onSetupMicrophone={vi.fn()} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(11400);
  expect(screen.queryByRole("alert")).toBeNull();
  if (mode === "limit" || mode === "public") {
    await advanceSafety(25100);
    if (mode === "limit") {
      expect(selected).not.toHaveBeenCalled();
      await advanceSafety(264000);
      expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_limit_reached");
    }
    expect(selected).toHaveBeenCalledOnce();
    return;
  }
  await advanceSafety(100);
  expect(screen.getByRole("alert")).toHaveTextContent("speak.recording_silence_warning");
  expect(screen.getByTestId("speak.keep_recording")).toHaveFocus();
  if (mode === "speech") level = 0.03;
  if (mode === "keep") fireEvent.click(screen.getByTestId("speak.keep_recording"));
  await advanceSafety(5000);
  expect(selected).not.toHaveBeenCalled();
  if (mode === "empty") {
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_nothing_heard");
    expect(screen.getByTestId("speak.test_microphone")).toHaveTextContent("task.adjust");
    expect(screen.getByTestId("speak.try_again")).toHaveTextContent("review.record_again");
    expect(localStorage.getItem(key)).toBeNull();
  } else {
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByTestId("record.area")).toHaveFocus();
    level = 0;
    await advanceSafety(15000);
    expect(selected).toHaveBeenCalledOnce();
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("task.silence_stop");
  }
});

it.each([
  { pauses: [2_000], late: false },
  { pauses: [10_000], late: false },
  { pauses: [2_000, 10_000], late: false },
  { pauses: [10_000], late: true },
  { pauses: [60_000], late: true },
])("keeps the encoded endpoint over $pauses ms with late chunk: $late", async ({ pauses, late }) => {
  build.v5 = true;
  const recorders = safetyCapture(() => 0.03), selected = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(8_500); // Cue at 1.5 s, last encoded chunk at 8 s.
  const recorder = recorders[0];
  recorder.emit = vi.fn(); // No further audio on resume or flush.
  for (const ms of pauses) {
    fireEvent.click(screen.getByTestId("record.discard"));
    await advanceSafety(1_000);
    if (late) recorder.ondataavailable?.({ data: new Blob(["final pre-pause audio"]) });
    await advanceSafety(ms - 1_000);
    if (ms < 60_000) {
      fireEvent.click(screen.getByTestId("record.resume"));
      await advanceSafety(500);
    }
  }
  await advanceSafety(6_000);
  expect(selected).toHaveBeenCalledOnce();
  expect(vi.mocked(capture.trimRecordedTake).mock.calls[0][1]).toBe(late ? 7 : 6.5);
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent(
    pauses[0] === 60_000 ? "task.pause_timeout" : "task.interrupted_take");
});

it.each([
  { pause: false, requested: false }, { pause: true, requested: false }, { pause: true, requested: true },
])("allows one last encoded slice after a gap (pause=$pause, requestData=$requested)", async ({ pause, requested }) => {
  build.v5 = true;
  const recorders = safetyCapture(() => 0.03), selected = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(8_500); // Last delivery at 8 s, half a second still in the encoder.
  const recorder = recorders[0];
  const flush = recorder.emit.bind(recorder), stop = recorder.stop.bind(recorder);
  recorder.emit = vi.fn();
  if (requested) recorder.requestData = flush;
  recorder.stop = () => { flush(); stop(); };
  if (pause) {
    fireEvent.click(screen.getByTestId("record.discard"));
    await advanceSafety(10_000);
    fireEvent.click(screen.getByTestId("record.resume"));
  }
  await advanceSafety(6_200);
  expect(selected).toHaveBeenCalledOnce();
  const [file, seconds] = vi.mocked(capture.trimRecordedTake).mock.calls[0];
  expect(file.size).toBe((requested ? 10 : 9) * new Blob(["encoded audio"]).size);
  expect(seconds).toBe(7.5); // 8 + one slice - 1.5 s cue, even when both callbacks flush.
});

it("ends at the pause when the recorder stops itself while paused", async () => {
  build.v5 = true;
  const recorders = safetyCapture(() => 0.03), selected = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(8_500);
  fireEvent.click(screen.getByTestId("record.discard"));
  await advanceSafety(10_000);
  await act(async () => recorders[0].stop());
  expect(selected).toHaveBeenCalledOnce();
  expect(vi.mocked(capture.trimRecordedTake).mock.calls[0][1]).toBe(7);
});

it("keeps the active endpoint if data arrives after sleep before the next meter tick", async () => {
  build.v5 = true;
  const recorders = safetyCapture(() => 0.03), selected = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(8_500);
  vi.setSystemTime(Date.now() + 60_000);
  act(() => recorders[0].emit());
  await advanceSafety(100);
  expect(recorders[0].state).toBe("recording");
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  await advanceSafety(1);
  expect(selected).toHaveBeenCalledOnce();
  expect(vi.mocked(capture.trimRecordedTake).mock.calls[0][1]).toBeCloseTo(67.1);
});

it.each(["before", "during"])("counts only active time when muted %s a pause", async when => {
  build.v5 = true;
  const recorders = safetyCapture(() => 0.03), input = microphoneWithTrack(), selected = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(6_000);
  input.track.muted = when === "before";
  await advanceSafety(300); // First muted reading at 6.1 s, then 200 ms muted.
  fireEvent.click(screen.getByTestId("record.discard"));
  input.track.muted = true;
  await advanceSafety(10_000);
  fireEvent.click(screen.getByTestId("record.resume"));
  await advanceSafety(when === "before" ? 5_700 : 5_900);
  expect(recorders[0].state).toBe("recording");
  expect(selected).not.toHaveBeenCalled();
  await advanceSafety(100);
  expect(selected).toHaveBeenCalledOnce();
});

it("keeps the silence clock when the first resumed chunk precedes the meter", async () => {
  build.v5 = true;
  const recorders = safetyCapture(() => 0);
  render(<RecorderPanel {...props} task={exercise} onFileSelected={vi.fn()} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(6_500);
  fireEvent.click(screen.getByTestId("record.discard"));
  await advanceSafety(10_000);
  fireEvent.click(screen.getByTestId("record.resume"));
  recorders[0].emit();
  await advanceSafety(5_000);
  expect(screen.getByTestId("speak.keep_recording")).toHaveFocus();
});

it.each(["resume", "discard", "timeout", "cap"])("pauses audio, both clocks and silence until %s", async mode => {
  build.v5 = true;
  const recorders = safetyCapture(() => mode === "cap" ? 0.04 : 0), selected = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(6500);
  fireEvent.click(screen.getByTestId("record.discard"));
  expect(recorders[0].state).toBe("paused");
  expect(screen.getByTestId("record.resume")).toHaveFocus();
  await advanceSafety(59000);
  expect(screen.getByRole("timer")).toHaveTextContent("0:05");
  expect(screen.queryByRole("alert")).toBeNull();
  if (mode === "discard") {
    fireEvent.click(screen.getByTestId("record.confirm"));
    await advanceSafety(1);
    expect(recorders[0].state).toBe("inactive");
    expect(selected).not.toHaveBeenCalled();
    return;
  }
  if (mode === "timeout") {
    await advanceSafety(1000);
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("task.pause_timeout");
  } else {
    fireEvent.click(screen.getByTestId("record.resume"));
    expect(recorders[0].state).toBe("recording");
    await advanceSafety(mode === "cap" ? 293500 : 10000);
  }
  expect(selected).toHaveBeenCalledOnce();
  expect(selected.mock.calls[0][1]).toBe(mode === "cap" ? 298.5 : mode === "resume" ? 15 : 5);
});

it.each(["clear", "quiet", "clipped", "no speech", "public"])("a %s take only invalidates a bad v5 check", async condition => {
  build.v5 = condition !== "public";
  const key = "vostavo.inline-microphone-check.v1";
  localStorage.setItem(key, "remembered");
  safetyCapture(() => condition === "clipped" ? 1 : condition === "quiet" || !build.v5 ? 0.003 : 0.04);
  const selected = vi.fn();
  vi.mocked(capture.trimRecordedTake).mockImplementationOnce(async (file, duration) =>
    ({ file, duration, hasSignal: true, hasSpeech: condition !== "no speech" }));
  render(<RecorderPanel {...props} onFileSelected={selected} maxSeconds={5} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(7000);
  expect(selected).toHaveBeenCalledTimes(condition === "no speech" ? 0 : 1);
  expect(localStorage.getItem(key)).toBe(["clear", "public"].includes(condition) ? "remembered" : null);
  localStorage.removeItem(key);
});

it("reports no sound when automatic recording receives no data", async () => {
  const instances = safetyCapture(() => 0.02);
  const status = vi.fn(), result = vi.fn();
  render(<RecorderPanel {...props} automatic={{ deviceId: "", at: Date.now() }}
    onAutomatic={result} onMicrophoneStatusChange={status} onFileSelected={vi.fn()} />);
  await advanceSafety(100);
  vi.spyOn(instances[0], "emit").mockImplementation(() => {});
  await advanceSafety(6000);
  expect(result).toHaveBeenCalledWith("problem");
  expect(status).toHaveBeenCalledWith("silent");
  expect(instances[0].state).toBe("inactive");
});

it.each([true, false])("rechecks a changed input only once (remembered %s)", async remembered => {
  const instances = safetyCapture(() => 0.02);
  const result = vi.fn();
  render(<RecorderPanel {...props} automatic={{ deviceId: "unplugged", remembered, at: Date.now() }}
    onAutomatic={result} onFileSelected={vi.fn()} />);
  await advanceSafety(2000);
  expect(result).toHaveBeenCalledWith(remembered ? "recheck" : "problem");
  expect(instances).toHaveLength(0);
});

it.each(["opening", "warm-up", "countdown"].flatMap(phase =>
  ["same", "added", "hidden", "removed", "moved"].map(change => ({ phase, change }))))(
  "checks the actual input on devicechange during $phase ($change)", async ({ phase, change }) => {
    safetyCapture(() => 0.02);
    const started = vi.fn(), count = vi.fn(), result = vi.fn();
    let groupId = "group";
    const track = { stop: vi.fn(), getSettings: () => ({ deviceId: "mic", groupId }) };
    const ids = change === "removed" ? ["other"] : change === "hidden" ? [""] : change === "added" ? ["mic", "other"] : ["mic"];
    const devices = Object.assign(new EventTarget(), {
      enumerateDevices: vi.fn(async () => ids.map(deviceId => ({ kind: "audioinput", deviceId }))),
      getUserMedia: vi.fn(async () => {
        if (phase === "opening") devices.dispatchEvent(new Event("devicechange"));
        return { getTracks: () => [track] };
      }),
    });
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: devices });
    render(<RecorderPanel {...props} automatic={{ deviceId: "mic", groupId: "group", at: Date.now() }}
      onAutomatic={result} onCountdown={count} onRecordingStarted={started} onFileSelected={vi.fn()} />);
    await advanceSafety(phase === "countdown" ? 2000 : 100);
    expect(devices.getUserMedia).toHaveBeenCalledOnce();
    expect(count.mock.calls.length > 0).toBe(phase === "countdown");
    if (change === "moved") groupId = "other";
    if (phase !== "opening") devices.dispatchEvent(new Event("devicechange"));
    await advanceSafety(5000);
    const interrupted = change === "removed" || change === "moved";
    expect(result).toHaveBeenCalledWith(interrupted ? "interrupted" : null);
    expect(started).toHaveBeenCalledTimes(interrupted ? 0 : 1);
  });

it.each(["finish", "sleep", "hide", "cancel"])("counts down after encoder warm-up before the take (%s)", async action => {
  const instances = safetyCapture(() => 0.02);
  const started = vi.fn(), count = vi.fn(), selected = vi.fn(), result = vi.fn();
  const { unmount } = render(<RecorderPanel {...props} automatic={{ deviceId: "", at: Date.now() }}
    onAutomatic={result} onCountdown={count} onRecordingStarted={started} onFileSelected={selected} maxSeconds={5} />);
  await advanceSafety(2000);
  expect(count).toHaveBeenCalledWith(3);
  expect(started).not.toHaveBeenCalled();
  if (action === "hide") {
    Object.assign(window, { __VOSTAVO_OCCLUDED__: true });
    act(() => { window.dispatchEvent(new Event("vostavo:occlusionchange")); });
  }
  if (action === "cancel") unmount();
  if (action === "sleep") vi.setSystemTime(Date.now() + 60_000);
  await advanceSafety(8000);
  expect(instances).toHaveLength(1);
  if (action === "finish") {
    expect(count.mock.calls).toEqual([[3], [2], [1]]);
    expect(started).toHaveBeenCalledOnce();
    expect(selected).toHaveBeenCalledOnce();
    expect(vi.mocked(capture.trimRecordedTake).mock.calls[0][1]).toBe(5);
  } else {
    if (action !== "cancel") expect(result).toHaveBeenCalledWith("interrupted");
    expect(started).not.toHaveBeenCalled();
    expect(selected).not.toHaveBeenCalled();
  }
});

it("warns and discards a quiet take with a nonzero noise floor, with actions to retry and test the mic", async () => {
  safetyCapture(() => 0);
  vi.mocked(capture.trimRecordedTake).mockImplementationOnce(async (file, postCueSeconds) => ({
    file, duration: postCueSeconds, hasSignal: true, hasSpeech: false,
  }));
  const selected = vi.fn();
  const setup = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} onSetupMicrophone={setup} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(2_000);
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  await advanceSafety(30_000);
  expect(screen.getByTestId("speak.silence_warning")).toHaveTextContent("speak.recording_silence_warning");
  await advanceSafety(5_100);
  expect(capture.trimRecordedTake).toHaveBeenCalledOnce();
  expect(selected).not.toHaveBeenCalled();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_nothing_heard");
  fireEvent.click(screen.getByTestId("speak.test_microphone"));
  expect(setup).toHaveBeenCalledOnce();
  fireEvent.click(screen.getByTestId("speak.try_again"));
  await advanceSafety(0);
  expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(2);
});

it("keeps audible short speech bursts when the live meter never reaches its sustained threshold", async () => {
  let burstStart = 0;
  safetyCapture(() => burstStart && (Date.now() - burstStart) % 600 < 200 ? 0.02 : 0);
  const selected = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(2_000);
  burstStart = Date.now();
  await advanceSafety(35_100);
  expect(capture.trimRecordedTake).toHaveBeenCalledOnce();
  expect(selected).toHaveBeenCalledOnce();
  expect(screen.queryByTestId("speak.try_again")).not.toBeInTheDocument();
});

it("keeps speech already captured when a later silence warning expires", async () => {
  let level = 0;
  safetyCapture(() => level);
  const selected = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(2_000);
  level = 0.02;
  await advanceSafety(500);
  level = 0;
  await advanceSafety(20_000);
  expect(screen.getByTestId("speak.silence_warning")).toBeInTheDocument();
  await advanceSafety(5_000);
  expect(selected).toHaveBeenCalledOnce();
  expect(screen.queryByTestId("speak.try_again")).not.toBeInTheDocument();
});

it("keeps a take captured after the meter suspends mid-recording", async () => {
  let meterState: "running" | "suspended" = "running";
  safetyCapture(() => 0, () => meterState);
  const selected = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(32_000);
  expect(screen.getByTestId("speak.silence_warning")).toBeInTheDocument();
  meterState = "suspended";
  await advanceSafety(40_000);
  expect(screen.getByTestId("speak.record_stop")).toBeInTheDocument();
  expect(screen.queryByTestId("speak.silence_warning")).not.toBeInTheDocument();
  expect(selected).not.toHaveBeenCalled();
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  await advanceSafety(0);
  expect(selected).toHaveBeenCalledOnce();
});

it.each([false, true])("preserves setup after a paused meter leads to a silence stop (speech: %s)", async (hasSpeech) => {
  let meterState: "running" | "suspended" = "running";
  safetyCapture(() => 0, () => meterState);
  vi.mocked(capture.trimRecordedTake).mockImplementationOnce(async (file, postCueSeconds) => ({
    file, duration: postCueSeconds, hasSignal: hasSpeech, hasSpeech,
  }));
  const selected = vi.fn();
  const status = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} onMicrophoneStatusChange={status} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(2_000);
  meterState = "suspended";
  await advanceSafety(1_000);
  meterState = "running";
  await advanceSafety(36_000);
  expect(capture.trimRecordedTake).toHaveBeenCalledOnce();
  expect(status).not.toHaveBeenCalled();
  if (hasSpeech) {
    expect(selected).toHaveBeenCalledOnce();
  } else {
    expect(selected).not.toHaveBeenCalled();
    expect(screen.getByTestId("speak.try_again")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("speak.try_again"));
    await advanceSafety(0);
    expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(2);
  }
});

it("lets the learner keep recording through a silence warning", async () => {
  safetyCapture(() => 0);
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(32_000);
  fireEvent.click(screen.getByTestId("speak.keep_recording"));
  await advanceSafety(5_000);
  expect(screen.getByTestId("speak.record_stop")).toBeInTheDocument();
  expect(screen.queryByTestId("speak.silence_warning")).not.toBeInTheDocument();
  await advanceSafety(25_000);
  expect(screen.getByTestId("speak.silence_warning")).toBeInTheDocument();
});

it("stops at the post-cue part limit and keeps a spoken take", async () => {
  safetyCapture(() => 0.02);
  const selected = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} maxSeconds={5} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(6_500);
  expect(selected).toHaveBeenCalledOnce();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_part_limit_reached");
});

it("gives a rehearsal part its full time after permission and warm-up", async () => {
  safetyCapture(() => 0.02);
  vi.mocked(navigator.mediaDevices.getUserMedia).mockImplementationOnce(() => new Promise(resolve => {
    window.setTimeout(() => resolve({ getTracks: () => [{ stop: vi.fn() }] } as unknown as MediaStream), 2_000);
  }));
  const selected = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} maxSeconds={5} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(2_000);
  await advanceSafety(1_500);
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  await advanceSafety(4_900);
  expect(screen.getByTestId("speak.record_stop")).toBeInTheDocument();
  expect(selected).not.toHaveBeenCalled();
  await advanceSafety(100);
  expect(selected).toHaveBeenCalledOnce();
  expect(selected.mock.calls[0][1]).toBe(5);
  expect(vi.mocked(capture.trimRecordedTake).mock.calls[0][4]).toBe(5);
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_part_limit_reached");
});

it("keeps all 180 rehearsal seconds after an empty retry and 10-second warm-up", async () => {
  safetyCapture(() => 0.02);
  let attempts = 0;
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    private attempt = 0;
    start() {
      this.state = "recording";
      this.attempt = ++attempts;
      if (this.attempt === 2) {
        window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["first frames"]) }), 5_400);
        window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["live frames"]) }), 10_000);
      }
    }
    requestData() { /* The first attempt has no bytes; the second has timed frames. */ }
    stop() {
      this.state = "inactive";
      if (this.attempt === 2) {
        this.ondataavailable?.({ data: new Blob(["tail"]) });
        this.onstop?.();
      }
    }
  });
  vi.mocked(capture.trimRecordedTake).mockImplementationOnce(async (file, postCueSeconds, _cueGuardSeconds, _fadeInSeconds, maxDurationSeconds) => ({
    file, duration: Math.min(postCueSeconds, maxDurationSeconds ?? Infinity), hasSignal: true, hasSpeech: true,
  }));
  const selected = vi.fn();
  const started = vi.fn();
  render(<RecorderPanel {...props} microphoneVoiceProcessing onFileSelected={selected} onRecordingStarted={started} maxSeconds={180} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(5_500);
  expect(attempts).toBe(2);
  expect(started).not.toHaveBeenCalled();
  await advanceSafety(9_999);
  expect(started).not.toHaveBeenCalled();
  await advanceSafety(1);
  expect(started).toHaveBeenCalledOnce();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  await advanceSafety(179_900);
  expect(screen.getByTestId("speak.record_stop")).toBeInTheDocument();
  expect(selected).not.toHaveBeenCalled();
  await advanceSafety(100);
  expect(selected).toHaveBeenCalledOnce();
  expect(selected.mock.calls[0][1]).toBe(180);
  expect(vi.mocked(capture.trimRecordedTake).mock.calls[0][4]).toBe(180);
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_part_limit_reached");
});

it("keeps the five-minute safety cap before the cue", async () => {
  const instances = safetyCapture(() => 0);
  const selected = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} maxSeconds={1} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  vi.setSystemTime(400_000);
  await act(async () => { instances[0].emit(); await Promise.resolve(); });
  expect(selected).not.toHaveBeenCalled();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_nothing_heard");
});

it("enforces the wall-clock cap on encoded data when intervals are throttled", async () => {
  const instances = safetyCapture(() => 0.02);
  const selected = vi.fn();
  vi.mocked(capture.trimRecordedTake).mockImplementationOnce(async (file, postCueSeconds, _cueGuardSeconds, _fadeInSeconds, maxDurationSeconds) => ({
    file, duration: Math.min(postCueSeconds, maxDurationSeconds ?? Infinity), hasSignal: true, hasSpeech: true,
  }));
  render(<RecorderPanel {...props} onFileSelected={selected} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(2_000);
  vi.setSystemTime(401_000);
  await act(async () => { instances[0].emit(); await Promise.resolve(); });
  const [, postCueSeconds, , , maxDurationSeconds] = vi.mocked(capture.trimRecordedTake).mock.calls[0];
  expect(postCueSeconds).toBeGreaterThan(maxDurationSeconds!);
  expect(maxDurationSeconds).toBeGreaterThan(0);
  expect(maxDurationSeconds).toBeLessThan(300);
  expect(selected).toHaveBeenCalledOnce();
  expect(selected.mock.calls[0][1]).toBeLessThanOrEqual(maxDurationSeconds!);
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_limit_reached");
});

it("rejects a final recorder chunk that crosses the byte cap before decoding", async () => {
  safetyCapture(() => 0.02);
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() { this.state = "recording"; this.ondataavailable?.({ data: new Blob(["first audio"]) }); }
    requestData() { /* Final data arrives in the stop event. */ }
    stop() {
      this.state = "inactive";
      window.setTimeout(() => {
        const tail = new Blob(["tail"]);
        Object.defineProperty(tail, "size", { value: 32 * 1024 * 1024 });
        this.ondataavailable?.({ data: tail });
        this.onstop?.();
      }, 0);
    }
  });
  const selected = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await advanceSafety(2_000);
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  await advanceSafety(0);
  expect(capture.trimRecordedTake).not.toHaveBeenCalled();
  expect(selected).not.toHaveBeenCalled();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_too_large");
});
it("unlocks the retained preview and permits another capture after a hung graph close", async () => {
  vi.useFakeTimers();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  const close = vi.fn(() => new Promise<void>(() => undefined));
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = close;
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  microphone();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() { this.state = "recording"; this.ondataavailable?.({ data: new Blob(["first audio"]) }); }
    requestData() { this.ondataavailable?.({ data: new Blob(["tail"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  });
  render(<RecorderPanel {...props} previewUrl="blob:retained" onFileSelected={vi.fn()} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(100); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  await act(async () => { await Promise.resolve(); });
  expect(close).toHaveBeenCalledOnce();
  const player = document.querySelector("audio") as HTMLAudioElement;
  await act(async () => { await vi.advanceTimersByTimeAsync(7_999); });
  expect(player).not.toHaveAttribute("controls");
  await act(async () => { await vi.advanceTimersByTimeAsync(1); });
  await act(async () => { await vi.advanceTimersByTimeAsync(1); });
  expect(player).toHaveAttribute("controls");
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(2);
});
it("waits for native replacement confirmation before switching input modes", async () => {
  let finish: (approved: boolean) => void = () => undefined;
  const onMode = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onInputModeChange={onMode}
    onBeforeReplace={() => new Promise(resolve => { finish = resolve; })} />);
  fireEvent.click(screen.getByTestId("speak.input_mode_upload"));
  expect(onMode).not.toHaveBeenCalled();
  await act(async () => finish(false));
  expect(onMode).not.toHaveBeenCalled();
  fireEvent.click(screen.getByTestId("speak.input_mode_upload"));
  await act(async () => finish(true));
  expect(onMode).toHaveBeenCalledWith("upload");
});
it("resumes the meter in the Record gesture before an asynchronous confirmation", async () => {
  const resume = vi.fn().mockResolvedValue(undefined);
  const close = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("AudioContext", class { resume = resume; close = close; });
  microphone();
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  let finish: (allowed: boolean) => void = () => undefined;
  render(<RecorderPanel {...props} onFileSelected={vi.fn()}
    onBeforeReplace={() => new Promise(resolve => { finish = resolve; })} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  fireEvent.click(screen.getByTestId("speak.record_start"));
  expect(resume).toHaveBeenCalledOnce();
  expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
  await act(async () => finish(false));
  expect(close).toHaveBeenCalledOnce();
  expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
});
it("waits for the voice-processing audio graph before starting its recorder", async () => {
  let resume!: () => void;
  const resumed = new Promise<void>(resolve => { resume = resolve; });
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn(() => resumed); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: vi.fn() }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  microphone();
  const started = vi.fn();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    start() { this.state = "recording"; started(); }
    stop() { this.state = "inactive"; }
  });
  render(<RecorderPanel {...props} microphoneVoiceProcessing onFileSelected={vi.fn()} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledOnce();
  expect(started).not.toHaveBeenCalled();
  await act(async () => resume());
  expect(started).toHaveBeenCalledOnce();
});
it.each(["resolves", "times out"] as const)("keeps a new take when a cancelled graph resume %s", async outcome => {
  vi.useFakeTimers();
  let resolveFirst!: () => void;
  const firstResume = new Promise<void>(resolve => { resolveFirst = resolve; });
  const closes: ReturnType<typeof vi.fn>[] = [];
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    private id = closes.length;
    close = vi.fn().mockResolvedValue(undefined);
    constructor() { closes.push(this.close); }
    resume = vi.fn(() => this.id === 0 ? firstResume : Promise.resolve());
    createAnalyser() { return { ...node(), fftSize: 2048,
      getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  const firstTrack = { stop: vi.fn(), readyState: "live", muted: false };
  const secondTrack = { stop: vi.fn(), readyState: "live", muted: false };
  const getUserMedia = vi.fn()
    .mockResolvedValueOnce({ getTracks: () => [firstTrack], getAudioTracks: () => [firstTrack] })
    .mockResolvedValueOnce({ getTracks: () => [secondTrack], getAudioTracks: () => [secondTrack] });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
  const started = vi.fn();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    start() {
      this.state = "recording"; started();
      window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["audio"]) }), 100);
    }
    stop() { this.state = "inactive"; }
  });
  const onMode = vi.fn();
  const selected = vi.fn();
  const { rerender } = render(<RecorderPanel {...props} onInputModeChange={onMode} onFileSelected={selected} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  expect(started).not.toHaveBeenCalled();
  fireEvent.click(screen.getByTestId("speak.input_mode_upload"));
  rerender(<RecorderPanel {...props} inputMode="upload" onInputModeChange={onMode} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.input_mode_record"));
  rerender(<RecorderPanel {...props} onInputModeChange={onMode} onFileSelected={selected} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(100); });
  expect(getUserMedia).toHaveBeenCalledTimes(2);
  expect(started).toHaveBeenCalledOnce();
  await act(async () => { await vi.advanceTimersByTimeAsync(1_400); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  if (outcome === "resolves") await act(async () => resolveFirst());
  else await act(async () => { await vi.advanceTimersByTimeAsync(8_000); });
  expect(firstTrack.stop).toHaveBeenCalledOnce();
  expect(secondTrack.stop).not.toHaveBeenCalled();
  expect(closes[1]).not.toHaveBeenCalled();
  expect(screen.getByTestId("speak.record_stop")).toBeInTheDocument();
});
it("retries a stalled audio graph once before showing the recording cue", async () => {
  vi.useFakeTimers();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  let contexts = 0;
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn(() => ++contexts === 1 ? new Promise<void>(() => undefined) : Promise.resolve());
    close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048,
      getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  microphone();
  const started = vi.fn();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    start() {
      this.state = "recording"; started();
      window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["audio"]) }), 100);
    }
    stop() { this.state = "inactive"; }
  });
  const onRecordingStarted = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onRecordingStarted={onRecordingStarted} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  expect(started).not.toHaveBeenCalled();
  await act(async () => { await vi.advanceTimersByTimeAsync(8_000); });
  expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(2);
  expect(started).toHaveBeenCalledOnce();
  expect(onRecordingStarted).not.toHaveBeenCalled();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
  await act(async () => { await vi.advanceTimersByTimeAsync(1_500); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  expect(onRecordingStarted).toHaveBeenCalledOnce();
});
it("does not request the microphone after switching to Upload during preparation", async () => {
  const close = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("AudioContext", class { resume = vi.fn().mockResolvedValue(undefined); close = close; });
  microphone();
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  let finish: (prepared: boolean) => void = () => undefined;
  const onMode = vi.fn();
  const { rerender } = render(<RecorderPanel {...props} onFileSelected={vi.fn()} onInputModeChange={onMode}
    onPrepareRecording={() => new Promise(resolve => { finish = resolve; })} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  fireEvent.click(screen.getByTestId("speak.input_mode_upload"));
  expect(onMode).toHaveBeenCalledWith("upload");
  rerender(<RecorderPanel {...props} inputMode="upload" onFileSelected={vi.fn()} onInputModeChange={onMode} />);
  await act(async () => finish(true));
  expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
  expect(close).toHaveBeenCalledOnce();
});
it("does not request the microphone after switching to Upload during native confirmation", async () => {
  const close = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("AudioContext", class { resume = vi.fn().mockResolvedValue(undefined); close = close; });
  microphone();
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  let finish: (allowed: boolean) => void = () => undefined;
  const beforeReplace = vi.fn().mockImplementationOnce(() => new Promise(resolve => { finish = resolve; })).mockReturnValue(true);
  const onMode = vi.fn();
  const { rerender } = render(<RecorderPanel {...props} onFileSelected={vi.fn()} onInputModeChange={onMode}
    onBeforeReplace={beforeReplace} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  fireEvent.click(screen.getByTestId("speak.input_mode_upload"));
  expect(onMode).toHaveBeenCalledWith("upload");
  rerender(<RecorderPanel {...props} inputMode="upload" onFileSelected={vi.fn()} onInputModeChange={onMode} />);
  await act(async () => finish(true));
  expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
  expect(close).toHaveBeenCalledOnce();
});
it.each(["cancel", "dialog throws", "prepare false", "prepare throws", "locked", "upload", "unconfirmed",
  "locked during dialog", "superseded", "unmounted"])("ends an automatic start safely: %s", async reason => {
  vi.useFakeTimers();
  microphone();
  const close = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("AudioContext", class { resume = vi.fn().mockResolvedValue(undefined); close = close; });
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  const result = vi.fn();
  const automatic = { deviceId: "mic", at: Date.now() };
  let release!: (allowed: boolean) => void;
  const pending = ["locked during dialog", "superseded", "unmounted"].includes(reason);
  const panel = <RecorderPanel {...props} previewUrl="blob:original" onFileSelected={vi.fn()}
    automatic={automatic} onAutomatic={result} takeChangesDisabled={reason === "locked"}
    inputMode={reason === "upload" ? "upload" : "record"} microphoneSetupPassed={reason !== "unconfirmed"}
    onBeforeReplace={() => {
      if (reason === "dialog throws") throw Error("dialog");
      return pending ? new Promise<boolean>(resolve => { release = resolve; }) : reason !== "cancel";
    }}
    onPrepareRecording={async () => {
      if (reason === "prepare throws") throw Error("preparation");
      return reason !== "prepare false";
    }} />;
  const { rerender, unmount } = render(panel);
  await advanceSafety(1);
  if (pending) {
    // Changing a parent callback must not supersede the current confirmation.
    rerender(<RecorderPanel {...panel.props} onFileSelected={vi.fn()} />);
    await advanceSafety(1);
    expect(close).not.toHaveBeenCalled();
    if (reason === "unmounted") unmount();
    else rerender(<RecorderPanel {...panel.props} automatic={reason === "superseded" ? undefined : automatic}
      takeChangesDisabled={reason === "locked during dialog"} />);
    await act(async () => release(true));
  }
  expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
  if (!["locked", "upload", "unconfirmed"].includes(reason)) expect(close).toHaveBeenCalledOnce();
  if (reason === "superseded" || reason === "unmounted") expect(result).not.toHaveBeenCalled();
  else expect(result.mock.calls).toEqual([[null]]);
  if (reason.startsWith("prepare")) expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_failed");
});

it("cancels a pending capture when result handoff locks take changes", async () => {
  const close = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("AudioContext", class { resume = vi.fn().mockResolvedValue(undefined); close = close; });
  microphone();
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  let finish: (allowed: boolean) => void = () => undefined;
  const beforeReplace = () => new Promise<boolean>(resolve => { finish = resolve; });
  const selected = vi.fn();
  const { rerender } = render(<RecorderPanel {...props} previewUrl="blob:retained" onFileSelected={selected} onBeforeReplace={beforeReplace} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  rerender(<RecorderPanel {...props} previewUrl="blob:retained" onFileSelected={selected}
    onBeforeReplace={beforeReplace} takeChangesDisabled />);
  await act(async () => finish(true));
  expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
  expect(screen.getByTestId("speak.record_start")).toBeDisabled();
  expect(close).toHaveBeenCalledOnce();
});
it("does not request the microphone after unmounting during preparation", async () => {
  const close = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("AudioContext", class { resume = vi.fn().mockResolvedValue(undefined); close = close; });
  microphone();
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  let finish: (prepared: boolean) => void = () => undefined;
  const { unmount } = render(<RecorderPanel {...props} onFileSelected={vi.fn()}
    onPrepareRecording={() => new Promise(resolve => { finish = resolve; })} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  unmount();
  await act(async () => finish(true));
  expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
  expect(close).toHaveBeenCalledOnce();
});
it("does not report silence when the meter remains suspended after confirmation", async () => {
  const status = vi.fn();
  const selected = vi.fn();
  let meterState: "suspended" | "running" = "suspended";
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    get state() { return meterState; } destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  microphone();
  class FakeRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    onstop?: () => void; ondataavailable?: (event: { data: Blob }) => void;
    start() {
      this.state = "recording";
      window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["first audio"]) }), 1_000);
      window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["second audio"]) }), 2_000);
    }
    requestData() { this.ondataavailable?.({ data: new Blob(["audio"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  }
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  vi.useFakeTimers();
  render(<RecorderPanel {...props} microphoneVoiceProcessing onFileSelected={selected} onMicrophoneStatusChange={status}
    onBeforeReplace={() => Promise.resolve(true)} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  expect(screen.getByTestId("speak.record_stop")).toBeEnabled();
  await act(async () => { await vi.advanceTimersByTimeAsync(3_999); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
  await act(async () => { await vi.advanceTimersByTimeAsync(1); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  await act(async () => { await vi.advanceTimersByTimeAsync(40_000); });
  expect(screen.getByTestId("speak.signal_warning")).toHaveTextContent("speak.meter_unavailable");
  expect(screen.getByTestId("speak.record_stop")).toBeInTheDocument();
  expect(screen.queryByTestId("speak.silence_warning")).not.toBeInTheDocument();
  expect(selected).not.toHaveBeenCalled();
  expect(status).not.toHaveBeenCalledWith("silent");
  meterState = "running";
  await act(async () => { await vi.advanceTimersByTimeAsync(29_000); });
  expect(screen.queryByTestId("speak.silence_warning")).not.toBeInTheDocument();
  await act(async () => { await vi.advanceTimersByTimeAsync(2_000); });
  expect(screen.getByTestId("speak.silence_warning")).toBeInTheDocument();
  await act(async () => { await vi.advanceTimersByTimeAsync(5_100); });
  expect(selected).toHaveBeenCalledOnce();
  expect(screen.queryByTestId("speak.try_again")).not.toBeInTheDocument();
});
it("times out an unanswered microphone request and stops a late grant", async () => {
  vi.useFakeTimers();
  let grant!: (stream: MediaStream) => void;
  const stop = vi.fn();
  const getUserMedia = vi.fn(() => new Promise<MediaStream>(resolve => { grant = resolve; }));
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
  const close = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("AudioContext", class { resume = vi.fn().mockResolvedValue(undefined); close = close; });
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  const status = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onMicrophoneStatusChange={status} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(8_000); });
  expect(status).toHaveBeenLastCalledWith("timeout");
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_permission_timeout");
  expect(close).toHaveBeenCalledOnce();
  await act(async () => grant({ getTracks: () => [{ stop }] } as unknown as MediaStream));
  expect(stop).toHaveBeenCalledOnce();
});

it("keeps the replacement deadline when an abandoned microphone request rejects", async () => {
  vi.useFakeTimers();
  const rejectRequests: Array<(reason: Error) => void> = [];
  const getUserMedia = vi.fn(() => new Promise<MediaStream>((_, reject) => { rejectRequests.push(reject); }));
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
  vi.stubGlobal("AudioContext", class { resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined); });
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  const onMode = vi.fn();
  const status = vi.fn();
  const panel = { ...props, onInputModeChange: onMode, onFileSelected: vi.fn(), onMicrophoneStatusChange: status };
  const { rerender } = render(<RecorderPanel {...panel} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  expect(getUserMedia).toHaveBeenCalledOnce();
  fireEvent.click(screen.getByTestId("speak.input_mode_upload"));
  rerender(<RecorderPanel {...panel} inputMode="upload" />);
  fireEvent.click(screen.getByTestId("speak.input_mode_record"));
  rerender(<RecorderPanel {...panel} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  expect(getUserMedia).toHaveBeenCalledTimes(2);
  await act(async () => rejectRequests[0](new DOMException("cancelled", "NotAllowedError")));
  await act(async () => { await vi.advanceTimersByTimeAsync(8_000); });
  expect(status).toHaveBeenLastCalledWith("timeout");
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_permission_timeout");
});

it("keeps a pending recording request alive while covered and resumes on reveal", async () => {
  vi.useFakeTimers();
  let grant!: (stream: MediaStream) => void;
  const { track } = microphoneWithTrack();
  const getUserMedia = vi.fn(() => new Promise<MediaStream>(resolve => { grant = resolve; }));
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
  liveMeter();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    start() { this.state = "recording"; }
    stop() { this.state = "inactive"; }
  });
  const status = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onMicrophoneStatusChange={status} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => {
    (window as Window & { __VOSTAVO_OCCLUDED__?: boolean }).__VOSTAVO_OCCLUDED__ = true;
    window.dispatchEvent(new Event("vostavo:occlusionchange"));
  });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_window_covered");
  await act(async () => { await vi.advanceTimersByTimeAsync(20_000); });
  expect(status).not.toHaveBeenCalledWith("timeout");
  await act(async () => {
    (window as Window & { __VOSTAVO_OCCLUDED__?: boolean }).__VOSTAVO_OCCLUDED__ = false;
    window.dispatchEvent(new Event("vostavo:occlusionchange"));
    grant({ getTracks: () => [track], getAudioTracks: () => [track] } as unknown as MediaStream);
  });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
  expect(getUserMedia).toHaveBeenCalledOnce();
});

it("waits for the previous recording graph to close before reacquiring the mic", async () => {
  vi.useFakeTimers();
  const decoded = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(35);
  let finishClose!: () => void;
  const close = vi.fn().mockImplementationOnce(() => new Promise<void>(resolve => { finishClose = resolve; }))
    .mockResolvedValue(undefined);
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = close;
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  const stop = vi.fn();
  const track = { stop, readyState: "live", muted: false, addEventListener: vi.fn(), removeEventListener: vi.fn() };
  const getUserMedia = vi.fn().mockImplementation(async () => ({ getTracks: () => [track], getAudioTracks: () => [track] }));
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["audio"]) }), 100); }
    requestData() { this.ondataavailable?.({ data: new Blob(["tail"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  });
  try {
    render(<RecorderPanel {...props} onFileSelected={vi.fn()} />);
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(100); });
    fireEvent.click(screen.getByTestId("speak.record_stop"));
    await act(async () => { await Promise.resolve(); });
    expect(close).toHaveBeenCalledOnce();
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    expect(getUserMedia).toHaveBeenCalledOnce();
    await act(async () => finishClose());
    expect(getUserMedia).toHaveBeenCalledTimes(2);
    expect(stop).toHaveBeenCalledOnce();
  } finally { decoded.mockRestore(); }
});

it("releases recording graph nodes and tracks over repeated takes", async () => {
  vi.useFakeTimers();
  const decoded = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(35);
  const disconnect = vi.fn();
  const close = vi.fn().mockResolvedValue(undefined);
  const stop = vi.fn();
  const track = { stop, readyState: "live", muted: false, addEventListener: vi.fn(), removeEventListener: vi.fn() };
  const getUserMedia = vi.fn().mockImplementation(async () => ({ getTracks: () => [track], getAudioTracks: () => [track] }));
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
  const node = () => ({ connect: vi.fn(), disconnect });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = close;
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() { this.state = "recording"; this.ondataavailable?.({ data: new Blob(["audio"]) }); }
    requestData() { this.ondataavailable?.({ data: new Blob(["tail"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  });
  const selected = vi.fn();
  try {
    render(<RecorderPanel {...props} onFileSelected={selected} />);
    for (let cycle = 0; cycle < 12; cycle += 1) {
      await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
      await act(async () => { await vi.advanceTimersByTimeAsync(100); });
      expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
      fireEvent.click(screen.getByTestId("speak.record_stop"));
      await act(async () => { await Promise.resolve(); });
    }
    expect(selected).toHaveBeenCalledTimes(12);
    expect(getUserMedia).toHaveBeenCalledTimes(12);
    expect(stop).toHaveBeenCalledTimes(12);
    expect(close).toHaveBeenCalledTimes(12);
    expect(disconnect).toHaveBeenCalledTimes(36);
    expect(track.removeEventListener).toHaveBeenCalledTimes(12);
  } finally { decoded.mockRestore(); }
});
it("clears the no-signal-still-running warning when Stop is pressed", async () => {
  vi.useFakeTimers();
  const decoded = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(35);
  let amplitude = 0.04;
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048,
      getFloatTimeDomainData: (samples: Float32Array) => samples.fill(amplitude) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  microphone();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    onstop?: () => void;
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["audio"]) }), 100); }
    requestData() { /* The first chunk is already available. */ }
    stop() {
      this.state = "inactive";
      window.setTimeout(() => {
        this.ondataavailable?.({ data: new Blob(["tail"]) });
        this.onstop?.();
      }, 500);
    }
  });
  const selected = vi.fn();
  try {
    render(<RecorderPanel {...props} onFileSelected={selected} />);
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(1_500); });
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
    amplitude = 0;
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000); });
    expect(screen.getByTestId("speak.signal_warning")).toHaveTextContent("speak.recording_silent_warning");
    fireEvent.click(screen.getByTestId("speak.record_stop"));
    await act(async () => { await vi.advanceTimersByTimeAsync(400); });
    expect(screen.queryByTestId("speak.signal_warning")).not.toBeInTheDocument();
    expect(selected).not.toHaveBeenCalled();
    await act(async () => { await vi.advanceTimersByTimeAsync(100); });
    expect(selected).toHaveBeenCalledOnce();
    expect((selected.mock.calls[0][0] as File).size).toBe(9); // first chunk plus terminal chunk
  } finally { decoded.mockRestore(); }
});
function microphone() {
  const stop = vi.fn();
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop }] }) } });
  return stop;
}
function liveMeter() {
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
}
function microphoneWithTrack() {
  const ended = new Set<() => void>();
  const track = {
    muted: false, readyState: "live", stop: vi.fn(),
    addEventListener: (_name: string, callback: () => void) => ended.add(callback),
    removeEventListener: (_name: string, callback: () => void) => ended.delete(callback),
  };
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
    getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [track], getAudioTracks: () => [track] }),
  } });
  return { track, end: () => { track.readyState = "ended"; ended.forEach(callback => callback()); } };
}
it("keeps the previous take when Stop cancels warm-up with encoded startup bytes", async () => {
  vi.useFakeTimers();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  microphone();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["startup silence"]) }), 100); }
    requestData() { this.ondataavailable?.({ data: new Blob(["tail"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  });
  const selected = vi.fn();
  const started = vi.fn();
  render(<RecorderPanel {...props} canRemove previewUrl="blob:previous" takeSeconds={42} goalSeconds={90}
    onFileSelected={selected} onRecordingStarted={started} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(100); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  await act(async () => { await Promise.resolve(); });
  expect(selected).not.toHaveBeenCalled();
  expect(started).not.toHaveBeenCalled();
  expect(document.querySelector("audio")).toHaveAttribute("src", "blob:previous");
  expect(screen.getByRole("timer", { name: "speak.timer_label" })).toHaveTextContent("0:42");
});
it("keeps undecodable task audio only for a deliberate local copy", async () => {
  build.v5 = true;
  safetyCapture(() => 0.03);
  vi.mocked(capture.trimRecordedTake).mockRejectedValueOnce(new Error("Unsupported codec"));
  const selected = vi.fn(), copyOnly = vi.fn();
  render(<RecorderPanel {...props} task={exercise} onFileSelected={selected} onCopyOnly={copyOnly} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await advanceSafety(2000);
  await act(async () => screen.getByTestId("speak.record_stop").click());
  expect(selected).not.toHaveBeenCalled();
  expect(copyOnly).toHaveBeenCalledOnce();
  expect(copyOnly.mock.calls[0][0].size).toBeGreaterThan(0);
});

it("keeps the previous take when post-cue audio cannot be trimmed", async () => {
  vi.useFakeTimers();
  microphone();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["frames"]) }), 100); }
    requestData() { this.ondataavailable?.({ data: new Blob(["more frames"]) }); }
    stop() { this.state = "inactive"; this.ondataavailable?.({ data: new Blob(["answer"]) }); this.onstop?.(); }
  });
  vi.mocked(capture.trimRecordedTake).mockRejectedValueOnce(new Error("Unsupported codec"));
  const selected = vi.fn();
  render(<RecorderPanel {...props} previewUrl="blob:previous" canRemove takeSeconds={42} goalSeconds={90} onFileSelected={selected} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(1_500); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  await act(async () => { await Promise.resolve(); });
  expect(selected).not.toHaveBeenCalled();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_trim_failed");
  expect(document.querySelector("audio")).toHaveAttribute("src", "blob:previous");
  expect(screen.getByRole("timer", { name: "speak.timer_label" })).toHaveTextContent("0:42");
});
it("releases the acquired microphone if constructing MediaRecorder fails", async () => {
  const stop = microphone();
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } constructor() { throw new DOMException("Unsupported", "NotSupportedError"); } });
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await waitFor(() => expect(stop).toHaveBeenCalledOnce());
});
it("does not present a recorder error's partial chunks as a saved answer", async () => {
  const stop = microphone(); const selected = vi.fn();
  let recorder: FakeRecorder;
  class FakeRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    onerror?: (event: object) => void; onstop?: () => void; ondataavailable?: (event: { data: Blob }) => void;
    constructor() { recorder = this; }
    start() { this.state = "recording"; }
    stop() { this.state = "inactive"; this.onstop?.(); }
  }
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  render(<RecorderPanel {...props} onFileSelected={selected} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await screen.findByTestId("speak.record_stop");
  act(() => { recorder.onerror?.({}); recorder.ondataavailable?.({ data: new Blob(["partial"]) }); recorder.stop(); });
  expect(stop).toHaveBeenCalled();
  expect(selected.mock.calls.some(([file]) => file instanceof File)).toBe(false);
  expect(screen.getByTestId("speak.recording_visualizer").getAttribute("data-recording-state")).toBe("error");
});

it("shows a microphone error over a previously saved status", async () => {
  const started = vi.fn();
  Object.defineProperty(navigator, "mediaDevices", { configurable: true,
    value: { getUserMedia: vi.fn().mockRejectedValue(new DOMException("denied", "NotAllowedError")) } });
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onRecordingStarted={started}
    previewUrl="blob:retained-take" statusMessage="Saved on this Mac" preferStatusMessage />);
  const playback = document.querySelector("audio") as HTMLAudioElement;
  expect(playback).toHaveAttribute("controls");
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_permission_denied"));
  await waitFor(() => expect(playback).toHaveAttribute("controls"));
  expect(screen.queryByText("speak.playback_preparing")).not.toBeInTheDocument();
  expect(screen.getByTestId("speak.recording_status")).not.toHaveTextContent("Saved on this Mac");
  expect(started).not.toHaveBeenCalled();
});

it("does not claim clear input merely because a recording was saved", async () => {
  microphone();
  const status = vi.fn();
  const started = vi.fn();
  let recorder!: FakeRecorder;
  class FakeRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    onstop?: () => void; ondataavailable?: (event: { data: Blob }) => void;
    constructor() { recorder = this; }
    start() { this.state = "recording"; }
    requestData() { this.ondataavailable?.({ data: new Blob(["recorded audio"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  }
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onMicrophoneStatusChange={status} onRecordingStarted={started} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await screen.findByTestId("speak.record_stop");
  expect(started).not.toHaveBeenCalled();
  expect(status).not.toHaveBeenCalledWith("ready");
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  expect(recorder.state).toBe("inactive");
  expect(started).not.toHaveBeenCalled();
  expect(status).not.toHaveBeenCalledWith("ready");
});

it("waits for the durable save callback before showing a saved status", async () => {
  microphone();
  liveMeter();
  let recorder!: FakeRecorder;
  class FakeRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    onstop?: () => void; ondataavailable?: (event: { data: Blob }) => void;
    constructor() { recorder = this; }
    start() { this.state = "recording"; this.ondataavailable?.({ data: new Blob(["first audio"]) }); }
    requestData() { this.ondataavailable?.({ data: new Blob(["finalized audio"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  }
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  let finish: () => void = () => undefined;
  const selected = vi.fn(() => new Promise<void>(resolve => { finish = resolve; }));
  const { rerender } = render(<RecorderPanel {...props} onFileSelected={selected} statusMessage="Take ready in memory" />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await screen.findByTestId("speak.record_stop");
  await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now"));
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  await waitFor(() => expect(selected).toHaveBeenCalledOnce());
  expect(screen.getByTestId("speak.recording_status").textContent).not.toContain("Saved on this Mac");
  await act(async () => { finish(); await Promise.resolve(); });
  rerender(<RecorderPanel {...props} onFileSelected={selected} statusMessage="Saved on this Mac" preferStatusMessage />);
  expect(screen.getByTestId("speak.recording_status").textContent).toContain("Saved on this Mac");
  expect(recorder.state).toBe("inactive");
});

it("keeps the Stop time when MediaRecorder finalizes later", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(100_000);
  try {
    microphone();
    liveMeter();
    const selected = vi.fn();
    let recorder!: FakeRecorder;
    class FakeRecorder {
      static isTypeSupported() { return true; }
      state = "inactive"; mimeType = "audio/webm";
      onstop?: () => void; ondataavailable?: (event: { data: Blob }) => void;
      constructor() { recorder = this; }
      start() { this.state = "recording"; this.ondataavailable?.({ data: new Blob(["first audio"]) }); }
      requestData() { this.ondataavailable?.({ data: new Blob(["finalized audio"]) }); }
      stop() { this.state = "inactive"; }
    }
    vi.stubGlobal("MediaRecorder", FakeRecorder);
    render(<RecorderPanel {...props} onFileSelected={selected} />);
    fireEvent.click(screen.getByTestId("speak.record_start"));
    await screen.findByTestId("speak.record_stop");
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now"));
    now.mockReturnValue(135_000);
    fireEvent.click(screen.getByTestId("speak.record_stop"));
    now.mockReturnValue(150_000);
    act(() => recorder.onstop?.());
    await waitFor(() => expect(selected).toHaveBeenCalledOnce());
    expect((selected.mock.calls[0][0] as File).lastModified).toBe(135_000);
  } finally { now.mockRestore(); }
});

it("requires setup confirmation before asking for recording permission", () => {
  microphone(); const setup = vi.fn();
  render(<RecorderPanel {...props} microphoneSetupPassed={false} onFileSelected={vi.fn()} onSetupMicrophone={setup} />);
  expect((screen.getByTestId("speak.record_start") as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
  fireEvent.click(screen.getByTestId("speak.microphone_setup"));
  expect(setup).toHaveBeenCalledOnce();
});

it("preserves a take but reports its actual short duration when the wall timer exceeds 30 seconds", async () => {
  const capture = await import("@/lib/setup/audioCapture");
  const probe = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(24.5);
  const now = vi.spyOn(Date, "now").mockReturnValue(100000);
  try {
    microphone(); liveMeter(); const selected = vi.fn();
    class FakeRecorder {
      static isTypeSupported() { return true; }
      state = "inactive"; mimeType = "audio/webm";
      onstop?: () => void; ondataavailable?: (event: { data: Blob }) => void;
      start() { this.state = "recording"; this.ondataavailable?.({ data: new Blob(["first audio"]) }); }
      requestData() { this.ondataavailable?.({ data: new Blob(["synthetic audio"]) }); }
      stop() { this.state = "inactive"; this.onstop?.(); }
    }
    vi.stubGlobal("MediaRecorder", FakeRecorder);
    render(<RecorderPanel {...props} onFileSelected={selected} />);
    fireEvent.click(screen.getByTestId("speak.record_start")); await screen.findByTestId("speak.record_stop");
    await waitFor(() => expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now"));
    now.mockReturnValue(135000); fireEvent.click(screen.getByTestId("speak.record_stop"));
    await waitFor(() => expect(selected).toHaveBeenCalledWith(expect.any(File), 24.5));
    expect(screen.getByTestId("speak.recording_status").textContent).toBe("speak.recording_too_short");
  } finally { probe.mockRestore(); now.mockRestore(); }
});

const en = createTranslator("en");
it("shows no goal timer or hint unless the route asks for them", () => {
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} />);
  expect(screen.queryByTestId("speak.recording_timer")).not.toBeInTheDocument();
  expect(screen.queryByTestId("speak.minimum_duration")).not.toBeInTheDocument();
});
it.each([
  [null, "0:00", "target", "At least 30 s · aim for 90 s"],
  [29.6, "0:29", "target", "At least 30 s · aim for 90 s"],
  // A take stopped as the live caption flips at 0:31 decodes to about 30 s; it is submittable.
  [30.4, "0:30", "minimum", "At least 30 s recorded. Aim for 90 s if you can."],
  [31, "0:31", "minimum", "At least 30 s recorded. Aim for 90 s if you can."],
  [88.9, "1:28", "minimum", "At least 30 s recorded. Aim for 90 s if you can."],
  [89.2, "1:29", "goal", "That’s long enough. Finish your thought when ready."],
  [90, "1:30", "goal", "That’s long enough. Finish your thought when ready."],
  [180, "3:00", "goal", "That’s long enough. Finish your thought when ready."],
])("measures an attached %s s take against the 30 s minimum and the 90 s aim", (take, clock, state, caption) => {
  render(<RecorderPanel {...props} translate={en} onFileSelected={vi.fn()} goalSeconds={90} takeSeconds={take}
    previewUrl={take === null ? "" : "blob:take"} hint={en("speak.recording_hint", { minimum: 30 })} />);
  const timer = screen.getByTestId("speak.recording_timer");
  expect(timer).toHaveAttribute("data-timer-state", state);
  expect(screen.getByRole("timer", { name: "Recording time" })).toHaveTextContent(clock);
  expect(timer).toHaveTextContent("/ 1:30");
  expect(screen.getByTestId("speak.recording_timer_caption")).toHaveTextContent(caption);
  expect(screen.getByTestId("speak.minimum_duration")).toHaveTextContent("You need at least 30 s for feedback.");
});
it("phrases the recording aim naturally in Italian", () => {
  render(<RecorderPanel {...props} translate={createTranslator("it")} onFileSelected={vi.fn()}
    goalSeconds={90} takeSeconds={60} previewUrl="blob:take" />);
  expect(screen.getByTestId("speak.recording_timer_caption")).toHaveTextContent(
    "Almeno 30 s registrati. Se puoi, punta a 90 s.");
});
it.each([90, 180])("keeps the Italian aim caption accurate for a %s-second take", take => {
  render(<RecorderPanel {...props} translate={createTranslator("it")} onFileSelected={vi.fn()}
    goalSeconds={90} takeSeconds={take} previewUrl="blob:take" />);
  expect(screen.getByTestId("speak.recording_timer")).toHaveAttribute("data-timer-state", "goal");
  expect(screen.getByTestId("speak.recording_timer_caption")).toHaveTextContent(
    "La durata è sufficiente. Concludi il pensiero quando vuoi.");
});
it("runs the goal timer live while recording and hides it for uploads", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(100_000);
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  try {
    microphone();
    const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
    vi.stubGlobal("AudioContext", class {
      state = "running"; destination = {};
      resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
      createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
      createMediaStreamSource() { return node(); }
      createGain() { return { ...node(), gain: { value: 0 } }; }
    });
    class FakeRecorder {
      static isTypeSupported() { return true; }
      state = "inactive"; mimeType = "audio/webm";
      ondataavailable?: (event: { data: Blob }) => void;
      constructor() { recorder = this; }
      start() { this.state = "recording"; }
      requestData() {}
      stop() { this.state = "inactive"; }
    }
    let recorder!: FakeRecorder;
    vi.stubGlobal("MediaRecorder", FakeRecorder);
    const { rerender } = render(<RecorderPanel {...props} translate={en} onFileSelected={vi.fn()} goalSeconds={90} />);
    fireEvent.click(screen.getByTestId("speak.record_start"));
    await screen.findByTestId("speak.record_stop");
    act(() => recorder.ondataavailable?.({ data: new Blob(["first frame"]) }));
    now.mockReturnValue(101_500);
    act(() => recorder.ondataavailable?.({ data: new Blob(["second frame"]) }));
    expect(screen.getByTestId("speak.recording_timer")).toHaveAttribute("data-recording", "true");
    // Live wall-clock time keeps the encoder margin: 0:30 is not yet the minimum.
    now.mockReturnValue(131_500);
    act(() => { vi.advanceTimersByTime(1_000); });
    expect(screen.getByRole("timer", { name: "Recording time" })).toHaveTextContent("0:30");
    expect(screen.getByTestId("speak.recording_timer")).toHaveAttribute("data-timer-state", "target");
    now.mockReturnValue(137_500);
    act(() => { vi.advanceTimersByTime(1_000); });
    expect(screen.getByRole("timer", { name: "Recording time" })).toHaveTextContent("0:36");
    expect(screen.getByTestId("speak.recording_timer")).toHaveAttribute("data-timer-state", "minimum");
    rerender(<RecorderPanel {...props} translate={en} inputMode="upload" onFileSelected={vi.fn()} goalSeconds={90} />);
    expect(screen.queryByTestId("speak.recording_timer")).not.toBeInTheDocument();
  } finally { now.mockRestore(); }
});

it("measures the first-frame delay before starting the visible take timer", async () => {
  vi.useFakeTimers();
  vi.setSystemTime(100_000);
  microphone();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  class DelayedRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["first frame"]) }), 2_500); }
    stop() { this.state = "inactive"; }
  }
  vi.stubGlobal("MediaRecorder", DelayedRecorder);
  render(<RecorderPanel {...props} translate={en} onFileSelected={vi.fn()} goalSeconds={90} takeSeconds={90} />);
  expect(screen.getByRole("timer", { name: "Recording time" })).toHaveTextContent("1:30");
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Wait for Speak now");
  expect(screen.getByRole("timer", { name: "Recording time" })).toHaveTextContent("0:00");
  await act(async () => { await vi.advanceTimersByTimeAsync(2_499); });
  expect(screen.getByRole("timer", { name: "Recording time" })).toHaveTextContent("0:00");
  await act(async () => { await vi.advanceTimersByTimeAsync(1); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("Speak now");
  expect(screen.getByRole("timer", { name: "Recording time" })).toHaveTextContent("0:00");
  await act(async () => { await vi.advanceTimersByTimeAsync(1_000); });
  expect(screen.getByRole("timer", { name: "Recording time" })).toHaveTextContent("0:01");
});

it("keeps the post-cue duration when decoding cannot provide a second measurement", async () => {
  vi.useFakeTimers();
  vi.setSystemTime(100_000);
  const decoded = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(undefined);
  microphone();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048,
      getFloatTimeDomainData: (samples: Float32Array) => samples.fill(Date.now() >= 104_000 ? 0.04 : 0) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["first frame"]) }), 100); }
    requestData() { this.ondataavailable?.({ data: new Blob(["tail"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  });
  const selected = vi.fn();
  try {
    render(<RecorderPanel {...props} microphoneVoiceProcessing onFileSelected={selected} goalSeconds={90} />);
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    // Live input starts at 4 s; voice processing settles for 1.5 s before the cue.
    await act(async () => { await vi.advanceTimersByTimeAsync(5_499); });
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
    await act(async () => { await vi.advanceTimersByTimeAsync(1); });
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
    await act(async () => { await vi.advanceTimersByTimeAsync(28_000); });
    expect(screen.getByRole("timer", { name: "speak.timer_label" })).toHaveTextContent("0:28");
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_stop")); await vi.advanceTimersByTimeAsync(0); });
    expect(selected).toHaveBeenCalledWith(expect.any(File), 28);
  } finally { decoded.mockRestore(); }
});

it.each([
  // Without voice processing there is no automatic gain to settle.
  [false, 1_000, 1_500],
  // VPIO's gain ramp starts with live audio at 2.9 s: the cue waits 1.5 s of it.
  [true, 2_900, 4_400],
])("waits for encoded output with voice processing %s and %i ms of startup", async (voiceProcessing, startupMs, cueMs) => {
  vi.useFakeTimers();
  vi.setSystemTime(100_000);
  microphone();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048,
      getFloatTimeDomainData: (samples: Float32Array) => samples.fill(Date.now() - 100_000 >= startupMs ? 0.04 : 0) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    start() {
      this.state = "recording";
      window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["early silent frames"]) }), 100);
      window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["live frames"]) }), startupMs);
    }
    stop() { this.state = "inactive"; }
  });
  render(<RecorderPanel {...props} microphoneVoiceProcessing={voiceProcessing} onFileSelected={vi.fn()} goalSeconds={90} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(cueMs - 1); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
  expect(screen.getByRole("timer", { name: "speak.timer_label" })).toHaveTextContent("0:00");
  await act(async () => { await vi.advanceTimersByTimeAsync(1); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  await act(async () => { await vi.advanceTimersByTimeAsync(1_000); });
  expect(screen.getByRole("timer", { name: "speak.timer_label" })).toHaveTextContent("0:01");
});
it("cues a learner who stays quiet through voice-processing warm-up and rejects only a silent answer", async () => {
  vi.useFakeTimers();
  vi.setSystemTime(100_000);
  microphone();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() {
      this.state = "recording";
      for (let second = 1; second <= 5; second++) {
        window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["quiet encoded frames"]) }), second * 1_000);
      }
    }
    requestData() { this.ondataavailable?.({ data: new Blob(["current frames"]) }); }
    stop() { this.state = "inactive"; this.ondataavailable?.({ data: new Blob(["answer"]) }); this.onstop?.(); }
  });
  const selected = vi.fn();
  const status = vi.fn();
  const setup = vi.fn();
  const trimmed = vi.mocked(capture.trimRecordedTake);
  trimmed.mockImplementation(async (file, postCueSeconds) => ({ file, duration: postCueSeconds, hasSignal: false, hasSpeech: false }));
  const { rerender } = render(<RecorderPanel {...props} microphoneVoiceProcessing onFileSelected={selected} goalSeconds={90}
    onMicrophoneStatusChange={status} onSetupMicrophone={setup} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(3_999); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
  await act(async () => { await vi.advanceTimersByTimeAsync(1); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  expect(screen.getByRole("timer", { name: "speak.timer_label" })).toHaveTextContent("0:00");
  await act(async () => { await vi.advanceTimersByTimeAsync(2_000); });
  fireEvent.click(screen.getByTestId("speak.record_stop"));
  await act(async () => { await Promise.resolve(); });
  expect(trimmed).toHaveBeenCalledWith(expect.any(File), 2, 0.05, 0.15, expect.any(Number));
  expect(selected).not.toHaveBeenCalled();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_nothing_heard");
  expect(status).toHaveBeenLastCalledWith("silent");
  rerender(<RecorderPanel {...props} microphoneVoiceProcessing microphoneSetupPassed={false} onFileSelected={selected} goalSeconds={90}
    onMicrophoneStatusChange={status} onSetupMicrophone={setup} />);
  expect(screen.queryByTestId("speak.try_again")).not.toBeInTheDocument();
  expect(screen.queryByTestId("speak.test_microphone")).not.toBeInTheDocument();
  expect(screen.getByTestId("speak.record_start")).toBeDisabled();
  fireEvent.click(screen.getByTestId("speak.microphone_setup"));
  expect(setup).toHaveBeenCalledOnce();
});

it("retries a live-input recorder that emits no bytes once before reporting failure", async () => {
  vi.useFakeTimers();
  const stopTrack = microphone();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  const requestData = vi.fn();
  const stop = vi.fn();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    start() { this.state = "recording"; }
    requestData = requestData;
    stop() { this.state = "inactive"; stop(); }
  });
  const selected = vi.fn();
  const onRecordingStarted = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={selected} onRecordingStarted={onRecordingStarted} goalSeconds={90} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(4_000); });
  expect(requestData).toHaveBeenCalledOnce();
  expect(screen.getByRole("timer", { name: "speak.timer_label" })).toHaveTextContent("0:00");
  await act(async () => { await vi.advanceTimersByTimeAsync(1_500); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
  expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(2);
  expect(stop).toHaveBeenCalledOnce();
  await act(async () => { await vi.advanceTimersByTimeAsync(5_500); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_no_data");
  expect(screen.queryByTestId("speak.record_stop")).not.toBeInTheDocument();
  expect(stop).toHaveBeenCalledTimes(2);
  expect(stopTrack).toHaveBeenCalledTimes(2);
  expect(selected).not.toHaveBeenCalled();
  expect(onRecordingStarted).not.toHaveBeenCalled();
});

it("waits for the empty attempt to close before retrying without repeating preparation", async () => {
  vi.useFakeTimers();
  let finishClose!: () => void;
  const close = vi.fn()
    .mockImplementationOnce(() => new Promise<void>(resolve => { finishClose = resolve; }))
    .mockResolvedValue(undefined);
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = close;
    createAnalyser() { return { ...node(), fftSize: 2048,
      getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  microphone();
  let starts = 0;
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    onstop?: () => void;
    start() {
      this.state = "recording";
      if (++starts === 2) window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["fresh audio"]) }), 100);
    }
    requestData() { /* The first encoder remains empty. */ }
    stop() { this.state = "inactive"; this.onstop?.(); }
  });
  const beforeReplace = vi.fn(() => true);
  const prepare = vi.fn().mockResolvedValue(true);
  const started = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onBeforeReplace={beforeReplace}
    onPrepareRecording={prepare} onRecordingStarted={started} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(5_500); });
  expect(starts).toBe(1);
  expect(close).toHaveBeenCalledOnce();
  expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledOnce();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
  await act(async () => { finishClose(); await Promise.resolve(); });
  expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(2);
  expect(starts).toBe(2);
  expect(beforeReplace).toHaveBeenCalledOnce();
  expect(prepare).toHaveBeenCalledOnce();
  expect(started).not.toHaveBeenCalled();
  await act(async () => { await vi.advanceTimersByTimeAsync(1_500); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
  expect(started).toHaveBeenCalledOnce();
});

it("ignores the empty recorder's late data while retaining the automatic retry's final chunk", async () => {
  vi.useFakeTimers();
  const decoded = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(35);
  vi.stubGlobal("AudioContext", undefined);
  microphone();
  const instances: DelayedRecorder[] = [];
  class DelayedRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    onstop?: () => void;
    requestData = vi.fn();
    constructor() { instances.push(this); }
    start() { this.state = "recording"; }
    stop() { this.state = "inactive"; }
  }
  vi.stubGlobal("MediaRecorder", DelayedRecorder);
  const selected = vi.fn();
  try {
    render(<RecorderPanel {...props} onFileSelected={selected} />);
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(5_500); });
    expect(instances).toHaveLength(2);
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_warming");
    act(() => instances[0].ondataavailable?.({ data: new Blob(["stale-recording"]) }));
    await act(async () => { await vi.advanceTimersByTimeAsync(4_000); });
    expect(instances[1].requestData).toHaveBeenCalledOnce();
    act(() => instances[1].ondataavailable?.({ data: new Blob(["fresh"]) }));
    fireEvent.click(screen.getByTestId("speak.record_stop"));
    act(() => {
      instances[1].ondataavailable?.({ data: new Blob(["tail"]) });
      instances[1].onstop?.();
    });
    await act(async () => { await Promise.resolve(); });
    expect(selected).toHaveBeenCalledOnce();
    expect((selected.mock.calls[0][0] as File).size).toBe(9);
  } finally { decoded.mockRestore(); }
});

it("reports a microphone track that ends during capture immediately", async () => {
  const input = microphoneWithTrack();
  const stop = vi.fn();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    start() { this.state = "recording"; }
    stop() { this.state = "inactive"; stop(); }
  });
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} />);
  fireEvent.click(screen.getByTestId("speak.record_start"));
  await screen.findByTestId("speak.record_stop");
  act(() => input.end());
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_input_lost");
  expect(screen.queryByTestId("speak.record_stop")).not.toBeInTheDocument();
  expect(stop).toHaveBeenCalledOnce();
  expect(input.track.stop).toHaveBeenCalledOnce();
});

it("marks a muted microphone unavailable when the first-chunk watchdog fires", async () => {
  vi.useFakeTimers();
  const input = microphoneWithTrack();
  vi.stubGlobal("AudioContext", undefined);
  const stop = vi.fn();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    start() { this.state = "recording"; }
    requestData() { /* No encoder bytes. */ }
    stop() { this.state = "inactive"; stop(); }
  });
  const status = vi.fn();
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} onMicrophoneStatusChange={status} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  input.track.muted = true;
  await act(async () => { await vi.advanceTimersByTimeAsync(5_500); });
  expect(status).toHaveBeenLastCalledWith("silent");
  expect(stop).toHaveBeenCalledOnce();
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_input_muted");
});

it.each([
  ["ended", false, "lost", "missing"],
  ["ended", true, "lost", "missing"],
  ["auto-ended", true, "lost", "missing"],
  ["muted", false, "muted", "silent"],
] as const)("keeps encoded audio when the input is %s after the cue (recorder already inactive: %s)", async (event, autoStopped, reason, statusName) => {
  vi.useFakeTimers();
  const decoded = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(35);
  const input = microphoneWithTrack();
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  let recorder: InterruptedRecorder;
  class InterruptedRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    onstop?: () => void;
    constructor() { recorder = this; }
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["recorded"]) }), 100); }
    requestData() { /* Keep the queued terminal chunk for the stop event. */ }
    stop() {
      this.state = "inactive";
      window.setTimeout(() => {
        this.ondataavailable?.({ data: new Blob(["tail"]) });
        this.onstop?.();
      }, 50);
    }
  }
  vi.stubGlobal("MediaRecorder", InterruptedRecorder);
  const selected = vi.fn();
  const status = vi.fn();
  try {
    const { rerender } = render(<RecorderPanel {...props} onFileSelected={selected} onMicrophoneStatusChange={status} />);
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(35_100); });
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_live");
    if (event === "ended" || event === "auto-ended") {
      if (autoStopped) {
        recorder!.state = "inactive";
        window.setTimeout(() => {
          recorder!.ondataavailable?.({ data: new Blob(["tail"]) });
          recorder!.onstop?.();
        }, 50);
      }
      if (event === "auto-ended") input.track.readyState = "ended";
      else act(() => input.end());
    } else {
      input.track.muted = true;
      await act(async () => { await vi.advanceTimersByTimeAsync(6_100); });
    }
    await act(async () => { await vi.advanceTimersByTimeAsync(50); });
    expect(selected).toHaveBeenCalledOnce();
    expect((selected.mock.calls[0][0] as File).size).toBe(12);
    expect(selected.mock.calls[0][1]).toBe(35);
    expect(status).toHaveBeenLastCalledWith(statusName);
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent(`speak.recording_input_${reason}_saved`);
    rerender(<RecorderPanel {...props} onFileSelected={selected} onMicrophoneStatusChange={status}
      canRemove previewUrl="blob:saved-take" preferStatusMessage statusMessage="Saved on this Mac" />);
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent(`Saved on this Mac speak.recording_input_${reason}_saved`);
  } finally { decoded.mockRestore(); }
});

it("warns on a muted track, then stops if it never resumes", async () => {
  vi.useFakeTimers();
  const input = microphoneWithTrack();
  input.track.muted = true;
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = vi.fn().mockResolvedValue(undefined);
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void;
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["early frames"]) }), 100); }
    stop() { this.state = "inactive"; }
  });
  render(<RecorderPanel {...props} onFileSelected={vi.fn()} />);
  await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
  await act(async () => { await vi.advanceTimersByTimeAsync(100); });
  expect(screen.getByTestId("speak.signal_warning")).toHaveTextContent("speak.recording_input_muted_warning");
  await act(async () => { await vi.advanceTimersByTimeAsync(6_000); });
  expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_input_muted");
  expect(screen.queryByTestId("speak.signal_warning")).not.toBeInTheDocument();
});
it("saves encoded audio when the track stays muted after the cue without a meter", async () => {
  vi.useFakeTimers();
  const decoded = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(35);
  vi.stubGlobal("AudioContext", undefined);
  const input = microphoneWithTrack();
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    ondataavailable?: (event: { data: Blob }) => void; onstop?: () => void;
    start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["recorded"]) }), 100); }
    requestData() { this.ondataavailable?.({ data: new Blob(["tail"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  });
  const selected = vi.fn();
  const status = vi.fn();
  try {
    render(<RecorderPanel {...props} onFileSelected={selected} onMicrophoneStatusChange={status} />);
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(1_500); });
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
    input.track.muted = true;
    await act(async () => { await vi.advanceTimersByTimeAsync(6_100); });
    expect(selected).toHaveBeenCalledOnce();
    expect((selected.mock.calls[0][0] as File).size).toBe(12);
    expect(status).toHaveBeenLastCalledWith("silent");
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_input_muted_saved");
  } finally { decoded.mockRestore(); }
});

it("keeps take playback disabled until tracks stop, the meter closes and WebKit settles", async () => {
  vi.useFakeTimers();
  const stopTrack = microphone();
  const close = vi.fn().mockResolvedValue(undefined);
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  vi.stubGlobal("AudioContext", class {
    state = "running"; destination = {};
    resume = vi.fn().mockResolvedValue(undefined); close = close;
    createAnalyser() { return { ...node(), fftSize: 2048, getFloatTimeDomainData: (samples: Float32Array) => samples.fill(0.04) }; }
    createMediaStreamSource() { return node(); }
    createGain() { return { ...node(), gain: { value: 0 } }; }
  });
  class FakeRecorder {
    static isTypeSupported() { return true; }
    state = "inactive"; mimeType = "audio/webm";
    onstop?: () => void; ondataavailable?: (event: { data: Blob }) => void;
    start() { this.state = "recording"; this.ondataavailable?.({ data: new Blob(["first frame"]) }); }
    requestData() { this.ondataavailable?.({ data: new Blob(["last frame"]) }); }
    stop() { this.state = "inactive"; this.onstop?.(); }
  }
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  const probe = vi.spyOn(capture, "capturedAudioSeconds").mockResolvedValue(32);
  try {
    const WithPreview = () => {
      const [previewUrl, setPreviewUrl] = useState("");
      return <RecorderPanel {...props} previewUrl={previewUrl} onFileSelected={() => setPreviewUrl("blob:take-preview")} />;
    };
    render(<WithPreview />);
    await act(async () => { fireEvent.click(screen.getByTestId("speak.record_start")); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(100); });
    expect(screen.getByTestId("speak.recording_status")).toHaveTextContent("speak.recording_speak_now");
    fireEvent.click(screen.getByTestId("speak.record_stop"));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(stopTrack).toHaveBeenCalledOnce();
    expect(close).toHaveBeenCalledOnce();
    const player = document.querySelector("audio[src='blob:take-preview']") as HTMLAudioElement;
    expect(player).not.toHaveAttribute("controls");
    await act(async () => { await vi.advanceTimersByTimeAsync(1_000); });
    expect(player).not.toHaveAttribute("controls");
    await act(async () => { await vi.advanceTimersByTimeAsync(1_830); });
    expect(player).not.toHaveAttribute("controls");
    await act(async () => { await vi.advanceTimersByTimeAsync(669); });
    expect(player).not.toHaveAttribute("controls");
    await act(async () => { await vi.advanceTimersByTimeAsync(1); });
    expect(player).toHaveAttribute("controls");
  } finally { probe.mockRestore(); }
});
