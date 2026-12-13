import { stubReadyReadiness } from "../readinessStub";
import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { expect, test } from "../fixtures";

test.use({ browserName: "webkit", launchOptions: {} });

test("WebKit captures a five-second sample and waits for teardown before Play", async ({ page }) => {
  await stubReadyReadiness(page);
  await page.addInitScript(() => {
    const sample = () => {
      const rate = 8000;
      const count = rate * 5;
      const bytes = new ArrayBuffer(44 + count * 2);
      const view = new DataView(bytes);
      const write = (offset: number, value: string) => {
        for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
      };
      write(0, "RIFF"); view.setUint32(4, bytes.byteLength - 8, true);
      write(8, "WAVEfmt "); view.setUint32(16, 16, true);
      view.setUint16(20, 1, true); view.setUint16(22, 1, true);
      view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
      view.setUint16(32, 2, true); view.setUint16(34, 16, true);
      write(36, "data"); view.setUint32(40, count * 2, true);
      for (let i = 0; i < count; i++) {
        view.setInt16(44 + i * 2, Math.round(3200 * Math.sin(2 * Math.PI * 440 * i / rate)), true);
      }
      return new Blob([bytes], { type: "audio/wav" });
    };
    // Linux WebKit can omit MediaRecorder even though its audio graph works.
    // The test supplies encoded PCM so it can still exercise the real meter,
    // five-second window, decoding, and playback handoff.
    Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
      static isTypeSupported() { return false; }
      state = "inactive";
      mimeType = "audio/wav";
      ondataavailable: ((event: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null;
      onerror: (() => void) | null = null;
      start() { this.state = "recording"; }
      stop() {
        this.state = "inactive";
        this.ondataavailable?.({ data: sample() });
        this.onstop?.();
      }
    } });
    const syntheticGetUserMedia = async () => {
      const context = new AudioContext();
      const oscillator = context.createOscillator();
      oscillator.frequency.value = 440;
      const gain = context.createGain();
      gain.gain.value = 0.1;
      const output = context.createMediaStreamDestination();
      oscillator.connect(gain); gain.connect(output);
      let started = false;
      window.setTimeout(() => { oscillator.start(); started = true; }, 3_000);
      await context.resume();
      const track = output.stream.getAudioTracks()[0];
      const stop = track.stop.bind(track);
      track.stop = () => { stop(); if (started) oscillator.stop(); void context.close(); };
      return output.stream;
    };
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
      getUserMedia: syntheticGetUserMedia,
      enumerateDevices: async () => [],
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    } });
  });
  await page.goto("/runtime-setup");
  await page.getByTestId("microphone-processing").uncheck();
  await page.getByTestId("microphone-test-start").click();
  await expect(page.getByTestId("microphone-test-status")).toContainText("Connecting the microphone");
  await expect(page.getByTestId("microphone-test-countdown")).toHaveCount(0);
  await expect(page.getByTestId("microphone-test-countdown")).toContainText("s left", { timeout: 10_000 });
  await expect(page.locator("#microphone-input-level")).not.toHaveAttribute("value", "0");
  await expect(page.getByTestId("microphone-test-status")).toContainText("Listen to the sample", { timeout: 15_000 });
  const playback = page.getByTestId("microphone-test-playback");
  await expect(playback).not.toHaveAttribute("controls", "");
  await expect(playback).toHaveAttribute("controls", "", { timeout: 6_000 });
});

test("WebKit stops a live microphone whose recorder produces no bytes", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("vostavo.microphone-check.v1", JSON.stringify({
      version: 1, deviceId: "", voiceProcessing: true, passedAt: Date.now(),
    }));
    (window as Window & { recorderProbes?: number }).recorderProbes = 0;
    (window as Window & { captureStarts?: number }).captureStarts = 0;
    Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
      static isTypeSupported() { return false; }
      state = "inactive";
      mimeType = "audio/wav";
      onstop: (() => void) | null = null;
      start() {
        this.state = "recording";
        const captureState = window as Window & { captureStarts?: number };
        captureState.captureStarts = (captureState.captureStarts ?? 0) + 1;
      }
      requestData() {
        const probeState = window as Window & { recorderProbes?: number };
        probeState.recorderProbes = (probeState.recorderProbes ?? 0) + 1;
      }
      stop() { this.state = "inactive"; this.onstop?.(); }
    } });
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
      getUserMedia: async () => {
        const context = new AudioContext();
        const oscillator = context.createOscillator();
        oscillator.frequency.value = 440;
        const output = context.createMediaStreamDestination();
        oscillator.connect(output);
        oscillator.start();
        await context.resume();
        const track = output.stream.getAudioTracks()[0];
        const stop = track.stop.bind(track);
        track.stop = () => { stop(); oscillator.stop(); void context.close(); };
        return output.stream;
      },
      enumerateDevices: async () => [],
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    } });
  });
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  await page.goto("/session-setup");
  await page.getByTestId("setup.speaker_id").fill("WebKit stalled recorder");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.record_start").click();
  await expect(page.getByTestId("speak.record_stop")).toBeVisible();
  await expect(page.getByTestId("speak.recording_status")).toContainText("received no audio after reconnecting", { timeout: 16_000 });
  await expect(page.getByTestId("speak.recording_status")).toContainText("Turn voice processing off");
  expect(await page.evaluate(() => (window as Window & { recorderProbes?: number }).recorderProbes)).toBe(2);
  expect(await page.evaluate(() => (window as Window & { captureStarts?: number }).captureStarts)).toBe(2);
  await expect(page.getByTestId("speak.record_stop")).toHaveCount(0);
  await expect(page.getByTestId("speak.signal_warning")).toHaveCount(0);
  await expect(page.getByTestId("speak.download_recording")).toHaveCount(0);
});
