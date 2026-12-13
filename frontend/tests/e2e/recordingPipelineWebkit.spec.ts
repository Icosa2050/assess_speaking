import { stubReadyReadiness } from "../readinessStub";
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
      oscillator.start();
      await context.resume();
      const track = output.stream.getAudioTracks()[0];
      const stop = track.stop.bind(track);
      track.stop = () => { stop(); oscillator.stop(); void context.close(); };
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
  await expect(page.getByTestId("microphone-test-countdown")).toContainText("s left", { timeout: 10_000 });
  await expect(page.locator("#microphone-input-level")).not.toHaveAttribute("value", "0");
  await expect(page.getByTestId("microphone-test-status")).toContainText("Listen to the sample", { timeout: 15_000 });
  const playback = page.getByTestId("microphone-test-playback");
  await expect(playback).not.toHaveAttribute("controls", "");
  await expect(playback).toHaveAttribute("controls", "", { timeout: 6_000 });
});
