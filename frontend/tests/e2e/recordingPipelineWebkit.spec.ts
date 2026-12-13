import { stubReadyReadiness } from "../readinessStub";
import { expect, test } from "../fixtures";

test.use({ browserName: "webkit", launchOptions: {} });

test("WebKit captures a five-second sample and waits for teardown before Play", async ({ page }) => {
  await stubReadyReadiness(page);
  await page.addInitScript(() => {
    const syntheticGetUserMedia = async () => {
      const context = new AudioContext();
      const oscillator = context.createOscillator();
      oscillator.frequency.value = 440;
      const gain = context.createGain();
      gain.gain.value = 0.1;
      const output = context.createMediaStreamDestination();
      oscillator.connect(gain); gain.connect(output);
      oscillator.start();
      void context.resume();
      const track = output.stream.getAudioTracks()[0];
      const stop = track.stop.bind(track);
      track.stop = () => { stop(); oscillator.stop(); void context.close(); };
      return output.stream;
    };
    Object.defineProperty(navigator.mediaDevices, "getUserMedia", { configurable: true, value: syntheticGetUserMedia });
    // WebKit can retrieve the method from the prototype rather than the
    // instance; replace both so this journey cannot open a real microphone.
    Object.defineProperty(Object.getPrototypeOf(navigator.mediaDevices), "getUserMedia", { configurable: true, value: syntheticGetUserMedia });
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
