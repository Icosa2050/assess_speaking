import { expect, test } from "../fixtures";
import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

test.use({ browserName: "webkit", launchOptions: {} });

test.describe("WebKit picker MIME and local recovery", () => {
  for (const [extension, pickerMime, storedMime] of [
    ["m4a", "audio/x-m4a", "audio/mp4"], ["wav", "audio/x-wav", "audio/wav"],
    ["mp4", "video/mp4", "audio/mp4"],
  ] as const) {
    test(`saves synthetic .${extension} without the format warning`, async ({ page }) => {
      await injectDraftBridge(page);
      await backend(page, { uploads: 0, assessments: 0 });
      await page.goto("/session-setup");
      await page.getByTestId("setup.speaker_id").fill(`WebKit ${extension}`);
      await page.getByTestId("setup.learning_language").selectOption("it");
      await page.getByTestId("setup.recommended_start").click();
      await page.getByTestId("setup.continue").click();
      await page.getByTestId("speak.input_mode_upload").click();
      const directory = mkdtempSync(join(tmpdir(), "vostavo-webkit-audio-"));
      try {
        const fixture = join(directory, `tone.${extension}`);
        const audio = ["-f", "lavfi", "-i", "sine=frequency=440:duration=32"];
        const video = extension === "mp4" ? ["-f", "lavfi", "-i", "color=c=black:s=16x16:r=1:d=32"] : [];
        execFileSync("ffmpeg", ["-loglevel", "error", ...video, ...audio,
          ...(video.length ? ["-c:v", "libx264", "-pix_fmt", "yuv420p"] : []),
          "-ar", "16000", "-ac", "1", "-c:a", extension === "wav" ? "pcm_s16le" : "aac", "-shortest", fixture]);
        await page.getByTestId("speak.upload_input").setInputFiles({
          name: `tone.${extension}`, mimeType: pickerMime, buffer: readFileSync(fixture),
        });
        const reportedType = await page.getByTestId("speak.upload_input").evaluate((input: HTMLInputElement) => input.files?.[0]?.type);
        expect(reportedType).toBe(pickerMime);
        await expect(page.getByRole("button", { name: "Keep this selected file as the local take" })).toHaveCount(0);
        await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac", { timeout: 20000 });
        await expect(page.getByText("This audio format cannot be saved for local recovery", { exact: false })).toHaveCount(0);
        expect(await page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1") || "[]")[0].manifest.take.mime)).toBe(storedMime);
      } finally { rmSync(directory, { recursive: true, force: true }); }
    });
  }

  test("rejects an empty-type CAF upload with conversion guidance", async ({ page }) => {
    await injectDraftBridge(page);
    await backend(page, { uploads: 0, assessments: 0 });
    await page.goto("/session-setup");
    await page.getByTestId("setup.speaker_id").fill("WebKit CAF");
    await page.getByTestId("setup.learning_language").selectOption("it");
    await page.getByTestId("setup.recommended_start").click();
    await page.getByTestId("setup.continue").click();
    await page.getByTestId("speak.input_mode_upload").click();
    await page.getByTestId("speak.upload_input").setInputFiles({ name: "tone.caf", mimeType: "", buffer: Buffer.from("caffsynthetic") });
    await expect(page.getByTestId("speak.local_recovery_notice")).toContainText("Convert it to WAV");
    await expect(page.getByTestId("speak.submit")).toBeDisabled();
  });

  test("records a WebKit take when capture is available and reports unsupported otherwise", async ({ page }) => {
    test.setTimeout(90_000);
    await page.addInitScript(() => {
      localStorage.setItem("vostavo.microphone-check.v1", JSON.stringify({
        version: 1, deviceId: "", voiceProcessing: false, passedAt: Date.now(),
      }));
    });
    const requests = { uploads: 0, assessments: 0 };
    await injectDraftBridge(page);
    await backend(page, requests);
    await page.goto("/session-setup");
    await page.evaluate(() => {
      navigator.mediaDevices.getUserMedia = async () => {
        (window as any).__fakeMicState = "called";
        const context = new AudioContext();
        const source = context.createOscillator();
        source.frequency.value = 440;
        const output = context.createMediaStreamDestination();
        source.connect(output);
        source.start();
        void context.resume();
        const track = output.stream.getAudioTracks()[0];
        const stop = track.stop.bind(track);
        track.stop = () => { stop(); source.stop(); void context.close(); };
        (window as any).__fakeMicState = "returned";
        return output.stream;
      };
    });
    await page.getByTestId("setup.speaker_id").fill("WebKit recorder");
    await page.getByTestId("setup.learning_language").selectOption("it");
    await page.getByTestId("setup.recommended_start").click();
    await page.getByTestId("setup.continue").click();
    await expect(page.getByTestId("speak.record_start")).toBeEnabled();
    const captureSupported = await page.evaluate(() => typeof MediaRecorder !== "undefined" &&
      typeof navigator.mediaDevices?.getUserMedia === "function");
    if (!captureSupported) {
      await page.getByTestId("speak.record_start").click();
      await expect(page.getByTestId("speak.recording_status")).toContainText("Recording is unavailable in Vostavo. Use Upload instead.");
      return;
    }
    await page.getByTestId("speak.record_start").click();
    await expect.poll(() => page.evaluate(() => (window as any).__fakeMicState || "not called")).toBe("returned");
    await expect(page.getByTestId("speak.record_stop")).toBeVisible();
    await page.waitForTimeout(32_000);
    await page.getByTestId("speak.record_stop").click();
    await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac", { timeout: 20_000 });
    expect(await page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1") || "[]")[0].manifest.take.mime)).toMatch(/^audio\/(webm|mp4|ogg)$/);
    await expect(page.getByTestId("speak.local_recovery_notice")).toHaveCount(0);
    await page.getByTestId("speak.submit").click();
    await expect.poll(() => requests.assessments).toBe(1);
    expect(requests.uploads).toBe(1);
  });
});
