import { expect, test } from "../fixtures";
import path from "node:path";

// WebKit uses upload journeys: Chromium-only fake microphone flags do not
// exercise the macOS microphone permission dialog in Safari.
test.use({ browserName: "webkit", permissions: [], launchOptions: {} });

test("WebKit skip link keeps Settings return origin", async ({ page }) => {
  await page.goto("/history");
  await page.getByTestId("home.open_settings").click();
  await expect(page).toHaveURL(/\/settings$/);
  const historyBeforeSkip = await page.evaluate(() => ({
    length: window.history.length,
    from: window.history.state?.usr?.from ?? null,
  }));
  expect(historyBeforeSkip.from).toBe("history");

  const skip = page.locator('a[href="#main-content"]');
  await skip.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("main")).toBeFocused();
  await expect(page).toHaveURL(/\/settings$/);
  expect(await page.evaluate(() => ({
    length: window.history.length,
    from: window.history.state?.usr?.from ?? null,
  }))).toEqual(historyBeforeSkip);

  await page.getByTestId("settings.return").click();
  await expect(page).toHaveURL(/\/history$/);
});

for (const language of ["en", "it"]) {
  test(`WebKit ${language}: upload, saved transcript, replay and retry`, async ({ page, request }) => {
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
    const saved = await request.put(`${process.env.VOSTAVO_FIXTURE_BACKEND_URL}/v1/runtime/settings`, { data: {
      ui_locale: language, whisper_model: "large-v3-turbo",
      connection: { provider_choice: "ollama_local", model: "journey-fixture", base_url: "http://127.0.0.1:11434/v1" },
    } });
    expect(saved.ok()).toBeTruthy();
    await page.goto("/session-setup");
    await page.getByTestId("setup.speaker_id").fill(`webkit-${language}`);
    await page.getByTestId("setup.customize_details").click();
    await page.getByTestId("setup.learning_language").selectOption(language);
    await page.getByTestId("setup.cefr").selectOption("B2");
    await page.getByTestId("setup.continue").click();
    await page.getByTestId("speak.input_mode_upload").click();
    await page.getByTestId("speak.upload_input").setInputFiles(path.join(process.env.VOSTAVO_JOURNEY_AUDIO_DIR!, language, "B2/remote_work.wav"));
    await expect(page.getByTestId("speak.download_recording")).toBeVisible();
    await page.getByTestId("speak.submit").click();
    await expect(page).toHaveURL(/\/review$/, { timeout: 45000 });
    await page.getByTestId("review-action-view-history").click();
    await expect(page.getByTestId("history-detail-caption")).toBeVisible();
    await page.reload();
    await expect(page.getByTestId("history-chatgpt-handoff")).toBeVisible();
    await page.getByTestId("history-detail-full-report-summary").click();
    await expect(page.getByTestId("review-transcript")).toHaveValue(language === "en"
      ? "I visited a library yesterday. I enjoyed reading there and would like to return with a friend."
      : "Ieri ho visitato una biblioteca. Mi è piaciuto leggere e vorrei tornarci con un amico.");
    const audio = page.locator("audio").first();
    await audio.evaluate(async (el: HTMLAudioElement) => { await el.play(); });
    await expect.poll(() => audio.evaluate((el: HTMLAudioElement) => el.currentTime)).toBeGreaterThan(0);
    await page.getByTestId("practice-retry").click();
    await expect(page).toHaveURL(/\/speak$/);
    await expect(page.getByTestId("speak.session_summary")).toContainText("B2");
    expect(errors).toEqual([]);
  });
}

for (const language of ["en", "it"] as const) {
  test(`WebKit ${language}: covered window pauses recording and mic test guidance`, async ({ page, request }) => {
    page.setDefaultTimeout(15_000);
    await request.put(`${process.env.VOSTAVO_FIXTURE_BACKEND_URL}/v1/runtime/settings`, { data: {
      ui_locale: language, whisper_model: "large-v3-turbo",
      connection: { provider_choice: "ollama_local", model: "journey-fixture", base_url: "http://127.0.0.1:11434/v1" },
    } });
    await page.addInitScript(() => {
      const state = window as Window & { __VOSTAVO_OCCLUDED__?: boolean; __rejectMic?: () => void };
      state.__VOSTAVO_OCCLUDED__ = true;
      if (!sessionStorage.getItem("covered-journey-seeded")) {
        localStorage.setItem("vostavo.microphone-check.v1", JSON.stringify({
          version: 1, deviceId: "", voiceProcessing: true, passedAt: Date.now(),
        }));
        sessionStorage.setItem("covered-journey-seeded", "1");
      }
      Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
        enumerateDevices: async () => [], addEventListener: () => undefined, removeEventListener: () => undefined,
        getUserMedia: () => new Promise<MediaStream>((_, reject) => {
          state.__rejectMic = () => reject(new DOMException("Microphone denied", "NotAllowedError"));
        }),
      } });
      Object.defineProperty(navigator, "permissions", { configurable: true, value: {
        query: async () => ({ state: "granted", addEventListener: () => undefined, removeEventListener: () => undefined }),
      } });
      // Linux WebKit in CI has no MediaRecorder; capture remains pending here,
      // so only the API presence and AudioContext resume path are needed.
      Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
        static isTypeSupported() { return true; }
      } });
      Object.defineProperty(window, "AudioContext", { configurable: true, value: class {
        state = "running";
        resume() { return Promise.resolve(); }
        close() { return Promise.resolve(); }
      } });
    });
    await page.goto("/session-setup");
    expect(await page.evaluate(() => localStorage.getItem("vostavo.microphone-check.v1"))).not.toBeNull();
    await page.getByTestId("setup.speaker_id").fill(`covered-${language}`);
    await page.getByTestId("setup.customize_details").click();
    await page.getByTestId("setup.learning_language").selectOption(language);
    await page.getByTestId("setup.cefr").selectOption("B2");
    await page.getByTestId("setup.continue").click();
    await page.getByTestId("speak.input_mode_record").click();
    await page.getByTestId("speak.record_start").click();
    await expect(page.getByTestId("speak.recording_status")).toContainText(language === "en"
      ? "Keep the Vostavo window visible" : "Tieni visibile la finestra di Vostavo");
    await page.evaluate(() => {
      const state = window as Window & { __VOSTAVO_OCCLUDED__?: boolean; __rejectMic?: () => void };
      state.__VOSTAVO_OCCLUDED__ = false;
      window.dispatchEvent(new Event("vostavo:occlusionchange"));
      state.__rejectMic?.();
    });
    await expect(page.getByTestId("speak.recording_status")).toContainText(language === "en"
      ? "Microphone access was denied" : "Accesso al microfono negato");

    await page.goto("/runtime-setup");
    await page.evaluate(() => {
      (window as Window & { __VOSTAVO_OCCLUDED__?: boolean }).__VOSTAVO_OCCLUDED__ = true;
      window.dispatchEvent(new Event("vostavo:occlusionchange"));
    });
    await page.getByTestId("microphone-test-start").click();
    await expect(page.getByTestId("microphone-test-help")).toContainText(language === "en"
      ? "Keep the Vostavo window visible" : "Tieni visibile la finestra di Vostavo");
    await page.evaluate(() => {
      const state = window as Window & { __VOSTAVO_OCCLUDED__?: boolean; __rejectMic?: () => void };
      state.__VOSTAVO_OCCLUDED__ = false;
      window.dispatchEvent(new Event("vostavo:occlusionchange"));
      state.__rejectMic?.();
    });
    await expect(page.getByTestId("microphone-test-status")).toContainText(language === "en"
      ? "Microphone access is blocked" : "L’accesso al microfono è bloccato");
  });
}
