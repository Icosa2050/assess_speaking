import path from "node:path";
import { expect, test } from "../fixtures";

test.use({ browserName: "webkit", launchOptions: {}, viewport: { width: 1440, height: 810 } });

test("WebKit chooses local ChatGPT handoff, previews, copies and opens a mocked browser", async ({ page }) => {
  test.setTimeout(120_000);
  let connectionTests = 0;
  await page.route("**/v1/runtime/settings/test-connection", route => {
    connectionTests++;
    return route.abort();
  });
  await page.addInitScript(() => {
    const state = window as Window & { __copiedRequest?: string; __openedUrl?: string };
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: {
      writeText: async (value: string) => { state.__copiedRequest = value; },
    } });
    window.open = ((url?: string | URL) => {
      state.__openedUrl = String(url);
      return { opener: null } as Window;
    }) as typeof window.open;
  });

  await page.goto("/runtime-setup");
  const primary = page.getByTestId("primary_setup.connect");
  await expect(primary).toBeVisible();
  const bounds = await primary.boundingBox();
  expect(bounds && bounds.y + bounds.height).toBeLessThanOrEqual(810);
  await expect(page.getByText("Vostavo is for ages 16 and up.", { exact: false })).toBeVisible();
  await page.getByText("Other ways", { exact: true }).click();
  await expect(page.getByText("Use my ChatGPT (copy & paste, no key)")).toBeVisible();
  await page.getByTestId("chatgpt-handoff-choose").click();
  await expect(page).toHaveURL(/\/session-setup$/);
  expect(connectionTests).toBe(0);

  await page.getByTestId("setup.speaker_id").fill("Handoff learner");
  await page.getByTestId("setup.learning_language").selectOption("en");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await expect(page).toHaveURL(/\/speak$/);
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles(path.join(process.env.VOSTAVO_JOURNEY_AUDIO_DIR!, "en", "B1/travel_story.wav"));
  await expect(page.getByTestId("speak.submit")).toBeEnabled();
  const accepted = page.waitForResponse(response => new URL(response.url()).pathname === "/v1/assessments" && response.request().method() === "POST");
  await page.getByTestId("speak.submit").click();
  const response = await accepted;
  expect(response.ok()).toBeTruthy();
  expect(response.request().postDataJSON()).toMatchObject({ provider: "chatgpt_handoff", llm_model: "", cloud_feedback_consent: false });
  await expect(page).toHaveURL(/\/review$/, { timeout: 45_000 });
  const preview = page.getByTestId("chatgpt-request-preview");
  await expect(preview).toBeVisible();
  await expect(preview).toHaveValue(/I visited a library yesterday/);
  await preview.fill("Edited request about my transcript");
  await page.getByTestId("chatgpt-copy-open").click();
  await expect.poll(() => page.evaluate(() => (window as Window & { __copiedRequest?: string }).__copiedRequest)).toBe("Edited request about my transcript");
  expect(await page.evaluate(() => (window as Window & { __openedUrl?: string }).__openedUrl)).toBe("https://chatgpt.com/");
  await page.getByTestId("review-action-view-history").click({ timeout: 5_000 });
  await expect(page.getByTestId("history-attempts-list")).toContainText("Feedback in ChatGPT (not stored in Vostavo)");
  expect(connectionTests).toBe(0);
});
