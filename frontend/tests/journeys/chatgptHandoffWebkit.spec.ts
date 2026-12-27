import path from "node:path";
import { expect, test } from "../fixtures";

test.use({ browserName: "webkit", launchOptions: {}, viewport: { width: 1440, height: 810 } });

test("WebKit lets an adult choose local practice without account or copy and paste", async ({ page }) => {
  test.setTimeout(120_000);
  const fixtureBase = process.env.VOSTAVO_FIXTURE_BACKEND_URL!;
  expect(new URL(fixtureBase).hostname).toBe("127.0.0.1");
  const stored = await (await page.request.get(`${fixtureBase}/v1/runtime/settings`, {
    headers: { "X-Vostavo-Client": "desktop" },
  })).json();
  for (const connection of stored.connections ?? []) {
    if (connection.provider_choice === "ollama_local") {
      const removed = await page.request.delete(`${fixtureBase}/v1/runtime/settings/connections/${encodeURIComponent(connection.connection_id)}`, {
        headers: { "X-Vostavo-Client": "desktop" },
      });
      expect(removed.ok()).toBeTruthy();
    }
  }
  let connectionTests = 0;
  await page.route("**/v1/runtime/settings/test-connection", route => {
    connectionTests++;
    return route.abort();
  });
  await page.goto("/runtime-setup");
  const primary = page.getByTestId("primary_setup.continue");
  await expect(primary).toBeVisible();
  const bounds = await primary.boundingBox();
  expect(bounds && bounds.y + bounds.height).toBeLessThanOrEqual(810);
  await page.getByText("Other ways", { exact: true }).click();
  await expect(page.getByTestId("chatgpt-handoff-choose")).toHaveCount(0);
  await primary.click();
  await expect(page.getByRole("button", { name: "Practise without feedback" })).toBeVisible();
  await page.getByRole("button", { name: "Practise without feedback" }).click();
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
  await expect(page.getByText(/You chose to practise without Tutor feedback/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Set up Tutor feedback" })).toBeVisible();
  await expect(page.getByTestId("chatgpt-request-preview")).toHaveCount(0);
  await expect(page.getByTestId("chatgpt-copy-open")).toHaveCount(0);
  await page.getByTestId("review-action-view-history").click({ timeout: 5_000 });
  await expect(page.getByTestId("history-attempts-list")).toContainText("Practice saved, no Tutor feedback");
  expect(connectionTests).toBe(0);
});
