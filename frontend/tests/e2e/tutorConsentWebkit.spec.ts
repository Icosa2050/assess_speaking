import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { expect, test } from "../fixtures";
import { testWav } from "../testAudio";

test.use({ browserName: "webkit", launchOptions: {} });

test("WebKit asks before the first cloud Tutor upload and shows both model choices", async ({ page }) => {
  const requests = { uploads: 0, assessments: 0, assessmentBodies: [] as Record<string, unknown>[] };
  await injectDraftBridge(page);
  await backend(page, requests);
  await page.route("**/v1/runtime", route => route.fulfill({ json: {
    configured: true, provider: "openrouter", model: "google/gemini-3.8-flash",
    base_url: "https://openrouter.ai/api/v1", requires_api_key: true, has_api_key: true,
  } }));
  await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
    ui_locale: "en", whisper_model: "large-v3-turbo", asr_provider: "local",
    active_connection_id: "cloud", connections: [{
      connection_id: "cloud", provider_key: "openrouter", provider_choice: "openrouter",
      provider_label: "OpenRouter", label: "Tutor", model: "google/gemini-3.8-flash",
      base_url: "https://openrouter.ai/api/v1", is_default: true, is_local: false,
      requires_api_key: true, has_api_key: true, secret_state: "present",
      last_test_status: "passed", last_tested_at: "", openrouter_http_referer: "",
      openrouter_app_title: "Vostavo", provider_metadata: {},
    }],
  } }));
  await page.route("**/v1/assessment-route", route => route.fulfill({ json: {
    version: 1, available: true, fingerprint: "a".repeat(64),
    audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "cloud", host: "openrouter.ai", local: false, mode: "paid" },
    fallback: null,
  } }));

  await page.goto("/runtime-setup");
  await expect(page.getByTestId("runtime_connection.provider")).toHaveValue("openrouter");
  const model = page.getByTestId("runtime_connection.model");
  await expect(model).toHaveValue("google/gemini-3.8-flash");
  await expect(model.locator('option[value="anthropic/claude-sonnet-5.5"]')).toHaveCount(1);

  await page.goto("/session-setup");
  await page.getByTestId("setup.speaker_id").fill("Synthetic learner");
  await page.getByTestId("setup.learning_language").selectOption("en");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "synthetic.wav", mimeType: "audio/wav", buffer: testWav() });
  await expect(page.getByTestId("speak.submit")).toBeEnabled();
  await page.getByTestId("speak.submit").click();
  const consent = page.getByTestId("speak-cloud-tutor-consent");
  await expect(consent).toContainText("openrouter.ai (google/gemini-3.8-flash)");
  await expect(consent).toContainText("audio stay on this device");
  expect(requests.uploads).toBe(0);
  expect(requests.assessments).toBe(0);
  await consent.getByRole("button", { name: "Not now" }).click();
  expect(requests.uploads).toBe(0);
  await page.getByTestId("speak.submit").click();
  await consent.getByRole("button", { name: "Agree and get Tutor feedback" }).click();
  await expect.poll(() => requests.assessments).toBe(1);
  expect(requests.uploads).toBe(1);
  expect(requests.assessmentBodies[0]).toMatchObject({ cloud_feedback_consent: true });
});
