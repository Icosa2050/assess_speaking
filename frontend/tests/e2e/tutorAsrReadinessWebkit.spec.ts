import { expect, test } from "../fixtures";
import { readyReadiness, tutorReadinessUrl } from "../readinessStub";

test.use({ browserName: "webkit", launchOptions: {} });

test("cloud Tutor uses local Whisper even when Groq speech is saved", async ({ page }) => {
  const model = "large-v3-turbo";
  let whisperStatusRequests = 0;
  const checks = readyReadiness.checks.map((check) => check.key === "speech_recognition"
    ? { ...check, state: "needs_setup", reason: "model_not_cached", detail_args: { provider: "local", model } }
    : check);
  await page.route(tutorReadinessUrl, (route) => route.fulfill({ json: { ready: false, checks } }));
  await page.route("**/v1/runtime/settings", (route) => route.fulfill({ json: {
    ui_locale: "en", whisper_model: model, asr_provider: "groq", active_connection_id: "tutor",
    connections: [{ connection_id: "tutor", provider_key: "openrouter", provider_choice: "openrouter",
      provider_label: "OpenRouter", label: "Tutor", model: "google/gemini-3.8-flash",
      base_url: "https://openrouter.ai/api/v1", is_default: true, is_local: false,
      requires_api_key: true, has_api_key: true, secret_state: "present", last_test_status: "",
      last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {} }],
  } }));
  await page.route("**/v1/runtime/whisper-models/large-v3-turbo", (route) => {
    whisperStatusRequests += 1;
    return route.fulfill({ json: { model, repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
      cached: false, cached_path: "", recommended: true, recommendation_reason: "", download: null } });
  });

  await page.goto("/runtime-setup");
  await expect(page.locator("#runtime-setup-whisper")).toBeVisible();
  await expect(page.getByTestId("runtime_setup.setup_guide.speech_recognition")).toContainText("Download speech model");
  await expect.poll(() => whisperStatusRequests).toBeGreaterThan(0);
});
