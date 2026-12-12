import { expect, test } from "../fixtures";
import { readyReadiness } from "../readinessStub";

test("uncached local speech opens the one-time turbo download step", async ({ page }) => {
  let downloaded = false;
  const model = "large-v3-turbo";
  await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
    ui_locale: "en", whisper_model: "small", active_connection_id: "", asr_provider: "local", connections: [],
  } }));
  await page.route("**/v1/readiness", route => route.fulfill({ json: {
    ready: downloaded,
    checks: readyReadiness.checks.map(check => check.key === "speech_recognition" && !downloaded
      ? { ...check, state: "needs_setup", reason: "model_not_cached", detail_args: { provider: "local", model } }
      : check),
  } }));
  const job = (status: "queued" | "completed") => ({ status, stage: status, downloaded_bytes: status === "completed" ? 1_622_000_000 : 0,
    total_bytes: 1_622_000_000, completed_files: status === "completed" ? 1 : 0, total_files: 1,
    progress: status === "completed" ? 1 : 0, error: null, started_at: null, updated_at: null });
  const response = (status: "queued" | "completed" | null) => ({ model, repo_id: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    cached: status === "completed", cached_path: status === "completed" ? "/tmp/turbo" : "",
    recommended: true, recommendation_reason: "", download: status ? job(status) : null });
  await page.route("**/v1/runtime/whisper-models/large-v3-turbo", route => route.fulfill({ json: response(downloaded ? "completed" : null) }));
  await page.route("**/v1/runtime/whisper-models/large-v3-turbo/download", route => {
    downloaded = true;
    return route.fulfill({ status: 202, json: response("queued") });
  });

  await page.goto("/runtime-setup");
  const speech = page.getByTestId("runtime_setup.setup_guide.speech_recognition");
  await expect(speech).toContainText("Go to Download speech model (1.6 GB)");
  await expect(page.getByRole("heading", { name: "Section A · Download speech model (1.6 GB)" })).toBeVisible();
  await expect(page.getByRole("combobox", { name: "Whisper model" })).toHaveCount(0);
  await page.getByTestId("runtime_setup.download_model").click();
  await expect(page.getByTestId("runtime_setup.whisper_status")).toContainText("/tmp/turbo");
  await expect(speech).toHaveAttribute("data-status", "ready");
});

test("unreachable local tutor shows rescue and refreshes to Ready before Speak", async ({ page }) => {
  let reachable = false;
  let calls = 0;
  await page.route("**/v1/readiness", (route) => {
    calls += 1;
    const checks = readyReadiness.checks.map((check) => check.key === "ai_tutor" && !reachable
      ? { ...check, state: "unavailable", reason: "local_service_unreachable" } : check);
    return route.fulfill({ json: { ready: reachable, checks } });
  });
  await page.route("**/v1/runtime", (route) => route.fulfill({ json: {
    configured: true, provider: "ollama", model: "fixture-model",
    base_url: "http://127.0.0.1:11434/v1", requires_api_key: false, has_api_key: false,
  } }));

  await page.goto("/");
  // Home shows one setup button: the hero button in setup mode, or the status-card button once practice is possible.
  await page.getByTestId("home.setup_guide_button").or(page.getByTestId("home.runtime_setup_button")).click();
  const tutor = page.getByTestId("runtime_setup.setup_guide.ai_tutor");
  await expect(tutor).toHaveAttribute("data-status", "setup");
  await expect(tutor).toContainText("The local tutor service cannot be reached.");
  await expect(tutor).toContainText("Start the local tutor app and confirm its address");
  await expect(page.getByRole("button", { name: "Choose a practice task" })).toHaveCount(0);

  reachable = true;
  await page.getByRole("button", { name: "Check again" }).click();
  await expect(tutor).toHaveAttribute("data-status", "ready");
  await expect(page.getByRole("button", { name: "Choose a practice task" })).toBeEnabled();
  expect(calls).toBeGreaterThanOrEqual(2);

  await page.getByRole("button", { name: "Choose a practice task" }).click();
  await page.getByTestId("setup.speaker_id").fill("readiness-journey");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await expect(page.getByRole("button", { name: "Start speaking" })).toBeVisible();
  await page.getByRole("button", { name: "Start speaking" }).click();
  await expect(page.getByTestId("speak.recording_panel")).toBeVisible();
  await expect(page.getByTestId("speak.record_start")).toBeDisabled();
});

test("ready Groq speech shows cloud processing copy and no action on the Ready row", async ({ page }) => {
  const checks = readyReadiness.checks.map((check) => check.key === "speech_recognition"
    ? { ...check, detail_args: { provider: "groq", model: "whisper-large-v3" } } : check);
  await page.route("**/v1/readiness", (route) => route.fulfill({ json: { ready: true, checks } }));
  await page.route("**/v1/runtime/settings", (route) => route.fulfill({ json: {
    ui_locale: "en", whisper_model: "small", active_connection_id: "",
    asr_provider: "groq", connections: [],
  } }));

  await page.goto("/runtime-setup");
  const speech = page.getByTestId("runtime_setup.setup_guide.speech_recognition");
  await expect(speech).toHaveAttribute("data-status", "ready");
  await expect(speech).toContainText("Groq cloud transcription is selected and its saved key is present.");
  await expect(speech).not.toContainText("on this device");
  // Ready rows carry no action; cloud settings stay reachable in the open cloud disclosure.
  await expect(page.getByTestId("runtime_setup.setup_guide.speech_recognition.action")).toHaveCount(0);
  await expect(page.locator("#runtime-setup-cloud details")).toHaveAttribute("open", "");
});

test("Groq readiness opens cloud rescue when saved settings are unavailable", async ({ page }) => {
  const checks = readyReadiness.checks.map((check) => check.key === "speech_recognition"
    ? { ...check, detail_args: { provider: "groq", model: "whisper-large-v3" } } : check);
  await page.route("**/v1/readiness", (route) => route.fulfill({ json: { ready: true, checks } }));
  await page.route("**/v1/runtime/settings", (route) => route.fulfill({ status: 503, json: { detail: "offline" } }));

  await page.goto("/runtime-setup");
  const speech = page.getByTestId("runtime_setup.setup_guide.speech_recognition");
  await expect(speech).toHaveAttribute("data-status", "ready");
  await expect(speech).toContainText("Groq cloud transcription is selected");
  await expect(page.getByText("Saved cloud connections could not be loaded. Retry saved settings before changing Groq transcription.")).toBeVisible({ timeout: 15_000 });
  await expect(page.locator("#runtime-setup-cloud details")).toHaveAttribute("open", "");
  await expect(speech.getByRole("button")).toHaveCount(0);
  await expect(page.locator("#runtime-setup-whisper")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Retry saved settings" })).toBeVisible();
});
