import { readyReadiness } from "../readinessStub";
import { backend, injectDraftBridge, type Requests } from "../draftRecoveryFixture";
import { expect, test } from "../fixtures";
import { testWav } from "../testAudio";

test.use({ browserName: "webkit", launchOptions: {} });

test("WebKit asks before cloud Tutor upload and preserves consented retry", async ({ page }) => {
  const requests: Requests & { assessmentBodies: Record<string, unknown>[] } = {
    uploads: 0, assessments: 0, assessmentBodies: [],
  };
  await injectDraftBridge(page);
  await backend(page, requests);
  await page.route("**/v1/assessments/assessment-1/cancel", route => {
    requests.assessmentStatus = "cancelled";
    return route.fulfill({ json: { assessment_id: "assessment-1", status: "cancelled", phase: "cancelled",
      progress: 0, error: null, report_path: null, payload: null, summary: null } });
  });
  await page.route("**/v1/assessments/assessment-1", route => route.fulfill({ json: {
    assessment_id: "assessment-1", status: requests.assessmentStatus || "queued",
    phase: requests.assessmentStatus || "queued", progress: 0,
    error: null, report_path: null, payload: null, summary: null,
  } }));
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
    version: 1, available: true, tutor: readyReadiness.tutor, fingerprint: "a".repeat(64),
    audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "cloud", host: "openrouter.ai", local: false, mode: "paid" },
    fallback: null,
  } }));

  await page.goto("/runtime-setup");
  await page.getByText("Other ways", { exact: true }).click();
  await expect(page.getByTestId("runtime_connection.provider")).toHaveValue("openrouter");
  const model = page.getByTestId("runtime_connection.model");
  await expect(model).toHaveValue("__custom__");
  await expect(page.getByTestId("runtime_connection.custom_model")).toHaveValue("google/gemini-3.8-flash");
  await expect(model.locator('option[value="anthropic/claude-sonnet-5.5"]')).toHaveCount(0);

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
  await expect(consent).toBeFocused();
  await expect(consent).toContainText("OpenRouter (openrouter.ai), which sends them to Google");
  await expect(consent).toContainText("On paid routes, a provider may keep your transcript for safety or service operation");
  await expect(consent).toContainText("Vostavo asks providers on paid OpenRouter routes not to keep or collect your data");
  await expect(consent).toContainText("audio stay on this Mac");
  expect(requests.uploads).toBe(0);
  expect(requests.assessments).toBe(0);
  await consent.getByRole("button", { name: "Not now" }).click();
  expect(requests.uploads).toBe(0);
  await page.getByTestId("speak.submit").click();
  await consent.getByRole("button", { name: "Agree and get Tutor feedback" }).click();
  await expect.poll(() => requests.assessments).toBe(1);
  expect(requests.uploads).toBe(1);
  expect(requests.assessmentBodies[0]).toMatchObject({ cloud_feedback_consent: true });

  await page.getByTestId("speak.cancel_assessment").click();
  await expect(page.getByTestId("speak.retry_assessment")).toBeEnabled();
  await page.evaluate(() => localStorage.removeItem(`vostavo.tutor.cloud-consent.v4:${"a".repeat(64)}`));
  await page.getByTestId("speak.retry_assessment").click();
  await expect(consent).toBeVisible();
  expect(requests.assessments).toBe(1);
  await consent.getByRole("button", { name: "Agree and get Tutor feedback" }).click();
  await expect.poll(() => requests.assessments).toBe(2);
  expect(requests.assessmentBodies[1]).toMatchObject({ resume_assessment_id: "assessment-1", cloud_feedback_consent: true });
  expect(requests.uploads).toBe(1);
});

test("WebKit asks before sending a saved Rehearsal take to cloud Tutor", async ({ page }) => {
  const requests: Requests & { assessmentBodies: Record<string, unknown>[] } = {
    uploads: 0, assessments: 0, assessmentBodies: [],
  };
  await injectDraftBridge(page);
  await backend(page, requests);
  await page.route("**/v1/runtime/sharing", route => route.fulfill({ json: {
    version: 1, available: true, tutor: readyReadiness.tutor, fingerprint: "b".repeat(64),
    audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "google/gemini-3.8-flash", connection_id: "cloud", host: "openrouter.ai", local: false, mode: "paid" },
    fallback: null,
  } }));
  await page.goto("/");
  await page.evaluate(async () => {
    localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open("vostavo-rehearsals", 2);
      request.onupgradeneeded = () => {
        for (const name of ["sessions", "recordings", "maintenance"]) {
          if (!request.result.objectStoreNames.contains(name)) request.result.createObjectStore(name, name === "sessions" ? { keyPath: "id" } : undefined);
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
      request.onblocked = () => reject(new Error("Rehearsal database upgrade was blocked"));
    });
    const session = {
      version: 1, revision: 1, id: "synthetic-rehearsal", createdAt: new Date().toISOString(),
      language: "en", goal: "B1", speaker: "Synthetic learner", preparationSec: 300, phase: "review",
      parts: [{ id: "rehearsal_v1_en_B1_1", prompt: "Describe a memorable visit.", durationSec: 180,
        taskFamily: "personal_experience", recorded: true, audioId: "audio-1" }],
      runtime: { provider: "openrouter", model: "google/gemini-3.8-flash", baseUrl: "",
        whisper: "large-v3-turbo", feedbackLanguage: "en" },
    };
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(["sessions"], "readwrite");
      tx.objectStore("sessions").put(session);
      tx.oncomplete = () => resolve();
      tx.onabort = () => reject(tx.error);
    });
    db.close();
  });
  await page.goto("/rehearsal");
  await page.getByRole("button", { name: /EN.*Synthetic learner/ }).click();
  await page.getByTestId("rehearsal-analyse").click();
  const consent = page.getByTestId("rehearsal-cloud-tutor-consent");
  await expect(consent).toContainText("OpenRouter (openrouter.ai), which sends them to Google");
  await expect(consent).toContainText("Vostavo asks providers on paid OpenRouter routes not to keep or collect your data");
  await expect(consent).toContainText("audio stay on this Mac");
  expect(requests.uploads).toBe(0);
  expect(requests.assessments).toBe(0);
  await consent.getByRole("button", { name: "Not now" }).click();
  expect(requests.uploads).toBe(0);
  await page.getByTestId("rehearsal-analyse").click();
  await consent.getByRole("button", { name: "Agree and get Tutor feedback" }).click();
  await expect.poll(() => requests.assessments).toBe(1);
  expect(requests.uploads).toBe(0);
  expect(requests.assessmentBodies[0]).toMatchObject({ cloud_feedback_consent: true });
});
