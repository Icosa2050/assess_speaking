import { backend, injectDraftBridge, type Requests } from "../draftRecoveryFixture";
import { expect, test } from "../fixtures";
import { testWav } from "../testAudio";

for (const locale of ["en", "it"] as const) {
  test.describe(`saved Review resume ${locale}`, () => {
    test.use({ locale });
    test("opens the original running feedback by keyboard without another request", async ({ page }) => {
      const requests: Requests = { uploads: 0, assessments: 0 };
      await injectDraftBridge(page);
      await backend(page, requests);
      const payload = { meta: { learning_language: locale }, transcript_full: "A saved recorded answer.",
        metrics: { duration_sec: 32 }, report: { session_id: "report-1",
          input: { provider: "ollama", expected_language: locale, feedback_language: locale },
          scores: { final: null, llm: null }, rubric: null,
          checks: { language_pass: true, topic_pass: true, content_validity_pass: null,
            duration_pass: true, min_words_pass: true },
          warnings: ["llm_unavailable"], coaching: null } };
      await page.route("**/v1/assessments/assessment-1", route => route.fulfill({ json: {
        assessment_id: "assessment-1", status: "completed", phase: "done", progress: 1,
        error: null, report_path: "/tmp/report-1.json", payload, summary: null,
      } }));
      const paidRoute = { version: 1, available: true, fingerprint: "f".repeat(64),
        audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
        analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid",
          host: "openrouter.ai", local: false, mode: "paid" }, fallback: null };
      await page.route("**/v1/runtime", route => route.fulfill({ json: {
        configured: true, provider: "openrouter", model: "vendor/paid",
        base_url: "https://openrouter.ai/api/v1", requires_api_key: true, has_api_key: true,
      } }));
      await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
        ui_locale: locale, whisper_model: "large-v3-turbo", active_connection_id: "paid",
        tutor_intent: "tutor", tutor_revision: 1, connections: [{
          connection_id: "paid", provider_key: "openrouter", provider_choice: "openrouter",
          model: "vendor/paid", base_url: "https://openrouter.ai/api/v1", label: "Tutor",
          is_default: true, is_local: false, requires_api_key: true, has_api_key: true,
          secret_state: "present", provider_metadata: {},
        }],
      } }));
      await page.route("**/v1/runtime/sharing", route => route.fulfill({ json: paidRoute }));
      await page.route("**/v1/assessment-route", route => route.fulfill({ json: paidRoute }));
      await page.route("**/v1/history/report-1/resume-route", route => route.fulfill({ json: paidRoute }));
      let resumes = 0;
      await page.route("**/v1/history/report-1/resume", route => {
        resumes++;
        return route.fulfill({ status: 409, json: { detail: { code: "resume_running",
          detail: "Feedback for this recording is still running.", assessment_id: "asmt_running",
          provider: "openrouter", model: "vendor/old" } } });
      });
      let polls = 0;
      await page.route("**/v1/assessments/asmt_running", route => {
        polls++;
        return route.fulfill({ json: { assessment_id: "asmt_running", status: "running",
          phase: "running", progress: 0.5, error: null, payload: null, report_path: null, summary: null } });
      });
      await page.goto("/session-setup");
      await page.getByTestId("setup.speaker_id").fill(`resume-${locale}`);
      await page.getByTestId("setup.learning_language").selectOption(locale);
      await page.getByTestId("setup.recommended_start").click();
      await page.getByTestId("setup.continue").click();
      await page.getByTestId("speak.input_mode_upload").click();
      await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: testWav() });
      await expect(page.getByTestId("speak.submit")).toBeEnabled();
      await page.getByTestId("speak.submit").click();
      const firstConsent = page.getByTestId("speak-cloud-tutor-consent");
      await expect(firstConsent).toBeVisible();
      await firstConsent.getByRole("button", { name: locale === "it" ? "Acconsento e ricevo il feedback" : "Agree and get Tutor feedback" }).click();
      await expect(page).toHaveURL(/\/review$/);
      const resume = page.getByRole("button", { name: locale === "it" ? "Riprendi l’analisi incompleta" : "Resume unfinished analysis" });
      await expect(resume).toBeEnabled();
      await resume.click();
      const consent = page.getByTestId("review-cloud-tutor-consent");
      await expect(consent).toBeVisible();
      await consent.getByRole("button", { name: locale === "it" ? "Acconsento e ricevo il feedback" : "Agree and get Tutor feedback" }).click();
      const alert = page.getByRole("alert").filter({ hasText: locale === "it" ? "ancora in corso" : "still running" });
      await expect(alert).toContainText("openrouter · vendor/old");
      expect(resumes).toBe(1);
      const open = alert.getByRole("button", { name: locale === "it" ? "Apri il feedback in corso" : "Open running feedback" });
      await open.focus();
      await page.keyboard.press("Enter");
      await expect.poll(() => polls).toBeGreaterThan(0);
      expect(resumes).toBe(1);
    });
  });
}
