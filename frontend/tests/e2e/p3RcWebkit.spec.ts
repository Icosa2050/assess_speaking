import { backend, injectDraftBridge, type Requests } from "../draftRecoveryFixture";
import { readyReadiness, stubReadyReadiness } from "../readinessStub";
import { expect, test, type Page } from "../fixtures";

test.use({ browserName: "webkit", launchOptions: {} });

const wav = () => {
  const rate = 8000, seconds = 32, samples = rate * seconds;
  const bytes = Buffer.alloc(44 + samples * 2);
  bytes.write("RIFF", 0); bytes.writeUInt32LE(bytes.length - 8, 4); bytes.write("WAVEfmt ", 8);
  bytes.writeUInt32LE(16, 16); bytes.writeUInt16LE(1, 20); bytes.writeUInt16LE(1, 22);
  bytes.writeUInt32LE(rate, 24); bytes.writeUInt32LE(rate * 2, 28);
  bytes.writeUInt16LE(2, 32); bytes.writeUInt16LE(16, 34); bytes.write("data", 36);
  bytes.writeUInt32LE(samples * 2, 40);
  for (let i = 0; i < samples; i++) bytes.writeInt16LE(Math.round(2500 * Math.sin(2 * Math.PI * 220 * i / rate)), 44 + i * 2);
  return bytes;
};

const chooseTask = async (page: Page) => {
  await page.goto("/session-setup");
  await page.getByTestId("setup.speaker_id").fill("P3");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
};

test("mic permission pending offers upload with honest guidance", async ({ page }) => {
  await stubReadyReadiness(page);
  await chooseTask(page);
  await expect(page.getByTestId("setup.runtime_callout")).toContainText("allow Vostavo to use the microphone");
  await expect(page.getByTestId("setup.continue")).toHaveText("Continue with upload");
  await page.getByTestId("setup.continue").click();
  await expect(page.getByTestId("speak.input_mode_upload")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("speak.input_mode_record").click();
  await expect(page.getByTestId("speak.record_start")).toBeDisabled();
  await expect(page.getByTestId("speak.input_mode_upload")).toBeEnabled();
});

test("label entered before a take survives automatic saving and relaunching", async ({ page }) => {
  const requests: Requests = { uploads: 0, assessments: 0 };
  await injectDraftBridge(page); await backend(page, requests);
  await chooseTask(page);
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.optional_context").locator("summary").click();
  await page.getByTestId("speak.label").fill("Verona P3");
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: wav() });
  await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac", { timeout: 20000 });
  await expect.poll(() => page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1")!)[0].manifest.setup.labelInput)).toBe("Verona P3");
  await page.reload();
  await page.getByRole("button", { name: "Resume" }).click();
  await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac");
  await expect(page.getByTestId("speak.label")).toHaveValue("Verona P3");
  await page.getByTestId("speak.submit").click();
  await expect.poll(() => requests.assessmentBodies?.[0]?.label).toBe("Verona P3");
});

test("completed playback locks Submit and offers View result without a duplicate assessment", async ({ page }) => {
  const requests: Requests = { uploads: 0, assessments: 0 };
  await backend(page, requests);
  let completed = false;
  await page.route("**/v1/assessments/assessment-1", route => route.fulfill({ json: completed ? {
    assessment_id: "assessment-1", status: "completed", phase: "finalizing_report", progress: 1,
    error: null, report_path: "/tmp/report-1.json",
    payload: { metrics: { duration_sec: 32 }, report: { session_id: "report-1",
      scores: { final: 3.5, band: 4, mode: "hybrid" },
      checks: { language_pass: true, topic_pass: true, content_validity_pass: true,
        duration_pass: true, min_words_pass: true },
      transcript: { text: "A recorded answer." }, coaching: { coach_summary: "Clear structure." },
    } },
    summary: { score_overall: 3.5, band: "4", next_focus: "Clear structure." },
  } : {
    assessment_id: "assessment-1", status: "queued", phase: "queued", progress: 0,
    error: null, report_path: null, payload: null, summary: null,
  } }));
  await chooseTask(page);
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: wav() });
  await expect(page.getByTestId("speak.submit")).toBeEnabled();
  await page.getByTestId("speak.submit").click();
  await expect.poll(() => requests.assessments).toBe(1);
  const pendingCount = () => page.evaluate(() => Object.keys(localStorage)
    .filter(key => key.startsWith("vostavo.pending-submission.v1.")).length);
  await expect.poll(pendingCount).toBe(1);
  const player = page.locator("audio[src]");
  await player.evaluate(async audio => { await (audio as HTMLAudioElement).play(); });
  const playbackAt = await player.evaluate(audio => (audio as HTMLAudioElement).currentTime);
  completed = true;
  await expect(page.getByTestId("speak.view_result")).toBeVisible({ timeout: 10_000 });
  await expect.poll(() => player.evaluate(audio => (audio as HTMLAudioElement).currentTime)).toBeGreaterThan(playbackAt + 0.1);
  await expect.poll(pendingCount).toBe(0);
  await expect(page.getByTestId("speak.submit")).toBeDisabled();
  await expect(page.getByTestId("speak.input_mode_upload")).toBeDisabled();
  expect(requests.assessments).toBe(1);
  await page.getByTestId("speak.view_result").click();
  await expect(page).toHaveURL(/\/review$/);
  await expect(page.getByTestId("review-summary")).toBeVisible();
  expect(requests.assessments).toBe(1);
});

test("completed playback opens Review at the end even without WebKit pause or ended events", async ({ page }) => {
  const requests: Requests = { uploads: 0, assessments: 0 };
  await backend(page, requests);
  let completed = false;
  await page.route("**/v1/assessments/assessment-1", route => route.fulfill({ json: completed ? {
    assessment_id: "assessment-1", status: "completed", phase: "finalizing_report", progress: 1,
    error: null, report_path: "/tmp/report-1.json",
    payload: { metrics: { duration_sec: 32 }, report: { session_id: "report-1",
      scores: { final: 3.5, band: 4, mode: "hybrid" },
      checks: { language_pass: true, topic_pass: true, content_validity_pass: true,
        duration_pass: true, min_words_pass: true },
      transcript: { text: "A recorded answer." }, coaching: { coach_summary: "Clear structure." },
    } },
    summary: { score_overall: 3.5, band: "4", next_focus: "Clear structure." },
  } : {
    assessment_id: "assessment-1", status: "queued", phase: "queued", progress: 0,
    error: null, report_path: null, payload: null, summary: null,
  } }));
  await chooseTask(page);
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: wav() });
  await page.getByTestId("speak.submit").click();
  const player = page.locator("audio[src]");
  await player.evaluate(async audio => { await (audio as HTMLAudioElement).play(); });
  completed = true;
  await expect(page.getByTestId("speak.view_result")).toBeVisible({ timeout: 10_000 });
  await player.evaluate(audio => {
    const media = audio as HTMLAudioElement;
    media.addEventListener("pause", event => event.stopImmediatePropagation(), true);
    media.addEventListener("ended", event => event.stopImmediatePropagation(), true);
    media.currentTime = media.duration - 0.05;
    media.dispatchEvent(new Event("timeupdate", { bubbles: true }));
  });
  await expect(page).toHaveURL(/\/review$/, { timeout: 5_000 });
  await expect(page.getByTestId("review-summary")).toBeVisible();
  expect(requests.assessments).toBe(1);
});

test("leaving with an auto-saved take keeps it available", async ({ page }) => {
  const requests: Requests = { uploads: 0, assessments: 0 };
  await injectDraftBridge(page); await backend(page, requests);
  await chooseTask(page);
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: wav() });
  await expect(page.getByTestId("speak.submit")).toBeEnabled();
  await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac");
  await page.getByRole("link", { name: "Progress", exact: true }).click();
  await expect(page).toHaveURL(/\/history$/);
  expect(await page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1") || "[]")[0].manifest.take.mime)).toBe("audio/wav");
  expect(requests).toMatchObject({ uploads: 0, assessments: 0 });
});

test("replacing an unkept CAF explains that no recovery copy exists", async ({ page }) => {
  const requests: Requests = { uploads: 0, assessments: 0 };
  await injectDraftBridge(page); await backend(page, requests);
  await chooseTask(page);
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.caf", mimeType: "audio/x-caf", buffer: Buffer.from("caf") });
  await expect(page.getByTestId("speak.local_recovery_notice")).toContainText("cannot be saved or assessed");
  await page.getByRole("link", { name: "Progress", exact: true }).click();
  await expect(page.getByRole("dialog", { name: "Confirm action" })).toContainText("no local recovery copy");
  await page.getByTestId("local-confirm-cancel").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "replacement.webm", mimeType: "audio/webm", buffer: Buffer.from("webm") });
  const dialog = page.getByRole("dialog", { name: "Confirm action" });
  await expect(dialog).toContainText("Replace this selected CAF file?");
  await expect(dialog).toContainText("It has no local recovery copy");
  await expect(dialog).not.toContainText("saved take remains");
  expect(requests).toMatchObject({ uploads: 0, assessments: 0 });
});

test("interrupted Ollama coaching keeps the estimate and gives a Resume instruction", async ({ page }) => {
  const requests: Requests = { uploads: 0, assessments: 0 };
  await backend(page, requests);
  const payload = {
    meta: { learning_language: "it" }, transcript_full: "Ho parlato del mio viaggio.", metrics: { duration_sec: 32 },
    report: { session_id: "report-1", input: { expected_language: "it" },
      scores: { final: 3.1, band: "3", mode: "hybrid", llm: 3.1, deterministic: 3.1 },
      checks: { language_pass: true, topic_pass: true, content_validity_pass: true, duration_pass: true, min_words_pass: true },
      rubric: { recurring_grammar_errors: [], coherence_issues: [] }, warnings: ["coaching_unavailable"],
      requires_human_review: true, coaching: null },
  };
  const route = { version: 1, available: true, tutor: readyReadiness.tutor, fingerprint: "a".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null };
  await page.route("**/v1/assessments/assessment-1", route => route.fulfill({ json: {
    assessment_id: "assessment-1", status: "completed", phase: "done", progress: 1,
    error: null, report_path: "/tmp/report-1.json", payload,
    summary: { score_overall: 3.1, band: "3", next_focus: "" },
  } }));
  await page.route("**/v1/history/report-1/resume-route", request => request.fulfill({ json: route }));
  await page.route("**/v1/history/report-1/resume", request => request.fulfill({ json: { assessment_id: "assessment-coaching", status: "queued" } }));
  await page.route("**/v1/assessments/assessment-coaching", request => request.fulfill({ json: {
    assessment_id: "assessment-coaching", status: "failed", phase: "failed", progress: 1,
    error: { code: "runtime_error", detail: "[Errno 61] Connection refused" },
    payload, report_path: "/tmp/report-1.json", summary: { score_overall: 3.1, band: "3", next_focus: "" },
  } }));
  await chooseTask(page);
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: wav() });
  await expect(page.getByTestId("speak.submit")).toBeEnabled();
  await page.getByTestId("speak.submit").click();
  await expect(page).toHaveURL(/\/review$/);
  await expect(page.getByTestId("review-result-estimate")).toContainText("3.1/5");
  await page.getByRole("button", { name: "Resume unfinished analysis" }).click();
  await expect(page.getByRole("alert")).toContainText("Open Ollama, then Resume");
  await expect(page.getByRole("alert")).not.toContainText("Errno 61");
  await expect(page.getByTestId("review-result-estimate")).toContainText("3.1/5");
});

test("WebKit asks for current cloud consent before resuming a local assessment", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("vostavo.setup.age-band.v1", "18_plus"));
  const requests: Requests = { uploads: 0, assessments: 0 };
  await backend(page, requests);
  const payload = {
    meta: { learning_language: "it" }, transcript_full: "Ho parlato del mio viaggio.", metrics: { duration_sec: 32 },
    report: { session_id: "report-1", input: { expected_language: "it" },
      scores: { final: 3.1, band: "3", mode: "hybrid", llm: 3.1, deterministic: 3.1 },
      checks: { language_pass: true, topic_pass: true, content_validity_pass: true, duration_pass: true, min_words_pass: true },
      rubric: { recurring_grammar_errors: [], coherence_issues: [] }, warnings: ["coaching_unavailable"],
      requires_human_review: true, coaching: null },
  };
  await page.route("**/v1/assessments/assessment-1", route => route.fulfill({ json: {
    assessment_id: "assessment-1", status: "completed", phase: "done", progress: 1,
    error: null, report_path: "/tmp/report-1.json", payload,
    summary: { score_overall: 3.1, band: "3", next_focus: "" },
  } }));
  const cloudRoute = { version: 1, available: true, tutor: readyReadiness.tutor, fingerprint: "f".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "chatgpt", model: "gpt-test", connection_id: "account", host: "chatgpt.com", local: false, mode: "" }, fallback: null };
  await page.route("**/v1/history/report-1/resume-route", route => route.fulfill({ json: cloudRoute }));
  const resumes: Record<string, unknown>[] = [];
  await page.route("**/v1/history/report-1/resume", route => {
    resumes.push(route.request().postDataJSON() as Record<string, unknown>);
    return route.fulfill({ json: { assessment_id: "assessment-cloud", status: "queued" } });
  });
  await page.route("**/v1/assessments/assessment-cloud", route => route.fulfill({ json: {
    assessment_id: "assessment-cloud", status: "queued", phase: "queued", progress: 0,
    error: null, report_path: null, payload: null, summary: null,
  } }));
  await chooseTask(page);
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: wav() });
  await expect(page.getByTestId("speak.submit")).toBeEnabled();
  await page.getByTestId("speak.submit").click();
  await expect(page).toHaveURL(/\/review$/);
  await page.getByRole("button", { name: "Resume unfinished analysis" }).click();
  const consent = page.getByTestId("review-cloud-tutor-consent");
  await expect(consent).toContainText("Your recording and audio stay on this Mac");
  await expect(consent).toContainText("go to ChatGPT (OpenAI) at chatgpt.com for feedback");
  await expect(consent).toContainText("Agree and get Tutor feedback");
  expect(resumes).toHaveLength(0);
  await consent.getByRole("button", { name: "Not now" }).click();
  expect(resumes).toHaveLength(0);
  await page.getByRole("button", { name: "Resume unfinished analysis" }).click();
  await consent.getByRole("button", { name: "Agree and get Tutor feedback" }).click();
  await expect.poll(() => resumes.length).toBe(1);
  expect(resumes[0]).toMatchObject({ cloud_feedback_consent: true, sharing_fingerprint: cloudRoute.fingerprint });
});
