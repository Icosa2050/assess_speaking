import { backend, injectDraftBridge, type Requests } from "../draftRecoveryFixture";
import { expect, test, type Page } from "../fixtures";

const wav = () => {
  const rate = 8000, seconds = 32, samples = rate * seconds;
  const bytes = Buffer.alloc(44 + samples * 2);
  bytes.write("RIFF", 0); bytes.writeUInt32LE(bytes.length - 8, 4); bytes.write("WAVEfmt ", 8);
  bytes.writeUInt32LE(16, 16); bytes.writeUInt16LE(1, 20); bytes.writeUInt16LE(1, 22);
  bytes.writeUInt32LE(rate, 24); bytes.writeUInt32LE(rate * 2, 28);
  bytes.writeUInt16LE(2, 32); bytes.writeUInt16LE(16, 34);
  bytes.write("data", 36); bytes.writeUInt32LE(samples * 2, 40);
  for (let i = 0; i < samples; i++) bytes.writeInt16LE(Math.round(2500 * Math.sin(2 * Math.PI * 220 * i / rate)), 44 + i * 2);
  return bytes;
};

const save = async (page: Page) => {
  await page.addInitScript(() => localStorage.setItem("vostavo.setup.age-band.v1", "18_plus"));
  await page.goto("/session-setup");
  await page.getByTestId("setup.speaker_id").fill("Alex");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: wav() });
  await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac", { timeout: 20000 });
  await expect(page.getByRole("button", { name: "Keep this selected file as the local take" })).toHaveCount(0);
};

for (const [label, viewport] of [["1360x900", { width: 1360, height: 900 }], ["1100x760", { width: 1100, height: 760 }]] as const) {
  test.describe(`draft recovery ${label}`, () => {
    test.use({ viewport });
    test("save, reload, resume, then explicit submit", async ({ page }) => {
      const requests = { uploads: 0, assessments: 0 };
      await injectDraftBridge(page); await backend(page, requests);
      await save(page);
      expect(requests).toEqual({ uploads: 0, assessments: 0 });
      await page.getByRole("link", { name: "Practice", exact: true }).click();
      await page.getByTestId("home.resume").click();
      await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac");
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toContainText("Alex");
      expect(requests).toEqual({ uploads: 0, assessments: 0 });
      await page.getByRole("button", { name: "Resume" }).click();
      await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac");
      expect(await page.locator("audio[controls]").evaluate(async node => {
        const audio = node as HTMLAudioElement;
        const bytes = await fetch(audio.src).then(response => response.arrayBuffer());
        return (await new AudioContext().decodeAudioData(bytes)).duration;
      })).toBeGreaterThan(30);
      expect(requests).toEqual({ uploads: 0, assessments: 0 });
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.assessments).toBe(1);
      expect(requests.uploads).toBe(1);
    });
    test("discard deletes only the local draft without uploading", async ({ page }) => {
      const requests = { uploads: 0, assessments: 0 };
      await injectDraftBridge(page); await backend(page, requests);
      await save(page);
      await page.reload();
      await page.getByRole("button", { name: "Discard draft and take" }).click();
      await expect(page.getByText(/Delete the local draft for Alex/)).toBeVisible();
      await page.getByRole("button", { name: "Discard draft and take" }).click();
      await expect(page.getByTestId("draft.entry")).toHaveCount(0);
      await page.reload();
      await expect(page.getByTestId("draft.recovery")).toHaveCount(0);
      expect(requests).toEqual({ uploads: 0, assessments: 0 });
    });
    test("lost assessment response reconciles after restart and clears only on a completed report", async ({ page }) => {
      const requests: Requests = { uploads: 0, assessments: 0, loseAssessmentResponse: true };
      await injectDraftBridge(page); await backend(page, requests);
      await save(page);
      expect(requests.uploads).toBe(0); expect(requests.assessments).toBe(0);
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.assessments).toBe(1);
      expect(requests.uploads).toBe(1);
      const submittedId = requests.assessmentId;
      await page.getByTestId("home.open_history").click();
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toContainText("Alex");
      await expect(page.getByTestId("draft.entry")).toContainText("in progress");
      expect(requests.uploads).toBe(1); expect(requests.assessments).toBe(1);
      expect(requests.assessmentId).toBe(submittedId);
      requests.assessmentStatus = "completed"; requests.reportId = "report-1";
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toHaveCount(0);
      expect(requests.uploads).toBe(1); expect(requests.assessments).toBe(1);
    });
    test("failed or cancelled reconciliation keeps the take and does not submit", async ({ page }) => {
      const requests: Requests = { uploads: 0, assessments: 0, loseAssessmentResponse: true };
      await injectDraftBridge(page); await backend(page, requests);
      await save(page);
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.assessments).toBe(1);
      await page.getByTestId("home.open_history").click();
      requests.assessmentStatus = "failed";
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toContainText("assessment failed");
      expect(requests.uploads).toBe(1); expect(requests.assessments).toBe(1);
      requests.assessmentStatus = "cancelled";
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toContainText("assessment was cancelled");
      expect(requests.uploads).toBe(1); expect(requests.assessments).toBe(1);
      const previousId = requests.assessmentId;
      await page.getByRole("button", { name: "Resume" }).click();
      await expect(page.getByTestId("speak.retry_assessment")).toBeEnabled();
      expect(requests.assessments).toBe(1);
      await page.getByTestId("speak.retry_assessment").click();
      await expect.poll(() => requests.assessments).toBe(2);
      expect(requests.assessmentId).not.toBe(previousId);
      expect(requests.uploads).toBe(1);
    });
    test("unknown assessment stays local and reuses the request ID only after Submit", async ({ page }) => {
      const requests: Requests = { uploads: 0, assessments: 0, loseAssessmentResponse: true };
      await injectDraftBridge(page); await backend(page, requests);
      await save(page);
      await page.getByTestId("speak.optional_context").locator("summary").click();
      await page.getByTestId("speak.label").fill("First label");
      await page.getByTestId("speak.notes").fill("First notes");
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.assessments).toBe(1);
      const submittedId = requests.assessmentId;
      requests.assessmentId = undefined;
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toContainText("Alex");
      expect(requests.uploads).toBe(1); expect(requests.assessments).toBe(1);
      await page.getByRole("button", { name: "Resume" }).click();
      await expect(page.getByTestId("speak.submit")).toBeEnabled();
      expect(requests.assessments).toBe(1);
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.assessments).toBe(2);
      expect(requests.assessmentId).toBe(submittedId);
      expect(requests.assessmentBodies?.[1]).toMatchObject({ label: "First label", notes: "First notes", request_id: submittedId });
      expect(requests.uploads).toBe(1);
    });
    test("lost terminal retry replays its frozen resume request after restart", async ({ page }) => {
      const requests: Requests = { uploads: 0, assessments: 0 };
      await injectDraftBridge(page); await backend(page, requests);
      await save(page);
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.assessments).toBe(1);
      const firstRequestId = requests.assessmentId;
      requests.assessmentStatus = "failed";
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toContainText("assessment failed");
      await page.getByRole("button", { name: "Resume" }).click();
      await expect(page.getByTestId("speak.retry_assessment")).toBeEnabled();
      requests.loseAssessmentResponse = true;
      await page.getByTestId("speak.retry_assessment").click();
      await expect.poll(() => requests.assessments).toBe(2);
      const retryRequestId = requests.assessmentId;
      expect(retryRequestId).not.toBe(firstRequestId);
      expect(requests.assessmentBodies?.[1]).toMatchObject({ resume_assessment_id: "assessment-1" });
      requests.assessmentId = undefined;
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toContainText("Alex");
      expect(requests.assessments).toBe(2);
      await page.getByRole("button", { name: "Resume" }).click();
      await expect(page.getByTestId("speak.submit")).toBeEnabled();
      expect(requests.assessments).toBe(2);
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.assessments).toBe(3);
      expect(requests.assessmentBodies?.[2]).toMatchObject({ request_id: retryRequestId,
        resume_assessment_id: "assessment-1" });
      expect(requests.uploads).toBe(1);
    });
    test("lost upload response is resolved by request ID without a second upload", async ({ page }) => {
      const requests: Requests = { uploads: 0, assessments: 0, loseUploadResponse: true };
      await injectDraftBridge(page); await backend(page, requests);
      await save(page);
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.uploads).toBe(1);
      expect(requests.assessments).toBe(0);
      const originalId = requests.uploadId;
      await page.reload();
      await expect(page.getByTestId("draft.entry")).toContainText("local helper has the upload");
      expect(requests.uploads).toBe(1); expect(requests.assessments).toBe(0);
      await page.getByRole("button", { name: "Resume" }).click();
      await expect(page.getByTestId("speak.submit")).toBeEnabled();
      await page.getByTestId("speak.submit").click();
      await expect.poll(() => requests.assessments).toBe(1);
      expect(requests.uploads).toBe(1);
      expect(requests.uploadId).toBe(originalId);
    });
  });
}

test("Italian draft confirmation keeps focus and cancels with Escape", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 760 });
  const requests = { uploads: 0, assessments: 0 };
  await injectDraftBridge(page); await backend(page, requests);
  await page.route("**/v1/runtime/preferences", route => route.fulfill({ json: { ui_locale: "it", whisper_model: "small" } }));
  await save(page);
  await page.locator('a[href="/settings"]').click();
  await page.getByTestId("settings.ui_locale").selectOption("it");
  await page.getByTestId("settings.save_preferences").click();
  await expect(page.getByText("Impostazioni salvate.")).toBeVisible();
  await page.locator('a[href="/"]').first().click();
  const startNew = page.getByTestId("home.start_new");
  await startNew.focus();
  await startNew.click();
  const dialog = page.getByRole("dialog", { name: "Conferma l'azione" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Annulla" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(startNew).toBeFocused();
  await startNew.click();
  await dialog.getByRole("button", { name: "Conferma" }).click();
  await expect(page).toHaveURL(/\/session-setup$/);
  expect(requests).toEqual({ uploads: 0, assessments: 0 });
});

test("restore warns about an imported retry parent and keeps the unsent take", async ({ page }) => {
  const requests = { uploads: 0, assessments: 0 };
  await injectDraftBridge(page); await backend(page, requests);
  await save(page);
  await page.evaluate(() => {
    const key = "draft-playwright-v1";
    const entries = JSON.parse(localStorage.getItem(key)!);
    entries[0].manifest.setup.retryOfSessionId = "imported-parent";
    entries[0].manifest.setup.retryGoalEligible = true;
    entries[0].manifest.setup.coachingGoal = "Finish clearly";
    localStorage.setItem(key, JSON.stringify(entries));
  });
  const transaction = "c".repeat(32);
  await page.route("**/v1/journal/status", route => route.fulfill({ json: { transaction: null, archived: [], completed: [] } }));
  await page.route("**/v1/journal/begin-restore", route => route.fulfill({ json: { id: transaction } }));
  await page.route(`**/v1/journal/${transaction}/restore`, route => route.fulfill({ json: {
    id: transaction, attempts: 1, restored_attempt_ids: ["imported-parent"], skipped_attempts: [],
    skipped_rehearsals: [], missing: [], browser: { sessions: [], recordings: [] },
  } }));
  await page.route(`**/v1/journal/${transaction}/commit`, route => route.fulfill({ json: { phase: "committed" } }));
  await page.route(`**/v1/journal/${transaction}/complete`, route => route.fulfill({ json: { phase: "complete" } }));
  await page.route("**/v1/history/imported-parent", route => route.fulfill({ json: {
    payload: { restored_from: { restored_at_ms: Date.now() + 1000 } },
  } }));
  await page.reload();
  await page.getByRole("button", { name: "Continue without resuming" }).click();
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  await expect(page.getByText(/Unfinished drafts and unsent recordings stay only on this Mac/).first()).toBeVisible();
  await page.getByLabel("Open backup ZIP").setInputFiles({ name: "backup.zip", mimeType: "application/zip", buffer: Buffer.from("synthetic") });
  const preview = page.getByRole("region", { name: /Restore 1 attempts/ });
  await expect(preview.getByRole("alert")).toContainText("1 local draft(s)");
  const commit = preview.getByRole("button", { name: "Restore these new items" });
  await expect(commit).toBeDisabled();
  await preview.getByLabel(/I understand that matching local drafts/).check();
  await commit.click();
  await expect(page.getByText("Backup restored.")).toBeVisible();
  await page.reload();
  await expect(page.getByText(/This draft refers to an attempt imported from a backup/)).toBeVisible();
  await page.getByRole("button", { name: "Resume" }).click();
  await expect(page.getByTestId("speak.recording_status")).toContainText("Saved on this Mac");
  expect(await page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1")!)[0].manifest.setup.retryOfSessionId)).toBe("");
  expect(requests).toEqual({ uploads: 0, assessments: 0 });
});
