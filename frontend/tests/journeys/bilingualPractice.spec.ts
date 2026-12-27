import { assertCapturedDuration, calibrateMicrophone } from "./microphone";
import { expect, test, type Page, type APIRequestContext } from "../fixtures";
import { readFileSync } from "node:fs";
import path from "node:path";

const backend = process.env.VOSTAVO_FIXTURE_BACKEND_URL!;
const samples = { B1: "travel_story.wav", B2: "remote_work.wav", C1: "public_debate.wav" };
type Language = "en" | "it";
type Goal = keyof typeof samples;

const localizedServiceError = (language: Language, code: string): string => {
  const messages = JSON.parse(readFileSync(new URL(`../../../locales/${language}.json`, import.meta.url), "utf8")) as
    { speak: { service_error: string } };
  return messages.speak.service_error.replace("{code}", code);
};

async function configure(request: APIRequestContext, language: Language) {
  const response = await request.put(`${backend}/v1/runtime/settings`, { data: {
    ui_locale: language, whisper_model: "large-v3-turbo",
    connection: { provider_choice: "ollama_local", label: "Journey fixture inference", model: "journey-fixture", base_url: "http://127.0.0.1:11434/v1" },
  } });
  expect(response.ok()).toBeTruthy();
}

async function setup(page: Page, language: Language, goal: Goal, speaker: string, theme?: string) {
  await page.goto("/session-setup");
  await page.getByTestId("setup.speaker_id").fill(speaker);
  await page.getByTestId("setup.customize_details").click();
  await page.getByTestId("setup.learning_language").selectOption(language);
  await page.getByTestId("setup.cefr").selectOption(goal);
  if (theme) {
    await page.getByTestId("setup.advanced_topic").click();
    await page.getByTestId("setup.custom_theme").fill(theme);
  }
  await page.getByTestId("setup.duration").selectOption("90");
  await page.getByTestId("setup.continue").click();
  await expect(page).toHaveURL(/\/speak$/);
  await expect(page.getByTestId("speak.session_summary")).toContainText(goal);
}

async function upload(page: Page, language: Language, goal: Goal) {
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles(path.join(process.env.VOSTAVO_JOURNEY_AUDIO_DIR!, language, goal, samples[goal]));
  await expect(page.getByTestId("speak.submit")).toBeEnabled();
}

async function submit(page: Page) {
  const responsePromise = page.waitForResponse(response =>
    new URL(response.url()).pathname === "/v1/assessments" && response.request().method() === "POST");
  await page.getByTestId("speak.submit").click();
  const response = await responsePromise;
  expect(response.ok()).toBeTruthy();
  return { body: response.request().postDataJSON(), id: (await response.json()).assessment_id as string };
}

async function review(page: Page, language: Language) {
  await expect(page).toHaveURL(/\/review$/, { timeout: 45_000 });
  await expect(page.getByTestId("review-summary")).toBeVisible();
  await expect(page.getByTestId("review-transcript")).toHaveValue(language === "en" ? /I visited a library/ : /Ieri ho visitato una biblioteca/);
  await expect(page.getByTestId("review-next-step-card")).toBeVisible();
}

// Verify displayed evidence against the persisted API rows, not fixture score guesses.
async function assertHistory(page: Page, request: APIRequestContext, speaker: string, language: Language, sessions: string[]) {
  await page.getByTestId("history-speaker-filter").selectOption(speaker);
  await page.getByTestId("history-language-filter").selectOption(language);
  await expect(page.getByTestId("history-detail-caption")).toContainText(sessions.at(-1)!);
  const cards = page.getByTestId("history-attempts-list").locator('[data-testid^="history-attempt-card-"]');
  await expect(cards).toHaveCount(sessions.length);
  expect(await cards.evaluateAll(elements => elements.map(el => el.getAttribute("data-testid"))))
    .toEqual([...sessions].reverse().map(id => `history-attempt-card-${id}`));
  const progress = page.getByTestId("practice-progress");
  const saved = (await (await request.get(`${backend}/v1/history`)).json()).items;
  const rows = sessions.map(id => saved.find((row: { session_id: string }) => row.session_id === id));
  const score = new Intl.NumberFormat(language, { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(Number(rows.at(-1).final_score));
  const displayedTenth = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1, useGrouping: false });
  await expect(cards.first()).toContainText(score);
  await expect(page.getByTestId("history-detail-digest-score")).toContainText(score);
  const metricPicker = progress.locator('select').first();
  for (const metric of ["final_score", "duration_sec", "elapsed_wpm", "pause_total_sec"]) {
    await metricPicker.selectOption(metric);
    const circles = progress.locator("svg circle");
    await expect(circles).toHaveCount(sessions.length);
    const maximum = metric === "final_score" ? 5 : Math.max(1, ...rows.map(row => Number(row[metric])));
    const positions = await circles.evaluateAll(elements => elements.map(el => Number(el.getAttribute("cy"))));
    rows.forEach((row, index) => expect(positions[index]).toBeCloseTo(174 - Number(row[metric]) / maximum * 140, 4));
    await expect(progress.locator("svg polyline")).toHaveCount(sessions.length > 1 ? 1 : 0);
    await expect(progress.locator("svg desc")).toHaveText(new RegExp(`^${sessions.length} `));
    if (sessions.length > 1) {
      const labels = await progress.locator('svg text[y="204"]').allTextContents();
      const sameDay = new Date(rows[0].timestamp).toISOString().slice(0, 10) === new Date(rows.at(-1).timestamp).toISOString().slice(0, 10);
      const axis = (stamp: string) => new Intl.DateTimeFormat(language, { timeZone: "UTC", ...(sameDay
        ? { hour: "2-digit", minute: "2-digit", second: "2-digit" } as const
        : { month: "short", day: "numeric" } as const) }).format(new Date(stamp));
      expect(labels).toEqual([axis(rows[0].timestamp), axis(rows.at(-1).timestamp)]);
    }
    if (sessions.length > 1) {
      const cells = page.getByTestId("practice-comparison").locator("tbody tr").nth(["final_score", "elapsed_wpm", "duration_sec", "pause_total_sec"].indexOf(metric)).locator("td");
      const before = Number(rows.at(-2)[metric]);
      const after = Number(rows.at(-1)[metric]);
      const displayedBefore = Number(displayedTenth.format(before));
      const displayedAfter = Number(displayedTenth.format(after));
      const delta = Math.round((displayedAfter - displayedBefore) * 10) / 10 || 0;
      const format = (value: number) => new Intl.NumberFormat(language, { maximumFractionDigits: 1 }).format(value);
      await expect(cells).toHaveText([format(before), format(after), `${delta > 0 ? "+" : ""}${format(delta)}`]);
    }
  }
  await metricPicker.selectOption("final_score");
  // Count distinct days, including the rare run that crosses midnight or Monday.
  const now = new Date();
  const monday = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));
  monday.setUTCDate(monday.getUTCDate() - (monday.getUTCDay() + 6) % 7);
  const days = new Set(rows.filter(row => Date.parse(row.timestamp) >= monday.getTime()).map(row => new Date(row.timestamp).toISOString().slice(0, 10)));
  await expect(page.getByTestId("practice-rhythm").locator('[data-completed="true"]')).toHaveCount(days.size);
}

for (const language of ["en", "it"] as const) {
  test.describe(language, () => {
  test.use({ locale: language, timezoneId: "UTC" });
  for (const goal of ["B1", "B2", "C1"] as const) {
    test(`${language} ${goal}: upload → review → microphone retry → saved history → playback → retry`, async ({ page, request }, testInfo) => {
      await configure(request, language);
      const speaker = `journey-${language}-${goal}`;
      await setup(page, language, goal, speaker);
      await upload(page, language, goal);
      const first = await submit(page);
      expect(first.body).toMatchObject({ expected_language: language, feedback_language: language, target_cefr: goal, retry_of_session_id: "" });
      expect(first.body.prompt_text.length).toBeGreaterThan(10);
      await review(page, language);
      const firstStatus = await (await request.get(`${backend}/v1/assessments/${first.id}`)).json();
      const firstSession = firstStatus.payload.report.session_id;
      expect(firstStatus.payload.report.tutor.summary).toBe("Fixture Tutor feedback");
      expect(firstStatus.payload.report.tutor.errors).toEqual([]);
      await expect(page.getByTestId("review-tutor")).toBeVisible();
      await page.screenshot({ path: testInfo.outputPath(`${language}-${goal}-tutor-review.png`), fullPage: true });
      expect(firstSession).not.toBe(first.id);
      await page.getByTestId("review-action-view-history").click();
      await assertHistory(page, request, speaker, language, [firstSession]);
      await expect(page.getByTestId("practice-comparison").locator("table")).toHaveCount(0);
      await expect(page.getByTestId("practice-progress").locator("audio")).toHaveCount(1);
      await page.getByTestId("practice-rhythm").getByRole("combobox").selectOption("3");
      await page.getByTestId("practice-retry").click();
      await expect(page.getByTestId("speak.submit")).toBeDisabled();
      await page.getByTestId("speak.input_mode_record").click();
      await calibrateMicrophone(page, "/speak");
      await page.getByTestId("speak.record_start").click();
      await expect(page.getByTestId("speak.record_stop")).toBeVisible();
      // MediaRecorder needs real elapsed audio, not a fake timer.
      await page.waitForTimeout(45_000);
      await page.getByTestId("speak.record_stop").click();
      await expect(page.getByTestId("speak.submit")).toBeEnabled();
      await assertCapturedDuration(page);
      const second = await submit(page);
      expect(second.body).toMatchObject({ expected_language: language, target_cefr: goal, retry_of_session_id: firstSession, feedback_language: language, prompt_text: first.body.prompt_text, target_duration_sec: 90 });
      await review(page, language);
      const secondStatus = await (await request.get(`${backend}/v1/assessments/${second.id}`)).json();
      const secondSession = secondStatus.payload.report.session_id;
      expect(secondStatus.payload.report.checks.duration_pass).toBe(true);
      expect(secondStatus.payload.report.checks.speaking_time_ratio_pass).toBe(false);
      const duration = secondStatus.payload.report.metrics.duration_sec;
      expect(duration).toBeGreaterThan(1);
      expect(duration).toBeGreaterThanOrEqual(30);
      expect(duration).toBeLessThan(55);
      const rows = (await (await request.get(`${backend}/v1/history`)).json()).items;
      const secondRow = rows.find((row: { session_id: string }) => row.session_id === secondSession);
      expect(secondRow.elapsed_wpm).toBeCloseTo(secondRow.word_count * 60 / duration, 1);
      const stored = await (await request.get(`${backend}/v1/history/${secondSession}`)).json();
      expect(stored.payload.report.tutor).toEqual(firstStatus.payload.report.tutor);
      expect(stored.payload.report.input.coaching_prompt_version).toBe("tutor_single_v2");
      expect(stored.payload.meta.practice).toMatchObject({ goal, prompt_text: first.body.prompt_text, retry_of_session_id: firstSession });
      await page.getByTestId("review-action-view-history").click();
      await assertHistory(page, request, speaker, language, [firstSession, secondSession]);
      await expect(page.getByTestId("practice-progress").locator("svg circle")).toHaveCount(2);
      await expect(page.getByTestId("practice-comparison").locator("tbody tr")).toHaveCount(4);
      const earlierAudio = page.locator(`audio[src$="/${firstSession}/audio"]`);
      await earlierAudio.evaluate(async (element: HTMLAudioElement) => { await element.play(); });
      await expect.poll(() => earlierAudio.evaluate((element: HTMLAudioElement) => element.currentTime)).toBeGreaterThan(0);
      await earlierAudio.evaluate((element: HTMLAudioElement) => { element.pause(); element.currentTime = 1; });
      await expect.poll(() => earlierAudio.evaluate((element: HTMLAudioElement) => element.seeking)).toBe(false);
      expect(await earlierAudio.evaluate((element: HTMLAudioElement) => element.currentTime)).toBeCloseTo(1, 1);
      const recordedAudio = page.locator(`audio[src$="/${secondSession}/audio"]`);
      await recordedAudio.evaluate(async (element: HTMLAudioElement) => { await element.play(); });
      await expect.poll(() => recordedAudio.evaluate((element: HTMLAudioElement) => element.currentTime)).toBeGreaterThan(0);
      await recordedAudio.evaluate((element: HTMLAudioElement) => element.pause());
      const range = await request.get(`${backend}/v1/history/${firstSession}/audio`, { headers: { Range: "bytes=0-63" } });
      expect(range.status()).toBe(206);
      expect((await range.body()).length).toBe(64);
      await page.reload();
      await page.getByTestId("history-language-filter").selectOption(language);
      await expect(page.getByTestId("practice-rhythm").getByRole("combobox")).toHaveValue("3");
      // Reload deliberately drops the in-memory draft; disk-backed reports must survive.
      await expect(page.getByTestId("history-detail-caption")).toContainText(secondSession);
      await expect(page.getByTestId("practice-progress")).toContainText(goal);
      await expect(page.getByTestId("review-tutor")).toContainText("Fixture Tutor feedback");
      await expect(page.getByTestId("practice-comparison").locator("tbody tr")).toHaveCount(4);
      await page.screenshot({ path: testInfo.outputPath(`${language}-${goal}-desktop.png`), fullPage: true });
      await page.setViewportSize({ width: 360, height: 800 });
      await expect(page.getByTestId("practice-retry")).toBeVisible();
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
      await page.screenshot({ path: testInfo.outputPath(`${language}-${goal}-mobile.png`), fullPage: true });
      await page.getByTestId("practice-retry").click();
      await expect(page).toHaveURL(/\/speak$/);
      await expect(page.getByTestId("speak.session_summary")).toContainText(goal);
      await expect(page.getByTestId("speak.submit")).toBeDisabled();
      await upload(page, language, goal);
      const third = await submit(page);
      expect(third.body).toMatchObject({ expected_language: language, target_cefr: goal, prompt_text: first.body.prompt_text, retry_of_session_id: secondSession, target_duration_sec: 90, feedback_language: language });
      await review(page, language);
      const thirdStatus = await (await request.get(`${backend}/v1/assessments/${third.id}`)).json();
      const thirdSession = thirdStatus.payload.report.session_id;
      await page.getByTestId("review-action-view-history").click();
      await assertHistory(page, request, speaker, language, [firstSession, secondSession, thirdSession]);
      await expect(page.locator(`audio[src$="/${secondSession}/audio"]`)).toHaveCount(1);
      await expect(page.locator(`audio[src$="/${thirdSession}/audio"]`)).toHaveCount(1);
      await page.getByTestId(`history-attempt-card-${firstSession}`).click();
      await expect(page.getByTestId("history-detail-caption")).toContainText(firstSession);
      await expect(page.getByTestId("practice-progress").locator("svg circle")).toHaveCount(1);
      await expect(page.getByTestId("practice-comparison").locator("table")).toHaveCount(0);
      await page.getByTestId(`history-attempt-card-${thirdSession}`).click();
      await expect(page.getByTestId("practice-progress").locator("svg circle")).toHaveCount(3);
      await page.screenshot({ path: testInfo.outputPath(`${language}-${goal}-third-attempt-mobile.png`), fullPage: true });
      await page.reload();
      await assertHistory(page, request, speaker, language, [firstSession, secondSession, thirdSession]);
      await page.setViewportSize({ width: 1280, height: 1000 });
      await page.getByTestId("practice-progress").scrollIntoViewIfNeeded();
      await page.screenshot({ path: testInfo.outputPath(`${language}-${goal}-progress-overview.png`) });
    });
  }

  test(`${language}: upload error, assessment failure, cancellation and recovery`, async ({ page, request }) => {
    await configure(request, language);
    await setup(page, language, "B1", `recovery-${language}`, "journey-fixture-failure");
    const empty = await request.post(`${backend}/v1/uploads`, { multipart: { file: { name: "empty.wav", mimeType: "audio/wav", buffer: Buffer.alloc(0) } } });
    expect(empty.status()).toBe(400);
    await upload(page, language, "B1");
    await page.route("**/v1/uploads", route => route.fulfill({ status: 503, json: { detail: { code: "runtime_error", detail: "Temporary upload failure" } } }), { times: 1 });
    await page.getByTestId("speak.submit").click();
    await expect(page.getByTestId("speak.status_panel")).toContainText(localizedServiceError(language, "runtime_error"));
    await expect(page.getByTestId("speak.status_panel")).not.toContainText("Temporary upload failure");
    await expect(page.getByTestId("speak.submit")).toBeEnabled();
    const failed = await submit(page);
    await expect.poll(async () => (await (await request.get(`${backend}/v1/assessments/${failed.id}`)).json()).status).toBe("failed");
    const failedStatus = await (await request.get(`${backend}/v1/assessments/${failed.id}`)).json();
    await expect(page.getByTestId("speak.status_panel")).toContainText(localizedServiceError(language, failedStatus.error.code));
    await expect(page.getByTestId("speak.status_panel")).not.toContainText("Journey fixture: assessment failed");
    await expect(page.getByTestId("speak.retry_assessment")).toBeEnabled();
    await expect(page.getByTestId("speak.submit")).toHaveCount(0);
    await setup(page, language, "B1", `recovery-${language}`, "journey-fixture-cancel");
    await upload(page, language, "B1");
    const cancelled = await submit(page);
    await expect.poll(async () => (await (await request.get(`${backend}/v1/assessments/${cancelled.id}`)).json()).phase).toBe("scoring_rubric");
    await page.getByTestId("speak.cancel_assessment").click();
    await expect.poll(async () => (await (await request.get(`${backend}/v1/assessments/${cancelled.id}`)).json()).status).toBe("cancelled");
    await expect(page.getByTestId("speak.retry_assessment")).toBeEnabled();
    await expect(page.getByTestId("speak.submit")).toHaveCount(0);
    await setup(page, language, "B1", `recovery-${language}`, "My library / La biblioteca");
    await upload(page, language, "B1");
    await submit(page);
    await review(page, language);
    expect((await (await request.get(`${backend}/v1/assessments/${cancelled.id}`)).json()).status).toBe("cancelled");
    const history = await (await request.get(`${backend}/v1/history`)).json();
    expect(history.items.filter((row: { speaker_id: string }) => row.speaker_id === `recovery-${language}`)).toHaveLength(1);
  });
  test(`${language}: changed goals and languages stay separate; missing audio is recoverable`, async ({ page, request }) => {
    await configure(request, language);
    const speaker = `isolation-${language}`;
    await setup(page, language, "B1", speaker);
    await upload(page, language, "B1");
    await submit(page);
    await review(page, language);
    await page.getByTestId("review-action-new-setup").click();
    await expect(page.getByTestId("setup.speaker_id")).toHaveValue(speaker);
    await page.getByTestId("setup.customize_details").click();
    await page.getByTestId("setup.cefr").selectOption("B2");
    await page.getByTestId("setup.continue").click();
    await upload(page, language, "B2");
    const changed = await submit(page);
    expect(changed.body).toMatchObject({ target_cefr: "B2", retry_of_session_id: "" });
    await review(page, language);
    await page.getByTestId("review-action-view-history").click();
    await expect(page.getByTestId("practice-progress").locator("svg circle")).toHaveCount(1);
    await expect(page.getByTestId("practice-comparison").locator("table")).toHaveCount(0);
    const otherLanguage = language === "en" ? "it" : "en";
    await setup(page, otherLanguage, "B2", speaker);
    await upload(page, otherLanguage, "B2");
    await submit(page);
    await review(page, otherLanguage);
    await page.getByTestId("review-action-view-history").click();
    await expect(page.getByTestId("history-language-filter")).toHaveValue("__all__");
    await page.getByTestId("history-language-filter").selectOption(otherLanguage);
    await expect(page.getByTestId("practice-progress").locator("svg circle")).toHaveCount(1);
    await page.getByTestId("history-language-filter").selectOption(language);
    await expect(page.getByTestId("practice-progress")).toContainText("B2");
    await expect(page.getByTestId("practice-progress").locator("svg circle")).toHaveCount(1);
    await page.route("**/v1/history/*/audio", route => route.fulfill({ status: 404 }));
    await page.getByTestId("practice-progress").locator("audio").evaluate((el: HTMLAudioElement) => el.load());
    await expect(page.getByTestId("practice-progress").locator("audio")).toHaveCount(0);
    await expect(page.getByTestId("practice-progress").getByRole("status")).toBeVisible();
    // Missing media must not prevent another attempt from the saved prompt.
    await page.getByTestId("practice-retry").click();
    await expect(page).toHaveURL(/\/speak$/);
    await expect(page.getByTestId("speak.session_summary")).toContainText("B2");
  });
  });
}
