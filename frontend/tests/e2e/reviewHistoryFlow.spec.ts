import { stubReadyReadiness } from "../readinessStub";
import { expect, test, type Page, type Route } from "../fixtures";
import { testWav } from "../testAudio";

type Attempt = {
  assessmentId: string;
  audioId: string;
  label: string;
  notes: string;
  score: number;
  sessionId: string;
  transcript: string;
};

const attempts: Attempt[] = [
  {
    assessmentId: "asmt-first",
    audioId: "audio-first",
    label: "first deterministic attempt",
    notes: "First attempt notes",
    score: 3.1,
    sessionId: "sess-first",
    transcript: "Sono andato a Roma e ho visitato il centro.",
  },
  {
    assessmentId: "asmt-second",
    audioId: "audio-second",
    label: "second deterministic attempt",
    notes: "Second attempt notes",
    score: 4.0,
    sessionId: "sess-second",
    transcript: "Sono andato a Roma, poi ho visitato il centro e infine ho cenato con amici.",
  },
];

const runtimeSettings = {
  ui_locale: "en",
  whisper_model: "large-v3-turbo",
  active_connection_id: "conn-dry-run",
  connections: [
    {
      connection_id: "conn-dry-run",
      provider_key: "ollama",
      provider_choice: "ollama_local",
      provider_label: "Ollama local",
      label: "Dry-run local",
      model: "llama3.2:3b",
      base_url: "http://127.0.0.1:11434/v1",
      is_default: true,
      is_local: true,
      requires_api_key: false,
      has_api_key: false,
      secret_state: "absent",
      last_test_status: "passed",
      last_tested_at: "2026-05-19T12:00:00Z",
      openrouter_http_referer: "",
      openrouter_app_title: "",
      provider_metadata: {},
    },
  ],
};

const reportPayload = (attempt: Attempt, previousSessionId = "") => ({
  meta: {
    label: attempt.label,
    learning_language: "it",
    practice: { retry_of_session_id: previousSessionId },
  },
  notes: attempt.notes,
  transcript_full: attempt.transcript,
  metrics: { duration_sec: 90 },
  baseline_comparison: {
    level: "B1",
    targets: {
      wpm: {
        expected: "80-130",
        actual: 104,
        ok: true,
      },
      cohesion_markers: {
        expected: "observed",
        actual: 2,
        ok: null,
        status: "observed",
      },
    },
  },
  report: {
    session_id: attempt.sessionId,
    transcript_preview: attempt.transcript,
    input: {
      expected_language: "it",
    },
    scores: {
      final: attempt.score,
      band: attempt.score >= 4 ? "4" : "3",
      mode: "hybrid",
      llm: attempt.score + 0.1,
      deterministic: attempt.score - 0.1,
    },
    checks: {
      language_pass: true,
      topic_pass: true,
      content_validity_pass: true,
      duration_pass: true,
      min_words_pass: true,
    },
    coaching: previousSessionId ? {
      summary: "Your story has a clear sequence.",
      fixes: [{ you_said: "poi ho visitato il centro", better: "Poi ho visitato il centro di Roma.",
        why: "Add the place to make this detail clearer." }],
      next_step: "Record a 90 seconds retry with one clear closing sentence.",
      feedback_language: "en", practice_language: "it",
    } : {
      coach_summary: `Coach summary for ${attempt.sessionId}`,
      strengths: ["Clearer sequencing"],
      top_3_priorities: ["Add one more concrete detail"],
      next_focus: "Keep the story close to the travel theme.",
      next_exercise: "Repeat the trip story with a clear closing sentence.",
    },
    warnings: [],
    requires_human_review: false,
    rubric: {
      recurring_grammar_errors: [],
      coherence_issues: [],
      style_suggestions: [{ original: "Sono andato a Roma", suggestion: "Sono stato a Roma", explanation: "Consider a more natural phrasing." }],
    },
    progress_delta: previousSessionId
      ? {
          comparison_verified: true,
          previous_session_id: previousSessionId,
          score_delta: {
            final: 0.9,
            wpm: 6.5,
          },
          new_priorities: ["Add one more concrete detail"],
          resolved_priorities: ["Stay closer to the travel theme"],
        }
      : null,
  },
});

const historyRows = attempts.map((attempt, index) => ({
  timestamp: `2026-05-19T12:0${index}:00Z`,
  session_id: attempt.sessionId,
  speaker_id: "playwright-review-history",
  learning_language: "it",
  theme: "Il mio ultimo viaggio all'estero",
  task_family: "travel_narrative",
  overall: attempt.score,
  wpm: index === 0 ? 96 : 103,
  report_path: `/tmp/${attempt.sessionId}.json`,
  requires_human_review: false,
  duration_pass: true,
  topic_pass: true,
  language_pass: true,
  min_words_pass: true,
  top_priorities: ["Add one more concrete detail"],
  grammar_error_categories: [],
  coherence_issue_categories: [],
  final_score: attempt.score,
  band: attempt.score >= 4 ? "4" : "3",
}));

const fulfillJson = (route: Route, json: unknown) =>
  route.fulfill({
    contentType: "application/json",
    json,
  });

const installDeterministicBackend = async (page: Page) => {
  await stubReadyReadiness(page);
  const submissions: Record<string, unknown>[] = [];
  let uploadCount = 0;
  let assessmentCount = 0;

  await page.route("**/v1/diagnostics", (route) => fulfillJson(route, { items: [] }));
  await page.route("**/v1/runtime", (route) =>
    fulfillJson(route, {
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://127.0.0.1:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    }),
  );
  await page.route("**/v1/runtime/settings", (route) => fulfillJson(route, runtimeSettings));
  await page.route("**/v1/uploads", (route) => {
    const attempt = attempts[Math.min(uploadCount, attempts.length - 1)];
    uploadCount += 1;
    return fulfillJson(route, {
      audio_id: attempt.audioId,
      stored_path: `/tmp/${attempt.audioId}.wav`,
      sha1: `sha1-${attempt.audioId}`,
      original_name: `${attempt.audioId}.wav`,
    });
  });
  await page.route("**/v1/assessments", (route) => {
    const submitted = route.request().postDataJSON();
    expect(submitted.prompt_text).toEqual(expect.any(String));
    expect(submitted.prompt_text.length).toBeGreaterThan(0);
    expect(submitted.retry_of_session_id).toBe(submissions.length ? "sess-first" : "");
    if (submissions.length) {
      expect(submitted.prompt_text).toBe(submissions[0].prompt_text);
      expect(submitted.target_cefr).toBe(submissions[0].target_cefr);
    }
    submissions.push(submitted);
    const attempt = attempts[Math.min(assessmentCount, attempts.length - 1)];
    assessmentCount += 1;
    return fulfillJson(route, {
      assessment_id: attempt.assessmentId,
      status: "queued",
    });
  });
  await page.route("**/v1/assessments/*", (route) => {
    const url = new URL(route.request().url());
    const assessmentId = decodeURIComponent(url.pathname.split("/").pop() ?? "");
    const attempt = attempts.find((item) => item.assessmentId === assessmentId) ?? attempts[0];
    const previousSessionId = attempt.sessionId === "sess-second" ? "sess-first" : "";
    return fulfillJson(route, {
      assessment_id: attempt.assessmentId,
      status: "completed",
      phase: "finalizing_report",
      progress: 1,
      error: null,
      report_path: `/tmp/${attempt.sessionId}.json`,
      payload: reportPayload(attempt, previousSessionId),
      summary: {
        score_overall: attempt.score,
        band: attempt.score >= 4 ? "4" : "3",
        next_focus: "Keep the story close to the travel theme.",
      },
    });
  });
  await page.route("**/v1/history", (route) => fulfillJson(route, { items: historyRows.slice(0, submissions.length).map((row, index) => ({
    ...row,
    elapsed_wpm: index ? 103 : 96, duration_sec: 90, pause_total_sec: index ? 8 : 12,
    practice: {
      version: 1, goal: submissions[index]?.target_cefr || "B1",
      prompt_id: submissions[index]?.prompt_id || "travel-b1",
      prompt_text: submissions[index]?.prompt_text || "Describe your trip.",
      retry_of_session_id: index ? "sess-first" : "", target_duration_sec: submissions[index]?.target_duration_sec || 90,
      scoring_version: "scorer-v1", scoring_mode: "hybrid", analysis_signature: "settings-v1", provider: "ollama", model: "llama3.2:3b",
      asr_provider: "faster_whisper", whisper_model: "large-v3-turbo", dry_run: false,
    },
  })) }));
  await page.route("**/v1/history/*", (route) => {
    const url = new URL(route.request().url());
    const sessionId = decodeURIComponent(url.pathname.split("/").pop() ?? "");
    const attempt = attempts.find((item) => item.sessionId === sessionId) ?? attempts[1];
    const previousSessionId = attempt.sessionId === "sess-second" ? "sess-first" : "";
    return fulfillJson(route, {
      payload: reportPayload(attempt, previousSessionId),
    });
  });
  await page.route("**/v1/history/*/audio", (route) => route.fulfill({
    contentType: "audio/wav", body: testWav(90),
  }));
};

const installReadyEmptyBackend = async (page: Page) => {
  await stubReadyReadiness(page);
  await page.route("**/v1/diagnostics", (route) => fulfillJson(route, { items: [] }));
  await page.route("**/v1/runtime", (route) =>
    fulfillJson(route, {
      configured: true,
      provider: "ollama",
      model: "llama3.2:3b",
      base_url: "http://127.0.0.1:11434/v1",
      requires_api_key: false,
      has_api_key: false,
    }),
  );
  await page.route("**/v1/runtime/settings", (route) => fulfillJson(route, runtimeSettings));
  await page.route("**/v1/history", (route) => fulfillJson(route, { items: [] }));
};

const attachAudio = async (page: Page, name: string) => {
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({
    name,
    mimeType: "audio/wav",
    buffer: testWav(),
  });
  await expect(page.getByTestId("speak.recording_status")).toHaveText(
    "A recording is attached and ready for assessment.",
  );
};

const fillOptionalContext = async (page: Page, attempt: Attempt) => {
  const disclosure = page.getByTestId("speak.optional_context");
  await disclosure.locator("summary").click();
  await expect(disclosure).toHaveAttribute("open", "");
  await page.getByTestId("speak.label").fill(attempt.label);
  await page.getByTestId("speak.notes").fill(attempt.notes);
};

const tabTo = async (page: Page, testId: string) => {
  for (let step = 0; step < 120; step += 1) {
    await page.keyboard.press("Tab");
    if (await page.evaluate(() => document.activeElement?.getAttribute("data-testid")) === testId) return;
  }
  throw new Error(`Keyboard navigation did not reach ${testId}`);
};

test.describe("review and history replacement flow", () => {
  test("History chart table and focus outline are reachable at desktop and narrow widths", async ({ page }, testInfo) => {
    await installReadyEmptyBackend(page);
    const comparableRows = historyRows.map((row, index) => ({ ...row,
      elapsed_wpm: index ? 103 : 96, duration_sec: 90, pause_total_sec: index ? 8 : 12,
      practice: { version: 1, goal: "B1", prompt_id: "travel-b1", prompt_text: "Describe your trip.",
        retry_of_session_id: index ? "sess-first" : "", target_duration_sec: 90, scoring_version: "scorer-v1",
        scoring_mode: "hybrid", analysis_signature: "settings-v1", provider: "ollama", model: "llama3.2:3b",
        asr_provider: "faster_whisper", whisper_model: "large-v3-turbo", dry_run: false },
    }));
    await page.route("**/v1/history", route => fulfillJson(route, { items: comparableRows }));
    await page.route("**/v1/history/*", route => fulfillJson(route, { payload: reportPayload(attempts[1], "sess-first") }));
    for (const [width, height] of [[1360, 900], [1100, 760], [360, 760], [320, 760]] as const) {
      await page.setViewportSize({ width, height });
      await page.goto("/history");
      const table = page.getByRole("table", { name: "Chart data: Overall performance" });
      await expect(table).toBeVisible();
      await expect(table.getByRole("row")).toHaveCount(3);
      await expect(table.getByRole("row", { name: /May 19.*3.1/ })).toBeVisible();
      await expect(table.getByRole("row", { name: /May 19.* 4$/ })).toBeVisible();
      await page.getByRole("combobox", { name: "Measurement" }).focus();
      await page.keyboard.press("Tab");
      await expect(table).toBeFocused();
      if (width <= 360) {
        const outline = await table.evaluate(element => {
          const wrapper = element.parentElement!;
          const style = getComputedStyle(element);
          const extent = parseFloat(style.outlineWidth) + parseFloat(style.outlineOffset);
          wrapper.scrollLeft = 0;
          const leftVisible = element.getBoundingClientRect().left - extent >= wrapper.getBoundingClientRect().left - 0.5;
          wrapper.scrollLeft = wrapper.scrollWidth;
          const rightVisible = element.getBoundingClientRect().right + extent <= wrapper.getBoundingClientRect().right + 0.5;
          return { scrollable: wrapper.scrollWidth > wrapper.clientWidth, leftVisible, rightVisible };
        });
        expect(outline).toEqual({ scrollable: true, leftVisible: true, rightVisible: true });
      }
      await page.keyboard.press("Tab");
      await expect(page.getByTestId("practice-rhythm").getByRole("combobox")).toBeFocused();
      if (width > 360) await page.screenshot({ path: testInfo.outputPath(`history-after-${width}x${height}.png`), fullPage: true });
    }
  });
  test("keeps empty Review and History states actionable", async ({ page }) => {
    await installReadyEmptyBackend(page);

    await page.goto("/review");
    await expect(page.getByTestId("review-guard-missing-review")).toBeVisible();
    await page.getByTestId("review-guard-cta").click();
    await expect(page).toHaveURL(/\/session-setup$/);

    await page.goto("/history");
    await expect(page.getByTestId("history-empty")).toBeVisible();
    await page.getByTestId("history-empty-cta").click();
    await expect(page).toHaveURL(/\/session-setup$/);
  });

  test("labels one and several unscored History takes without implying a score", async ({ page }) => {
    await installReadyEmptyBackend(page);
    let count = 1;
    await page.route("**/v1/history", route => fulfillJson(route, { items: historyRows.slice(0, count).map(row => ({
      ...row, final_score: null, overall: null,
    })) }));
    await page.goto("/history");
    await expect(page.getByText("First take recorded on this Mac")).toBeVisible();
    await expect(page.getByTestId("history-attempts-list")).toBeVisible();
    count = 2;
    await page.reload();
    await expect(page.getByText("Practice recorded without a score")).toBeVisible();
    await expect(page.getByText("First take recorded on this Mac")).toHaveCount(0);
    await expect(page.getByTestId("history-attempts-list")).toBeVisible();
  });

  test("runs two deterministic attempts, shows Coach-first compact feedback and saved fixes, and opens history", async ({
    page,
  }, testInfo) => {
    await installDeterministicBackend(page);

    await page.goto("/");
    await page.getByTestId("home.start_new").click();
    await expect(page).toHaveURL(/\/session-setup$/);
    await page.getByTestId("setup.speaker_id").fill("playwright-review-history");
    await page.getByTestId("setup.learning_language").selectOption("it");
    await page.getByTestId("setup.recommended_start").click();
    await page.getByTestId("setup.continue").click();
    await expect(page).toHaveURL(/\/speak$/);
    await expect(page.getByTestId("speak.session_summary")).toContainText(
      "Speaker playwright-review-history",
    );

    await attachAudio(page, "first-attempt.wav");
    await fillOptionalContext(page, attempts[0]);
    await page.getByTestId("speak.submit").click();

    await expect(page).toHaveURL(/\/review$/);
    await expect(page.getByTestId("review-next-step-card")).toBeVisible();
    await expect(page.getByTestId("review-next-step-focus")).toContainText(
      "Keep the story close to the travel theme.",
    );
    await expect(page.getByTestId("review-summary")).toBeVisible();
    await expect(page.getByTestId("review-transcript")).toHaveValue(attempts[0].transcript);
    await expect(page.getByTestId("review-notes")).toHaveValue(attempts[0].notes);
    await expect(page.getByTestId("review-gates")).toContainText("Pass");
    await expect(page.getByTestId("review-metric-mode")).toContainText("Full assessment");

    for (const theme of ["light", "dark"] as const) {
      await page.evaluate(value => { document.documentElement.dataset.theme = value; }, theme);
      await page.screenshot({ path: testInfo.outputPath(`feedback-before-${theme}.png`), fullPage: true });
    }
    await page.evaluate(() => { document.documentElement.dataset.theme = "light"; });

    await page.setViewportSize({ width: 1360, height: 900 });
    await expect(page.getByTestId("review-goal-input")).toHaveValue("Keep the story close to the travel theme.");
    await tabTo(page, "review-goal-input");
    await page.keyboard.press(process.platform === "darwin" ? "Meta+A" : "Control+A");
    await page.keyboard.type("Add one concrete detail");
    await page.screenshot({ path: testInfo.outputPath("retry-review-1360x900.png"), fullPage: true });
    await tabTo(page, "review-action-try-again");
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/speak$/);
    await expect(page.getByTestId("speak-retry-goal-text")).toContainText("Add one concrete detail");
    await page.reload();
    await expect(page).toHaveURL(/\/speak$/);
    await expect(page.getByTestId("speak-retry-resume")).toContainText("playwright-review-history");
    await expect(page.getByTestId("speak-retry-brief")).not.toBeVisible();
    await page.getByRole("button", { name: "Resume this retry" }).click();
    await expect(page.getByTestId("speak-retry-goal-text")).toContainText("Add one concrete detail");
    await page.setViewportSize({ width: 1100, height: 760 });
    await tabTo(page, "speak-retry-goal");
    await expect(page.getByTestId("speak-retry-goal")).toBeFocused();
    await page.screenshot({ path: testInfo.outputPath("retry-speak-1100x760.png"), fullPage: true });

    await attachAudio(page, "second-attempt.wav");
    await fillOptionalContext(page, attempts[1]);
    await page.getByTestId("speak.submit").click();

    await expect(page).toHaveURL(/\/review$/);
    await expect(page.getByTestId("review-next-step-card")).toBeVisible();
    await expect(page.getByTestId("review-compact-fixes")).toContainText("poi ho visitato il centro");
    await expect(page.getByTestId("review-compact-fixes")).toContainText("Poi ho visitato il centro di Roma.");
    await expect(page.getByTestId("review-compact-next-step")).toContainText("90 seconds");
    const scoreTop = await page.getByTestId("review-result-estimate").evaluate(element => element.getBoundingClientRect().top);
    const coachTop = await page.getByTestId("review-next-step-card").evaluate(element => element.getBoundingClientRect().top);
    const detailsTop = await page.getByTestId("review-summary").evaluate(element => element.getBoundingClientRect().top);
    expect(scoreTop).toBeLessThan(coachTop);
    expect(coachTop).toBeLessThan(detailsTop);
    await expect(page.getByTestId("review-next-step-card").getByTestId("review-retry-follow-up")).toContainText("Add one concrete detail");
    for (const theme of ["light", "dark"] as const) {
      await page.evaluate(value => { document.documentElement.dataset.theme = value; }, theme);
      await page.screenshot({ path: testInfo.outputPath(`feedback-after-${theme}.png`), fullPage: true });
    }
    await page.evaluate(() => { document.documentElement.dataset.theme = "light"; });
    await page.setViewportSize({ width: 320, height: 860 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    const goalDisclosure = page.getByTestId("review-goal-disclosure");
    await goalDisclosure.locator("summary").focus();
    await page.keyboard.press("Enter");
    await expect(page.getByTestId("review-goal-input")).toBeVisible();
    await page.setViewportSize({ width: 1100, height: 760 });
    await expect(page.getByTestId("review-summary")).toBeVisible();
    await expect(page.getByTestId("review-progress")).toContainText(
      "Change in overall score: +0.90.",
    );
    await expect(page.getByTestId("review-retry-follow-up")).toContainText("Add one concrete detail");
    expect(await page.evaluate(() => window.localStorage.getItem("vostavo.retry-draft.v2"))).toBeNull();
    await expect(page.getByTestId("review-transcript")).toHaveValue(attempts[1].transcript);
    await page.getByTestId("review-evidence-toggle").click();
    await page.getByTestId("review-transcript").focus();
    await page.keyboard.press("Tab");
    const annotation = page.getByRole("button", { name: "Feedback for “Sono andato a Roma”" });
    await expect(annotation).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(annotation).toHaveAttribute("aria-expanded", "true");
    await expect(page.getByTestId("transcript-feedback")).toContainText("Consider a more natural phrasing.");

    await page.getByTestId("review-action-view-history").click();
    await expect(page).toHaveURL(/\/history$/);
    await expect(page.getByTestId("history-detail-panel")).toBeVisible();
    await expect(page.getByTestId("history-detail-caption")).toContainText("sess-second");
    await page.getByTestId("history-detail-full-report-summary").click();
    await expect(page.getByTestId("history-compact-fixes")).toContainText("Poi ho visitato il centro di Roma.");
    await expect(page.getByTestId("review-notes")).toHaveValue(attempts[1].notes);
    await expect(page.getByTestId("practice-comparison")).toContainText("Your retry, compared with its original");
    await expect(page.getByTestId("practice-comparison")).toContainText("+0.9");
    await expect(page.getByRole("img", { name: "Overall performance" })).toBeVisible();
    await expect(page.locator('audio[aria-label="Listen: earlier attempt"]')).toHaveAttribute("src", /sess-first\/audio$/);
    await page.screenshot({ path: testInfo.outputPath("practice-desktop.png"), fullPage: true });
    await page.setViewportSize({ width: 320, height: 860 });
    await expect(page.getByTestId("practice-retry")).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.screenshot({ path: testInfo.outputPath("practice-mobile.png"), fullPage: true });
    await page.getByTestId("practice-progress").screenshot({ path: testInfo.outputPath("practice-panel-mobile.png") });
    await page.getByTestId("practice-retry").click();
    await expect(page).toHaveURL(/\/speak$/);
  });
});
