import { contrastRatio, paletteIds, showPalette } from "../contrast";
import { stubReadyReadiness } from "../readinessStub";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

import { expect, test, type Page, type Route } from "../fixtures";
const speakerId = "visual-refresh-smoke";
const localeMessages = Object.fromEntries(
  (["de", "en", "es", "fr", "it"] as const).map(locale => [locale,
    JSON.parse(readFileSync(new URL(`../../../locales/${locale}.json`, import.meta.url), "utf8"))]),
) as Record<"de" | "en" | "es" | "fr" | "it", {
  your_data: { state_damaged: string };
  speak: { assessment_error: string; service_error: string; job_status_cancelled: string };
}>;
const screenshotDir = process.env.VISUAL_REFRESH_SCREENSHOT_DIR ?? "";
const desktopViewport = { width: 1280, height: 720 };
const mobileViewport = { width: 390, height: 844 };
const narrowMobileViewport = { width: 360, height: 780 };

// Playwright WebKit on macOS follows the system's default Tab preference, which
// skips links and buttons. Option+Tab exercises full keyboard navigation there.
const pressFullKeyboardTab = async (page: Page, reverse = false) => {
  const webkit = page.context().browser()?.browserType().name() === "webkit";
  await page.keyboard.press(`${reverse ? "Shift+" : ""}${webkit ? "Alt+" : ""}Tab`);
};

// Compare rendered text fragments, not element boxes (which include padding and descendants).
function findTextOverlaps() {
  const dialog = document.querySelector("dialog[open]");
  const scope = dialog ?? document.body;
  const skipLink = document.querySelector('a[href="#main-content"]');
  const inactiveSkipLink = !dialog && skipLink && document.activeElement !== skipLink ? skipLink : null;
  const excludedLayers = [
    ...(dialog ? [{ reason: "behind modal dialog", selector: "body outside dialog[open]" }] : []),
    ...(inactiveSkipLink ? [{ reason: "inactive skip link", selector: 'a[href="#main-content"]' }] : []),
  ];
  const fragments: Array<{ label: string; node: Node; element: Element; box: DOMRect }> = [];
  const walker = document.createTreeWalker(scope, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const element = node.parentElement;
    const label = node.textContent?.trim();
    if (!element || !label) continue;
    if (inactiveSkipLink?.contains(element)) continue;
    const closedDisclosure = element.closest("details:not([open])");
    if (closedDisclosure && !closedDisclosure.querySelector(":scope > summary")?.contains(element)) continue;
    let hidden = false;
    const clips: DOMRect[] = [];
    for (let ancestor: Element | null = element; ancestor; ancestor = ancestor.parentElement) {
      const style = getComputedStyle(ancestor);
      if (style.display === "none" || style.visibility !== "visible" || Number(style.opacity) === 0 ||
          style.clipPath === "inset(50%)" || style.clip === "rect(0px, 0px, 0px, 0px)" ||
          ancestor.getAttribute("aria-hidden") === "true" || ancestor.hasAttribute("inert")) { hidden = true; break; }
      if (ancestor !== element && /auto|scroll|hidden|clip/.test(`${style.overflowX} ${style.overflowY}`)) clips.push(ancestor.getBoundingClientRect());
    }
    if (hidden) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    for (const box of range.getClientRects()) {
      const left = Math.max(box.left, ...clips.map(clip => clip.left));
      const right = Math.min(box.right, ...clips.map(clip => clip.right));
      const top = Math.max(box.top, ...clips.map(clip => clip.top));
      const bottom = Math.min(box.bottom, ...clips.map(clip => clip.bottom));
      if (right - left > 1 && bottom - top > 1) fragments.push({ label: label.slice(0, 55), node, element,
        box: new DOMRect(left, top, right - left, bottom - top) });
    }
  }
  fragments.sort((a, b) => a.box.top - b.box.top);
  const overlaps: Array<{ first: string; second: string; width: number; height: number; firstElement: string; secondElement: string; top: number }> = [];
  for (let i = 0; i < fragments.length; i++) {
    const first = fragments[i];
    for (let j = i + 1; j < fragments.length && fragments[j].box.top < first.box.bottom - 1; j++) {
      const second = fragments[j];
      if (first.node === second.node) continue;
      const width = Math.min(first.box.right, second.box.right) - Math.max(first.box.left, second.box.left);
      const height = Math.min(first.box.bottom, second.box.bottom) - Math.max(first.box.top, second.box.top);
      if (width > 1 && height > 1) overlaps.push({ first: first.label, second: second.label, width, height,
        firstElement: first.element.outerHTML.slice(0, 180), secondElement: second.element.outerHTML.slice(0, 180), top: Math.max(first.box.top, second.box.top) });
    }
  }
  return { checked: fragments.length, overlaps, excludedLayers };
}

const runtimeSettings = {
  ui_locale: "en",
  whisper_model: "large-v3-turbo",
  active_connection_id: "conn-visual-smoke",
  connections: [
    {
      connection_id: "conn-visual-smoke",
      provider_key: "ollama",
      provider_choice: "ollama_local",
      provider_label: "Ollama local",
      label: "Visual smoke local",
      model: "llama3.2:3b",
      base_url: "http://127.0.0.1:11434/v1",
      is_default: true,
      is_local: true,
      requires_api_key: false,
      has_api_key: false,
      secret_state: "absent",
      last_test_status: "passed",
      last_tested_at: "2026-06-06T12:00:00Z",
      openrouter_http_referer: "",
      openrouter_app_title: "",
      provider_metadata: {},
    },
  ],
};

const historyRows = [
  {
    timestamp: "2026-06-06T12:00:00Z",
    session_id: "visual-first",
    speaker_id: speakerId,
    learning_language: "it",
    theme: "Il mio ultimo viaggio all'estero",
    task_family: "travel_narrative",
    overall: 3.8,
    wpm: 104,
    report_path: "/tmp/visual-first.json",
    requires_human_review: false,
    duration_pass: true,
    topic_pass: true,
    language_pass: true,
    min_words_pass: true,
    top_priorities: ["Stay closer to the travel theme, explain why the journey mattered, give a concrete example of what changed during the trip, and close with one personal reflection that connects the experience to your next journey.", "Add one clearer closing sentence"],
    grammar_error_categories: [],
    coherence_issue_categories: [],
    final_score: 3.8,
    band: "4",
  },
  {
    timestamp: "2026-06-06T12:01:00Z",
    session_id: "visual-second",
    speaker_id: speakerId,
    learning_language: "it",
    theme: "Il mio ultimo viaggio all'estero",
    task_family: "travel_narrative",
    overall: 4.1,
    wpm: 118,
    report_path: "/tmp/visual-second.json",
    requires_human_review: false,
    duration_pass: true,
    topic_pass: true,
    language_pass: true,
    min_words_pass: true,
    top_priorities: ["Add one clearer closing sentence"],
    grammar_error_categories: [],
    coherence_issue_categories: [],
    final_score: 4.1,
    band: "4",
  },
];

const reportPayload = {
  meta: {
    label: "visual smoke attempt",
    learning_language: "it",
  },
  notes: "Visual smoke note",
  transcript_full: "Sono andato a Roma, poi ho visitato il centro e infine ho cenato con amici.",
  metrics: { duration_sec: 120 },
  report: {
    session_id: "visual-second",
    transcript_preview: "Sono andato a Roma, poi ho visitato il centro.",
    input: {
      expected_language: "it",
    },
    scores: {
      final: 4.1,
      band: "4",
      mode: "hybrid",
      llm: 4.2,
      deterministic: 4.0,
      cefr_estimate: { level: "B2", calibrated: false, confidence: "low" },
      dimensions: { pronunciation_intelligibility: { score: 3.6, confidence: "low", method: "asr_proxy_v1" } },
    },
    checks: {
      language_pass: true,
      topic_pass: true,
      content_validity_pass: true,
      duration_pass: true,
      min_words_pass: true,
    },
    coaching: {
      coach_summary: "Keep the structure and close with one personal reflection.",
      strengths: ["Clearer sequencing"],
      top_3_priorities: ["Add one clearer closing sentence"],
      next_focus: "Close with one personal reflection.",
      next_exercise: "Repeat the story with a stronger final sentence.",
    },
    warnings: [],
    requires_human_review: false,
    rubric: {
      recurring_grammar_errors: [],
      coherence_issues: [],
    },
    progress_delta: {
      previous_session_id: "visual-first",
      score_delta: {
        final: 0.3,
        wpm: 14,
      },
      new_priorities: [],
      resolved_priorities: ["Stay closer to the travel theme"],
    },
  },
};

const failedReportPayload = {
  ...reportPayload,
  meta: {
    label: "visual smoke failed gate attempt",
    learning_language: "it",
  },
  notes: "Visual smoke failed-gate note",
  report: {
    ...reportPayload.report,
    session_id: "visual-failed",
    scores: {
      final: 2.4,
      band: "2",
      mode: "hybrid",
      llm: 2.2,
      deterministic: 2.6,
    },
    checks: {
      language_pass: true,
      topic_pass: false,
      content_validity_pass: false,
      duration_pass: true,
      min_words_pass: true,
    },
    coaching: {
      coach_summary: "Stay closer to the travel prompt before adding extra detail.",
      strengths: ["You kept speaking through the full take"],
      top_3_priorities: ["Answer the prompt more directly"],
      next_focus: "Name the travel moment first, then add one supporting detail.",
      next_exercise: "Repeat the story with one clear travel detail in the first sentence.",
    },
    warnings: ["llm_skipped_low_word_count"],
    requires_human_review: true,
    rubric: {
      recurring_grammar_errors: [{ type: "verb_tense" }],
      coherence_issues: [{ type: "off_topic_detail" }],
    },
    progress_delta: {},
  },
};

const assessmentSummary = (payload: typeof reportPayload | typeof failedReportPayload) => ({
  band: payload.report.scores.band,
  next_focus: payload.report.coaching.next_focus,
  score_overall: payload.report.scores.final,
});

const fulfillJson = (route: Route, json: unknown) =>
  route.fulfill({
    contentType: "application/json",
    json,
  });

const installVisualBackend = async (page: Page, locale = "en") => {
  await stubReadyReadiness(page);
  let assessmentCount = 0;
  let activeAssessment: {
    assessmentId: string;
    payload: typeof reportPayload | typeof failedReportPayload;
    reportPath: string;
  } = {
    assessmentId: "visual-assessment-clean",
    payload: reportPayload,
    reportPath: "/tmp/visual-second.json",
  };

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
  await page.route("**/v1/runtime/settings", (route) => fulfillJson(route, { ...runtimeSettings, ui_locale: locale }));
  await page.route("**/v1/uploads", (route) =>
    fulfillJson(route, {
      audio_id: "visual-audio",
      stored_path: "/tmp/visual-audio.wav",
      sha1: "sha1-visual-audio",
      original_name: "visual-audio.wav",
    }),
  );
  await page.route("**/v1/assessments", (route) => {
    assessmentCount += 1;
    activeAssessment =
      assessmentCount > 1
        ? {
            assessmentId: "visual-assessment-failed",
            payload: failedReportPayload,
            reportPath: "/tmp/visual-failed.json",
          }
        : {
            assessmentId: "visual-assessment-clean",
            payload: reportPayload,
            reportPath: "/tmp/visual-second.json",
          };

    return fulfillJson(route, {
      assessment_id: activeAssessment.assessmentId,
      status: "queued",
    });
  });
  await page.route("**/v1/assessments/*", (route) =>
    fulfillJson(route, {
      assessment_id: activeAssessment.assessmentId,
      status: "completed",
      phase: "finalizing_report",
      progress: 1,
      error: null,
      report_path: activeAssessment.reportPath,
      payload: activeAssessment.payload,
      summary: assessmentSummary(activeAssessment.payload),
    }),
  );
  await page.route("**/v1/history", (route) => fulfillJson(route, { items: historyRows }));
  await page.route("**/v1/history/*", (route) =>
    fulfillJson(route, {
      payload: reportPayload,
    }),
  );
};

const attachAudio = async (page: Page) => {
  const sampleRate = 8000;
  const samples = sampleRate * 32;
  const buffer = Buffer.alloc(44 + samples * 2);
  buffer.write("RIFF", 0); buffer.writeUInt32LE(buffer.length - 8, 4); buffer.write("WAVEfmt ", 8);
  buffer.writeUInt32LE(16, 16); buffer.writeUInt16LE(1, 20); buffer.writeUInt16LE(1, 22);
  buffer.writeUInt32LE(sampleRate, 24); buffer.writeUInt32LE(sampleRate * 2, 28);
  buffer.writeUInt16LE(2, 32); buffer.writeUInt16LE(16, 34); buffer.write("data", 36);
  buffer.writeUInt32LE(samples * 2, 40);
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles({
    name: "visual-smoke.wav",
    mimeType: "audio/wav",
    buffer,
  });
  await expect(page.getByTestId("speak.recording_status")).toHaveAttribute("data-tone", "success");
};

test("report finalization marks Coach complete and Finalizing current", async ({ page }) => {
  await installVisualBackend(page);
  await page.unroute("**/v1/assessments/*");
  await page.route("**/v1/assessments/*", route => fulfillJson(route, {
    assessment_id: "visual-assessment-clean", status: "running", phase: "finalizing_report", progress: 0.95,
    created_at: new Date().toISOString(), updated_at: new Date().toISOString(),
    worker_seen_at: new Date().toISOString(), error: null,
  }));
  await page.goto("/");
  await page.getByTestId("home.start_new").click();
  await page.getByTestId("setup.speaker_id").fill("finalize-test");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await attachAudio(page);
  await page.getByTestId("speak.submit").click();
  const progress = page.getByTestId("speak.assessment_progress");
  await expect(progress.locator('li[aria-current="step"]')).toHaveText("Finalizing the report.");
  await expect(progress.getByRole("listitem").filter({ hasText: "Coach" })).toContainText("Completed");
  await expect(page.getByTestId("speak.retry_assessment")).toHaveCount(0);
});

test("assessment wait explains a stall and recovers without a second upload", async ({ page }) => {
  await installVisualBackend(page);
  const shots = process.env.ASSESSMENT_WAIT_SCREENSHOT_DIR;
  let uploads = 0;
  let cancels = 0;
  let workerFresh = true;
  let pollNetworkError = false;
  let phaseAgeMs = 180_000;
  let currentId = "";
  let state: "stalled" | "failed" | "running" | "cancelled" = "stalled";
  const requests: Record<string, unknown>[] = [];
  await page.route("**/v1/uploads", route => {
    uploads += 1;
    return fulfillJson(route, { audio_id: "wait-audio", stored_path: "/tmp/wait-audio.wav", sha1: "wait-sha1", original_name: "wait.wav" });
  });
  await page.route("**/v1/assessments", route => {
    requests.push(route.request().postDataJSON());
    currentId = `wait-${requests.length}`;
    state = requests.length === 1 ? "stalled" : requests.length === 2 ? "failed" : "running";
    return fulfillJson(route, { assessment_id: currentId, status: "queued" });
  });
  await page.route("**/v1/assessments/*/cancel", route => {
    cancels += 1;
    state = "cancelled";
    return fulfillJson(route, { assessment_id: currentId, status: "cancelled", phase: "cancelled", last_phase: "scoring_rubric", progress: 1 });
  });
  await page.route("**/v1/assessments/*", route => {
    if (pollNetworkError) return route.abort("failed");
    const old = new Date(Date.now() - phaseAgeMs).toISOString();
    const recent = new Date().toISOString();
    const stopped = state === "failed" || state === "cancelled";
    return fulfillJson(route, { assessment_id: currentId, status: state === "stalled" ? "running" : state,
      phase: stopped ? state : "scoring_rubric", progress: 0,
      created_at: state === "stalled" ? old : recent,
      updated_at: state === "stalled" ? old : recent,
      worker_seen_at: stopped ? null : state === "stalled" && !workerFresh ? old : recent,
      quiet_warning_after_sec: 210,
      phase_started_at: state === "stalled" ? old : recent,
      last_phase: stopped ? "scoring_rubric" : null,
      error: state === "failed" ? { code: "runtime_error", detail: "Model request failed" } : null });
  });

  await page.setViewportSize({ width: 1360, height: 900 });
  await page.goto("/");
  await page.getByTestId("home.start_new").click();
  await page.getByTestId("setup.speaker_id").fill("wait-test");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await attachAudio(page);
  await page.getByTestId("speak.submit").click();
  await expect(page.getByTestId("speak.assessment_progress")).toHaveAttribute("data-stalled", "false");
  await expect(page.getByTestId("speak.wait_time")).toContainText("Last progress update 3 min");
  await expect(page.getByTestId("speak.cancel_assessment")).toBeVisible();
  pollNetworkError = true;
  await expect(page.getByTestId("speak.status_panel")).toContainText("Could not refresh progress", { timeout: 15_000 });
  await expect(page.getByTestId("speak.cancel_assessment")).toBeVisible();
  pollNetworkError = false;
  await expect(page.getByTestId("speak.status_panel")).not.toContainText("Could not refresh progress", { timeout: 15_000 });
  phaseAgeMs = 240_000;
  await expect(page.getByTestId("speak.assessment_progress")).toHaveAttribute("data-stalled", "true");
  await expect(page.getByTestId("speak.media_state")).toContainText("Audio uploaded and retained");
  await expect(page.getByTestId("speak.wait_time")).toContainText("Last progress update 4 min");
  await expect(page.getByTestId("speak.cancel_assessment")).toBeVisible();
  await expect(page.getByTestId("speak.retry_assessment")).toHaveCount(0);
  await page.getByTestId("speak.status_panel").scrollIntoViewIfNeeded();
  await expect(page.getByTestId("speak.cancel_assessment")).toBeInViewport();
  if (shots) {
    mkdirSync(shots, { recursive: true });
    await page.screenshot({ path: path.join(shots, "after-assessment-stall-1360x900.png") });
  }
  await page.setViewportSize({ width: 1100, height: 760 });
  await expect(page.getByTestId("speak.cancel_assessment")).toBeVisible();
  await page.getByTestId("speak.status_panel").scrollIntoViewIfNeeded();
  await expect(page.getByTestId("speak.cancel_assessment")).toBeInViewport();
  if (shots) await page.screenshot({ path: path.join(shots, "after-assessment-stall-1100x760.png") });

  workerFresh = false;
  await expect(page.getByTestId("speak.assessment_progress")).toHaveAttribute("data-stalled", "false");

  await page.getByTestId("speak.cancel_assessment").click();
  await expect(page.getByTestId("speak.assessment_progress")).toHaveCount(0);
  await expect(page.getByTestId("speak.submit")).toHaveCount(0);
  await page.getByTestId("speak.retry_assessment").click();
  await expect(page.getByTestId("speak.status_panel")).toContainText(localeMessages.en.speak.service_error.replace("{code}", "runtime_error"));
  await expect(page.getByTestId("speak.status_panel")).not.toContainText("Model request failed");
  for (const theme of ["light", "dark"] as const) {
    await page.evaluate(value => { document.documentElement.dataset.theme = value; }, theme);
    await expectStatusRailIconContrast(page, "attention");
  }
  await page.evaluate(() => { document.documentElement.dataset.theme = "light"; });
  await expect(page.getByTestId("speak.submit")).toHaveCount(0);
  await page.getByTestId("speak.retry_assessment").click();
  await expect(page.getByTestId("speak.cancel_assessment")).toBeVisible();
  await page.getByTestId("speak.cancel_assessment").click();
  await expect(page.getByTestId("speak.status_panel")).toContainText("cancelled");
  await expect(page.getByTestId("speak.assessment_progress")).toHaveCount(0);
  expect(uploads).toBe(1);
  expect(cancels).toBe(2);
  expect(requests).toHaveLength(3);
  expect(requests[1]).toMatchObject({ audio_id: "wait-audio", resume_assessment_id: "wait-1" });
  expect(requests[2]).toMatchObject({ audio_id: "wait-audio", resume_assessment_id: "wait-2" });
  expect(new Set(requests.map(request => request.request_id)).size).toBe(3);
});

test("cancelled upload keeps local media without claiming a lost confirmation", async ({ page }) => {
  await installVisualBackend(page);
  let uploadStarted!: () => void;
  const started = new Promise<void>(resolve => { uploadStarted = resolve; });
  await page.route("**/v1/uploads", async route => {
    uploadStarted();
    await new Promise(resolve => setTimeout(resolve, 1500));
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({
      audio_id: "should-not-be-used", stored_path: "/tmp/should-not-be-used.wav", sha1: "unused", original_name: "wait.wav",
    }) }).catch(() => undefined);
  });
  await page.goto("/");
  await page.getByTestId("home.start_new").click();
  await page.getByTestId("setup.speaker_id").fill("upload-abort-test");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await attachAudio(page);
  await page.getByTestId("speak.submit").click();
  await started;
  await page.getByTestId("speak.cancel_assessment").click();
  await expect(page.getByTestId("speak.status_panel")).toContainText("Upload cancelled");
  await expect(page.getByTestId("speak.media_state")).not.toContainText("Upload confirmation was lost");
  await expect(page.getByTestId("speak.media_state")).toContainText("selected on this device");
});

const visibleFontFamilies = async (page: Page) =>
  page.evaluate(() => {
    const families = new Set<string>();
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT);
    let node = walker.nextNode();

    while (node) {
      const element = node as HTMLElement;
      const style = window.getComputedStyle(element);
      const hasVisibleText = Boolean(element.textContent?.trim());
      const isVisible =
        style.visibility !== "hidden" &&
        style.display !== "none" &&
        element.getClientRects().length > 0;

      if (hasVisibleText && isVisible) {
        families.add(style.fontFamily);
      }

      node = walker.nextNode();
    }

    return [...families].sort();
  });

const expectNoVisibleSerifTypography = async (page: Page) => {
  const families = await visibleFontFamilies(page);
  const serifFamilies = families.filter((family) =>
    family
      .split(",")
      .map((part) => part.trim().replace(/^["']|["']$/g, "").toLowerCase())
      .some((part) => part === "times" || part === "times new roman" || part === "serif"),
  );

  expect(serifFamilies).toEqual([]);
};

const expectNoPageHorizontalOverflow = async (page: Page) => {
  const overflow = await page.evaluate(() => {
    const viewportWidth = window.innerWidth;
    const documentWidth = document.scrollingElement?.scrollWidth ?? document.documentElement.scrollWidth;
    const overflowingElements = [...document.body.querySelectorAll<HTMLElement>("*")]
      .map((element) => {
        const rect = element.getBoundingClientRect();
        const style = getComputedStyle(element);
        if (style.display === "none" || style.visibility !== "visible" || rect.width === 0) return null;
        for (let parent = element.parentElement; parent; parent = parent.parentElement) {
          if (/(auto|scroll)/.test(getComputedStyle(parent).overflowX) && parent.scrollWidth > parent.clientWidth) return null;
        }

        return {
          className: element.className ? String(element.className) : "",
          tagName: element.tagName.toLowerCase(),
          testId: element.dataset.testid ?? "",
          width: Math.ceil(rect.width),
          left: Math.floor(rect.left),
          right: Math.ceil(rect.right),
        };
      })
      .filter((element): element is NonNullable<typeof element> => element !== null)
      .filter((element) => element.width > viewportWidth + 1 || element.right > viewportWidth + 1 || element.left < -1)
      .sort((left, right) => Math.max(right.width, right.right) - Math.max(left.width, left.right))
      .slice(0, 8);

    return {
      documentWidth,
      overflowingElements,
      viewportWidth,
    };
  });

  expect(overflow, JSON.stringify(overflow, null, 2)).toMatchObject({
    documentWidth: overflow.viewportWidth,
  });
  expect(overflow.overflowingElements, JSON.stringify(overflow, null, 2)).toEqual([]);
};

const expectStatusRailIconContrast = async (page: Page, state: "active" | "attention") => {
  const icon = page.locator(`[data-testid="speak.status_rail"] [data-step-state="${state}"] > span`).first();
  await expect(icon).toBeVisible();
  const colors = await icon.evaluate(element => ({
    foreground: getComputedStyle(element).color,
    background: getComputedStyle(element).backgroundColor,
  }));
  expect(contrastRatio(colors.foreground, colors.background), `${state} status icon`).toBeGreaterThanOrEqual(3);
};

const captureScreenshot = async (page: Page, filename: string) => {
  if (!screenshotDir) {
    return;
  }

  mkdirSync(screenshotDir, { recursive: true });
  await page.screenshot({
    fullPage: true,
    path: path.join(screenshotDir, filename),
  });
};

const expectMobileRouteAudit = async (page: Page, filename: string) => {
  await page.setViewportSize(mobileViewport);
  await expectNoVisibleSerifTypography(page);
  await expectNoPageHorizontalOverflow(page);
  await captureScreenshot(page, filename);
  await page.setViewportSize(desktopViewport);
};

test("renders primary visual-refresh artifacts without serif typography", async ({ page }) => {
  await installVisualBackend(page);

  await page.setViewportSize(desktopViewport);
  await page.goto("/");
  await expect(page.getByRole("progressbar", { name: "Practice readiness" })).toBeVisible();
  await expectNoVisibleSerifTypography(page);
  await captureScreenshot(page, "visual-refresh-smoke-home-desktop.png");
  await expectMobileRouteAudit(page, "visual-refresh-smoke-home-mobile.png");

  await page.getByTestId("home.start_new").click();
  await expect(page).toHaveURL(/\/session-setup$/);
  await expect(page.getByRole("heading", { name: "Set up today's speaking practice" })).toBeVisible();
  await expect(page.getByTestId("setup.wizard")).toBeVisible();
  await expect(page.getByTestId("setup.recommended_start")).toBeVisible();
  await expectMobileRouteAudit(page, "visual-refresh-smoke-session-setup-mobile.png");
  await page.getByTestId("setup.speaker_id").fill(speakerId);
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await expect(page.getByTestId("setup.runtime_callout")).toContainText("Upload is available now");
  await expect(page.getByTestId("setup.continue")).toHaveText("Continue with upload");
  await page.getByTestId("setup.continue").click();

  await expect(page).toHaveURL(/\/speak$/);
  await expect(page.getByTestId("speak.recording_visualizer")).toHaveAttribute(
    "data-recording-state",
    "upload",
  );
  await expectNoVisibleSerifTypography(page);
  await captureScreenshot(page, "visual-refresh-smoke-speak-desktop.png");
  await expectMobileRouteAudit(page, "visual-refresh-smoke-speak-mobile.png");

  await attachAudio(page);
  await expect(page.getByTestId("speak.optional_context")).toContainText("Add optional context");
  await expect(page.getByTestId("speak.label")).toHaveCount(1);
  await expect(page.getByTestId("speak.notes")).toHaveCount(1);
  await expectMobileRouteAudit(page, "visual-refresh-smoke-speak-ready-mobile.png");
  await page.getByTestId("speak.submit").click();

  await expect(page).toHaveURL(/\/review$/);
  await expect(page.getByTestId("review-next-step-card")).toContainText("Coach note");
  await expect(page.getByTestId("review-coach-takeaway")).toContainText(
    "Keep the structure and close with one personal reflection.",
  );
  const estimate = page.getByTestId("review-result-estimate");
  await expect(estimate.getByTestId("review-estimate-text")).toHaveText("4.1/5");
  await expect(estimate).toContainText("Position on a 1–5 practice scale");
  await expect(estimate).toContainText("Provisional · not an exam result");
  await expect(estimate.getByText("How this estimate was calculated").locator("..")).not.toHaveAttribute("open", "");
  await expect(estimate.getByTestId("review-provisional-cefr")).not.toBeVisible();
  await estimate.getByText("How this estimate was calculated").click();
  await expect(estimate.getByTestId("review-provisional-cefr")).toContainText("Provisional CEFR B2");
  await expect(estimate).toContainText("3.6/5 · limited proxy");
  await expect(estimate).toContainText("does not assess individual sounds or accent quality");
  await expect(estimate.getByRole("progressbar")).toHaveCount(0);
  await expect(estimate.getByRole("link", { name: "Read the scoring Guide" })).toHaveAttribute("href", "/guide");
  await expect(page.getByTestId("review-next-step-focus")).toContainText(
    "Close with one personal reflection.",
  );
  await expect(page.getByTestId("review-coach-summary")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Score details" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Feedback summary" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Quality checks" })).toBeVisible();
  await expect(page.getByTestId("review-quality-summary")).toHaveText("5 of 5 checks passed");
  await expect(page.getByTestId("review-gates").getByRole("listitem")).toHaveCount(5);
  await expect(page.getByTestId("review-evidence-disclosure")).not.toHaveAttribute("open", "");
  await expectNoVisibleSerifTypography(page);
  await captureScreenshot(page, "visual-refresh-smoke-review-desktop.png");
  for (const viewport of [{ width: 1360, height: 900 }, { width: 1100, height: 760 }]) {
    await page.setViewportSize(viewport);
    await expectNoPageHorizontalOverflow(page);
    await captureScreenshot(page, `review-result-${viewport.width}x${viewport.height}.png`);
    await page.locator("body").click({ position: { x: 1, y: 1 } });
    await page.keyboard.press("ControlOrMeta+Home");
    let guideFocused = false;
    for (let step = 0; step < 60 && !guideFocused; step += 1) {
      await pressFullKeyboardTab(page);
      guideFocused = await page.evaluate(() =>
        document.activeElement?.getAttribute("href") === "/guide" &&
        Boolean(document.activeElement?.closest('[data-testid="review-result-estimate"]')));
    }
    expect(guideFocused).toBe(true);
    await expect(estimate.getByRole("link", { name: "Read the scoring Guide" })).toBeFocused();
  }
  await page.setViewportSize(desktopViewport);
  await expectMobileRouteAudit(page, "visual-refresh-smoke-review-mobile.png");

  await page.getByTestId("review-action-try-again").click();
  await expect(page).toHaveURL(/\/speak$/);
  await attachAudio(page);
  await page.getByTestId("speak.submit").click();

  await expect(page).toHaveURL(/\/review$/);
  await expect(page.getByTestId("review-next-step-card")).toBeVisible();
  await expect(page.getByTestId("review-quality-summary")).toContainText("3 of 5 checks passed");
  // Failed checks are listed once, in Quality checks, not again in the warnings box.
  await expect(page.getByTestId("review-failed-gates")).toHaveCount(0);
  await expect(page.getByTestId("review-gate-topic")).toHaveAttribute("data-gate-state", "fail");
  await expect(page.getByTestId("review-gate-content-validity")).toHaveAttribute("data-gate-state", "fail");
  await expect(page.getByTestId("review-requires-human-review")).toBeVisible();
  await expect(page.getByTestId("review-human-review-guidance")).toBeVisible();
  await expectNoVisibleSerifTypography(page);
  await captureScreenshot(page, "visual-refresh-smoke-review-failed-desktop.png");
  await expectMobileRouteAudit(page, "visual-refresh-smoke-review-failed-mobile.png");

  await page.getByTestId("review-action-view-history").click();
  await expect(page).toHaveURL(/\/history$/);
  await expect(page.getByTestId("practice-progress")).toBeVisible();
  // These legacy reports have no saved analysis context; don't chart unlike attempts.
  await expect(page.getByTestId("practice-legacy")).toBeVisible();
  await expect(page.getByTestId("history-priority-resolved")).toHaveCount(0);
  await expect(page.getByTestId("history-attempts-list")).toBeVisible();
  await expect(page.getByTestId("history-detail-digest")).toBeVisible();
  await expect(page.getByTestId("history-detail-digest")).toContainText(
    "Keep the structure and close with one personal reflection.",
  );
  await expect(page.getByTestId("history-detail-digest")).toContainText("Clearer sequencing");
  await expect(page.getByTestId("history-detail-digest")).toContainText("Add one clearer closing sentence");
  await expect(page.getByTestId("history-detail-digest")).toContainText(
    "Close with one personal reflection.",
  );
  await expect(page.getByTestId("history-detail-full-report")).not.toHaveAttribute("open", "");
  await expect(page.getByTestId("review-summary")).not.toBeVisible();
  await expectNoVisibleSerifTypography(page);
  await captureScreenshot(page, "visual-refresh-smoke-history-desktop.png");
  await page.getByTestId("history-detail-full-report-summary").click();
  await expect(page.getByTestId("history-detail-full-report")).toHaveAttribute("open", "");
  await expect(page.getByTestId("review-summary")).toBeVisible();
  await captureScreenshot(page, "visual-refresh-smoke-history-expanded-desktop.png");
  await page.getByTestId("history-detail-full-report-summary").click();
  await expect(page.getByTestId("history-detail-full-report")).not.toHaveAttribute("open", "");
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByTestId("practice-progress")).toBeVisible();
  await expect(page.getByTestId("history-attempt-card-visual-second")).toBeVisible();
  await expect(page.getByTestId("history-attempt-card-visual-second")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("history-attempt-card-visual-second")).toContainText("Score 4.1");
  await expect(page.getByTestId("history-attempts-table")).not.toBeVisible();
  await expect(page.getByTestId("history-detail-select")).not.toBeVisible();
  await expect(page.getByTestId("history-detail-digest")).toBeVisible();
  await page.evaluate(() => window.scrollTo(0, 0));
  const storyBox = await page.getByTestId("practice-progress").boundingBox();
  expect(storyBox?.y ?? Number.POSITIVE_INFINITY).toBeLessThan(844);
  await expectMobileRouteAudit(page, "visual-refresh-smoke-history-mobile.png");
  await page.setViewportSize(narrowMobileViewport);
  await expect(page.getByTestId("practice-progress")).toBeVisible();
  await expectNoPageHorizontalOverflow(page);
  await captureScreenshot(page, "visual-refresh-smoke-history-narrow-mobile.png");
  await page.setViewportSize(desktopViewport);
  await page.getByTestId("history-detail-full-report-summary").click();
  await expect(page.getByTestId("history-detail-full-report")).toHaveAttribute("open", "");
  await expect(page.getByTestId("review-summary")).toBeVisible();
  await expectMobileRouteAudit(page, "visual-refresh-smoke-history-expanded-mobile.png");
});

test("Home keeps the practice panel dark and the disabled draft readable in every palette", async ({ page }) => {
  await installVisualBackend(page);
  await page.setViewportSize({ width: 1360, height: 900 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  const resume = page.getByTestId("home.resume");
  const start = page.getByTestId("home.start_new");
  await expect(resume).toBeDisabled();
  await start.focus();
  const output = process.env.THEME_MIGRATION_SCREENSHOT_DIR;
  for (const palette of paletteIds) {
    for (const theme of ["light", "dark"]) {
      await showPalette(page, palette, theme);
      const colors = await resume.evaluate(button => {
        const panel = button.closest("section")!;
        const action = panel.querySelector('[data-testid="home.start_new"]')!;
        const main = getComputedStyle(action);
        const draft = getComputedStyle(button);
        return {
          panel: getComputedStyle(panel).backgroundColor, ink: getComputedStyle(panel).color,
          start: main.backgroundColor, label: main.color, focus: main.outlineColor,
          resume: draft.backgroundColor, disabled: draft.color, border: draft.borderStyle,
        };
      });
      const label = `${palette} ${theme}`;
      expect(colors.resume, label).toBe(colors.panel);
      expect(colors.border, label).toBe("dashed");
      expect(contrastRatio(colors.ink, colors.panel), label).toBeGreaterThanOrEqual(4.5);
      expect(contrastRatio(colors.disabled, colors.resume), label).toBeGreaterThanOrEqual(4.5);
      expect(contrastRatio(colors.label, colors.start), label).toBeGreaterThanOrEqual(4.5);
      expect(contrastRatio(colors.start, colors.panel), label).toBeGreaterThanOrEqual(3);
      expect(contrastRatio(colors.focus, colors.panel), label).toBeGreaterThanOrEqual(3);
      if (theme === "dark") expect(contrastRatio("rgb(255, 255, 255)", colors.panel), label).toBeGreaterThanOrEqual(7);
      if (output) await page.screenshot({ path: path.join(output, `${palette}-${theme}-home.png`) });
    }
  }
});

test("keyboard palette selection, System changes and reset are independent", async ({ page }) => {
  await installVisualBackend(page);
  await page.emulateMedia({ colorScheme: "light", reducedMotion: "reduce" });
  await page.goto("/settings");
  const root = page.locator("html");
  const picker = page.getByRole("group", { name: "Colour theme" });
  const indigo = picker.getByRole("radio", { name: "Indigo" });
  const plum = picker.getByRole("radio", { name: "Plum" });
  await expect(indigo).toBeChecked();
  await indigo.press("ArrowRight");
  await expect(plum).toBeFocused();
  await expect(plum).toBeChecked();
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(250, 246, 251)");
  await page.emulateMedia({ colorScheme: "dark" });
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(30, 19, 33)");
  await page.reload();
  await expect(plum).toBeChecked();
  await page.getByTestId("settings.appearance").selectOption("light");
  await expect(root).toHaveAttribute("data-palette", "plum");
  await picker.getByRole("button", { name: "Back to default" }).click();
  await expect(indigo).toBeChecked();
  await expect(root).toHaveAttribute("data-theme", "light");
  await page.reload();
  await expect(indigo).toBeChecked();
});

test("saved palette paints the loading and main canvas before React starts", async ({ page }) => {
  await page.goto("/loading.html");
  await page.emulateMedia({ colorScheme: "dark" });
  await page.route("**/src/main.tsx*", route => route.abort());
  for (const [saved, expected, canvas] of [
    ["plum", "plum", "rgb(30, 19, 33)"],
    ["unknown", "indigo", "rgb(17, 21, 37)"],
  ]) {
    await page.evaluate(id => localStorage.setItem("vostavo.palette.v1", id), saved);
    for (const url of ["/loading.html", "/"]) {
      await page.goto(url);
      await expect(page.locator("#root > *")).toHaveCount(0);
      await expect(page.locator("html")).toHaveAttribute("data-palette", expected);
      await expect(page.locator("html")).toHaveCSS("background-color", canvas);
    }
  }
});

test("stored appearance is applied before loading and main DOM content is ready", async ({ page }) => {
  await installVisualBackend(page);
  await page.addInitScript(() => {
    document.addEventListener("DOMContentLoaded", () => {
      document.documentElement.setAttribute("data-theme-at-dom-ready", document.documentElement.dataset.theme ?? "");
    });
  });
  await page.goto("/");
  for (const [appearance, system, theme] of [
    ["", "light", "light"], ["", "dark", "dark"],
    ["dark", "light", "dark"], ["system", "dark", "dark"], ["light", "dark", "light"],
  ] as const) {
    await page.evaluate(value => value
      ? localStorage.setItem("vostavo.appearance.v1", value)
      : localStorage.removeItem("vostavo.appearance.v1"), appearance);
    await page.emulateMedia({ colorScheme: system });
    for (const url of ["/loading.html", "/"]) {
      await page.goto(url);
      await expect(page.locator("html")).toHaveAttribute("data-theme-at-dom-ready", theme);
      await expect(page.locator("html")).toHaveCSS("color-scheme", theme);
      const colors = await page.evaluate(() => ({
        text: getComputedStyle(document.body).color,
        background: getComputedStyle(document.body).backgroundColor,
      }));
      expect(contrastRatio(colors.text, colors.background), `${appearance} ${url} first surface`).toBeGreaterThanOrEqual(4.5);
      const opposite = theme === "dark" ? "rgb(255, 255, 255)" : "rgb(0, 0, 0)";
      expect(contrastRatio(opposite, colors.background), `${appearance} ${url} surface polarity`).toBeGreaterThanOrEqual(4.5);
    }
  }
});

test("system default and explicit themes keep the journal card usable at desktop sizes", async ({ page }) => {
  test.setTimeout(120_000);
  await installVisualBackend(page);
  await page.goto("/");
  await page.emulateMedia({ colorScheme: "dark" });
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(17, 21, 37)");
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("/runtime-setup");
  await page.getByText("Other ways", { exact: true }).click();
  const otherRoutes = page.getByText("Choose another route: cloud or expert setup");
  await otherRoutes.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", { name: "Cloud services" })).toBeVisible();
  await page.goto("/");
  await page.getByTestId("home.start_new").click();
  await page.getByTestId("setup.speaker_id").fill(speakerId);
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await expect(page).toHaveURL(/\/speak$/);

  for (const viewport of [{ width: 1360, height: 900 }, { width: 1100, height: 760 }]) {
    await page.setViewportSize(viewport);
    await page.evaluate(() => { document.documentElement.dataset.theme = "light"; });
    const suffix = `light-${viewport.width}x${viewport.height}.png`;

    await page.getByRole("link", { name: "Practice", exact: true }).click();
    const homeLink = page.getByRole("link", { name: "Practice", exact: true });
    await homeLink.focus();
    await expect(homeLink).toHaveCSS("outline-width", "3px");
    await pressFullKeyboardTab(page);
    expect(await page.evaluate(() => document.activeElement?.tagName)).toBe("A");
    await expectNoPageHorizontalOverflow(page);
    await captureScreenshot(page, `migration-shell-${suffix}`);

    await page.getByTestId("home.start_new").click();
    const speaker = page.getByTestId("setup.speaker_id");
    await speaker.focus();
    await expect(speaker).toHaveCSS("outline-width", "3px");
    await expectNoPageHorizontalOverflow(page);
    await captureScreenshot(page, `migration-form-${suffix}`);

    await speaker.fill(speakerId);
    await page.getByTestId("setup.learning_language").selectOption("it");
    await page.getByTestId("setup.recommended_start").click();
    await page.getByTestId("setup.continue").click();
    const recordMode = page.getByTestId("speak.input_mode_record");
    await expect(page.getByTestId("speak.input_mode_upload")).toHaveAttribute("aria-pressed", "true");
    await recordMode.click();
    await expect(recordMode).toHaveAttribute("aria-pressed", "true");
    await recordMode.focus();
    await expect(recordMode).toHaveCSS("outline-width", "3px");
    await recordMode.hover();
    await expect(recordMode).toHaveCSS("background-color", "rgb(227, 233, 255)");
    await expect(page.getByTestId("speak.record_start")).toHaveCSS("min-height", "48px");
    await expectNoPageHorizontalOverflow(page);
    await captureScreenshot(page, `migration-speak-${suffix}`);

    await page.getByRole("link", { name: "Settings", exact: true }).click();
    const journal = page.getByTestId("journal-panel");
    await expect(journal).toBeVisible();
    await expect(journal.getByRole("button", { name: "Create and save backup" })).toHaveCSS("min-height", "44px");
    const restore = journal.getByRole("button", { name: "Choose a backup ZIP" });
    await restore.focus();
    await expect(restore).toHaveCSS("outline-width", "3px");
    await expectNoPageHorizontalOverflow(page);
    await captureScreenshot(page, `migration-journal-${suffix}`);

    await page.getByRole("link", { name: "Progress", exact: true }).click();
    const archive = page.getByRole("button", { name: "Archive attempt" });
    await expect(archive).toBeVisible();
    await archive.focus();
    await expect(archive).toHaveCSS("outline-width", "3px");
    await captureScreenshot(page, `migration-archive-${suffix}`);
    await expectNoPageHorizontalOverflow(page);

    // Exercise an explicit theme override on the journal, form and focus state.
    await page.evaluate(() => { document.documentElement.dataset.theme = "dark"; });
    await page.goBack();
    await page.goBack();
    await page.getByRole("link", { name: "Session Setup" }).click();
    const darkSpeaker = page.getByTestId("setup.speaker_id");
    await expect(darkSpeaker).toHaveCSS("background-color", "rgb(27, 33, 53)");
    await expect(darkSpeaker).toHaveCSS("color", "rgb(244, 246, 255)");
    await page.getByRole("link", { name: "Settings", exact: true }).click();
    const darkJournal = page.getByTestId("journal-panel");
    const panelBackground = await darkJournal.evaluate(element => getComputedStyle(element).backgroundColor);
    const headingColor = await darkJournal.locator("h2").evaluate(element => getComputedStyle(element).color);
    expect(panelBackground).toBe("rgb(27, 33, 53)");
    expect(contrastRatio(headingColor, panelBackground)).toBeGreaterThanOrEqual(4.5);
    const backup = darkJournal.getByRole("button", { name: "Create and save backup" });
    await backup.focus();
    await pressFullKeyboardTab(page);
    await pressFullKeyboardTab(page, true);
    await expect(backup).toBeFocused();
    await expect(backup).toHaveCSS("outline-width", "3px");
    const focusColor = await backup.evaluate(element => getComputedStyle(element).outlineColor);
    expect(focusColor).toBe("rgb(242, 182, 250)");
    expect(contrastRatio(focusColor, panelBackground)).toBeGreaterThanOrEqual(3);
    await captureScreenshot(page, `migration-journal-dark-${viewport.width}x${viewport.height}.png`);
    await page.evaluate(() => { document.documentElement.dataset.theme = "light"; });
  }

  await page.route("**/v1/journal/status", route => fulfillJson(route, {
    transaction: null, archived: [], completed: [], recovery_error: "Recovery files are unavailable.",
  }));
  await page.goto("/settings");
  await page.getByRole("button", { name: "Start a fresh journal" }).click();
  const danger = page.getByRole("button", { name: "Confirm: start fresh" });
  await danger.hover();
  await page.mouse.down();
  await expect(danger).toHaveCSS("background-color", "rgb(155, 37, 48)");
  const dangerColors = await danger.evaluate(element => ({
    foreground: getComputedStyle(element).color,
    background: getComputedStyle(element).backgroundColor,
  }));
  expect(contrastRatio(dangerColors.foreground, dangerColors.background)).toBeGreaterThanOrEqual(4.5);
  await page.mouse.move(0, 0);
  await page.mouse.up();
  await page.evaluate(() => { document.documentElement.dataset.theme = "dark"; });
  await danger.hover();
  await page.mouse.down();
  await expect(danger).toHaveCSS("background-color", "rgb(255, 180, 180)");
  const darkDangerColors = await danger.evaluate(element => ({
    foreground: getComputedStyle(element).color,
    background: getComputedStyle(element).backgroundColor,
  }));
  expect(contrastRatio(darkDangerColors.foreground, darkDangerColors.background)).toBeGreaterThanOrEqual(4.5);
  await page.mouse.move(0, 0);
  await page.mouse.up();
});

for (const locale of ["de", "en", "es", "fr", "it"] as const) {
test(`start-fresh actions stay reachable at 200% (${locale})`, async ({ page }) => {
  await installVisualBackend(page, locale);
  await page.route("**/v1/journal/status", route => fulfillJson(route, {
    transaction: null, archived: [], completed: [], recovery_error: "Recovery files are unavailable.",
  }));
  await page.setViewportSize({ width: 550, height: 380 });
  await Promise.all([page.waitForResponse("**/v1/journal/status"), page.goto("/settings")]);
  await expect(page.getByTestId("journal-state")).toContainText(localeMessages[locale].your_data.state_damaged);
  await page.locator("#journal-fresh").click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.locator("#fresh-dialog-consequences")).toBeVisible();
  await expect(dialog.locator("#fresh-dialog-consequences p")).toHaveCount(3);
  await expect(dialog.locator("#fresh-error")).toHaveCount(0);
  await page.setViewportSize({ width: 1100, height: 760 });
  const desktopBottomGap = await dialog.evaluate(element =>
    element.getBoundingClientRect().bottom - element.lastElementChild!.getBoundingClientRect().bottom);
  expect(desktopBottomGap, `${locale} desktop dialog follows its actions`).toBeGreaterThanOrEqual(0);
  expect(desktopBottomGap, `${locale} desktop dialog follows its actions`).toBeLessThanOrEqual(4);
  await page.setViewportSize({ width: 550, height: 380 });
  const captureDir = process.env.DIALOG_REACHABILITY_SCREENSHOT_DIR;
  if (captureDir) {
    mkdirSync(captureDir, { recursive: true });
    await page.screenshot({ path: path.join(captureDir, `${locale}.png`) });
  }
  for (const button of await dialog.getByRole("button").all()) {
    const result = await button.evaluate(element => {
      const box = element.getBoundingClientRect();
      const point = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
      return { top: box.top, bottom: box.bottom, hit: point === element || element.contains(point) };
    });
    expect(result.top, `${locale} action top`).toBeGreaterThanOrEqual(0);
    expect(result.bottom, `${locale} action bottom`).toBeLessThanOrEqual(380);
    expect(result.hit, `${locale} action hit target`).toBe(true);
  }
  await page.setViewportSize({ width: 550, height: 321 });
  const scrollBody = dialog.getByRole("region", { name: /.+/ });
  await page.locator("#fresh-cancel").focus();
  await pressFullKeyboardTab(page, true);
  await expect(scrollBody).toBeFocused();
  expect(await scrollBody.evaluate(element => element.scrollHeight - element.clientHeight), `${locale} consequences overflow`).toBeGreaterThan(0);
  await page.keyboard.press("PageDown");
  await expect.poll(() => scrollBody.evaluate(element => element.scrollTop), { message: `${locale} consequences keyboard scroll` }).toBeGreaterThan(0);
  await page.setViewportSize({ width: 320, height: 150 });
  for (const button of await dialog.getByRole("button").all()) {
    await button.scrollIntoViewIfNeeded();
    const result = await button.evaluate(element => {
      const box = element.getBoundingClientRect();
      const point = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
      return { top: box.top, bottom: box.bottom, hit: point === element || element.contains(point) };
    });
    expect(result.top, `${locale} short viewport action top`).toBeGreaterThanOrEqual(0);
    expect(result.bottom, `${locale} short viewport action bottom`).toBeLessThanOrEqual(150);
    expect(result.hit, `${locale} short viewport action hit target`).toBe(true);
  }
});
test(`semantic light and dark surfaces keep primary routes readable at both desktop sizes (${locale})`, async ({ page }) => {
  test.setTimeout(180_000);
  await installVisualBackend(page, locale);
  const healthyJournal = (route: Route) => fulfillJson(route, {
    transaction: null, archived: [], completed: [], recovery_error: null,
  });
  await page.route("**/v1/journal/status", healthyJournal);
  await page.emulateMedia({ reducedMotion: "reduce" });
  const output = process.env.THEME_MIGRATION_SCREENSHOT_DIR;
  const contrastChecks: Array<{ locale: string; route: string; theme: string; viewport: string; text: number; border: number | null; focus: number; focusTarget: string; focusLabel: string; textCount: number; borderCount: number; textFragmentCount: number; overlapExcludedLayers: Array<{ reason: string; selector: string }>; reachabilityCount?: number; contentReachabilityCount?: number; skipLinkChecked?: boolean; reachabilityExcluded?: Array<{ label: string; reason: string }> }> = [];
  const evidenceDir = output || test.info().config.metadata.fixtureOutput;
  if (typeof evidenceDir !== "string" || !evidenceDir) throw new Error("Missing Playwright evidence output directory");
  try {
  const focusTargets: Record<string, string> = {
    home: '[data-testid="home.start_new"]',
    setup: '[data-testid="primary_setup.continue"]',
    history: '[data-testid="history-speaker-filter"]',
    "history-empty": '[data-testid="history-empty-cta"]',
    library: 'main select',
    "library-error": 'main select',
    guide: 'main a[href="#guide-summary"]',
    settings: '[data-testid="settings.appearance"]',
    "your-data": '#journal-restore-action',
    "settings-error": '#journal-restore-action',
    "settings-dialog": '#fresh-cancel',
    rehearsal: '[data-testid="rehearsal-speaker"]',
    "review-empty": '[data-testid="review-guard-cta"]',
    "session-setup": '[data-testid="setup.speaker_id"]',
    speak: '[data-testid="speak.input_mode_record"]',
    "speak-wait": '[data-testid="speak.cancel_assessment"]',
    review: '[data-testid="review-action-try-again"]',
    "speak-failed": '[data-testid="speak.retry_assessment"]',
    "speak-cancelled": '[data-testid="speak.retry_assessment"]',
  };

  const audit = async (route: string, theme: string) => {
    if (route === "settings-dialog") {
      const dialog = page.getByRole("dialog");
      await expect(dialog.locator("#fresh-dialog-consequences p")).toHaveCount(3);
      await expect(dialog.locator("#fresh-error")).toHaveCount(0);
    }
    for (const viewport of [{ width: 1360, height: 900 }, { width: 1100, height: 760 }]) {
      await page.setViewportSize(viewport);
      if (route === "review") {
        const calculation = page.getByTestId("review-result-estimate").locator("details").first();
        if (!await calculation.evaluate(element => (element as HTMLDetailsElement).open)) {
          await calculation.locator("summary").click();
        }
      }
      await expect(page.locator("main").getByRole("heading").first()).toBeVisible();
      await expect(page.locator("html")).toHaveAttribute("lang", locale);
      await expectNoPageHorizontalOverflow(page);
      const focusSelector = focusTargets[route];
      if (!focusSelector) throw new Error(`Missing focus target for ${route}`);
      const focusTarget = page.locator(focusSelector).first();
      await expect(focusTarget).toBeVisible();
      await expect(focusTarget).toBeEnabled();
      await focusTarget.focus();
      await pressFullKeyboardTab(page);
      await pressFullKeyboardTab(page, true);
      await expect(focusTarget).toBeFocused();
      expect(await focusTarget.evaluate(element => element.matches(":focus-visible")), `${locale} ${theme} ${route} keyboard focus-visible`).toBe(true);
      await expect(focusTarget).toHaveCSS("outline-offset", "3px");
      const computed = await page.evaluate(() => {
        const scope = document.querySelector("dialog[open]") ?? document.body;
        const parse = (value: string): [number, number, number, number] => {
          const values = value.match(/[\d.]+/g)?.map(Number) ?? [];
          return values.length >= 3 ? [values[0], values[1], values[2], values[3] ?? 1] : [0, 0, 0, 0];
        };
        const blend = (top: number[], bottom: number[]) => {
          const alpha = top[3] + bottom[3] * (1 - top[3]);
          return [0, 1, 2].map(index => (top[index] * top[3] + bottom[index] * bottom[3] * (1 - top[3])) / alpha).concat(alpha);
        };
        const background = (element: Element) => {
          const chain: Element[] = [];
          for (let node: Element | null = element; node; node = node.parentElement) chain.unshift(node);
          return chain.reduce<number[]>((result, node) => blend(parse(getComputedStyle(node).backgroundColor), result), [255, 255, 255, 1]);
        };
        const luminance = (rgb: number[]) => {
          const channels = rgb.slice(0, 3).map(value => {
            const fraction = value / 255;
            return fraction <= 0.04045 ? fraction / 12.92 : ((fraction + 0.055) / 1.055) ** 2.4;
          });
          return .2126 * channels[0] + .7152 * channels[1] + .0722 * channels[2];
        };
        const ratio = (first: number[], second: number[]) => {
          const values = [luminance(first), luminance(second)].sort((a, b) => b - a);
          return (values[0] + .05) / (values[1] + .05);
        };
        const visible = (element: Element) => {
          const style = getComputedStyle(element);
          return style.display !== "none" && style.visibility === "visible" && style.opacity !== "0" &&
            element.getClientRects().length > 0;
        };
        const text: Array<{ label: string; tag: string; ratio: number; foreground: string; background: number[] }> = [];
        const walker = document.createTreeWalker(scope, NodeFilter.SHOW_TEXT);
        while (walker.nextNode()) {
          const node = walker.currentNode;
          const element = node.parentElement;
          const label = node.textContent?.trim();
          if (!element || !label || !visible(element) ||
              element.closest("button:disabled, [aria-disabled='true'], script, style, noscript")) continue;
          const range = document.createRange();
          range.selectNodeContents(node);
          if (!range.getClientRects().length) continue;
          const style = getComputedStyle(element);
          const foreground = element instanceof SVGElement ? style.fill : style.color;
          if (foreground === "none") continue;
          const surface = background(element);
          text.push({ label: label.slice(0, 55), tag: element.tagName.toLowerCase(), ratio: ratio(blend(parse(foreground), surface), surface), foreground, background: surface });
        }
        for (const element of scope.querySelectorAll("input, select, textarea")) {
          if (!visible(element) || (element as HTMLInputElement).disabled) continue;
          const surface = background(element);
          const foreground = getComputedStyle(element).color;
          text.push({ label: element.getAttribute("aria-label") ?? element.tagName, tag: element.tagName.toLowerCase(),
            ratio: ratio(parse(foreground), surface), foreground, background: surface });
        }
        const border = [...scope.querySelectorAll("button, input, select, textarea, summary, [role='button'], [role='tab']")]
          .filter(element => visible(element) && !(element as HTMLButtonElement).disabled && element.getAttribute("aria-disabled") !== "true")
          .flatMap(element => {
            const style = getComputedStyle(element);
            const fill = background(element);
            const outside = background(element.parentElement ?? element);
            if (ratio(fill, outside) >= 3) return [];
            const edges = ["Top", "Right", "Bottom", "Left"] as const;
            const ratios = edges.flatMap(edge => {
              const width = Number.parseFloat(style[`border${edge}Width`]);
              if (!width || style[`border${edge}Style`] === "none") return [];
              const borderColor = parse(style[`border${edge}Color`]);
              if (borderColor[3] === 0) return [];
              const ink = blend(borderColor, fill);
              return [Math.min(ratio(ink, fill), ratio(ink, outside))];
            });
            return ratios.length ? [{ label: (element.textContent?.trim() || element.getAttribute("aria-label") || element.tagName).slice(0, 55),
              ratio: Math.min(...ratios) }] : [];
          });
        const clippedText = [...scope.querySelectorAll<HTMLElement>("button, a, summary, label, h1, h2, h3, p, span, div, li, td")]
          .filter(element => visible(element) && element.textContent?.trim())
          .flatMap(element => {
            const style = getComputedStyle(element);
            if (element.clientWidth <= 1 || style.clipPath === "inset(50%)" || style.clip === "rect(0px, 0px, 0px, 0px)") return [];
            const horizontal = /hidden|clip/.test(style.overflowX) && element.scrollWidth > element.clientWidth + 1;
            const vertical = (/hidden|clip/.test(style.overflowY) || style.webkitLineClamp !== "none") && element.scrollHeight > element.clientHeight + 1;
            return horizontal || vertical ? [{ label: element.textContent!.trim().slice(0, 55), width: element.clientWidth,
              scrollWidth: element.scrollWidth, height: element.clientHeight, scrollHeight: element.scrollHeight }] : [];
          });
        const focused = document.activeElement;
        if (!focused) throw new Error("No focused control to audit");
        const focusStyle = getComputedStyle(focused);
        const outside = background(focused.parentElement ?? focused);
        const focusContrast = (ink: string) => ratio(blend(parse(ink), outside), outside);
        // A ring matching its surrounding surface must fail this same calculation.
        const invisibleInk = `rgb(${outside.slice(0, 3).join(", ")})`;
        const invisibleRatio = focusContrast(invisibleInk);
        const focus = { width: Number.parseFloat(focusStyle.outlineWidth), style: focusStyle.outlineStyle,
          alpha: parse(focusStyle.outlineColor)[3],
          ratio: focusContrast(getComputedStyle(focused).outlineColor), invisibleRatio,
          label: focused.textContent?.trim().slice(0, 50) ?? focused.tagName,
          ink: focusStyle.outlineColor,
          outside };
        return { text, border, clippedText, focus };
      });
      expect(computed.text.length, `${theme} ${route} ${viewport.width} text coverage`).toBeGreaterThan(0);
      if (route !== "guide" && route !== "history-empty") {
        expect(computed.border.length, `${theme} ${route} ${viewport.width} essential border coverage`).toBeGreaterThan(0);
      }
      if (route === "review") {
        expect(computed.text.some(item => item.tag === "li" && item.label === "1"), "score-scale tick coverage").toBe(true);
        await expect(page.getByTestId("review-provisional-cefr")).toBeVisible();
        expect(computed.text.some(item => item.label.includes("B2")), "CEFR badge coverage").toBe(true);
      }
      if (route === "guide") expect(computed.text.some(item => item.tag === "a"), "guide link contrast coverage").toBe(true);
      if (route === "history") {
        expect(await page.getByTestId("history-attempts-list").locator("li").count(), "history list item coverage").toBeGreaterThan(0);
      }
      if (route === "settings-error") await expect(page.getByTestId("journal-state")).toContainText(localeMessages[locale].your_data.state_damaged);
      if (route === "speak-failed") {
        await expect(page.getByTestId("speak.status_panel")).toContainText(localeMessages[locale].speak.assessment_error.replace(
          "{detail}", localeMessages[locale].speak.service_error.replace("{code}", "runtime_error")));
        await expect(page.getByTestId("speak.status_panel")).not.toContainText("Model request failed");
      }
      if (route === "speak-cancelled") await expect(page.getByTestId("speak.status_panel")).toContainText(localeMessages[locale].speak.job_status_cancelled);
      for (const item of computed.text) expect(item.ratio, `${theme} ${route} ${viewport.width}: ${JSON.stringify(item)}`).toBeGreaterThanOrEqual(4.5);
      for (const item of computed.border) expect(item.ratio, `${theme} ${route} ${viewport.width}: ${item.label} border`).toBeGreaterThanOrEqual(3);
      expect(computed.focus.width, `${locale} ${theme} ${route} ${viewport.width} focus width`).toBeGreaterThanOrEqual(3);
      expect(computed.focus.style, `${locale} ${theme} ${route} focus style`).not.toBe("none");
      expect(computed.focus.alpha, `${locale} ${theme} ${route} focus alpha`).toBeGreaterThan(0);
      expect(computed.focus.ratio, `${locale} ${theme} ${route} ${viewport.width} focus contrast ${JSON.stringify(computed.focus)}`).toBeGreaterThanOrEqual(3);
      expect(computed.focus.invisibleRatio, `${locale} ${theme} ${route} invisible focus regression`).toBeLessThan(3);
      expect(computed.clippedText, `${locale} ${theme} ${route} ${viewport.width} clipped text`).toEqual([]);
      const overlap = await page.evaluate(findTextOverlaps);
      expect(overlap.checked, `${locale} ${theme} ${route} ${viewport.width} text fragment coverage`).toBeGreaterThan(0);
      expect(overlap.overlaps, `${locale} ${theme} ${route} ${viewport.width} text overlap`).toEqual([]);
      if (route === "speak" || route === "speak-wait") await expectStatusRailIconContrast(page, "active");
      if (route === "speak-failed" || route === "speak-cancelled") await expectStatusRailIconContrast(page, "attention");
      contrastChecks.push({ locale, route, theme, viewport: `${viewport.width}x${viewport.height}`,
        text: Math.min(...computed.text.map(item => item.ratio)),
        border: computed.border.length ? Math.min(...computed.border.map(item => item.ratio)) : null,
        focus: computed.focus.ratio, focusTarget: focusSelector, focusLabel: computed.focus.label,
        textCount: computed.text.length, borderCount: computed.border.length, textFragmentCount: overlap.checked,
        overlapExcludedLayers: overlap.excludedLayers });
      if (output) {
        mkdirSync(output, { recursive: true });
        if (route !== "your-data" && route !== "speak-wait") await page.evaluate(() => window.scrollTo(0, 0));
        await page.screenshot({ path: path.join(output, `${locale}-${theme}-${route}-${viewport.width}x${viewport.height}.png`) });
        if (locale === "en" && viewport.width === 1360 && route === "review") {
          for (const palette of paletteIds) {
            await page.evaluate(id => { document.documentElement.dataset.palette = id; }, palette);
            await page.screenshot({ path: path.join(output, `${palette}-${theme}-${route}.png`) });
          }
          await page.evaluate(() => { document.documentElement.dataset.palette = "indigo"; });
        }
        if (route === "settings") {
          await page.getByTestId("settings.appearance").scrollIntoViewIfNeeded();
          await page.screenshot({ path: path.join(output, `${locale}-${theme}-settings-appearance-${viewport.width}x${viewport.height}.png`) });
        }
      }
    }
    if (route === "setup") {
      await page.setViewportSize({ width: 900, height: 760 });
      const longAction = page.locator('[data-testid^="runtime_setup.setup_guide."][data-testid$=".action"]:not(:disabled)').first();
      await expect(longAction).toBeVisible();
      await longAction.evaluate(element => { element.textContent = "Check the microphone and audio processing settings before continuing with the speaking session"; });
      const splitWords = await longAction.evaluate(element => {
        const text = element.firstChild;
        if (!text?.textContent || text.nodeType !== Node.TEXT_NODE) throw new Error("Missing setup action text");
        return [...text.textContent.matchAll(/\S+/g)].flatMap(match => {
          const range = document.createRange();
          range.setStart(text, match.index);
          range.setEnd(text, match.index + match[0].length);
          return range.getClientRects().length > 1 ? [match[0]] : [];
        });
      });
      expect(splitWords, `${locale} ${theme} setup action split a word in the three-column row`).toEqual([]);
      const minimum = await longAction.evaluate(element => {
        const clone = element.cloneNode(true) as HTMLElement;
        clone.style.position = "fixed";
        clone.style.left = "-10000px";
        clone.style.width = "min-content";
        document.body.appendChild(clone);
        const style = getComputedStyle(clone);
        const contentWidth = clone.getBoundingClientRect().width -
          Number.parseFloat(style.paddingLeft) - Number.parseFloat(style.paddingRight) -
          Number.parseFloat(style.borderLeftWidth) - Number.parseFloat(style.borderRightWidth);
        const word = [...(clone.textContent?.matchAll(/\S+/g) ?? [])]
          .map(match => match[0]).sort((a, b) => b.length - a.length)[0];
        const measure = document.createElement("span");
        measure.style.font = style.font;
        measure.style.letterSpacing = style.letterSpacing;
        measure.style.whiteSpace = "nowrap";
        measure.textContent = word;
        document.body.appendChild(measure);
        const wordWidth = measure.getBoundingClientRect().width;
        clone.remove();
        measure.remove();
        return { contentWidth, wordWidth, word };
      });
      expect(minimum.contentWidth + 1, `${locale} ${theme} setup action min-content must fit ${minimum.word}`).toBeGreaterThanOrEqual(minimum.wordWidth);
    }
    // A 1100px window at 200% browser zoom has roughly a 550px CSS viewport.
    await page.setViewportSize({ width: 550, height: 380 });
    await expectNoPageHorizontalOverflow(page);
    let skipLinkChecked = false;
    if (route !== "settings-dialog") {
      await page.evaluate(() => window.scrollTo(0, 0));
      const skip = page.locator('a[href="#main-content"]');
      await skip.focus();
      await pressFullKeyboardTab(page);
      await pressFullKeyboardTab(page, true);
      await expect(skip).toBeFocused();
      expect(await skip.evaluate(element => element.matches(":focus-visible"))).toBe(true);
      await expect(skip).toHaveCSS("transform", "none");
      const skipHit = await skip.evaluate(element => {
        const box = element.getBoundingClientRect();
        const target = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
        return { box: { left: box.left, right: box.right, top: box.top, bottom: box.bottom }, hit: target === element || element.contains(target),
          scrollY, transform: getComputedStyle(element).transform, focused: document.activeElement === element };
      });
      expect(skipHit.box.left, `${locale} ${theme} ${route} skip left`).toBeGreaterThanOrEqual(-1);
      expect(skipHit.box.right, `${locale} ${theme} ${route} skip right`).toBeLessThanOrEqual(551);
      expect(skipHit.box.top, `${locale} ${theme} ${route} skip top ${JSON.stringify(skipHit)}`).toBeGreaterThanOrEqual(-1);
      expect(skipHit.box.bottom, `${locale} ${theme} ${route} skip bottom`).toBeLessThanOrEqual(381);
      expect(skipHit.hit, `${locale} ${theme} ${route} skip hit`).toBe(true);
      skipLinkChecked = true;
      await skip.evaluate(element => (element as HTMLElement).blur());
    }
    const zoomOverlap = await page.evaluate(findTextOverlaps);
    expect(zoomOverlap.checked, `${locale} ${theme} ${route} 200% text fragment coverage`).toBeGreaterThan(0);
    expect(zoomOverlap.overlaps, `${locale} ${theme} ${route} 200% text overlap`).toEqual([]);
    const reachability = await page.evaluate(() => {
      const root = document.body;
      const dialog = document.querySelector("dialog[open]");
      const dialogGeometry = dialog ? (() => {
        const box = dialog.getBoundingClientRect();
        return { top: box.top, bottom: box.bottom, height: box.height,
          maxHeight: getComputedStyle(dialog).maxHeight, supportsDvh: CSS.supports("height", "100dvh") };
      })() : null;
      const skipLink = root.querySelector<HTMLElement>('a[href="#main-content"]');
      if (!dialog && !skipLink) throw new Error("Missing shell skip link");
      const candidates = [...root.querySelectorAll<HTMLElement>("button, a[href], input, select, textarea, summary")];
      const excluded: Array<{ label: string; reason: string }> = [];
      const checkedTargets: Array<{ href: string | null; inNav: boolean; inContent: boolean; testId: string | null }> = [];
      const issues: Array<{ label: string; left: number; right: number; top: number; bottom: number; viewport: number; height: number; scrollY: number; covering: string; element: string }> = [];
      let checked = 0;
      for (const element of candidates) {
        const label = element.getAttribute("data-testid") || element.textContent?.trim().slice(0, 40) || element.tagName;
        if (dialog && !dialog.contains(element)) { excluded.push({ label, reason: "behind modal dialog" }); continue; }
        if (element === skipLink) { excluded.push({ label, reason: "inactive skip link (checked while focused)" }); continue; }
        if (element.matches(":disabled, [aria-disabled='true'], [tabindex='-1']")) { excluded.push({ label, reason: "disabled or outside tab order" }); continue; }
        const insideClosedDisclosure = [...root.querySelectorAll("details:not([open])")].some(
          disclosure => disclosure.contains(element) && disclosure.querySelector(":scope > summary") !== element,
        );
        if (insideClosedDisclosure) {
          excluded.push({ label, reason: "inside closed disclosure" });
          continue;
        }
        let hidden = false;
        for (let node: Element | null = element; node; node = node.parentElement) {
          const style = getComputedStyle(node);
          if (style.display === "none" || style.visibility !== "visible" || style.opacity === "0" ||
              style.clipPath === "inset(50%)" || style.clip === "rect(0px, 0px, 0px, 0px)") { hidden = true; break; }
        }
        if (hidden || !element.getClientRects().length) { excluded.push({ label, reason: "intentionally hidden" }); continue; }
        if (dialog) {
          const scrollContainer = dialog.querySelector<HTMLElement>("[data-dialog-scroll]");
          if (scrollContainer?.contains(element)) {
            const containerBox = scrollContainer.getBoundingClientRect();
            const elementBox = element.getBoundingClientRect();
            scrollContainer.scrollTop += elementBox.top - containerBox.top - (containerBox.height - elementBox.height) / 2;
          }
        } else {
          element.scrollIntoView({ behavior: "instant" as ScrollBehavior, block: "center", inline: "nearest" });
        }
        const range = document.createRange();
        if (element.tagName === "A") range.selectNodeContents(element);
        const fragments = [...(element.tagName === "A" && element !== skipLink ? range.getClientRects() : element.getClientRects())]
          .filter(box => box.width > 1 && box.height > 1);
        if (!fragments.length) { excluded.push({ label, reason: "no visible geometry" }); continue; }
        checked += 1;
        checkedTargets.push({ href: element.getAttribute("href"), inNav: Boolean(element.closest("nav")),
          inContent: Boolean(element.closest("main, dialog[open]")), testId: element.getAttribute("data-testid") });
        const outside = fragments.some(box => box.left < -1 || box.right > innerWidth + 1);
        const hit = fragments.some(box => [0.2, 0.5, 0.8].some(fraction => {
          const target = document.elementFromPoint(box.left + box.width * fraction, box.top + box.height / 2);
          return Boolean(target && (target === element || element.contains(target)));
        }));
        if (outside || !hit) {
          const box = fragments[0];
          const covering = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
          issues.push({ label, left: box.left, right: box.right, top: box.top, bottom: box.bottom,
            viewport: innerWidth, height: innerHeight, scrollY,
            covering: covering?.getAttribute("data-testid") || covering?.tagName || "none", element: element.outerHTML.slice(0, 180) });
        }
      }
      return { checked, checkedTargets, excluded, issues, dialogGeometry };
    });
    expect(reachability.checked, `${locale} ${theme} ${route} 200% control coverage ${JSON.stringify(reachability.excluded)}`).toBeGreaterThan(0);
    const contentReachabilityCount = reachability.checkedTargets.filter(target => target.inContent).length;
    expect(contentReachabilityCount, `${locale} ${theme} ${route} 200% route control coverage ${JSON.stringify(reachability.excluded)}`).toBeGreaterThan(0);
    expect(reachability.excluded.filter(item => item.reason === "no visible geometry" ||
      item.reason === "intentionally hidden" && !(route.startsWith("speak") && item.label === "speak.upload_input")),
    `${locale} ${theme} ${route} unexpected hidden controls`).toEqual([]);
    if (route !== "settings-dialog") {
      expect(reachability.checkedTargets.some(target => target.href === "/settings" && target.inNav), `${locale} ${theme} ${route} preferences navigation coverage`).toBe(true);
      if (route === "settings") expect(reachability.checkedTargets.some(target => target.testId === "settings.appearance"), `${locale} ${theme} appearance coverage`).toBe(true);
    }
    expect(reachability.issues, `${locale} ${theme} ${route} 200% control reachability ${JSON.stringify(reachability.dialogGeometry)}`).toEqual([]);
    for (const item of contrastChecks.slice(-2)) {
      item.reachabilityCount = reachability.checked;
      item.contentReachabilityCount = contentReachabilityCount;
      item.skipLinkChecked = skipLinkChecked;
      item.reachabilityExcluded = reachability.excluded;
    }
  };

  for (const theme of ["light", "dark"] as const) {
    await page.goto("/settings");
    await expect(page.locator("html")).toHaveAttribute("lang", locale);
    await page.getByTestId("settings.appearance").selectOption(theme);
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    await expect(page.locator("html")).toHaveCSS("color-scheme", theme);
    for (const [route, url] of [
      ["home", "/"], ["setup", "/runtime-setup"], ["history", "/history"],
      ["library", "/library"], ["guide", "/guide"], ["settings", "/settings"],
      ["your-data", "/settings#your-data"], ["rehearsal", "/rehearsal"],
    ]) {
      await page.goto(url);
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await audit(route, theme);
      if (route === "your-data") {
        await page.unroute("**/v1/journal/status");
        await page.route("**/v1/journal/status", response => fulfillJson(response, {
          transaction: null, archived: [], completed: [], recovery_error: "Recovery files are unavailable.",
        }));
        await Promise.all([page.waitForResponse("**/v1/journal/status"), page.reload()]);
        await expect(page.getByTestId("journal-state")).toContainText(localeMessages[locale].your_data.state_damaged);
        await audit("settings-error", theme);
        await page.locator("#journal-fresh").click();
        await expect(page.locator("dialog[open]")).toBeVisible();
        await audit("settings-dialog", theme);
        await page.locator("#fresh-cancel").click();
        await page.unroute("**/v1/journal/status");
        await page.route("**/v1/journal/status", healthyJournal);
      }
    }

    await page.unroute("**/v1/history");
    await page.route("**/v1/history", response => fulfillJson(response, { items: [] }));
    await page.goto("/history");
    await expect(page.getByTestId("history-empty")).toBeVisible();
    await audit("history-empty", theme);
    await page.unroute("**/v1/history");
    await page.route("**/v1/history", response => fulfillJson(response, { items: historyRows }));

    await page.route("**/v1/samples", response => response.fulfill({ status: 503, json: { detail: "Samples unavailable" } }));
    await page.goto("/library");
    await expect(page.getByTestId("library-samples-error")).toBeVisible({ timeout: 20_000 });
    await audit("library-error", theme);
    await page.unroute("**/v1/samples");

    await page.goto("/review");
    await expect(page.getByTestId("review-guard-missing-review")).toBeVisible();
    await audit("review-empty", theme);

    await page.goto("/");
    await page.getByTestId("home.start_new").click();
    await audit("session-setup", theme);
    await page.getByTestId("setup.speaker_id").fill(speakerId);
    await page.getByTestId("setup.learning_language").selectOption("it");
    await page.getByTestId("setup.recommended_start").click();
    await page.getByTestId("setup.continue").click();
    await audit("speak", theme);
    const meter = page.getByTestId("speak.recording_visualizer");
    await meter.evaluate(element => element.setAttribute("data-recording-state", "recording"));
    const recordingColors = await meter.evaluate(element => {
      const bar = element.querySelector("span");
      if (!bar) throw new Error("Recording meter bar is missing");
      const background = getComputedStyle(element).backgroundColor;
      const ink = getComputedStyle(bar);
      const base = background.match(/[\d.]+/g)?.slice(0, 3).map(Number) ?? [];
      const top = ink.backgroundColor.match(/[\d.]+/g)?.slice(0, 3).map(Number) ?? [];
      const alpha = Number(ink.opacity);
      return { background, bar: `rgb(${top.map((value, index) => Math.round(value * alpha + base[index] * (1 - alpha))).join(", ")})` };
    });
    expect(contrastRatio(recordingColors.bar, recordingColors.background), `${theme} recording meter`).toBeGreaterThanOrEqual(3);
    await meter.evaluate(element => element.setAttribute("data-recording-state", "idle"));
    await attachAudio(page);
    await page.unroute("**/v1/assessments");
    await page.unroute("**/v1/assessments/*");
    let submission = 0;
    let outcome: "running" | "completed" | "failed" | "cancelled" = "running";
    await page.route("**/v1/assessments", route => {
      submission += 1;
      return fulfillJson(route, { assessment_id: `visual-${theme}-${submission}`, status: "queued" });
    });
    await page.route("**/v1/assessments/*", route => {
      const id = route.request().url().split("/").pop();
      return fulfillJson(route, outcome === "completed"
      ? { assessment_id: id, status: "completed", phase: "finalizing_report", progress: 1,
          report_path: "/tmp/visual-second.json", payload: reportPayload, summary: assessmentSummary(reportPayload) }
      : outcome === "failed" || outcome === "cancelled"
      ? { assessment_id: id, status: outcome, phase: outcome, last_phase: "scoring_rubric", progress: 1,
          error: outcome === "failed" ? { code: "runtime_error", detail: "Model request failed" } : null }
      : { assessment_id: id, status: "running", phase: "scoring_rubric", progress: .6,
          created_at: new Date().toISOString(), updated_at: new Date().toISOString(), worker_seen_at: new Date().toISOString() });
    });
    await page.getByTestId("speak.submit").click();
    await expect(page.getByTestId("speak.assessment_progress")).toBeVisible();
    await audit("speak-wait", theme);
    outcome = "completed";
    await expect(page).toHaveURL(/\/review$/, { timeout: 15000 });
    await audit("review", theme);
    outcome = "running";
    await page.getByTestId("review-action-try-again").click();
    await attachAudio(page);
    await page.getByTestId("speak.submit").click();
    const retryGoal = page.getByTestId("speak-retry-goal");
    await expect(retryGoal).toBeDisabled();
    await expect(retryGoal).toHaveCSS("background-color", theme === "light" ? "rgb(227, 231, 241)" : "rgb(51, 59, 84)");
    await expect(retryGoal).toHaveCSS("color", theme === "light" ? "rgb(75, 86, 114)" : "rgb(195, 203, 227)");
    outcome = "failed";
    await expect(page.getByTestId("speak.retry_assessment")).toBeVisible({ timeout: 15_000 });
    await page.setViewportSize({ width: 1440, height: 810 });
    await page.evaluate(() => window.scrollTo(0, 0));
    await expect.poll(async () => {
      const bounds = await page.getByTestId("speak.retry_assessment").boundingBox();
      return bounds !== null && bounds.y >= 0 && bounds.y + bounds.height <= 810;
    }, { message: `${locale} ${theme} retry visible at 1440x810 without scrolling` }).toBe(true);
    await audit("speak-failed", theme);
    outcome = "cancelled";
    await page.getByTestId("speak.retry_assessment").click();
    await expect(page.getByTestId("speak.status_panel")).toHaveAttribute("data-assessment-state", "cancelled", { timeout: 15_000 });
    await audit("speak-cancelled", theme);

    await page.goto("/");
    await page.setViewportSize({ width: 1100, height: 760 });
    await pressFullKeyboardTab(page);
    const skip = page.locator('a[href="#main-content"]');
    await expect(skip).toBeFocused();
    await expect(skip).toHaveCSS("outline-width", "3px");
    const focus = await skip.evaluate(element => ({
      outline: getComputedStyle(element).outlineColor,
      surface: getComputedStyle(element).backgroundColor,
    }));
    expect(contrastRatio(focus.outline, focus.surface)).toBeGreaterThanOrEqual(3);
    await page.keyboard.press("Enter");
    await expect(page.locator("main")).toBeFocused();

    await page.emulateMedia({ reducedMotion: "reduce" });
    expect(await page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue("--motion-fast").trim())).toBe("0ms");
    const transitionMs = await page.getByTestId("home.start_new").evaluate(element =>
      getComputedStyle(element).transitionDuration.split(",").map(value => {
        const duration = Number.parseFloat(value);
        return value.trim().endsWith("ms") ? duration : duration * 1000;
      }));
    expect(Math.max(...transitionMs), `${theme} reduced-motion action transition`).toBeLessThanOrEqual(0.01);
    await page.setViewportSize({ width: 550, height: 380 });
    await expectNoPageHorizontalOverflow(page);
  }

  } finally {
    mkdirSync(evidenceDir, { recursive: true });
    writeFileSync(path.join(evidenceDir, `computed-contrast-${locale}.json`), JSON.stringify(contrastChecks, null, 2));
  }
});
}
