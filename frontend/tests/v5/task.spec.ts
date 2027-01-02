import { expect, test, type Page } from "../fixtures";
import { injectDraftBridge } from "../draftRecoveryFixture";
import { testWav } from "../testAudio";
import { readyReadiness, stubReadyReadiness } from "../readinessStub";

test.beforeEach(async ({ page }) => {
  await injectDraftBridge(page);
  await stubReadyReadiness(page);
});

const saved = (page: Page) => page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1")!)[0].manifest);

async function checkCue(page: Page, countdown = false) {
  const cue = page.getByTestId(countdown ? "mic.countdown" : "mic.example");
  for (const [width, height] of [[1100, 760], [375, 740]]) {
    await page.setViewportSize({ width, height });
    await expect(cue).toBeInViewport({ ratio: 1, timeout: 850 });
    if (!countdown) await expect(page.getByRole("timer")).toBeInViewport({ ratio: 1, timeout: 850 });
    await expect(page.getByTestId("mic.cancel")).toBeInViewport({ ratio: 1, timeout: 850 });
  }
}

async function checkWarning(page: Page) {
  await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
  await page.setViewportSize({ width: 1100, height: 760 });
  await page.evaluate(() => {
    scrollTo(0, 0);
    // Feed quiet meter samples without interrupting the live synthetic track.
    const meter = AnalyserNode.prototype;
    const read = meter.getFloatTimeDomainData, now = Date.now;
    let elapsed = 0;
    meter.getFloatTimeDomainData = samples => {
      samples.fill(0);
      elapsed = Math.min(10_000, elapsed + 500);
    };
    Date.now = () => now() + elapsed;
    Object.assign(window, { restoreMeter: () => { meter.getFloatTimeDomainData = read; Date.now = now; } });
  });
  const keep = page.getByTestId("speak.keep_recording");
  await expect(keep).toBeFocused({ timeout: 6000 });
  for (const width of [1100, 375]) {
    await page.setViewportSize({ width, height: 760 });
    if (width === 375) await keep.evaluate(el => el.scrollIntoView({ block: "end" }));
    await expect.poll(() => keep.evaluate(el => {
      const a = el.getBoundingClientRect();
      const b = document.querySelector('[data-testid="speak.record_stop"]')!.getBoundingClientRect();
      return {
        overlap: a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom,
        reachable: document.elementFromPoint(a.x + a.width / 2, a.y + a.height / 2) === el,
      };
    }), { timeout: 900 }).toEqual({ overlap: false, reachable: true });
  }
  await keep.click();
  await page.evaluate(() => (window as any).restoreMeter());
  await page.getByTestId("record.discard").scrollIntoViewIfNeeded();
  await page.getByTestId("record.discard").click({ trial: true, timeout: 1500 });
}

for (const language of ["en", "it"]) {
  test(`one Start checks the microphone, counts down and records (${language})`, async ({ page }) => {
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: language, connections: [], active_connection_id: "", whisper_model: "large-v3-turbo",
      tutor_intent: "unset", tutor_revision: 0,
    } }));
    if (language === "it") await page.route("**/v1/readiness*", route => route.fulfill({ json: {
      ...readyReadiness, ready: false, checks: readyReadiness.checks.map(check => check.key === "speech_recognition"
        ? { ...check, state: "needs_setup", reason: "model_not_cached" } : check),
    } }));
    await page.addInitScript(initialId => {
      const deviceId = sessionStorage.getItem("test-input") || initialId;
      const group = crypto.randomUUID();
      const request = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      const tracks: MediaStreamTrack[] = [];
      navigator.mediaDevices.getUserMedia = async constraints => {
        const stream = await request(constraints);
        const [track] = stream.getAudioTracks();
        const original = track.getSettings.bind(track);
        track.getSettings = () => ({ ...original(), deviceId, groupId: (window as any).moved ? "moved" : group });
        tracks.push(track);
        return stream;
      };
      navigator.mediaDevices.enumerateDevices = async () => [{ kind: "audioinput", deviceId } as MediaDeviceInfo];
      Object.assign(window, { tracks, group });
    }, language === "it" ? "default" : "specific-mic");
    await page.goto("/");
    await page.getByTestId("task." + language).click();
    const tracks = () => page.evaluate(() => (window as any).tracks.map((t: MediaStreamTrack) => t.readyState));
    const before = await page.evaluate(() => history.state.idx);
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    await page.setViewportSize({ width: 375, height: 740 });
    await page.getByTestId("task.start").dblclick();
    await expect(page.getByTestId("mic.example")).toHaveAttribute("lang", language);
    await expect(page.getByTestId("mic.cancel")).toHaveText(language === "it" ? "Interrompi la prova" : "Stop test");
    await expect(page.getByRole("timer")).toBeVisible();
    await checkCue(page);
    expect(await page.evaluate(() => history.state.idx)).toBe(before + 1);
    await expect(page.getByTestId("mic.countdown")).toContainText("3", { timeout: 20_000 });
    await checkCue(page, true);
    await page.evaluate(() => { document.documentElement.style.fontSize = ""; });
    await page.setViewportSize({ width: 1100, height: 760 });
    expect(await tracks()).toEqual(["ended", "live"]);
    expect((await saved(page)).take).toBeFalsy();
    await page.getByTestId("mic.cancel").click();
    await expect.poll(tracks).toEqual(["ended", "ended"]);
    await expect(page.getByTestId("task.start")).toBeVisible();
    expect(await page.evaluate(() => history.state.idx)).toBe(before);
    const pass = await page.evaluate(() => localStorage.getItem("vostavo.inline-microphone-check.v1")!);
    expect(JSON.parse(pass)).not.toHaveProperty("groupId");
    if (language === "en") {
      const group = await page.evaluate(() => (window as any).group);
      await page.reload();
      expect(await page.evaluate(() => (window as any).group)).not.toBe(group);
      await page.getByTestId("draft.entry").getByRole("button", { name: "Resume", exact: true }).click();
    }
    await page.evaluate(() => {
      (window as any).__VOSTAVO_DESKTOP__.setUnsavedTake = async (message: string | null) => {
        document.body.dataset.quitPrompt = message || "";
      };
    });
    const previous = await tracks();
    await page.getByTestId("task.start").click();
    await expect(page.getByTestId("mic.countdown")).toHaveText(language === "it"
      ? "La registrazione inizia tra 3…" : "Recording starts in 3…", { timeout: 10_000 });
    const area = page.getByTestId("record.area");
    // Locator assertions back off to 1 s polls and can miss the whole first second.
    await page.waitForFunction(() => document.activeElement?.getAttribute("data-testid") === "record.area",
      undefined, { timeout: 10_000 });
    await page.keyboard.press("Enter");
    await page.keyboard.press("Space");
    await expect(area).toBeFocused();
    await expect(page.getByTestId("record.question")).toHaveAttribute("lang", language);
    await expect(page.getByRole("progressbar")).toHaveAttribute("max", "90");
    await expect(page.getByRole("timer")).toHaveText("0:00");
    expect(await tracks()).toEqual([...previous, "live"]);
    expect(await page.evaluate(() => localStorage.getItem("vostavo.microphone-check.v1"))).toBeNull();
    const originalSize = page.viewportSize()!;
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    for (const width of [1100, 375]) {
      await page.setViewportSize({ width, height: 760 });
      for (const bottom of [false, true]) {
        await page.evaluate(end => scrollTo(0, end ? document.body.scrollHeight : 0), bottom);
        await expect(page.getByTestId("speak.record_stop")).toBeInViewport({ ratio: 1, timeout: 1500 });
      }
    }
    // Silence can invalidate the remembered device. Check it after the last automatic start.
    await checkWarning(page);
    await page.evaluate(() => { document.documentElement.style.fontSize = ""; });
    await page.setViewportSize(originalSize);
    const quit = page.locator("body");
    const prompt = language === "it" ? /andrà persa/ : /no local recovery copy/;
    await expect(quit).toHaveAttribute("data-quit-prompt", prompt);
    await page.goBack();
    await expect(page.getByTestId("record.resume")).toBeFocused();
    await expect(quit).toHaveAttribute("data-quit-prompt", prompt);
    await page.keyboard.press("Escape");
    await expect(area).toBeFocused();
    await page.getByTestId("record.discard").click();
    await page.getByTestId("record.confirm").click();
    await expect(quit).toHaveAttribute("data-quit-prompt", "");
    await expect.poll(tracks).toEqual([...previous, "ended"]);
    await page.evaluate(() => { (window as any).moved = true; });
    await page.getByTestId("task.start").click();
    await expect.poll(tracks).toEqual([...previous, "ended", "ended", "live"]);
    await expect(page.getByTestId("mic.example")).toBeVisible();
    await page.getByTestId("mic.cancel").click();
    await expect(page.getByTestId("task.start")).toBeVisible();

    // Reopen with the original pass, but a different input (EN) or an ambiguous default (IT).
    await page.evaluate(({ pass, language }) => {
      localStorage.setItem("vostavo.inline-microphone-check.v1", pass);
      if (language === "en") sessionStorage.setItem("test-input", "another-mic");
    }, { pass, language });
    await page.reload();
    await page.getByTestId("draft.entry").getByRole("button", { name: language === "it" ? "Riprendi" : "Resume", exact: true }).click();
    await page.getByTestId("task.start").click();
    await expect(page.getByRole("timer")).toBeVisible();
    expect(await tracks()).toEqual(["live"]);
    await page.getByTestId("mic.cancel").click();
    await expect.poll(tracks).toEqual(["ended"]);
    await expect(page.getByTestId("task.start")).toBeVisible();
  });

  test(`microphone denial, device change and retest after reopening (${language})`, { tag: "@mic-retest" }, async ({ page }) => {
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: language, connections: [], active_connection_id: "", whisper_model: "large-v3-turbo",
      tutor_intent: "unset", tutor_revision: 0,
    } }));
    await page.goto("/runtime-setup#runtime-setup-microphone");
    const start = page.getByTestId("microphone-test-start");
    await expect(page.locator("html")).toHaveAttribute("lang", language);
    await page.evaluate(() => {
      navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("denied", "NotAllowedError"); };
    });
    await start.click();
    await expect(page.getByTestId("microphone-test-help")).toContainText(language === "it"
      ? "Privacy e sicurezza › Microfono" : "Privacy & Security › Microphone");
    await page.reload();
    await expect(page.getByTestId("microphone-test-help")).toHaveCount(0);
    const input = page.getByTestId("microphone-device");
    await input.selectOption({ index: 1 });
    await start.click();
    await expect(page.getByTestId("microphone-test-playback")).toBeVisible({ timeout: 15_000 });
    await input.selectOption("");
    await expect(page.getByTestId("microphone-test-playback")).toHaveCount(0);

    await page.goto("/");
    await page.getByTestId("task." + language).click();
    await page.setViewportSize({ width: 375, height: 740 });
    await page.evaluate(() => {
      document.documentElement.style.fontSize = "200%";
      const media = navigator.mediaDevices, request = media.getUserMedia.bind(media);
      media.getUserMedia = async () => {
        media.getUserMedia = request;
        throw new DOMException("denied", "NotAllowedError");
      };
    });
    await page.getByTestId("task.start").click();
    await expect(page.getByTestId("mic.retry")).toBeVisible();
    await expect(page.locator("header nav")).toBeVisible();
    await page.getByTestId("mic.retry").click();
    await expect(page.getByRole("timer")).toBeVisible();
    await checkCue(page);
    await expect(page.getByTestId("mic.countdown")).toBeVisible({ timeout: 12_000 });
    await checkCue(page, true);
    await page.getByTestId("mic.cancel").click();
  });
}

test("topics, learner, cancel, custom question and repeat", async ({ page }) => {
  await page.route("**/v1/history", route => route.fulfill({ status: 500 }));
  await page.goto("/");
  await page.getByRole("button", { name: "Continue without it" }).click();
  await page.getByTestId("task.it").click();
  await page.getByTestId("task.options").click();
  await expect(page.getByTestId("setup.speaker_id")).toHaveValue("Learner");
  await page.reload();
  await expect(page.getByRole("button", { name: "Check again" })).toBeVisible();
  await page.route("**/v1/history", route => route.fulfill({ json: { items: [
    { speaker_id: "Alex", timestamp: "2026-10-12" }, { speaker_id: "Jo", timestamp: "2026-10-15" },
  ] } }));
  await page.getByRole("button", { name: "Check again" }).click();
  await page.getByTestId("task.it").click();
  await page.getByTestId("task.options").click();
  const learner = page.getByTestId("setup.speaker_id");
  await expect(learner).toHaveValue("Jo");
  await learner.fill("Sam");
  await page.getByTestId("setup.cefr").selectOption("C1");
  await page.getByText("Cancel", { exact: true }).click();
  await page.getByTestId("task.options").click();
  await expect(learner).toHaveValue("Jo");
  await expect(page.getByTestId("setup.cefr")).toHaveValue("B1");
  await learner.fill("  ");
  await page.getByText("Apply", { exact: true }).click();
  await expect(page.getByText("Learner name or nickname is required.")).toBeVisible();
  await learner.fill("Sam");
  await expect(page.getByText(/earlier recordings/)).toBeVisible();
  await page.getByTestId("setup.duration").selectOption("120");
  await page.getByTestId("setup.cefr").selectOption("C1");
  await page.getByText("Apply", { exact: true }).click();
  await page.locator('nav a[href="/library"]').click();
  await page.getByTestId("task.en").click();
  await page.getByText(/Describe a special dinner/).click();
  await expect(page.getByTestId("task.prompt")).toContainText("Describe a special dinner");
  await expect(page.getByTestId("task.prompt")).toHaveAttribute("lang", "en");
  await page.locator('nav a[href="/library"]').click();
  await page.getByText("Write a prompt").click();
  await page.getByRole("textbox").fill("Why learn a language?");
  await page.getByText("Use this prompt").click();
  await expect(page.getByTestId("task.meaning")).toHaveCount(0);
  await page.evaluate(() => {
    const store = (window as any).__VOSTAVO_DESKTOP__.draftStore;
    const save = store.saveSetup;
    store.saveSetup = async () => {
      store.saveSetup = save;
      await new Promise(resolve => { store.releaseSave = resolve; });
      throw Error("Storage unavailable");
    };
  });
  await page.getByTestId("task.start").click();
  await expect(page.getByTestId("task.start")).toBeDisabled();
  // Try the same pointer action even while the form is inert.
  await page.getByTestId("task.options").click({ force: true });
  await expect(page.locator("details").filter({ has: page.getByTestId("task.options") })).toHaveJSProperty("open", false);
  await page.evaluate(() => (window as any).__VOSTAVO_DESKTOP__.draftStore.releaseSave());
  await expect(page.getByText(/Could not use local draft storage/).first()).toBeVisible();
  await expect(page.getByRole("button", { name: "Manage saved drafts" })).toBeVisible();
  await expect(page.getByTestId("task.prompt")).toHaveText("Why learn a language?");
  await page.getByTestId("task.start").click();
  await expect(page).toHaveURL(/\/speak$/);
  expect((await saved(page)).setup).toMatchObject({ speakerId: "Sam", cefrLevel: "C1", durationSec: 120,
    learningLanguage: "en", promptText: "Why learn a language?" });
  await page.goBack();
  await expect(page.getByTestId("task.prompt")).toHaveText("Why learn a language?");
  await page.getByTestId("task.start").click();
  await expect(page).toHaveURL(/\/speak$/);

  // The desktop draft store limits UTF-8 bytes, unlike the browser fixture.
  await page.goBack();
  await page.locator('nav a[href="/library"]').click();
  await page.getByText("Write a prompt").click();
  const question = "Discuss a trip. ".repeat(20) + "🌍".repeat(2920);
  expect(Buffer.byteLength(question)).toBe(12000);
  await page.getByRole("textbox").fill(question);
  await page.getByText("Use this prompt").click();
  await page.getByTestId("task.start").click();
  await page.getByTestId("local-confirm-accept").click();
  await expect(page).toHaveURL(/\/speak$/);
  const setup = (await saved(page)).setup;
  expect(Buffer.byteLength(setup.themeId)).toBeLessThanOrEqual(256);
  expect(Buffer.byteLength(setup.promptId)).toBeLessThanOrEqual(256);
  expect(Buffer.byteLength(setup.themeLabel)).toBeLessThanOrEqual(1000);
  expect(setup.themeLabel).toBe("Discuss a trip. ".repeat(20) + "🌍".repeat(169) + "…");
  expect(setup.promptText).toBe(question);
  await page.goBack();
  await page.locator('nav a[href="/library"]').click();
  await page.getByText("Write a prompt").click();
  await page.getByRole("textbox").fill(question + "?");
  await page.getByText("Use this prompt").click();
  await expect(page.getByRole("alert")).toContainText("Shorten");
  await expect(page.getByRole("textbox")).toHaveValue(question + "?");
  expect((await saved(page)).setup.promptText).toBe(question);
});

test("older custom draft keeps its exact duration and replacement needs confirmation", async ({ page }) => {
  await page.goto("/");
  await page.evaluate(() => (window as any).__VOSTAVO_DESKTOP__.draftStore.saveSetup({
    sessionId: "old", speakerId: "Alex", learningLanguage: "it", learningLanguageLabel: "Italiano",
    cefrLevel: "B2", durationSec: 60, themeId: "old", themeLabel: "Roma", promptText: "Parla di Roma.",
    taskFamily: "free_monologue", promptId: "old-b2", retryOfSessionId: "",
  }));
  await page.reload();
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  await expect(page.getByTestId("task.prompt")).toHaveText("Parla di Roma.");
  await expect(page.getByText("Record at least 30 seconds. Aim for 60 seconds.")).toBeVisible();
  await expect(page.getByTestId("task.meaning")).toHaveCount(0);
  await page.getByTestId("task.options").click();
  await expect(page.getByTestId("setup.duration")).toHaveValue("60");
  await page.locator('nav a[href="/library"]').click();
  await page.getByText(/Racconta un viaggio/).click();
  await page.getByTestId("task.start").click();
  await page.getByTestId("local-confirm-cancel").click();
  expect((await saved(page)).setup).toMatchObject({ durationSec: 60, promptText: "Parla di Roma." });
});

test("resume another learner in both languages over open options", async ({ page }) => {
  await page.goto("/session-setup");
  const tasks = [
    { speakerId: "Alex", learningLanguage: "en", promptText: "Tell me about London." },
    { speakerId: "Bea", learningLanguage: "it", promptText: "Parla di Roma." },
  ];
  await page.evaluate(async rows => {
    for (const row of rows) await (window as any).__VOSTAVO_DESKTOP__.draftStore.saveSetup({
      ...row, sessionId: row.speakerId, learningLanguageLabel: row.learningLanguage === "it" ? "Italiano" : "English",
      cefrLevel: "B2", durationSec: 60, themeId: "old", themeLabel: "Travel",
      taskFamily: "free_monologue", promptId: "old-b2", retryOfSessionId: "",
    });
  }, tasks);
  await page.reload();
  const resume = (name: string) => page.getByTestId("draft.entry").filter({ hasText: name })
    .getByRole("button", { name: "Resume", exact: true }).click();
  await resume("Alex");
  for (const next of [tasks[1], tasks[0]]) {
    await expect(page).toHaveURL(/\/session-setup$/);
    await page.getByTestId("task.options").click();
    await page.getByTestId("setup.speaker_id").fill("Unsaved name");
    await page.getByRole("button", { name: "Manage saved drafts" }).click();
    await resume(next.speakerId);
    await expect(page.getByTestId("task.prompt")).toHaveText(next.promptText);
    await expect(page.getByTestId("task.prompt")).toHaveAttribute("lang", next.learningLanguage);
    await expect(page.getByTestId("setup.speaker_id")).toHaveCount(0);
    await page.getByTestId("task.start").click();
    await expect(page).toHaveURL(/\/speak$/);
    await expect(page.getByTestId("mic.example")).toHaveAttribute("lang", next.learningLanguage);
    await page.getByTestId("mic.file").click();
    await expect(page.getByTestId("speak.session_summary")).toContainText(next.speakerId);
    await page.goBack();
  }
});

test("browser retry still needs confirmation after Resume from Practice", async ({ context }) => {
  // A second page has no page-local desktop bridge.
  const page = await context.newPage();
  await stubReadyReadiness(page);
  await page.goto("/session-setup");
  await page.evaluate(() => {
    const draft = { sessionId: "B", speakerId: "Alex", learningLanguage: "it", learningLanguageLabel: "Italiano",
      themeId: "trip", themeLabel: "Roma", promptId: "trip-b1", taskFamily: "free_monologue", cefrLevel: "B1",
      durationSec: 90, promptText: "Parla di Roma.", retryOfSessionId: "A", retryGoalEligible: true,
      coachingGoal: "Finish clearly", labelInput: "" };
    const context = JSON.stringify([draft.speakerId, draft.learningLanguage, draft.themeId, draft.promptId,
      draft.taskFamily, draft.cefrLevel, draft.durationSec, draft.promptText, draft.retryOfSessionId]);
    localStorage.setItem("vostavo.retry-draft.v2", JSON.stringify({ version: 2, createdAt: Date.now(), context, draft }));
  });
  await page.reload();
  await page.getByTestId("task.resume").click();
  await expect(page.getByTestId("speak-retry-resume")).toContainText("Alex");
  await expect(page.getByTestId("speak-retry-brief")).toHaveCount(0);
  await page.getByRole("button", { name: "Resume this retry" }).click();
  await expect(page.getByTestId("speak-retry-goal-text")).toContainText("Finish clearly");
});

test("a held take keeps its language when browsing Topics", async ({ page }, info) => {
  await page.goto("/");
  await page.getByTestId("task.it").click();
  await page.getByTestId("task.start").click();
  await page.getByTestId("mic.file").click();
  await page.getByTestId("speak.upload_input").setInputFiles(`${info.config.metadata.fixtureRoot}/tone.wav`);
  await expect.poll(async () => (await saved(page)).take?.mediaId).toBeTruthy();
  const original = await saved(page);
  await page.locator('nav a[href="/library"]').click();
  await page.getByTestId("task.en").click();
  await expect(page.getByText(/Describe a special dinner/)).toBeVisible();
  await page.getByTestId("task.resume").click();
  await expect(page).toHaveURL(/\/speak$/);
  await expect(page.getByTestId("speak.recording_status")).toContainText("Record at least 30 seconds");
  const player = page.locator("audio[controls]");
  const originalUrl = await player.getAttribute("src");
  await page.getByTestId("speak.input_mode_record").click();
  await page.getByTestId("local-confirm-accept").click();
  await page.getByTestId("speak.microphone_setup").click();
  await page.getByTestId("mic.cancel").click();
  await expect(page).toHaveURL(/\/speak$/);
  await expect(player).toHaveAttribute("src", originalUrl!);
  expect(await player.evaluate(async audio => {
    const bytes = await fetch((audio as HTMLAudioElement).src).then(response => response.arrayBuffer());
    return (await new OfflineAudioContext(1, 1, 48000).decodeAudioData(bytes)).duration;
  })).toBe(2);
  expect(await saved(page)).toEqual(original);
  expect(original.setup.learningLanguage).toBe("it");
});

for (const locale of ["en", "it"]) {
  test(`make room for a fourth learner and start the same long question (${locale})`, async ({ page }) => {
    const it = locale === "it";
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: locale, connections: [], active_connection_id: "", whisper_model: "large-v3-turbo",
      tutor_intent: "unset", tutor_revision: 0,
    } }));
    await page.goto("/library");
    await expect(page.locator("html")).toHaveAttribute("lang", locale);
    await page.getByTestId(`task.${locale}`).click();
    await page.getByText(it ? "Scrivi una domanda" : "Write a prompt").click();
    const question = "a".repeat(300) + "è".repeat(5850);
    const field = page.getByRole("textbox");
    const use = page.getByText(it ? "Usa la domanda" : "Use this prompt");
    await field.fill(question + "à");
    await use.click();
    await expect(page.getByRole("alert")).toContainText(it ? "Accorciala" : "Shorten");
    await expect(field).toHaveValue(question + "à");
    await field.fill(question);
    await use.click();
    // Back immediately after pushState can leave Task mounted before Speak renders.
    await page.evaluate(() => {
      const push = history.pushState.bind(history);
      history.pushState = (...args) => {
        push(...args);
        if (location.pathname === "/speak") {
          history.pushState = push;
          history.back();
        }
      };
    });
    for (const speaker of ["Ada", "Bea", "Cleo", "Dan"]) {
      await page.getByTestId("task.options").click();
      await page.getByTestId("setup.speaker_id").fill(speaker);
      await page.getByText(it ? "Applica" : "Apply", { exact: true }).click();
      await page.getByTestId("task.start").click();
      if (speaker === "Dan") break;
      if (speaker === "Ada") {
        await expect(page.getByTestId("task.start")).toBeEnabled();
        continue;
      }
      await expect(page).toHaveURL(/\/speak$/);
      await expect(page.getByTestId("mic.example")).toHaveAttribute("lang", locale);
      await page.goBack();
    }
    await expect(page.getByRole("alert")).toContainText(it ? "è pieno" : "storage is full");
    await page.getByRole("button", { name: it ? "Gestisci bozze salvate" : "Manage saved drafts" }).click();
    const entries = page.getByTestId("draft.entry");
    await expect(entries).toHaveCount(3);
    const discard = entries.filter({ hasText: "Ada" }).getByRole("button", {
      name: it ? "Elimina bozza e registrazione" : "Discard draft and take",
    });
    await discard.click();
    await discard.click();
    await expect(entries).toHaveCount(2);
    await page.getByText(it ? "Continua senza riprendere" : "Continue without resuming").click();
    await page.getByTestId("task.start").click();
    await expect(page).toHaveURL(/\/speak$/);
    const entriesAfter = await page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1")!));
    expect(entriesAfter.map((entry: { manifest: { setup: { speakerId: string } } }) =>
      entry.manifest.setup.speakerId)).toEqual(["Bea", "Cleo", "Dan"]);
    expect(entriesAfter[2].manifest.setup.promptText).toBe(question);

    // Keep the check audible, then silence the synthetic input for the take.
    await expect(page.locator('[data-timed="true"]').getByTestId("mic.example")).toBeVisible();
    await page.evaluate(() => {
      const request = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      navigator.mediaDevices.getUserMedia = async constraints => {
        const stream = await request(constraints);
        stream.getAudioTracks()[0].enabled = false;
        navigator.mediaDevices.getUserMedia = request;
        return stream;
      };
    });
    await expect(page.getByTestId("record.area")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole("timer")).not.toHaveText("0:00");
    await page.getByTestId("speak.record_stop").click();
    await expect(page.getByTestId("speak.try_again")).toBeEnabled();
    const check = page.getByTestId("speak.microphone_setup");
    await expect(check).toHaveCount(0);
    await page.getByTestId("speak.input_mode_upload").click();
    await page.getByTestId("speak.input_mode_record").click();
    await expect(page.getByTestId("speak.try_again")).toHaveCount(0);
    await expect(check).toBeEnabled();
    await check.click();
    await expect(page.getByTestId("mic.example")).toHaveAttribute("lang", locale);
  });
}

for (const locale of ["en", "it"]) {
  test(`choosing a meal after a finished trip clears the old report (${locale})`, async ({ context }) => {
    const page = await context.newPage();
    const it = locale === "it";
    await page.route("**/v1/runtime/settings", r => r.fulfill({ json: {
      ui_locale: locale, whisper_model: "large-v3-turbo", active_connection_id: "", connections: [],
      tutor_intent: "local", tutor_revision: 1,
    } }));
    await page.route("**/v1/readiness*", r => r.fulfill({ json: readyReadiness }));
    const sharing = { version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { local: true, provider: "local" }, analysis: { local: true, provider: "chatgpt_handoff" }, fallback: null };
    await page.route("**/v1/runtime/sharing**", r => r.fulfill({ json: sharing }));
    await page.route("**/v1/assessment-route", r => r.fulfill({ json: sharing }));
    const submissions: { prompt_text: string; retry_of_session_id: string }[] = [];
    await page.route("**/v1/uploads", r => r.fulfill({ json: { audio_id: "test-audio" } }));
    await page.route("**/v1/assessments", r => {
      submissions.push(r.request().postDataJSON());
      return r.fulfill({ json: { assessment_id: "job-" + submissions.length, status: "queued" } });
    });
    await page.route("**/v1/assessments/*", r => r.fulfill({ json: {
      assessment_id: "job-" + submissions.length, status: "completed", progress: 1, phase: "finalizing_report",
      report_path: "trip.json", payload: { metrics: { duration_sec: 32 }, report: { session_id: "trip",
        checks: { language_pass: true, min_words_pass: true, content_validity_pass: true },
        rubric: { overall: 4 }, coaching: { next_focus: "Finish clearly" } } },
    } }));
    async function submit() {
      await page.getByTestId("task.start").click();
      await page.getByTestId("mic.file").click();
      await page.getByTestId("speak.upload_input").setInputFiles({ name: "test.wav", mimeType: "audio/wav", buffer: testWav() });
      await page.getByTestId("speak.submit").click();
    }
    await page.goto("/");
    await page.getByTestId("task." + locale).click();
    await submit();
    await expect(page.getByTestId("review-action-try-again")).toBeVisible();
    await page.locator('nav a[href="/library"]').click();
    await page.getByText(it ? "Un pasto da ricordare" : "A meal to remember").click();
    const meal = it ? /Descrivi una cena/ : /Describe a special dinner/;
    await expect(page.getByTestId("task.prompt")).toHaveText(meal);
    await page.goBack();
    await page.goBack();
    await expect(page).toHaveURL(/\/review$/);
    await expect(page.getByTestId("review-guard-missing-review")).toBeVisible();
    await expect(page.getByTestId("review-action-try-again")).toHaveCount(0);
    await page.getByRole("button", { name: it ? "Avvia una sessione" : "Start a session" }).click();
    await submit();
    await expect.poll(() => submissions.length).toBe(2);
    expect(submissions[1]).toMatchObject({ prompt_text: expect.stringMatching(meal), retry_of_session_id: "" });
  });
}
