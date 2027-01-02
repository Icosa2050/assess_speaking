import { expect, test, type Page } from "../fixtures";
import type { Locator } from "@playwright/test";
import { injectDraftBridge } from "../draftRecoveryFixture";
import { testWav } from "../testAudio";
import { readyReadiness, stubReadyReadiness } from "../readinessStub";
import running from "../../../tests/fixtures/take_feedback_running.json" with { type: "json" };
import approvalRequired from "../../../tests/fixtures/take_feedback_approval_required.json" with { type: "json" };

test.beforeEach(async ({ page }) => {
  await page.route("**/v1/runtime/whisper-models/**", route => route.fulfill({ json: { cached: true } }));
  await injectDraftBridge(page, true);
  await stubReadyReadiness(page);
});

const saved = (page: Page) => page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1")!)[0].manifest);

async function checkControlTextFits(panel: Locator) {
  const clipped = await panel.locator("button, a").evaluateAll(controls => controls.flatMap(control => {
    const box = control.getBoundingClientRect();
    const range = document.createRange();
    range.selectNodeContents(control);
    const text = range.getBoundingClientRect();
    return control.scrollHeight > control.clientHeight + 1 || control.scrollWidth > control.clientWidth + 1
      || text.top < box.top - 1 || text.bottom > box.bottom + 1
      || text.left < box.left - 1 || text.right > box.right + 1
      ? [{ label: control.textContent?.trim(), scrollHeight: control.scrollHeight,
        clientHeight: control.clientHeight, scrollWidth: control.scrollWidth, clientWidth: control.clientWidth,
        textTop: text.top, textBottom: text.bottom, textLeft: text.left, textRight: text.right,
        boxTop: box.top, boxBottom: box.bottom, boxLeft: box.left, boxRight: box.right }] : [];
  }));
  expect(clipped).toEqual([]);
}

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

async function fakeTaskInput(page: Page, language: string) {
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
}

test("a native copy releases the quit warning until the next recording", async ({ page }) => {
  await fakeTaskInput(page, "en");
  await page.goto("/");
  await page.getByTestId("task.en").click();
  await page.evaluate(() => {
    (window as any).__VOSTAVO_DESKTOP__.setUnsavedTake = async (message: string | null) => {
      document.body.dataset.quitPrompt = message || "";
    };
  });
  const quit = page.locator("body"), prompt = /no local recovery copy/;
  const area = page.getByTestId("record.area");
  await page.getByTestId("task.start").click();
  await expect(area).toBeVisible({ timeout: 20_000 });
  await expect(quit).toHaveAttribute("data-quit-prompt", prompt);
  // A native copy releases the warning even when the recorder unmounts while finalizing.
  await page.route("**/v1/takes/*", r => r.fulfill({ status: 507 }));
  await page.evaluate(() => { (window as any).__VOSTAVO_DESKTOP__.saveTakeCopy = async () => "saved"; });
  await expect(page.getByRole("timer")).not.toHaveText("0:00");
  await page.getByTestId("speak.record_stop").click();
  await expect(quit).toHaveAttribute("data-quit-prompt", prompt);
  const saving = page.locator("dialog.pendingTake");
  await expect(saving.getByTestId("speak.playback_waiting")).toBeDisabled();
  await expect(saving).toContainText("Getting your take ready…");
  await expect(saving.locator("audio[controls]")).toHaveCount(0);
  await page.getByTestId("take.copy").click();
  await expect(page.getByTestId("take.leave")).toBeVisible();
  await expect(quit).toHaveAttribute("data-quit-prompt", "");
  await expect(page.locator("#saving")).toBeFocused();
  await expect(saving.locator("audio[controls]")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#saving")).toBeFocused();
  await page.getByTestId("take.retry").click();
  await expect(page.getByRole("dialog")).toContainText("Your copy is safe");
  await expect(page.getByRole("dialog").getByRole("alert")).toHaveText("Free up space and try again.");
  await expect(quit).toHaveAttribute("data-quit-prompt", "");
  await page.getByTestId("take.leave").click();
  await page.getByTestId("task.start").click();
  await expect(page.getByTestId("mic.countdown")).toContainText("3", { timeout: 12_000 });
  await expect(area).toBeVisible({ timeout: 8_000 });
  await expect(quit).toHaveAttribute("data-quit-prompt", prompt);
});

for (const language of ["en", "it"]) {
  test(`one Start checks the microphone, counts down and records (${language})`, async ({ page }) => {
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: language, connections: [], active_connection_id: "", whisper_model: "large-v3-turbo",
      tutor_intent: "unset", tutor_revision: 0,
    } }));
    const commands: string[] = [];
    let status = "";
    await page.route("**/v1/runtime/whisper-models/**", route => {
      if (route.request().method() === "POST") {
        commands.push(route.request().url().split("/").pop()!);
        status = commands.length === 1 ? "running" : "cancelled";
      }
      return route.fulfill({ json: { cached: false, download: status && { status, stage: status, total_bytes: 1e9, downloaded_bytes: 35e7, progress: .35 } } });
    });
    if (language === "it") await page.route("**/v1/readiness*", route => route.fulfill({ json: {
      ...readyReadiness, ready: false, checks: readyReadiness.checks.map(check => check.key === "speech_recognition"
        ? { ...check, state: "needs_setup", reason: "model_not_cached" } : check),
    } }));
    await fakeTaskInput(page, language);
    await page.goto("/");
    await page.getByTestId("task." + language).click();
    const tracks = () => page.evaluate(() => (window as any).tracks.map((t: MediaStreamTrack) => t.readyState));
    const checkQuit = async (recording: boolean) => {
      await page.evaluate(() => (window as any).__VOSTAVO_DESKTOP_QUIT_REQUEST__(1, document.body.dataset.quitPrompt || "Quit?"));
      const stay = page.getByTestId("local-confirm-cancel");
      await expect(stay).toBeFocused();
      await expect(stay).toHaveText(recording
        ? language === "it" ? "Continua a registrare" : "Keep recording"
        : language === "it" ? "Torna indietro" : "Go back");
      await expect(page.getByTestId("local-confirm-accept")).toHaveText(language === "it" ? "Chiudi e perdi la registrazione" : "Close and lose recording");
      await stay.click();
    };
    const before = await page.evaluate(() => history.state.idx);
    await expect(page.getByTestId("transcription")).toContainText(language === "it" ? "1,6 GB" : "1.6 GB");
    expect(commands).toEqual([]);
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    await page.setViewportSize({ width: 375, height: 740 });
    await page.getByTestId("task.start").dblclick();
    await expect(page.getByTestId("transcription")).toContainText("35%");
    await expect(page.getByTestId("mic.example")).toHaveAttribute("lang", language);
    await expect(page.getByTestId("mic.cancel")).toHaveText(language === "it" ? "Interrompi la prova" : "Stop test");
    await expect(page.getByRole("timer")).toBeVisible();
    await checkCue(page);
    await checkQuit(false);
    expect(await page.evaluate(() => history.state.idx)).toBe(before + 1);
    await expect(page.getByTestId("mic.countdown")).toContainText("3", { timeout: 20_000 });
    await checkCue(page, true);
    await checkQuit(false);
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
    await expect(area.getByRole("progressbar")).toHaveAttribute("max", "90");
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
    await page.getByTestId("transcription.cancel").click();
    await expect(page.getByTestId("transcription")).toContainText(language === "it" ? "annullato" : "cancelled");
    expect(commands).toEqual(["download?cancellable=true", "cancel"]);
    expect((await tracks()).at(-1)).toBe("live");
    const quit = page.locator("body");
    const prompt = language === "it" ? /andrà persa/ : /no local recovery copy/;
    await expect(quit).toHaveAttribute("data-quit-prompt", prompt);
    await page.goBack();
    await expect(page.getByTestId("record.resume")).toBeFocused();
    await expect(quit).toHaveAttribute("data-quit-prompt", prompt);
    await page.keyboard.press("Escape");
    await expect(area).toBeFocused();
    await checkQuit(true);
    await page.getByTestId("record.discard").click();
    await page.getByTestId("record.confirm").click();
    await expect(quit).toHaveAttribute("data-quit-prompt", "");
    await expect.poll(tracks).toEqual([...previous, "ended"]);
    await page.evaluate(() => { (window as any).moved = true; });
    await page.getByTestId("task.start").click();
    await expect.poll(tracks).toEqual([...previous, "ended", "ended", "live"]);
    await expect(page.getByTestId("mic.example")).toBeVisible();
    expect(commands).toHaveLength(2);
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

async function saveOlderUpload(page: Page, seconds: number) {
  await page.evaluate(async ({ wav, seconds }) => {
    const store = (window as any).__VOSTAVO_DESKTOP__.draftStore;
    const [trip] = (await store.list()).drafts;
    const bytes = Uint8Array.from(atob(wav), c => c.charCodeAt(0));
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    const transfer = await store.beginTake(trip.draftId, trip.revision, { inputMethod: "upload", captureEndedAt: Date.now(),
      mime: "audio/wav", originalFilename: "trip.wav", durationSec: seconds, size: bytes.length,
      sha256: Array.from(digest, b => b.toString(16).padStart(2, "0")).join("") });
    for (let offset = 0; offset < bytes.length; offset += 262144)
      await store.writeTakeChunk(transfer, bytes.slice(offset, offset + 262144));
    await store.finishTake(transfer);
  }, { wav: testWav(seconds).toString("base64"), seconds });
}

test("a held take keeps its language when browsing Topics", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("task.it").click();
  await page.getByTestId("task.start").click();
  await expect(page.getByTestId("mic.file")).toBeVisible();
  await saveOlderUpload(page, 2);
  await page.goto("/");
  await page.getByTestId("draft.entry").getByRole("button", { name: "Resume", exact: true }).click();
  await expect(page.getByTestId("speak.remove_recording")).toBeVisible();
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

test("a saved recording survives an interrupted setup cleanup and remains deletable", async ({ page }, info) => {
  await page.goto("/");
  await page.getByTestId("task.it").click();
  await page.getByTestId("task.start").click();
  const original = await saved(page);
  await page.evaluate(() => {
    const bridge = (window as any).__VOSTAVO_DESKTOP__.draftStore;
    const discard = bridge.discard;
    bridge.discard = async () => {
      bridge.discard = discard;
      throw Error("Cleanup interrupted before removing the manifest");
    };
  });
  await page.getByTestId("mic.file").click();
  await page.getByTestId("speak.upload_input").setInputFiles(`${info.config.metadata.fixtureRoot}/tone.wav`);
  await expect(page.getByTestId("take.saved")).toBeVisible();
  const route = page.url();
  expect(route).toContain(original.draftId);
  expect((await saved(page)).draftId).toBe(original.draftId);
  await page.locator('nav a[href="/"]').click();
  await page.getByTestId("task.start").click();
  await page.getByTestId("mic.file").click();
  const second = await saved(page);
  expect(second.speakerId).toBe(original.speakerId);
  expect(second.draftId).not.toBe(original.draftId);
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "sample.wave", mimeType: "audio/wav", buffer: testWav(2) });
  await expect(page.getByTestId("take.saved")).toBeVisible();
  expect(page.url()).toContain(second.draftId);
  await page.locator('nav a[href="/library"]').click();
  await page.getByTestId("task.en").click();
  await expect(page.getByText(/Describe a special dinner/)).toBeVisible();
  // Simulate exit after the journal committed but before the old setup was cleared.
  await page.evaluate(manifest => localStorage.setItem("draft-playwright-v1", JSON.stringify([{ manifest, chunks: [] }])), original);
  await page.route(`**/v1/takes/${original.draftId}`, route => route.fulfill({ status: 404 }), { times: 1 });
  await page.goto(route);
  await expect(page.getByTestId("draft.recovery")).toBeVisible();
  expect((await saved(page)).draftId).toBe(original.draftId);
  await page.reload();
  await expect(page.getByTestId("take.prompt")).toHaveAttribute("lang", "it");
  await expect(page.getByTestId("take.prompt")).toHaveText(original.setup.promptText);
  await expect(page.locator("audio[controls]")).toBeVisible();
  expect(await page.locator("audio[controls]").evaluate(async audio => {
    const bytes = await fetch((audio as HTMLAudioElement).src).then(response => response.arrayBuffer());
    return (await new OfflineAudioContext(1, 1, 48000).decodeAudioData(bytes)).duration;
  })).toBe(2);
  await expect(page.getByTestId("draft.recovery")).toHaveCount(0);

  const sameTask = (id: string, time: string) => ({
    id, localDate: "2026-12-30", context: { setup: original.setup, recordedAt: `2026-12-30T${time}:00-07:00` },
  });
  await page.route("**/v1/takes", route => route.fulfill({ json: [
    sameTask(original.draftId, "09:15"), sameTask("b".repeat(32), "09:16"),
    { id: "c".repeat(32), unavailable: true, localDate: "2026-12-30" },
  ] }), { times: 2 });
  await page.route(`**/v1/takes/${original.draftId}/audio`, route => route.fulfill({ status: 404 }));
  await page.locator('nav a[href="/history"]').click();
  const unavailable = page.getByRole("link", { name: /2026-12-30.*Recording unavailable/ });
  await expect(unavailable).toBeVisible();
  await expect(page.getByTestId("history-empty")).toHaveCount(0);
  await expect(page.getByRole("link", { name: /2026-12-30 09:16/ })).toBeVisible();
  await page.getByRole("link", { name: /2026-12-30 09:15/ }).click();
  await expect(page.getByTestId("take.saved")).toHaveText("Recording unavailable");
  await expect(page.getByText(/2026-12-30 09:15/)).toBeVisible();
  await expect(page.locator("audio[controls]")).toHaveCount(0);
  await page.getByTestId("take.delete").click();
  await page.getByTestId("local-confirm-accept").click();
  await expect(page).toHaveURL(/\/history$/);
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
  test(`choosing a meal after a finished trip clears the old report (${locale})`, async ({ page }) => {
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
    await page.route("**/v1/assessments/by-request/**", r => r.fulfill({ json: {
      assessment_id: "job-1", status: "completed", report_id: "trip",
    } }));
    await page.route("**/v1/history/trip", r => r.fulfill({ json: { payload: { report: { session_id: "trip" } } } }));
    // A pre-upgrade recording still opens the classic Review after recovery.
    await page.goto("/");
    await page.getByTestId("task." + locale).click();
    await page.getByTestId("task.start").click();
    await expect(page.getByTestId("mic.file")).toBeVisible();
    await saveOlderUpload(page, 32);
    await page.goto("/");
    await page.getByTestId("draft.entry").getByRole("button", { name: it ? "Riprendi" : "Resume", exact: true }).click();
    await page.getByTestId("speak.submit").click();
    await expect(page.getByTestId("review-action-try-again")).toBeVisible();
    await expect.poll(() => page.evaluate(() => localStorage.getItem("draft-playwright-v1"))).toBe("[]");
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
    await page.getByTestId("task.start").click();
    await page.getByTestId("mic.file").click();
    const writing = page.waitForResponse(req => req.request().method() === "PUT" && req.url().includes("/v1/takes/"));
    await page.getByTestId("speak.upload_input").setInputFiles({ name: "meal.wav", mimeType: "audio/wav", buffer: testWav() });
    const { context } = await (await writing).json();
    expect(context).toMatchObject({ setup: { promptText: expect.stringMatching(meal), retryOfSessionId: "" }, parent: "", number: 1 });
    await expect(page.getByTestId("take.saved")).toBeVisible();
    expect(submissions).toHaveLength(1);
  });
}

for (const language of ["en", "it"]) {
  test(`unsaved recording stays through retry, reload and confirmed deletion (${language})`, async ({ page }, info) => {
    const ids: string[] = [];
    let rejection = 507;
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: language, connections: [], active_connection_id: "", whisper_model: "large-v3-turbo",
      tutor_intent: "unset", tutor_revision: 0,
    } }));
    await page.route("**/v1/takes/*", async route => {
      if (route.request().method() !== "PUT") return route.continue();
      ids.push(route.request().url());
      if (ids.length === 1) return route.fulfill({ status: rejection });
      return route.continue();
    });
    await page.addInitScript(() => {
      const send = window.fetch;
      let lost = false;
      window.fetch = async (...args) => {
        const response = await send(...args);
        if (!lost && response.ok && args[1]?.method === "PUT" && response.url.includes("/v1/takes/")) {
          lost = true;
          throw new TypeError("Reply lost after saving");
        }
        return response;
      };
    });
    await page.goto("/");
    await page.getByTestId("task." + language).click();
    await page.evaluate(() => {
      const bridge = (window as any).__VOSTAVO_DESKTOP__;
      bridge.draftStore.saveSetup = async () => { throw "draft_disk_full"; };
      bridge.setUnsavedTake = async (text: string) => { document.body.dataset.guard = text || ""; };
    });
    await page.getByTestId("task.start").click();
    await page.getByTestId("mic.file").click();
    await page.getByTestId("speak.upload_input").setInputFiles(`${info.config.metadata.fixtureRoot}/tone.wav`);
    const retry = page.getByTestId("take.retry");
    await expect(retry).toHaveText(language === "it" ? "Riprova a salvare" : "Retry saving");
    await expect(page.getByRole("heading", { name: language === "it" ? "Lascia aperta la finestra." : "Keep this window open." })).toBeVisible();
    await expect(page.getByRole("dialog")).toContainText(language === "it" ? "Lo spazio sul Mac" : "enough space");
    await page.goBack();
    await expect(retry).toBeVisible();
    await expect(page.locator("body")).toHaveAttribute("data-guard", /.+/);
    await expect(page.locator("#saving")).toBeFocused();
    await expect(page.getByTestId("take.discard")).toHaveCSS("text-decoration-line", "underline");
    await page.getByTestId("take.discard").click();
    await expect(page.getByTestId("local-confirm-cancel")).toBeFocused();
    await expect(page.getByTestId("local-confirm-accept")).toHaveText(language === "it" ? "Elimina registrazione" : "Discard recording");
    await page.getByTestId("local-confirm-cancel").click();
    await expect(page.locator("audio[controls]")).toBeVisible();
    await retry.click();
    await expect(page.getByRole("dialog")).toContainText(language === "it"
      ? "Lascia aperta la finestra e riprova." : "Keep this window open and try again.");
    await expect(page.getByRole("dialog")).not.toContainText(language === "it" ? "spazio" : "space");
    await retry.click();
    await expect(page.getByTestId("take.saved")).toBeFocused();
    expect(ids).toEqual([ids[0], ids[0], ids[0]]);
    await expect(page.locator("body")).toHaveAttribute("data-guard", "");
    // A changed target keeps its session ID. No setup could be written while the disk was full.
    await page.locator('nav a[href="/"]').click();
    await page.getByTestId("task.options").click();
    await page.getByTestId("setup.duration").selectOption("120");
    await page.getByRole("button", { name: language === "it" ? "Applica" : "Apply" }).click();
    await page.goBack();
    await page.getByTestId("take.again").click();
    await expect(page.getByTestId("local-confirm-cancel")).toBeFocused();
    await page.getByTestId("local-confirm-cancel").click();
    await page.locator('nav a[href="/"]').click();
    await expect(page.getByText(/120 (seconds|secondi)/)).toBeVisible();
    await page.goBack();
    await page.reload();
    await expect(page.getByTestId("take.measured")).toContainText(language === "it" ? "Hai registrato 2 secondi" : "You recorded 2 seconds");
    await expect(page.getByTestId("take.measured")).toContainText(language === "it" ? "90 secondi" : "90 seconds");
    await expect(page.getByTestId("take.hint")).toContainText(language === "it" ? "la destinazione" : "where you went");
    await page.getByTestId("take.more").click();
    await expect(page.getByTestId("take.delete")).toHaveCSS("text-decoration-line", "underline");
    await page.getByTestId("take.delete").click();
    await expect(page.getByTestId("local-confirm-cancel")).toBeFocused();
    await expect(page.getByTestId("local-confirm-accept")).toHaveText(language === "it" ? "Elimina" : "Delete");
    await page.getByTestId("local-confirm-cancel").click();
    await page.getByTestId("take.delete").click();
    await page.getByTestId("local-confirm-accept").click();
    await expect(page).toHaveURL(/\/history$/);
    await expect(page.locator(`[href$="${ids[0].split("/").pop()}"]`)).toHaveCount(0);
    ids.length = 0;
    await page.locator('nav a[href="/"]').click();
    await page.getByTestId("task.start").click();
    await page.getByTestId("mic.file").click();
    await page.getByTestId("speak.upload_input").setInputFiles(`${info.config.metadata.fixtureRoot}/tone.wav`);
    // The first successful PUT after reload loses its reply. Discard must remove the published audio.
    await retry.click();
    await expect(page.getByRole("dialog")).toContainText(language === "it"
      ? "Lascia aperta la finestra e riprova." : "Keep this window open and try again.");
    const stored = () => page.request.get(ids[0], { headers: { "X-Vostavo-Client": "desktop" } });
    expect((await stored()).status()).toBe(200);
    await page.getByTestId("take.discard").click();
    await page.getByTestId("local-confirm-accept").click();
    await expect(page.getByTestId("task.start")).toBeVisible();
    expect((await stored()).status()).toBe(404);

    ids.length = 0;
    rejection = 400;
    await page.evaluate(() => {
      const bridge = (window as any).__VOSTAVO_DESKTOP__;
      bridge.setUnsavedTake = async (text: string) => { document.body.dataset.guard = text || ""; };
      let calls = 0;
      bridge.saveTakeCopy = async (bytes: ArrayBuffer, extension: string) => {
        if (extension !== "wav" || new TextDecoder().decode(bytes.slice(0, 4)) !== "RIFF") throw Error();
        if (++calls === 1) return "cancelled";
        if (calls === 2) throw Error("failed write");
        return "saved";
      };
    });
    await page.getByTestId("task.start").click();
    await page.getByTestId("mic.file").click();
    await page.getByTestId("speak.upload_input").setInputFiles({ name: "sample.wave", mimeType: "audio/wav", buffer: testWav(2) });
    const copy = page.getByTestId("take.copy"), leave = page.getByTestId("take.leave");
    await expect(copy).toHaveText(language === "it" ? "Salva una copia" : "Save a copy");
    await expect(retry).toHaveCount(0);
    await copy.click();
    await expect(copy).toBeEnabled();
    await expect(leave).toHaveCount(0);
    await expect(page.locator("body")).toHaveAttribute("data-guard", /.+/);
    await page.evaluate(() => (window as any).__VOSTAVO_DESKTOP_QUIT_REQUEST__(42, document.body.dataset.guard));
    await expect(page.getByTestId("local-confirm-cancel")).toBeFocused();
    await expect(page.getByTestId("local-confirm-cancel")).toHaveText(language === "it" ? "Torna indietro" : "Go back");
    await page.getByTestId("local-confirm-cancel").click();
    await copy.click();
    await expect(page.getByTestId("take.copy_error")).toBeVisible();
    await expect(leave).toHaveCount(0);
    await expect(page.locator("audio[controls]")).toBeVisible();
    await copy.click();
    await expect(leave).toBeVisible();
    await expect(retry).toHaveCount(0);
    await expect(page.locator("body")).toHaveAttribute("data-guard", "");
    await leave.click();
    await expect(page.getByTestId("task.start")).toBeVisible();
    await expect(page.getByTestId("task.prompt")).toBeFocused();

    // Two takes from the same day remain distinguishable without starting playback.
    await page.route("**/v1/takes", r => r.fulfill({ json: [{ id: "a".repeat(32), duration: 90, context: {
      setup: { learningLanguage: language, promptText: "Roma", speakerId: "Learner" }, recordedAt: "2027-01-01T10:00:00+02:00",
    } }, { id: "b".repeat(32), duration: 30, context: {
      setup: { learningLanguage: language, promptText: "Napoli", speakerId: "Alex" }, recordedAt: "2027-01-01T11:00:00+02:00",
    } }] }));
    await page.goto("/history");
    const entry = page.getByRole("link", { name: /Roma/ });
    await expect(entry).toContainText("2027-01-01 10:00");
    await expect(entry).toContainText(language === "it" ? "Ospite · Italiano · 1:30" : "Learner · English · 1:30");
    await expect(page.getByRole("link", { name: /Alex.*Napoli/ })).toContainText("11:00:00");
  });
}

for (const language of ["en", "it"]) {
  test(`local transcription choice, retries and stored online preference (${language})`, async ({ page }) => {
    const it = language === "it";
    const panel = page.getByTestId("transcription");
    const start = page.getByTestId("transcription.download");
    const online = page.getByTestId("transcription.online");
    const requests: string[] = [];
    const wake = () => page.evaluate(() => window.dispatchEvent(new Event("visibilitychange")));
    let space = 1e9, cached = false, practice = false;
    let download: Record<string, unknown> | null = null;
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: language, tutor_intent: practice ? "local" : "tutor", tutor_revision: 3, asr_provider: "groq",
      connections: [{ connection_id: "speech", provider_key: "groq", has_api_key: true }],
    } }));
    let probes = 0;
    await page.route("**/v1/runtime/sharing", r => {
      probes++;
      return r.fulfill({ json: { available: true, audio: { provider: "groq", connection_id: "speech" } } });
    });
    await page.route("**/v1/runtime/whisper-models/**", route => {
      if (route.request().method() === "POST") {
        requests.push(route.request().url().split("/").pop()!);
        download = { status: "running", stage: "downloading", progress: null, total_bytes: 0 };
      }
      return route.fulfill({ json: { disk_required_bytes: 2.2e9, disk_available_bytes: space, cached, download } });
    });
    await page.goto("/");
    await page.getByTestId("task." + language).click();
    await expect(panel).toContainText(it ? "1,2 GB" : "1.2 GB");
    await page.setViewportSize({ width: 375, height: 740 });
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true);
    await expect(page.getByTestId("task.start")).toBeEnabled();
    await expect(online).toHaveCount(0);
    space = 4e9;
    await page.getByTestId("transcription.check").click();
    await expect(start).toBeVisible();
    expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true);
    expect(requests).toEqual([]);
    await start.click();
    await expect(panel.getByRole("progressbar")).toBeVisible();
    await expect(panel.getByRole("progressbar")).not.toHaveAttribute("value");
    expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true);
    await expect(panel).not.toContainText("%");
    for (const [stage, en, italian] of [
      ["retrying", "Connection interrupted", "Connessione interrotta"],
      ["stalled", "No data", "Nessun dato"],
      ["verifying", "Checking", "Verifica"],
      ["stopping", "Stopping the download", "Interruzione del download"],
      ["stopping_slow", "longer", "più tempo"],
    ]) {
      download = { status: "running", stage, progress: .999, total_bytes: 1e9, downloaded_bytes: 999e6 };
      if (stage !== "retrying") await wake(); // Also prove the first update arrives by polling alone.
      await expect(panel).toContainText(it ? italian : en);
      await expect(panel).not.toContainText("100%");
    }
    await expect(start).toHaveCount(0);
    await expect(page.getByTestId("transcription.cancel")).toBeDisabled();
    await expect(page.getByTestId("task.start")).toBeEnabled();
    expect(requests).toHaveLength(1);
    download = { status: "cancelled" };
    await wake();
    await expect(start).toHaveText(it ? "Scarica di nuovo (1,6 GB)" : "Download again (1.6 GB)");
    await start.click();
    await expect(panel.getByRole("progressbar")).toBeVisible();
    for (const [code, en, italian] of [
      ["runtime_error", "connection", "connessione"], ["download_busy", "already", "già"],
      ["model_integrity", "damaged", "danneggiato"], ["storage_error", "1.2 GB", "1,2 GB"],
    ]) {
      if (code === "storage_error") space = 1e9;
      download = { status: "failed", error: { code } };
      await wake();
      await expect(panel).toContainText(it ? italian : en);
      if (code === "storage_error") {
        space = 4e9;
        await page.getByTestId("transcription.check").click();
        await expect(start).toHaveText(it ? "Riprova il download" : "Retry download");
        await expect(panel).not.toContainText(it ? "Libera" : "Free up");
        expect(requests).toHaveLength(5);
      }
      await start.click();
      await expect(panel.getByRole("progressbar")).toBeVisible();
    }
    expect(requests).toEqual(Array(6).fill("download?cancellable=true"));
    await page.evaluate(lang => localStorage.setItem("assess-speaking.session-setup.practice-language", lang), language);
    cached = true;
    download = { status: "cancelled" }; // The completed model wins over a late cancellation.
    await page.reload();
    await expect(panel).toContainText(it ? "su questo Mac" : "on this Mac");
    await expect(start).toHaveCount(0);
    await expect(online).toHaveCount(0);
    expect(probes).toBe(0);
    await expect(page.getByText(it ? "Se serve, prima controlliamo il microfono." : "If needed, we check your microphone first.")).toBeVisible();
    const preference = "vostavo.transcription.v1";
    await page.evaluate(key => localStorage.setItem(key, "online"), preference);
    await page.reload();
    await expect(panel).toContainText(it ? "Per ricevere feedback" : "For feedback");
    await expect(page.getByTestId("task.start")).toBeEnabled();
    expect(await page.evaluate(key => localStorage.getItem(key), preference)).toBe("online");
    await page.getByTestId("transcription.local").click();
    await expect(panel).toContainText(it ? "La tua voce" : "Your speech");
    expect(await page.evaluate(key => localStorage.getItem(key), preference)).toBe("local");
    cached = false;
    download = null;
    await page.evaluate(key => localStorage.setItem(key, "defer"), preference);
    await page.reload();
    await expect(panel).toContainText(it ? "non è ancora" : "No transcription model");
    await expect(start).toHaveText(it ? "Scarica il modello (1,6 GB)" : "Download model (1.6 GB)");
    await expect(page.getByTestId("task.start")).toBeEnabled();
    practice = true;
    await page.reload();
    await expect(panel).toContainText(it ? "senza feedback" : "without feedback");
    await expect(online).toHaveCount(0);
    expect(requests).toHaveLength(6);
  });
}

for (const language of ["en", "it"]) {
  test(`short recording starts the same exercise as a fresh session (${language})`, async ({ page }, info) => {
    const it = language === "it";
    const setup = { sessionId: "short", speakerId: "Alex", learningLanguage: language,
      learningLanguageLabel: it ? "Italiano" : "English", cefrLevel: "C1", durationSec: 75,
      themeId: "old", themeLabel: "Roma", promptText: it ? "Parla di Roma." : "Describe Rome.",
      promptId: "legacy", taskFamily: "free_monologue", retryOfSessionId: "old", coachingGoal: "old goal", retryGoalEligible: true };
    const id = "e".repeat(32), longer = "f".repeat(32);
    const context = { setup, number: 2, parent: "old", stopReason: "speak.recording_input_lost_saved" };
    const sends: string[] = [];
    page.on("request", r => { if (/\/v1\/(assessments|uploads|assessment-route)/.test(r.url())) sends.push(r.url()); });
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: language, connections: [], active_connection_id: "", whisper_model: "large-v3-turbo",
      tutor_intent: "unset", tutor_revision: 0,
    } }));
    await page.route("**/v1/takes", route => route.fulfill({ json: [
      { id, duration: 29.9, context }, { id: longer, duration: 30, context: { ...context, stopReason: "" } },
    ] }));
    await page.route("**/v1/takes/*/audio", r => r.fulfill({
      body: testWav(r.request().url().includes(id) ? 29.9 : 30), contentType: "audio/wav",
    }));
    let cancelled = false;
    await page.route("**/v1/runtime/whisper-models/**", route => {
      if (route.request().url().endsWith("/cancel")) cancelled = true;
      return route.fulfill({ json: { cached: false, download: { status: cancelled ? "cancelled" : "running" } } });
    });
    await page.route("**/v1/takes/*/transcript", route => route.fulfill({ json: { status: "idle" } }));
    await page.goto("/history?take=" + longer);
    await page.getByTestId("transcription.cancel").click();
    await expect(page.getByTestId("take.feedback")).toHaveText(it ? "Ricevi feedback" : "Get feedback");
    await expect(page.locator("audio[controls]")).toBeVisible();
    await expect(page.getByTestId("take.again")).toHaveCount(0);
    await page.goto("/history?take=" + id);
    const again = page.getByTestId("take.again");
    await expect(page.getByTestId("transcription")).toHaveCount(0);
    await expect(again).toHaveText(it ? "Registra di nuovo" : "Record again");
    await expect.poll(() => page.locator("audio[controls]").evaluate((audio: HTMLAudioElement) => audio.duration)).toBeCloseTo(29.9);
    const text = await page.locator("main").innerText();
    const reason = it ? "Il microfono si è scollegato" : "The microphone disconnected";
    expect(text).toContain(reason);
    expect(text.indexOf(reason)).toBeLessThan(text.indexOf(it ? "Registrazione troppo breve" : "Too short for feedback"));
    await expect(page.getByTestId("take.measured")).toContainText(it ? "29 secondi" : "29 seconds");
    await expect(page.getByTestId("take.measured")).toContainText(it ? "almeno 30 secondi" : "at least 30 seconds");
    await expect(page.getByTestId("take.measured")).toContainText(it ? "75 secondi" : "75 seconds");
    await expect(page.getByTestId("take.hint")).toContainText(it ? "aggiungi un esempio" : "add an example");
    await expect(page.getByTestId("take.delete")).toBeHidden();
    await expect(page.getByText(it ? /Nessun addebito/ : /No charge/)).toBeVisible();
    await expect(page.locator("audio[controls]")).toBeVisible();
    expect(sends).toEqual([]);
    await again.dblclick();
    await expect(page.getByTestId("mic.file")).toBeVisible();
    const first = await saved(page);
    expect(first.setup.sessionId).not.toBe(setup.sessionId);
    expect(first.setup).toMatchObject({ ...setup, sessionId: first.setup.sessionId, retryOfSessionId: "", coachingGoal: "", retryGoalEligible: false });
    await page.getByTestId("mic.cancel").click();
    await expect(page).toHaveURL(new RegExp(id + "$"));
    await again.click();
    await page.getByTestId("local-confirm-cancel").click();
    expect(await saved(page)).toEqual(first);
    await again.click();
    await page.getByTestId("local-confirm-accept").click();
    await page.getByTestId("mic.file").click();
    const next = await saved(page);
    expect(next.setup.sessionId).not.toBe(first.setup.sessionId);
    expect(next.draftId).not.toBe(id);
    const savedTake = page.waitForResponse(r => r.url().endsWith("/v1/takes/" + next.draftId) && r.request().method() === "PUT");
    await page.getByTestId("speak.upload_input").setInputFiles(info.config.metadata.fixtureRoot + "/tone.wav");
    expect((await (await savedTake).json()).context).toMatchObject({ parent: "", number: 1 });
    await page.goto("/history?take=" + id);
    await expect(page.locator("audio[controls]")).toBeVisible();
  });
}

for (const language of ["en", "it"]) {
  test(`one feedback choice keeps transcription local (${language})`, async ({ page }) => {
    if (process.env.VOSTAVO_TEST_ARIAL) await page.addInitScript(() => {
      document.addEventListener("DOMContentLoaded", () => {
        const style = document.createElement("style");
        style.textContent = "*, *::before, *::after { font-family: Arial, sans-serif !important; }";
        document.head.append(style);
      });
    });
    const it = language === "it", id = "a".repeat(32);
    let intent = "tutor", cached = false, downloading = false, status = "idle", downloads = 0;
    let feedback = "approval_required";
    let requestId = running.accepted.request_id;
    let dispatched = false;
    let transcriptText = "Roma!";
    let crossed = false;
    let unavailableReason = "price_unavailable";
    let previewDelay: Promise<void> | undefined, approveDelay: Promise<void> | undefined;
    await page.route("**/v1/assessments/only/cancel", r => {
      if (crossed) {
        dispatched = true;
        return r.fulfill({ json: { status: "running", phase: "already_sent", assessment_id: "only" } });
      }
      feedback = "cancelled";
      return r.fulfill({ json: { status: feedback } });
    });
    await page.route("**/v1/takes/" + id, r => r.fulfill(feedback === "running"
      ? { status: 409, json: { detail: { code: "busy" } } } : { json: {} }));
    const analysis: string[] = [];
    let approvals = 0;
    await page.route("**/v1/runtime/cloud", r => r.fulfill({ json: {
      settings: { monthly_budget_usd: 5 }, spending: { spent_usd: 1.02, reserved_usd: 0.014, month: "2027-01" },
    } }));
    await page.route("**/v1/takes/*/feedback/approve", async r => {
      approvals++;
      if (approveDelay) await approveDelay;
      try { return await r.fulfill({ json: { request_id: r.request().postDataJSON().request_id, expires_in_sec: 600 } }); }
      catch { /* Navigation can cancel the mocked reply after Not now. */ }
    });
    await page.route("**/v1/takes/*/feedback", async r => {
      if (r.request().method() === "POST") {
        analysis.push(r.request().headers()["x-vostavo-audio-route"]);
        expect(Object.keys(r.request().postDataJSON()).sort()).toEqual(["fingerprint", "request_id"]);
        requestId = r.request().postDataJSON().request_id;
        feedback = "running";
        return r.fulfill({ json: { assessment_id: "only", status: "queued" } });
      }
      if (previewDelay) await previewDelay;
      const other = r.request().url().includes("b".repeat(32));
      if (feedback === "running") return r.fulfill({ json: {
        ...(dispatched ? running.dispatched : running.accepted),
        assessment_id: other ? "another" : "only", request_id: requestId,
        ...(crossed && dispatched && { cancel_requested: true, may_have_charged: true }),
      } });
      return r.fulfill({ json: { status: feedback, assessment_id: other ? "another" : "only",
        report_id: other ? "report-two" : "report",
        fingerprint: feedback === "approval_required" ? approvalRequired.fingerprint : "a".repeat(64),
        ...(feedback === "price_unavailable" ? { reason: unavailableReason, cost_usd: 0.014 } : {}),
        ...(feedback === "approval_required" ? { model: approvalRequired.model,
          quote: { ...approvalRequired.quote, max_usd: "0.014" },
          shared_text: { ...approvalRequired.shared_text, transcript: transcriptText,
            language, feedback_language: language, theme: "Roma" } } : {}),
        route: { ...approvalRequired.route, fingerprint: "route", tutor: { action: "ready" },
          audio: { ...approvalRequired.route.audio, model: "tiny" },
          analysis: { provider: "openrouter", model: "vendor/primary", connection_id: "main", host: "openrouter.ai",
            local: feedback !== "approval_required", mode: "paid" },
          fallback: { provider: "openrouter", model: "vendor/backup", connection_id: "backup", host: "openrouter.ai",
            local: false, mode: "paid" } } } });
    });
    const sends: string[] = [], routes: string[] = [];
    page.on("request", r => { if (/\/v1\/(assessments|uploads|assessment-route)/.test(r.url()) && !r.url().endsWith("/only/cancel")) sends.push(r.url()); });
    await page.route("**/v1/runtime/settings", r => r.fulfill({ json: {
      ui_locale: language, tutor_intent: intent, tutor_revision: 3, asr_provider: "groq", connections: [],
    } }));
    await page.route("**/v1/takes", r => r.fulfill({ json: [{ id, duration: 30, context: {
      setup: { learningLanguage: language, promptText: "Roma" }, recordedAt: "2027-01-01T10:00:00Z",
    } }] }));
    await page.route("**/v1/takes/*/audio", r => r.fulfill({ body: testWav(30), contentType: "audio/wav" }));
    await page.route("**/v1/runtime/whisper-models/**", r => {
      if (r.request().url().endsWith("/cancel")) downloading = false;
      else if (r.request().method() === "POST") { downloads++; downloading = true; }
      return r.fulfill({ json: { cached, download: !cached && downloading ?
        { status: "running", stage: "downloading", progress: .4, total_bytes: 1e9, downloaded_bytes: 4e8 } : null } });
    });
    await page.route("**/v1/takes/*/transcript**", r => {
      if (r.request().url().endsWith("/cancel")) status = "cancelled";
      else if (r.request().method() === "POST") {
        routes.push(r.request().headers()["x-vostavo-audio-route"]);
        status = "transcribing";
      }
      return r.fulfill({ json: { status, text: status === "ready" ? transcriptText : "", uncertain: feedback === "approval_required" } });
    });
    const wake = () => page.evaluate(() => window.dispatchEvent(new Event("visibilitychange")));
    const get = page.getByTestId("take.feedback");
    await page.goto("/history?take=" + id);
    await expect(get).toHaveText(it ? "Ricevi feedback" : "Get feedback");
    const size = page.getByText(it ? /prima il modello.*1,6 GB/ : /model first.*1\.6 GB/);
    await expect(size).toBeVisible();
    expect(downloads).toBe(0);
    await get.click();
    await expect(page.getByTestId("transcription.cancel")).toHaveText(it ? "Annulla il download" : "Cancel download");
    await expect(page.getByTestId("take.cancel")).toHaveCount(0);
    await page.getByTestId("transcription.cancel").click();
    await expect(page.getByTestId("take.cancelled")).toBeVisible();
    await expect(size).toBeVisible();
    expect(routes).toEqual([]);
    await get.dblclick();
    await expect(page.getByTestId("transcription")).toContainText("40%");
    await page.locator('a[href="/"]').last().click();
    cached = true;
    await wake();
    await expect.poll(() => routes).toEqual(["local"]);
    await page.goBack();
    await expect(page.getByTestId("take.transcribing")).toBeVisible();
    await expect(page.getByRole("progressbar")).toHaveCount(0);
    await page.getByTestId("take.cancel").click();
    await expect(page.getByTestId("take.cancelled")).toBeVisible();
    await page.evaluate(() => localStorage.setItem("vostavo.transcription.v1", "online"));
    await page.reload();
    await expect(get).toHaveText(it ? "Trascrivi sul Mac" : "Transcribe on this Mac");
    await expect(page.getByTestId("take.online")).toBeVisible();
    await get.click();
    await expect.poll(() => routes).toEqual(["local", "local"]);
    status = "load";
    await wake();
    await expect(get).toHaveText(it ? "Riprova" : "Try again");
    await expect(page.getByText(it ? /Chiudi le altre app/ : /Close other apps/)).toBeVisible();
    await get.click();
    await expect.poll(() => routes).toEqual(["local", "local", "local"]);
    for (const n of [1, 2]) {
      await expect(page.getByTestId("take.transcribing")).toBeVisible();
      status = "failed";
      await wake();
      await expect(get).toHaveText(it ? "Riprova" : "Try again");
      await expect(page.getByRole("button", { name: it ? "Registra di nuovo" : "Record again" })).toHaveCount(n - 1);
      await expect(page.locator("audio[controls]")).toBeVisible();
      await get.click();
    }
    await expect(page.getByTestId("take.transcribing")).toBeVisible();
    await page.locator('nav a[href="/library"]').click();
    const next = page.getByTestId("take.strip");
    await expect(next).toBeVisible();
    status = "ready";
    await wake();
    await expect(next).toContainText(it ? "Trascrizione pronta" : "Transcript ready");
    expect(analysis).toEqual([]);
    await next.getByRole("link").click();
    await expect(next).toHaveCount(0);
    await expect(page.getByTestId("take.transcript")).toHaveText("Roma!");
    await expect(page.getByTestId("take.approval")).toContainText(it ? "Al massimo 1,4 centesimi" : "At most 1.4 US cents");
    await expect(get).toHaveCount(0);
    transcriptText = "Roma! ".repeat(120).trim();
    // The shared GET fixtures are accepted 86s ago and dispatched 76s ago.
    await page.clock.setFixedTime(new Date("2027-01-01T10:01:16Z"));
    await page.setViewportSize({ width: 375, height: 740 });
    await page.reload();
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    const approval = page.getByTestId("take.approval");
    await expect(approval).toContainText(transcriptText);
    await expect(approval).toContainText(it ? "italiano" : "English");
    await expect(approval).toContainText(it ? "Al massimo 1,4 centesimi di dollaro USA"
      : "At most 1.4 US cents");
    await expect(approval).toContainText(it ? "Limite mensile dell’app" : "Monthly app limit");
    await expect(approval).toContainText("vendor/primary");
    await expect(approval).toContainText("vendor/backup");
    await expect(page.getByTestId("take.transcript")).toBeHidden();
    const approveButton = page.getByTestId("take.approval_confirm");
    const notNow = approval.getByRole("link", { name: it ? "Non ora" : "Not now" });
    await expect(approveButton).toHaveText(it ? "Invia il testo e paga" : "Send text and pay");
    await expect(approveButton).toBeVisible();
    // Reload opens the saved recording; the later price read must not steal focus.
    await expect(page.getByTestId("take.saved")).toBeFocused();
    await expect(page.getByTestId("take.approval_heading")).toBeVisible();
    expect(await page.evaluate(() => parseFloat(getComputedStyle(document.documentElement).fontSize))).toBeGreaterThanOrEqual(32);
    for (let n = 0; n < 20 && !await approval.locator("details summary").evaluate(el => el === document.activeElement); n++)
      await page.keyboard.press("Tab");
    await expect(approval.locator("details summary")).toBeFocused();
    await page.keyboard.press("Tab");
    await expect(approveButton).toBeFocused();
    await expect(page.getByTestId("take.approval_action_price")).toBeInViewport({ ratio: 1 });
    await page.keyboard.press("Tab");
    await expect(notNow).toBeFocused();
    await expect(page.getByTestId("take.approval_action_price")).toBeInViewport({ ratio: 1 });
    await checkControlTextFits(approval);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    if (process.env.VOSTAVO_24B_SCREENSHOT_DIR)
      await page.screenshot({ path: `${process.env.VOSTAVO_24B_SCREENSHOT_DIR}/take-approval-${language}.png`, fullPage: true });
    await notNow.press("Enter");
    await expect(page).toHaveURL(/\/history$/);
    await expect(page.getByTestId("take.recordings-heading")).toBeFocused();
    expect(analysis).toEqual([]);
    expect(approvals).toBe(0);
    await page.getByRole("link", { name: /Roma/ }).click();
    feedback = "interrupted";
    await page.reload();
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    await expect(page.getByTestId("take.transcript")).toHaveText(transcriptText);
    await expect(page.getByTestId("take.interrupted")).toBeVisible();
    expect(analysis).toEqual([]);
    for (let n = 0; n < 12 && !await get.evaluate(el => el === document.activeElement); n++)
      await page.keyboard.press("Tab");
    await expect(get).toBeFocused();
    await page.keyboard.press("Enter");
    const waiting = page.getByTestId("take.analysis");
    await expect(waiting).toBeFocused();
    await expect(waiting).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId("take.transcript")).toBeHidden();
    await expect(page.getByTestId("take.transcriptSummary")).toBeVisible();
    await page.locator('nav a[href="/library"]').click();
    await expect(waiting).toHaveCount(0);
    const strip = page.getByTestId("take.strip");
    await expect(strip).toContainText(it ? "In attesa del feedback" : "Waiting for feedback");
    await expect(strip).toContainText("Roma");
    await expect(strip.getByRole("link")).toHaveAttribute("href", "/history?take=" + id);
    await page.goBack();
    await expect(strip).toHaveCount(0);
    await expect(page.getByRole("timer")).toHaveAttribute("aria-live", "off");
    await expect(page.getByTestId("take.slow")).toHaveCount(0);
    if (process.env.VOSTAVO_TEST_WAIT_ZOOM === "100")
      await page.evaluate(() => { document.documentElement.style.fontSize = "100%"; });
    await expect(waiting).toBeFocused();
    await expect(waiting).toBeInViewport({ ratio: 1 });
    const usual = page.getByText(it ? /Di solito da 20 a 50/ : /Usually 20 to 50/);
    await expect(usual).toBeVisible();
    const cancel = page.getByTestId("take.cancelAnalysis");
    await expect(cancel).toBeInViewport({ ratio: 1 });
    const cancelTop = (await cancel.boundingBox())!.y;
    if (it && process.env.VOSTAVO_150_SCREENSHOT_DIR)
      await page.screenshot({ path: `${process.env.VOSTAVO_150_SCREENSHOT_DIR}/slow-before-it-200.png` });
    dispatched = true;
    await wake();
    const keep = page.getByTestId("take.slow").getByRole("button");
    await expect(keep).toBeVisible();
    await expect(cancel).toBeInViewport({ ratio: 1 });
    await expect(waiting).toBeFocused();
    await expect.poll(async () => Math.abs((await cancel.boundingBox())!.y - cancelTop)).toBeLessThanOrEqual(2);
    if (it && process.env.VOSTAVO_150_SCREENSHOT_DIR)
      await page.screenshot({ path: `${process.env.VOSTAVO_150_SCREENSHOT_DIR}/slow-after-it-200.png` });
    await expect(usual).toBeVisible();
    await keep.press("Enter");
    await expect(keep).toHaveCount(0);
    await expect(usual).toHaveCount(0);
    await expect(waiting).toBeFocused();
    expect(analysis).toEqual(["local"]);
    const remove = async () => {
      await page.getByTestId("take.delete").click();
      await page.getByTestId("local-confirm-accept").click();
    };
    await remove();
    await expect(page.getByText(it ? /Annulla prima il feedback/ : /Cancel feedback first/)).toBeVisible();
    await expect(page.locator("audio[controls]")).toBeVisible();
    await page.getByTestId("take.cancelAnalysis").click();
    await expect(page.getByTestId("take.cancelled")).toBeVisible();
    await remove();
    await expect(page).toHaveURL(/\/history$/);
    let reports = 0;
    await page.route("**/v1/history/report*", route => {
      reports++;
      return route.fulfill({ json: { payload: { metrics: { duration_sec: 65 }, report: {
        scores: { final: 3.5, llm: 3.7 }, checks: { language_pass: true, min_words_pass: true, content_validity_pass: true },
        coaching: { practice_language: "it", feedback_language: language, summary: "Roma",
          fixes: [{ you_said: "Ho andato", better: "Sono andato", why: it ? "Usa essere." : "Use essere." }],
          next_step: it ? "Riprova al passato." : "Try again in the past tense." },
      } } } });
    });
    // A queued screen can be stale by the time the server receives Cancel.
    feedback = "running";
    requestId = "second";
    dispatched = false;
    crossed = true;
    await page.goto("/history?take=" + id);
    await expect(waiting).toBeVisible();
    // Rediscovering a queued job after a hard reload must not take focus from the title.
    await page.reload();
    await expect(page.getByRole("timer")).toHaveText("1:26");
    await expect(page.getByTestId("take.saved")).toBeFocused();
    await expect(usual).toBeVisible();
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    await page.getByTestId("take.cancelAnalysis").click();
    const sentNotice = page.getByText(it ? /già stata inviata/ : /already been sent/);
    const charge = page.getByTestId("take.charge");
    const check = page.getByTestId("take.checkOriginal");
    await expect(sentNotice).toBeVisible();
    await expect(charge).toBeVisible();
    await expect(check).toBeInViewport({ ratio: 1 });
    await check.press("Enter");
    await expect(page.getByText(it ? /Stiamo ancora aspettando/ : /still waiting for the answer/)).toBeVisible();
    await expect(check).toBeInViewport({ ratio: 1 });
    await expect(check).toBeFocused();
    await expect(sentNotice).toHaveCount(0);
    await expect(charge).toBeVisible();
    feedback = "completed";
    await check.click();
    await expect(page.getByTestId("take.open")).toBeVisible();
    expect(reports).toBe(0);
    const heading = page.getByTestId("take.saved");
    const report = page.getByTestId("take.report");
    const correction = page.getByTestId("take.fix");
    await page.getByTestId("take.open").press("Enter");
    await expect(heading).toHaveAttribute("aria-live", "polite");
    await expect(heading).toHaveText(it ? "Feedback pronto" : "Feedback ready");
    await expect(report).toBeFocused();
    await expect(correction).toContainText("Ho andato");
    await expect(correction).toContainText("Sono andato");
    await expect(correction).toContainText(it ? "Usa essere" : "Use essere");
    await expect(correction).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId("take.nextStep")).toBeVisible();
    await expect(page.getByTestId("take.score")).toBeHidden();
    const box = await correction.boundingBox();
    expect(box!.y + box!.height).toBeLessThan((await page.getByTestId("take.details").boundingBox())!.y);
    await expect(page.getByTestId("history-ai-feedback-label")).toBeVisible();
    await page.getByTestId("take.details").click();
    await expect(page.getByTestId("take.score")).toBeVisible();
    await expect(page.getByTestId("history-detail-caption")).toContainText("report");
    expect(reports).toBe(1);
    await page.route("**/v1/history/report*", route => route.fulfill({ json: { payload: {
      metrics: { duration_sec: 90 }, report: { checks: { language_pass: false, min_words_pass: true } },
    } } }));
    await page.reload();
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    await page.getByTestId("take.open").press("Enter");
    const reason = page.getByTestId("review-failed-gate-item-0");
    await expect(reason).toHaveText(it ? "Lingua" : "Language");
    await expect(page.getByRole("heading", { name: it ? "Feedback pronto" : "Feedback ready", exact: true })).toHaveCount(1);
    await expect(reason).toBeInViewport({ ratio: 1 });
    await expect(page.getByRole("button", { name: it ? "Registra di nuovo" : "Record again" })).toBeInViewport({ ratio: 1 });
    expect(analysis).toEqual(["local"]);
    intent = "local";
    status = "idle";
    cached = false;
    await page.reload();
    await expect(page.getByTestId("take.practice")).toBeVisible();
    await expect(get).toHaveCount(0);
    expect(routes).toEqual(Array(5).fill("local"));
    expect(downloads).toBe(2);
    expect(sends).toEqual([]);

    // The same local fixture captures the three short states added to the approval flow.
    intent = "tutor";
    status = "ready";
    feedback = "price_unavailable";
    let releasePreview!: () => void;
    previewDelay = new Promise(resolve => { releasePreview = resolve; });
    await page.goto(`/history?take=${id}`);
    await page.evaluate(() => { document.documentElement.style.fontSize = "200%"; });
    await expect(page.getByTestId("take.approval_checking")).toContainText(it
      ? "Controllo questa registrazione" : "Checking this recording");
    const openingBox = await page.getByTestId("take.approval_checking").boundingBox();
    const openingTranscript = await page.getByTestId("take.transcript").boundingBox();
    expect(openingBox!.y + openingBox!.height).toBeLessThan(openingTranscript!.y);
    expect(openingBox!.y).toBeLessThan(740);
    if (process.env.VOSTAVO_24B_SCREENSHOT_DIR)
      await page.screenshot({ path: `${process.env.VOSTAVO_24B_SCREENSHOT_DIR}/take-opening-${language}.png`, fullPage: true });
    releasePreview();
    previewDelay = undefined;
    await expect(page.getByTestId("take.price_unavailable")).toContainText(it
      ? "tentativo precedente" : "earlier attempt");
    await checkControlTextFits(page.getByTestId("take.price_unavailable"));
    const unavailableBox = await page.getByTestId("take.price_unavailable").boundingBox();
    const recoveryBox = await page.getByRole("button", { name: it ? "Controlla di nuovo" : "Check again" }).boundingBox();
    const collapsedTranscript = await page.getByTestId("take.transcriptSummary").boundingBox();
    expect(unavailableBox!.y).toBeLessThan(collapsedTranscript!.y);
    expect(recoveryBox!.y).toBeLessThan(collapsedTranscript!.y);
    await expect(page.getByTestId("take.transcript")).toBeHidden();
    if (process.env.VOSTAVO_24B_SCREENSHOT_DIR)
      await page.screenshot({ path: `${process.env.VOSTAVO_24B_SCREENSHOT_DIR}/take-unavailable-${language}.png`, fullPage: true });
    await page.evaluate(y => window.scrollTo(0, y), unavailableBox!.y - 16);
    await expect(page.getByTestId("take.price_unavailable").getByRole("heading")).toBeInViewport({ ratio: 1 });
    const checkAgain = page.getByRole("button", { name: it ? "Controlla di nuovo" : "Check again" });
    await checkAgain.scrollIntoViewIfNeeded();
    for (let n = 0; n < 20 && !await checkAgain.evaluate(el => el === document.activeElement); n++)
      await page.keyboard.press("Tab");
    await expect(checkAgain).toBeFocused();
    await expect(checkAgain).toBeInViewport({ ratio: 1 });
    await checkControlTextFits(checkAgain);
    feedback = "approval_required";
    await page.getByRole("button", { name: it ? "Controlla di nuovo" : "Check again" }).click();
    await expect(page.getByTestId("take.approval")).toBeVisible();
    let releaseApprove!: () => void;
    approveDelay = new Promise(resolve => { releaseApprove = resolve; });
    await page.getByTestId("take.approval_confirm").click();
    await expect(page.getByText(it ? "Controllo di nuovo il prezzo…" : "Checking the price once more…")).toBeVisible();
    if (process.env.VOSTAVO_24B_SCREENSHOT_DIR)
      await page.screenshot({ path: `${process.env.VOSTAVO_24B_SCREENSHOT_DIR}/take-rechecking-${language}.png`, fullPage: true });
    await page.getByRole("link", { name: it ? "Non ora" : "Not now" }).click();
    releaseApprove();
    await expect(page).toHaveURL(/\/history$/);
    await page.waitForTimeout(150);
    expect(analysis).toEqual(["local"]);
    if (it) for (const reason of ["price_unavailable", "connect_openrouter", "review_limit", "choose_tutor"]) {
      feedback = "price_unavailable";
      unavailableReason = reason;
      await page.goto(`/history?take=${id}`);
      const panel = page.getByTestId("take.price_unavailable");
      await expect(panel.getByRole("heading")).toHaveAttribute("aria-live", "polite");
      await expect(panel).toBeVisible();
      const panelBox = await panel.boundingBox();
      const transcriptBox = await page.getByTestId("take.transcriptSummary").boundingBox();
      expect(panelBox!.y).toBeLessThan(transcriptBox!.y);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
      expect(analysis).toEqual(["local"]);
    }
  });
}
