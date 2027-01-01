import { expect, test, type Page } from "../fixtures";
import { injectDraftBridge } from "../draftRecoveryFixture";
import { stubReadyReadiness } from "../readinessStub";

test.beforeEach(async ({ page }) => {
  await injectDraftBridge(page);
  await stubReadyReadiness(page);
});

const saved = (page: Page) => page.evaluate(() => JSON.parse(localStorage.getItem("draft-playwright-v1")!)[0].manifest);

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
    store.saveSetup = async () => { store.saveSetup = save; throw Error("Storage unavailable"); };
  });
  await page.getByTestId("task.start").click();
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
    cefrLevel: "B2", durationSec: 75, themeId: "old", themeLabel: "Roma", promptText: "Parla di Roma.",
  }));
  await page.reload();
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  await expect(page.getByTestId("task.prompt")).toHaveText("Parla di Roma.");
  await expect(page.getByTestId("task.meaning")).toHaveCount(0);
  await page.getByTestId("task.options").click();
  await expect(page.getByTestId("setup.duration")).toHaveValue("75");
  await page.locator('nav a[href="/library"]').click();
  await page.getByText(/Racconta un viaggio/).click();
  await page.getByTestId("task.start").click();
  await page.getByTestId("local-confirm-cancel").click();
  expect((await saved(page)).setup).toMatchObject({ durationSec: 75, promptText: "Parla di Roma." });
});

test("a held take keeps its language when browsing Topics", async ({ page }, info) => {
  await page.goto("/");
  await page.getByTestId("task.it").click();
  await page.getByTestId("task.start").click();
  await page.getByTestId("speak.input_mode_upload").click();
  await page.getByTestId("speak.upload_input").setInputFiles(`${info.config.metadata.fixtureRoot}/tone.wav`);
  await expect.poll(async () => (await saved(page)).take?.mediaId).toBeTruthy();
  const original = await saved(page);
  await page.locator('nav a[href="/library"]').click();
  await page.getByTestId("task.en").click();
  await expect(page.getByText(/Describe a special dinner/)).toBeVisible();
  await page.getByTestId("task.resume").click();
  await expect(page).toHaveURL(/\/speak$/);
  await expect(page.getByTestId("speak.recording_status")).toContainText("Record at least 30 seconds");
  expect(await page.locator("audio[controls]").evaluate(async audio => {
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
    for (const speaker of ["Ada", "Bea", "Cleo", "Dan"]) {
      await page.getByTestId("task.options").click();
      await page.getByTestId("setup.speaker_id").fill(speaker);
      await page.getByText(it ? "Applica" : "Apply", { exact: true }).click();
      await page.getByTestId("task.start").click();
      if (speaker === "Dan") break;
      await expect(page).toHaveURL(/\/speak$/);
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
  });
}
