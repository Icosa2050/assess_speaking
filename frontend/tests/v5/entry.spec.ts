import { expect, test } from "../fixtures";
import { injectDraftBridge } from "../draftRecoveryFixture";
import { readyReadiness } from "../readinessStub";

test.use({ adultAgeGate: false, viewport: { width: 1100, height: 760 } });
test.beforeEach(async ({ page }) => {
  await injectDraftBridge(page);
  await page.route("**/v1/readiness*", route => route.fulfill({ json: readyReadiness }));
});

test("age gate before deep links and adult restart", async ({ page }) => {
  await page.goto("/library");
  await expect(page.getByRole("navigation")).toHaveCount(0);
  await page.getByRole("radio", { name: "Under 18" }).check();
  await page.getByRole("button", { name: "Continue" }).click();
  await page.reload();
  await expect(page.getByRole("navigation")).toHaveCount(0);
  await page.getByRole("button", { name: "I chose the wrong answer" }).click();
  await page.getByRole("radio", { name: "18 or older" }).check();
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.locator('nav a[href="/library"]')).toHaveAttribute("aria-current", "page");
  await page.reload();
  await expect(page.locator('nav a[href="/library"]')).toHaveAttribute("aria-current", "page");
  await page.goto("/v5/not-built-yet");
  await expect(page).toHaveURL(/\/$/);
  await expect(page.locator('nav a[href="/"]')).toHaveAttribute("aria-current", "page");
  await expect(page.getByTestId("home.runtime_setup_button").or(page.getByTestId("home.start_new"))).toBeVisible();
  await expect(page.getByTestId("shell.route_error")).toHaveCount(0);
});

for (const language of ["en", "it"] as const) {
  test(`shell navigation and practice (${language})`, async ({ page }, info) => {
    const internal = info.project.name === "v5";
    await page.addInitScript(locale => {
      localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
      localStorage.setItem("VOSTAVO_INTERNAL_V5", "1");
      localStorage.setItem("vostavo.appearance.v1", locale === "it" ? "dark" : "light");
    }, language);
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: language, connections: [], active_connection_id: "", whisper_model: "large-v3-turbo",
      tutor_intent: "unset", tutor_revision: 0,
    } }));
    await page.goto("/?VOSTAVO_INTERNAL_V5=1&v5=1");
    await expect(page.locator("html")).toHaveAttribute("lang", language);
    await expect(page.locator("html")).toHaveAttribute("data-theme", language === "it" ? "dark" : "light");
    const nav = page.getByRole("navigation");
    const links = nav.getByRole("link");
    await expect(links).toHaveText(internal
      ? language === "it" ? ["Esercizi", "Argomenti", "Registrazioni"] : ["Practice", "Topics", "Recordings"]
      : language === "it" ? ["Esercitati", "Progressi", "Libreria", "Come funzionano i punteggi", "I tuoi dati", "Impostazioni"]
        : ["Practice", "Progress", "Library", "How scores work", "Your data", "Settings"]);
    if (internal) {
      const header = page.getByRole("banner");
      await header.screenshot({ path: info.outputPath("header.png") });
      await page.setViewportSize({ width: 375, height: 740 });
      await header.screenshot({ path: info.outputPath("header-narrow.png") });
      expect(await header.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
    }
    await page.keyboard.press("Tab");
    await expect(page.locator('a[href="#main-content"]')).toBeFocused();
    if (internal) {
      const locale = page.locator('header a[href="/settings#interface-language"]');
      const settings = page.locator('header a[href="/settings"]');
      await expect(locale).toHaveText(language.toUpperCase());
      await expect(settings).toHaveText(language === "it" ? "Impostazioni" : "Settings");
      for (const link of [...await links.all(), locale, settings]) {
        await page.keyboard.press("Tab");
        await expect(link).toBeFocused();
      }
      await page.keyboard.press("Shift+Tab");
      await page.keyboard.press("Enter");
      await expect(page.locator("#interface-language")).toBeFocused();
      await expect(page.getByTestId("settings.ui_locale").locator("option")).toHaveCount(5);
      await page.goBack();
    }
    await nav.locator('a[href="/history"]').click();
    await expect(page).toHaveURL(/\/history$/);
    await nav.locator('a[href="/library"]').click();
    await expect(page).toHaveURL(/\/library$/);
    await page.goto("/session-setup");
    await page.getByTestId("setup.learning_language").selectOption(language);
    await expect(page.getByTestId("setup.learning_language")).toHaveValue(language);
  });
}

test("older German practice draft is retained without offering German", async ({ page }) => {
  await page.goto("/");
  await page.evaluate(async () => {
    localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    localStorage.setItem("assess-speaking.session-setup.practice-language", "de");
    await (window as any).__VOSTAVO_DESKTOP__.draftStore.saveSetup({
      speakerId: "Alex", learningLanguage: "de", learningLanguageLabel: "Deutsch",
      cefrLevel: "B1", durationSec: 90, themeLabel: "Reisen", promptText: "Eine Reise",
    });
  });
  const draft = () => page.evaluate(() => localStorage.getItem("draft-playwright-v1"));
  const original = await draft();
  await page.reload();
  await expect(page.getByTestId("draft.entry")).toContainText("Alex");
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  const picker = page.getByTestId("setup.learning_language");
  await expect(picker).toHaveValue("");
  expect(await picker.locator("option").evaluateAll(items => items.map(item => item.getAttribute("value")))).toEqual(["", "en", "it"]);
  await expect(page.getByTestId("shell.route_error")).toHaveCount(0);
  expect(await draft()).toBe(original);
});

test("recording guard releases on leaving Speak, failed start and stop", async ({ page }, info) => {
  await page.addInitScript(() => {
    localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    localStorage.setItem("vostavo.microphone-check.v1", JSON.stringify({
      version: 1, deviceId: "", voiceProcessing: false, passedAt: Date.now(),
    }));
  });
  const nav = page.getByRole("navigation");
  const start = page.getByTestId("speak.record_start");
  const stop = page.getByTestId("speak.record_stop");
  for (const action of ["leave", "fail", "stop"]) {
    await page.goto("/session-setup");
    await page.getByTestId("setup.speaker_id").fill("Alex");
    await page.getByTestId("setup.customize_details").click();
    await page.getByTestId("setup.learning_language").selectOption("it");
    await page.getByTestId("setup.cefr").selectOption("B1");
    await page.getByTestId("setup.duration").selectOption("90");
    await page.getByTestId("setup.continue").click();
    await page.getByTestId("speak.input_mode_record").click();
    await expect(nav).toBeVisible();
    if (action === "fail") {
      await page.evaluate(() => {
        navigator.mediaDevices.getUserMedia = () => new Promise<MediaStream>((_, reject) => {
          document.body.dataset.micRequested = "true";
          window.addEventListener("fail-start", () => reject(new DOMException("Busy", "NotReadableError")), { once: true });
        });
      });
    }
    await start.click();
    if (action === "fail") await expect(page.locator("body")).toHaveAttribute("data-mic-requested", "true");
    else await expect(start).toHaveAttribute("aria-pressed", "true");
    await expect(nav).toBeVisible({ visible: info.project.name === "public" });
    if (action === "leave") {
      const origin = await page.evaluate(() => performance.timeOrigin);
      await page.goBack();
      await expect(page.getByTestId("setup.speaker_id")).toBeVisible();
      expect(await page.evaluate(() => performance.timeOrigin)).toBe(origin);
    } else if (action === "fail") {
      await page.evaluate(() => window.dispatchEvent(new Event("fail-start")));
      await expect(page.getByTestId("speak.microphone_setup_required")).toBeVisible();
    } else {
      await stop.click();
      await expect(stop).toBeHidden();
    }
    await expect(nav).toBeVisible();
    await page.evaluate(() => localStorage.removeItem("draft-playwright-v1"));
  }
});
