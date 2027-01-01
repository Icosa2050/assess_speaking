import { writeFileSync } from "node:fs";
import path from "node:path";
import type { APIRequestContext, Page, TestInfo } from "@playwright/test";
import { injectDraftBridge } from "../draftRecoveryFixture";
import { testWav } from "../testAudio";
import { calibrateMicrophone } from "../journeys/microphone";
import { expect, test } from "../fixtures";

const backend = process.env.VOSTAVO_FIXTURE_BACKEND_URL!;
const headers = { "X-Vostavo-Client": "desktop" };

test.beforeEach(async ({ request }) => {
  const saved = await (await request.get(`${backend}/v1/runtime/settings`, { headers })).json();
  for (const connection of saved.connections as { connection_id: string; provider_key: string }[]) {
    const route = connection.provider_key === "chatgpt"
      ? `/v1/runtime/chatgpt/connections/${connection.connection_id}`
      : `/v1/runtime/settings/connections/${connection.connection_id}`;
    expect((await request.delete(`${backend}${route}`, { headers })).ok()).toBeTruthy();
  }
  const cloud = await (await request.get(`${backend}/v1/runtime/cloud`, { headers })).json();
  expect((await request.put(`${backend}/v1/runtime/cloud`, { headers, data: {
    ...cloud.settings, openrouter_modes: {}, fallback_connection_id: "", paid_fallback_enabled: false,
  } })).ok()).toBeTruthy();
});

const practiceThenTutor = async (page: Page, request: APIRequestContext, testInfo: TestInfo, language: "en" | "it") => {
    const it = language === "it";
    writeFileSync(path.join(process.env.VOSTAVO_CONNECTIONS_TEST_ROOT!, "scenario.json"), JSON.stringify({ mode: "free", language }));
    expect((await request.patch(`${backend}/v1/runtime/preferences`, { data: { ui_locale: language } })).ok()).toBeTruthy();
    await page.goto("/runtime-setup");
    await page.getByTestId("primary_setup.continue").click();
    await expect(page.getByRole("heading", { name: it ? "Scegli come esercitarti" : "Choose how to practise" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath(it ? "it-practice-choice.png" : "practice-choice.png"), fullPage: true });
    // Simulate loss of internet without blocking the desktop backend on localhost.
    if (!it) await page.evaluate(() => window.dispatchEvent(new Event("offline")));
    await page.getByRole("button", { name: it ? "Esercitati senza feedback" : "Practise without feedback" }).click();
    await expect(page).toHaveURL(/\/session-setup$/);
    await page.getByTestId("setup.speaker_id").fill(`practice-${language}`);
    if (!it) await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await page.getByTestId("setup.customize_details").click();
    await page.getByTestId("setup.learning_language").selectOption(language);
    await page.getByTestId("setup.cefr").selectOption("B1");
    await page.getByTestId("setup.duration").selectOption("90");
    await page.getByTestId("setup.continue").click();
    await expect(page).toHaveURL(/\/speak$/);
    await page.getByTestId("speak.input_mode_record").click();
    await calibrateMicrophone(page, "/speak");
    await page.getByTestId("speak.record_start").click();
    await page.waitForTimeout(32_000);
    await page.getByTestId("speak.record_stop").click();
    await expect(page.getByTestId("speak.submit")).toBeEnabled();
    await page.getByTestId("speak.submit").click();
    await expect(page).toHaveURL(/\/review$/, { timeout: 60_000 });
    await expect(page.getByText(it ? "Hai scelto di esercitarti senza feedback del Tutor. La registrazione e la trascrizione sono qui." :
      "You chose to practise without Tutor feedback. Your recording and transcript are here.")).toBeVisible();
    const setupLabel = it ? "Configura il feedback del Tutor" : "Set up Tutor feedback";
    await expect(page.getByRole("button", { name: setupLabel })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath(it ? "it-practice-review.png" : "practice-review.png"), fullPage: true });
    const transcript = await page.getByTestId("review-transcript").inputValue();
    await page.getByRole("button", { name: setupLabel }).click();
    await expect(page).toHaveURL(/\/runtime-setup#runtime-setup-cloud$/);
    const cloud = page.locator("#runtime-setup-cloud");
    await expect(cloud).toBeFocused();
    const panel = page.getByRole("region", {name:it ? "Servizi cloud" : "Cloud services"});
    await expect(panel).toBeVisible();
    await expect(panel.getByRole("button", {name:it ? "Collega OpenRouter" : "Connect OpenRouter"})).toBeVisible();
    await page.screenshot({path:testInfo.outputPath(`${language}-practice-repair-open.png`), fullPage:true});
    await page.getByRole("button", { name: it ? "Torna a questa revisione" : "Return to this review" }).click();
    await expect(page).toHaveURL(/\/review$/);
    await expect(page.getByTestId("review-transcript")).toHaveValue(transcript);
    await page.getByRole("button", { name: setupLabel }).click();
    await panel.getByRole("button", {name:it ? "Collega OpenRouter" : "Connect OpenRouter"}).click();
    const link = panel.getByRole("link", {name:it ? "Continua nel browser" : "Continue in your browser"});
    await expect(link).toBeVisible();
    const authorization = new URL((await link.getAttribute("href"))!);
    const callback = new URL(authorization.searchParams.get("callback_url")!);
    callback.searchParams.set("state", authorization.searchParams.get("state")!);
    callback.searchParams.set("code", "fixture-code");
    expect((await request.get(callback.toString())).ok()).toBeTruthy();
    await panel.getByRole("button", {name:it ? "Usa il feedback del Tutor a pagamento" : "Use paid Tutor feedback"}).click();
    await expect(panel.getByRole("status").filter({hasText:it ? "Il feedback del Tutor è pronto" : "Tutor feedback is ready"})).toBeVisible();
    await panel.getByRole("button", {name:it ? "Torna a questa revisione" : "Return to this review"}).click();
    await expect(page).toHaveURL(/\/review$/);
    await expect(page.getByTestId("review-transcript")).toHaveValue(transcript);
    await page.getByTestId("review-action-try-again").click();
    await expect(page).toHaveURL(/\/speak$/);
    await page.getByTestId("speak.input_mode_record").click();
    await page.getByTestId("speak.record_start").click();
    await page.waitForTimeout(32_000);
    await page.getByTestId("speak.record_stop").click();
    await expect(page.getByTestId("speak.submit")).toBeEnabled();
    await page.getByTestId("speak.submit").click();
    const consent = page.getByTestId("speak-cloud-tutor-consent");
    await expect(consent).toBeVisible();
    await consent.getByRole("button", {name:it ? "Acconsento e ricevo il feedback" : "Agree and get Tutor feedback"}).click();
    await expect(page).toHaveURL(/\/review$/, {timeout:60_000});
    await expect(page.getByTestId("review-tutor")).toBeVisible();
};

test.describe("practice without feedback", () => {
  test.use({ locale: "en" });
  test("requires an explicit choice and explains the recorded take", async ({page,request},testInfo) => {
    test.setTimeout(240_000);
    await practiceThenTutor(page, request, testInfo, "en");
  });
});

test.describe("practice without feedback in Italian", () => {
  test.use({ locale: "it" });
  test("repairs a practice-only take and uses Tutor feedback next", async ({page,request},testInfo) => {
    test.setTimeout(240_000);
    await practiceThenTutor(page, request, testInfo, "it");
  });
});

for (const language of ["en", "it"] as const) {
  test.describe(language, () => {
  test.use({ locale: language });
  test(`first launch signs in, chooses paid Tutor, records and receives feedback (${language})`, async ({ page, request }, testInfo) => {
    test.setTimeout(150_000);
    writeFileSync(path.join(process.env.VOSTAVO_CONNECTIONS_TEST_ROOT!, "scenario.json"), JSON.stringify({ mode: "free", language }));
    expect((await request.patch(`${backend}/v1/runtime/preferences`, { data: { ui_locale: language } })).ok()).toBeTruthy();
    await calibrateMicrophone(page, "/runtime-setup", true);
    await page.goto("/runtime-setup#runtime-setup-cloud");
    await expect(page.getByTestId("primary_setup.continue")).toBeVisible();
    const panel = page.getByRole("region", { name: language === "en" ? "Cloud services" : "Servizi cloud" });
    await panel.getByRole("button", { name: language === "en" ? "Connect OpenRouter" : "Collega OpenRouter" }).click();
    const link = panel.getByRole("link", { name: language === "en" ? "Continue in your browser" : "Continua nel browser" });
    await expect(link).toBeVisible();
    const authorization = new URL((await link.getAttribute("href"))!);
    const callback = new URL(authorization.searchParams.get("callback_url")!);
    callback.searchParams.set("state", authorization.searchParams.get("state")!);
    callback.searchParams.set("code", "fixture-code");
    expect((await request.get(callback.toString())).ok()).toBeTruthy();
    const access = panel.getByRole("button", { name: language === "en" ? "Use paid Tutor feedback" : "Usa il feedback del Tutor a pagamento" });
    await expect(access).toBeVisible();
    await expect(panel).toContainText(language === "en" ? "No free Tutor model" : "Nessun modello Tutor gratuito");
    await expect(panel).toContainText(language === "en" ? "Usually 4–8 US cents per feedback" : "Di solito 4–8 centesimi di dollaro per feedback");
    await page.screenshot({ path: testInfo.outputPath(`${language}-access-choice.png`), fullPage: true });
    const before = await (await request.get(`${backend}/v1/runtime/cloud`, { headers })).json();
    expect(before.settings.openrouter_modes).toEqual({});
    await access.click();
    await expect(panel.getByRole("status").filter({ hasText: language === "en" ? "Tutor feedback is ready" : "Il feedback del Tutor è pronto" })).toBeVisible();
    const saved = await (await request.get(`${backend}/v1/runtime/settings`, { headers })).json();
    const connection = saved.connections.find((item: { provider_key: string }) => item.provider_key === "openrouter");
    expect(connection).toMatchObject({ model: "google/gemini-4-hydrogen", is_default: true, has_api_key: true });
    const cloud = await (await request.get(`${backend}/v1/runtime/cloud`, { headers })).json();
    expect(cloud.settings.openrouter_modes[connection.connection_id]).toBe("paid");
    await page.screenshot({ path: testInfo.outputPath(`${language}-tutor-ready.png`), fullPage: true });
    await panel.getByRole("button", { name: language === "en" ? "Start practising" : "Inizia a esercitarti" }).click();
    await expect(page).toHaveURL(/\/session-setup$/);
    await page.getByTestId("setup.speaker_id").fill(`fixture-${language}`);
    await page.getByTestId("setup.customize_details").click();
    await page.getByTestId("setup.learning_language").selectOption(language);
    await page.getByTestId("setup.cefr").selectOption("B1");
    await page.getByTestId("setup.duration").selectOption("90");
    await page.getByTestId("setup.continue").click();
    await expect(page).toHaveURL(/\/speak$/);
    await page.getByTestId("speak.input_mode_record").click();
    await page.getByTestId("speak.record_start").click();
    await expect(page.getByTestId("speak.record_stop")).toBeVisible();
    await page.waitForTimeout(32_000);
    await page.getByTestId("speak.record_stop").click();
    await expect(page.getByTestId("speak.submit")).toBeEnabled();
    await page.getByTestId("speak.submit").click();
    const consent = page.getByTestId("speak-cloud-tutor-consent");
    await expect(consent).toBeVisible();
    await expect(consent).toContainText(language === "en" ? "Usually 4–8 US cents per feedback" : "Di solito 4–8 centesimi di dollaro per feedback");
    await page.screenshot({ path: testInfo.outputPath(`${language}-send-confirmation.png`), fullPage: true });
    await consent.getByRole("button", { name: language === "en" ? "Agree and get Tutor feedback" : "Acconsento e ricevo il feedback" }).click();
    await expect(page).toHaveURL(/\/review$/, { timeout: 60_000 });
    await expect(page.getByTestId("review-tutor")).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath(`${language}-review-feedback.png`), fullPage: true });
  });
  });
}

test.describe("existing sign-in", () => {
  test.use({ locale: "en" });
  test("shows the missing access choice and repairs it without guessing", async ({ page, request }, testInfo) => {
    writeFileSync(path.join(process.env.VOSTAVO_CONNECTIONS_TEST_ROOT!, "scenario.json"), JSON.stringify({ mode: "free", language: "en" }));
    expect((await request.patch(`${backend}/v1/runtime/preferences`, { data: { ui_locale: "en" } })).ok()).toBeTruthy();
    await page.goto("/runtime-setup#runtime-setup-cloud");
    const panel = page.getByRole("region", { name: "Cloud services" });
    await panel.getByRole("button", { name: "Connect OpenRouter" }).click();
    const link = panel.getByRole("link", { name: "Continue in your browser" });
    await expect(link).toBeVisible();
    const authorization = new URL((await link.getAttribute("href"))!);
    const callback = new URL(authorization.searchParams.get("callback_url")!);
    callback.searchParams.set("state", authorization.searchParams.get("state")!);
    callback.searchParams.set("code", "fixture-code");
    expect((await request.get(callback.toString())).ok()).toBeTruthy();
    await expect(panel.getByRole("button", { name: "Use paid Tutor feedback" })).toBeVisible();
    const saved = await (await request.get(`${backend}/v1/runtime/settings`, { headers })).json();
    const connection = saved.connections.find((item: { provider_key: string }) => item.provider_key === "openrouter");
    expect(connection.model).toBe("");
    expect((await (await request.get(`${backend}/v1/runtime/cloud`, { headers })).json()).settings.openrouter_modes[connection.connection_id]).toBeUndefined();
    await page.reload();
    await expect(panel.getByText("You are signed in, but this connection still needs a Tutor access choice.")).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("existing-connection-repair.png"), fullPage: true });
    const cloudBefore = await (await request.get(`${backend}/v1/runtime/cloud`, { headers })).json();
    expect((await request.put(`${backend}/v1/runtime/cloud`, {headers, data:{
      ...cloudBefore.settings, openrouter_modes:{[connection.connection_id]:"paid"},
    }})).ok()).toBeTruthy();
    await page.reload();
    await expect(panel.getByText("This connection still needs a Tutor model. Choose paid Tutor feedback below to finish setup.")).toBeVisible();
    await page.screenshot({path:testInfo.outputPath("existing-paid-empty-model.png"), fullPage:true});
    await panel.getByRole("button", { name: "Use paid Tutor feedback" }).click();
    await expect(panel.getByRole("status").filter({ hasText: "Tutor feedback is ready" })).toBeVisible();
    await panel.getByRole("button", {name:"Save cloud settings"}).click();
    await expect(panel.getByText("Saved", {exact:true})).toBeVisible();
  });
});

for (const language of ["en", "it"] as const) {
  test.describe(language, () => {
    test.use({ locale: language });
    test("damaged spending record is repaired and the same recording gets feedback", async ({ page, request }) => {
      await injectDraftBridge(page);
      writeFileSync(path.join(process.env.VOSTAVO_CONNECTIONS_TEST_ROOT!, "scenario.json"), JSON.stringify({ mode: "free", language }));
      expect((await request.patch(`${backend}/v1/runtime/preferences`, { data: { ui_locale: language, tutor_intent: "tutor" } })).ok()).toBeTruthy();
      const saved = await request.put(`${backend}/v1/runtime/settings`, { headers, data: { connection: {
        provider_choice: "openrouter", label: "Tutor", model: "google/gemini-4-hydrogen", api_key: "fixture-analysis",
      } } });
      expect(saved.ok()).toBeTruthy();
      const { active_connection_id } = await saved.json();
      expect((await request.put(`${backend}/v1/runtime/cloud`, { headers, data: {
        openrouter_modes: { [active_connection_id]: "paid" },
      } })).ok()).toBeTruthy();

      await page.goto("/session-setup");
      await page.getByTestId("setup.speaker_id").fill(`repair-${language}`);
      await page.getByTestId("setup.customize_details").click();
      await page.getByTestId("setup.learning_language").selectOption(language);
      await page.getByTestId("setup.cefr").selectOption("B1");
      await page.getByTestId("setup.continue").click();
      await page.getByTestId("speak.input_mode_upload").click();
      await page.getByTestId("speak.upload_input").setInputFiles({ name: "take.wav", mimeType: "audio/wav", buffer: testWav() });
      await page.getByTestId("speak.submit").click();
      const panel = page.getByRole("region", { name: language === "en" ? "Cloud services" : "Servizi cloud" });

      // Damage the isolated record after the pre-upload check, before creation.
      await page.route("**/v1/assessments", async route => {
        writeFileSync(path.join(process.env.VOSTAVO_CONNECTIONS_TEST_ROOT!, "app", "cloud-spending.json"), "{");
        await route.continue();
      }, { times: 1 });
      const attempts: { audio: string; status: number }[] = [];
      page.on("response", response => {
        const req = response.request();
        if (req.method() === "POST" && new URL(req.url()).pathname === "/v1/assessments") {
          attempts.push({ audio: req.postDataJSON().audio_id, status: response.status() });
        }
      });
      await page.getByTestId("speak-cloud-tutor-consent").getByRole("button", {
        name: language === "en" ? "Agree and get Tutor feedback" : "Acconsento e ricevo il feedback",
      }).click();
      await page.getByRole("link", { name: language === "en" ? "Review limit" : "Controlla il limite" }).click();
      await panel.getByRole("button", { name: language === "en" ? "Start a new spending record" : "Inizia un nuovo registro delle spese" }).click();
      await page.getByTestId("local-confirm-accept").click();
      await page.getByRole("button", { name: language === "en" ? "Return to the recording step" : "Torna alla registrazione" }).click();
      await expect(page).toHaveURL(/\/speak$/);
      await page.getByTestId("speak.submit").click();
      const secondConsent = page.getByTestId("speak-cloud-tutor-consent");
      await expect(secondConsent).toBeVisible();
      expect(attempts.map(attempt => attempt.status)).toEqual([409]);
      await secondConsent.getByRole("button", {
        name: language === "en" ? "Agree and get Tutor feedback" : "Acconsento e ricevo il feedback",
      }).click();
      await expect(page).toHaveURL(/\/review$/, { timeout: 60_000 });
      expect(attempts.map(attempt => attempt.status)).toEqual([409, 200]);
      expect(attempts[0].audio).toBeTruthy();
      expect(attempts[1].audio).toBe(attempts[0].audio);
      await expect(page.getByTestId("review-tutor")).toBeVisible();
    });
  });
}
