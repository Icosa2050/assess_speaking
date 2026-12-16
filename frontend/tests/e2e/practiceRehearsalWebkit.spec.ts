import { expect, test } from "../fixtures";
import { backend, injectDraftBridge } from "../draftRecoveryFixture";

test.use({ browserName: "webkit", launchOptions: {} });

for (const language of ["en", "it"] as const) {
  test.describe(`practice-only rehearsal ${language}`, () => {
    test.use({ locale: language });

    test("starts a rehearsal without a local Tutor or cloud account", async ({ page }) => {
      await injectDraftBridge(page);
      await backend(page, { uploads: 0, assessments: 0 });
      await page.addInitScript(() => {
        localStorage.setItem("vostavo.setup.age-band.v1", "16_17");
        // A direct visit with an older cloud preference still stays in practice.
        localStorage.setItem("vostavo.tutor.feedback-mode.v1", "openrouter");
        // A previously confirmed microphone test is retained across launches.
        localStorage.setItem("vostavo.microphone-check.v1", JSON.stringify({
          version: 1, deviceId: "", voiceProcessing: true, passedAt: Date.now(),
        }));
      });
      await page.route("**/v1/runtime", route => route.fulfill({ json: { configured: false } }));
      await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
        ui_locale: language, whisper_model: "large-v3-turbo", asr_provider: "local",
        active_connection_id: "", connections: [],
      } }));
      await page.goto("/rehearsal");
      await page.getByTestId("rehearsal-speaker").fill("Practice learner");
      await page.getByTestId("rehearsal-language").selectOption(language);
      await expect(page.getByTestId("rehearsal-create")).toBeEnabled();
      await page.getByTestId("rehearsal-create").click();
      await expect(page.getByTestId("rehearsal-prepare")).toBeEnabled();
      await expect(page.getByTestId("rehearsal-screen")).toContainText(language === "it"
        ? "Puoi esercitarti e riascoltare la registrazione senza feedback"
        : "You can practise and review your recording without feedback");
      await page.getByTestId("rehearsal-prepare").click();
      await page.getByTestId("rehearsal-speak").click();
      await expect(page.getByTestId("speak.record_start")).toBeEnabled();
    });
  });
}
