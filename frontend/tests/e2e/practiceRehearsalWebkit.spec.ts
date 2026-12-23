import { expect, test } from "../fixtures";
import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { createRehearsal } from "../../src/lib/rehearsal/session";

test.use({ browserName: "webkit", launchOptions: {} });

for (const language of ["en", "it"] as const) {
  test.describe(`practice-only rehearsal ${language}`, () => {
    test.use({ locale: language });

    test("starts a rehearsal without a local Tutor or cloud account", async ({ page }) => {
      await injectDraftBridge(page);
      await backend(page, { uploads: 0, assessments: 0 });
      await page.addInitScript(() => {
        localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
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

    test("shows a saved transcript when a practice rehearsal is reopened", async ({ page }) => {
      await injectDraftBridge(page);
      await backend(page, { uploads: 0, assessments: 0 });
      await page.addInitScript(() => {
        localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
        // The saved result remains practice-only after the adult selects a Tutor.
        localStorage.setItem("vostavo.tutor.feedback-mode.v1", "openrouter");
      });
      await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
        ui_locale: language, whisper_model: "large-v3-turbo", asr_provider: "local",
        active_connection_id: "", connections: [],
      } }));
      await page.route(`**/v1/history/practice-report-${language}`, route => route.fulfill({ json: {
        payload: { transcript_full: language === "it" ? "Ho parlato del mio viaggio a Roma." : "I spoke about my trip to Rome.",
          report: { session_id: `practice-report-${language}`, metrics: { duration_sec: 90, wpm: 75 },
            eligibility: { state: "assessable" }, scores: { final: null }, coaching: {} } },
      } }));
      const session = createRehearsal(language, "B1", "Practice learner", {
        provider: "chatgpt_handoff", model: "", baseUrl: "", whisper: "large-v3-turbo", feedbackLanguage: language,
      });
      session.phase = "review";
      session.parts = [{ ...session.parts[0], recorded: true, reportId: `practice-report-${language}` }];
      await page.goto("/");
      await page.evaluate(async saved => {
        const db = await new Promise<IDBDatabase>((resolve, reject) => {
          const request = indexedDB.open("vostavo-rehearsals", 2);
          request.onupgradeneeded = () => {
            for (const name of ["sessions", "recordings", "maintenance"]) {
              if (!request.result.objectStoreNames.contains(name)) request.result.createObjectStore(name, name === "sessions" ? { keyPath: "id" } : undefined);
            }
          };
          request.onsuccess = () => resolve(request.result);
          request.onerror = () => reject(request.error);
        });
        await new Promise<void>((resolve, reject) => {
          const transaction = db.transaction("sessions", "readwrite");
          transaction.objectStore("sessions").put(saved);
          transaction.oncomplete = () => resolve();
          transaction.onabort = () => reject(transaction.error);
        });
        db.close();
      }, session);
      await page.goto("/rehearsal");
      await page.getByRole("button", { name: /Practice learner/ }).click();
      await expect(page.getByTestId("rehearsal-transcript-0")).toContainText(language === "it"
        ? "Ho parlato del mio viaggio a Roma." : "I spoke about my trip to Rome.");
      await expect(page.getByTestId("rehearsal-result-0")).not.toContainText(language === "it" ? "Punteggio di pratica" : "Practice score");
    });
  });
}
