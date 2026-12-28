import { expect, test } from "../fixtures";
import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { readyReadiness, tutorReadinessUrl } from "../readinessStub";

test.use({ browserName: "webkit", launchOptions: {}, viewport: { width: 1440, height: 810 } });
test.use({ adultAgeGate: false });

const onScreen = async (page: import("@playwright/test").Page, testId: string) => {
  const target = page.getByTestId(testId);
  await expect(target).toBeVisible();
  const bounds = await target.boundingBox();
  expect(bounds).not.toBeNull();
  expect(bounds!.y).toBeGreaterThanOrEqual(0);
  expect(bounds!.y + bounds!.height).toBeLessThanOrEqual(810);
};

test("adult first-run can choose practice without an untested Tutor", async ({ page }) => {
  await injectDraftBridge(page);
  // Use the clean fixture backend here. Draft recovery seeds a saved local account.
  await page.route(tutorReadinessUrl, route => route.fulfill({ json: {
    ready: false, tutor_intent: "unset",
    tutor: { reason: "connection_missing", action: "sign_in", revision: 0, can_request: false },
    checks: readyReadiness.checks.map(check => check.key === "ai_tutor"
      ? { ...check, state: "needs_setup", reason: "not_configured" } : check),
  } }));
  let signIns = 0;
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => {
    signIns++;
    return route.fulfill({ status: 500, json: { detail: "Should not sign in" } });
  });
  await page.goto("/runtime-setup");
  await page.getByRole("radio", { name: "18 or older" }).check();
  await page.getByRole("button", { name: "Continue" }).click();
  await onScreen(page, "primary_setup.continue");
  await expect(page.getByTestId("runtime_connection.model")).not.toBeVisible();
  await page.screenshot({ path: "/tmp/asp88-adult.png", fullPage: false });
  await page.getByTestId("primary_setup.continue").click();
  await expect(page.getByRole("button", { name: "Practise without feedback" })).toBeVisible();
  await page.getByRole("button", { name: "Practise without feedback" }).click();
  await expect(page).toHaveURL(/\/session-setup$/);
  expect(signIns).toBe(0);
});

test("under-18 answer blocks every route and allows correction", async ({ page }) => {
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
    ui_locale: "it", whisper_model: "large-v3-turbo", asr_provider: "local", active_connection_id: "", connections: [],
  } }));
  let signIns = 0;
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => {
    signIns++;
    return route.fulfill({ status: 500, json: { detail: "Should not sign in" } });
  });
  await page.goto("/runtime-setup");
  await expect(page.getByRole("group", { name: "Quanti anni hai?" })).toBeVisible();
  await page.getByRole("radio", { name: "Meno di 18 anni" }).check();
  await page.getByRole("button", { name: "Continua" }).click();
  await expect(page).toHaveURL(/\/runtime-setup$/);
  await expect(page.getByRole("status")).toContainText("Vostavo è per adulti");
  await expect(page.getByTestId("runtime_connection.provider")).not.toBeVisible();
  await page.goto("/settings");
  await expect(page.getByRole("status")).toContainText("Vostavo è per adulti");
  await expect(page.getByTestId("settings-use-tutor")).toHaveCount(0);
  await page.getByRole("button", { name: "Ho scelto la risposta sbagliata" }).click();
  await expect(page.getByRole("group", { name: "Quanti anni hai?" })).toBeVisible();
  await expect(page).toHaveURL(/\/settings$/);
  expect(signIns).toBe(0);
});

test("a saved local Tutor becomes practice only with a one-time notice", async ({ page }) => {
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  await page.addInitScript(() => localStorage.setItem("vostavo.setup.age-band.v1", "18_plus"));
  let connectionKind: "ollama_local" | "openai_compatible" | "ollama_cloud" = "ollama_local";
  await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
    ui_locale: "en", whisper_model: "large-v3-turbo", asr_provider: "local",
    active_connection_id: "old-local", connections: [{
      connection_id: "old-local", provider_key: connectionKind === "openai_compatible" ? "openai_compatible" : "ollama",
      provider_choice: connectionKind, provider_label: connectionKind,
      label: connectionKind === "ollama_cloud" ? "Ollama Cloud Tutor" : "Old local Tutor", model: "qwen3.5:4b",
      base_url: connectionKind === "openai_compatible" ? "http://[::1]:8000/v1"
        : connectionKind === "ollama_cloud" ? "https://ollama.com/api" : "http://localhost:11434/v1",
      is_default: true, is_local: connectionKind !== "ollama_cloud",
      requires_api_key: false, has_api_key: false, secret_state: "absent",
      last_test_status: "passed", last_tested_at: "", openrouter_http_referer: "",
      openrouter_app_title: "", provider_metadata: {},
    }],
  } }));
  await page.goto("/settings");
  await expect(page.getByRole("status").filter({ hasText: "Local Tutor feedback is not available" })).toBeVisible();
  await expect(page.getByTestId("settings-use-tutor")).toBeDisabled();
  await expect(page.getByTestId("settings-use-tutor")).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByText("Old local Tutor")).toHaveCount(0);
  await page.getByRole("button", { name: "See cloud Tutor options" }).click();
  await expect(page).toHaveURL(/\/runtime-setup/);
  await expect(page.getByTestId("runtime_connection.provider")).toHaveValue("openrouter");
  await page.goto("/settings");
  const save = page.getByTestId("settings.save_preferences");
  await expect(save).toBeEnabled();
  const settingsLoaded = page.waitForResponse("**/v1/runtime/settings");
  await page.reload();
  await settingsLoaded;
  await expect(save).toBeEnabled();
  await expect(page.getByText("Local Tutor feedback is not available")).toHaveCount(0);

  connectionKind = "openai_compatible";
  await page.evaluate(() => localStorage.removeItem("vostavo.local-tutor-migration.v1"));
  await page.goto("/settings");
  await expect(page.getByRole("status").filter({ hasText: "Local Tutor feedback is not available" })).toBeVisible();
  await expect(page.getByTestId("settings-use-tutor")).toBeDisabled();
  await expect(page.getByText("Old local Tutor")).toHaveCount(0);

  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.continue").click();
  await expect(page).toHaveURL(/\/session-setup$/);
  expect(await page.evaluate(() => localStorage.getItem("vostavo.tutor.feedback-mode.v1"))).toBeNull();

  connectionKind = "ollama_cloud";
  await page.goto("/settings");
  await expect(page.getByTestId("settings-use-tutor")).toBeEnabled();
  await expect(page.getByTestId("settings-use-tutor")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("settings.connection_id")).toHaveValue("old-local");
  await expect(page.getByTestId("settings.connection_id").getByRole("option", { name: "Ollama Cloud Tutor" })).toHaveCount(1);
});
