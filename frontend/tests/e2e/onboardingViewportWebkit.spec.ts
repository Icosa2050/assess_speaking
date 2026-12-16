import { expect, test } from "../fixtures";
import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { readyReadiness } from "../readinessStub";

test.use({ browserName: "webkit", launchOptions: {}, viewport: { width: 1440, height: 810 } });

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
  await backend(page, { uploads: 0, assessments: 0 });
  await page.route("**/v1/readiness", route => route.fulfill({ json: {
    ready: false,
    checks: readyReadiness.checks.map(check => check.key === "ai_tutor"
      ? { ...check, state: "needs_setup", reason: "not_configured" } : check),
  } }));
  let signIns = 0;
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => {
    signIns++;
    return route.fulfill({ status: 500, json: { detail: "Should not sign in" } });
  });
  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.age").selectOption("18_plus");
  await onScreen(page, "primary_setup.continue");
  await expect(page.getByTestId("runtime_connection.model")).not.toBeVisible();
  await page.screenshot({ path: "/tmp/asp88-adult.png", fullPage: false });
  await page.getByTestId("primary_setup.continue").click();
  await expect(page).toHaveURL(/\/session-setup$/);
  expect(signIns).toBe(0);
});

test("ages 16–17 enter practice without any account flow", async ({ page }) => {
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  let signIns = 0;
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => {
    signIns++;
    return route.fulfill({ status: 500, json: { detail: "Should not sign in" } });
  });
  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.age").selectOption("under_16");
  await page.getByTestId("primary_setup.continue").click();
  await expect(page).toHaveURL(/\/runtime-setup$/);
  await expect(page.getByRole("alert").filter({ hasText: /Vostavo is for people aged 16 or older/ })).toBeVisible();
  await page.getByTestId("primary_setup.age").selectOption("16_17");
  await onScreen(page, "primary_setup.continue");
  await expect(page.getByText(/Cloud feedback needs age 18 or older/)).toBeVisible();
  await expect(page.getByTestId("runtime_connection.provider")).not.toBeVisible();
  await page.screenshot({ path: "/tmp/asp88-teen.png", fullPage: false });
  await page.getByTestId("primary_setup.continue").click();
  await expect(page).toHaveURL(/\/session-setup$/);
  expect(signIns).toBe(0);

  await page.route("**/v1/runtime", route => route.fulfill({ json: { configured: false } }));
  await page.goto("/settings");
  await page.getByRole("button", { name: "Set up a Tutor" }).click();
  await expect(page.getByRole("status").filter({ hasText: /Cloud feedback needs age 18 or older/ })).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page).toHaveURL(/\/settings$/);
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
  await expect(page.getByText("Old local Tutor")).toHaveCount(0);
  await page.getByRole("button", { name: "See cloud Tutor options" }).click();
  await expect(page).toHaveURL(/\/runtime-setup/);
  await expect(page.getByTestId("runtime_connection.provider")).toHaveValue("openrouter");
  await page.reload();
  await expect(page.getByText("Local Tutor feedback is not available")).toHaveCount(0);

  connectionKind = "openai_compatible";
  await page.goto("/settings");
  await page.evaluate(() => localStorage.removeItem("vostavo.local-tutor-migration.v1"));
  await page.reload();
  await expect(page.getByRole("status").filter({ hasText: "Local Tutor feedback is not available" })).toBeVisible();
  await expect(page.getByTestId("settings-use-tutor")).toBeDisabled();
  await expect(page.getByText("Old local Tutor")).toHaveCount(0);

  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.continue").click();
  await expect(page).toHaveURL(/\/session-setup$/);
  expect(await page.evaluate(() => localStorage.getItem("vostavo.tutor.feedback-mode.v1"))).toBe("chatgpt_handoff");

  connectionKind = "ollama_cloud";
  await page.goto("/settings");
  await expect(page.getByTestId("settings-use-tutor")).toBeEnabled();
  await expect(page.getByTestId("settings.connection_id")).toHaveValue("old-local");
  await expect(page.getByTestId("settings.connection_id").getByRole("option", { name: "Ollama Cloud Tutor" })).toHaveCount(1);
});
