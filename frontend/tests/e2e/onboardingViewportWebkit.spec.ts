import { expect, test } from "../fixtures";
import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { PRIMARY_TUTOR_ROUTE } from "../../src/lib/setup/primaryTutorRoute";

test.use({ browserName: "webkit", launchOptions: {}, viewport: { width: 1440, height: 810 } });

const onScreen = async (page: import("@playwright/test").Page, testId: string) => {
  const target = page.getByTestId(testId);
  await expect(target).toBeVisible();
  const bounds = await target.boundingBox();
  expect(bounds).not.toBeNull();
  expect(bounds!.y).toBeGreaterThanOrEqual(0);
  expect(bounds!.y + bounds!.height).toBeLessThanOrEqual(810);
};

test("adult first-run uses one Continue and free OpenRouter browser sign-in", async ({ page }) => {
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  let signIns = 0;
  let freeChecks = 0;
  let savedMode = "";
  let savedModel = "";
  await page.route("**/v1/runtime/cloud/openrouter/free-tutor-route", route => {
    freeChecks++;
    return route.fulfill({ json: { model: PRIMARY_TUTOR_ROUTE.model, mode: "free" } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => {
    signIns++;
    return route.fulfill({ json: { attempt_id: "adult-login", authorization_url: "https://openrouter.ai/auth" } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/attempts/adult-login**", route => {
    if (route.request().url().endsWith("open-browser")) return route.fulfill({ json: { opened: true } });
    return route.fulfill({ json: { status: "connected", connection_id: "adult-connection" } });
  });
  await page.route("**/v1/runtime/settings", route => {
    if (route.request().method() === "PUT") {
      savedModel = route.request().postDataJSON().connection.model;
    }
    return route.fulfill({ json: { ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "adult-connection",
      connections: [{ connection_id: "adult-connection", provider_key: "openrouter", provider_choice: "openrouter",
        provider_label: "OpenRouter", label: "OpenRouter", model: savedModel,
        base_url: PRIMARY_TUTOR_ROUTE.baseUrl, is_default: true, is_local: false, requires_api_key: true,
        has_api_key: true, secret_state: "present", last_test_status: "", last_tested_at: "",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {} }] } });
  });
  await page.route("**/v1/runtime/cloud", route => {
    if (route.request().method() === "PUT") {
      const body = route.request().postDataJSON();
      expect(savedModel).toBe(PRIMARY_TUTOR_ROUTE.model);
      expect(body.paid_fallback_enabled).toBe(false);
      expect(body.fallback_connection_id).toBe("");
      savedMode = body.openrouter_modes["adult-connection"];
    }
    return route.fulfill({ json: { settings: { version: 1, asr_provider: "local", asr_connection_id: "",
      asr_model: "whisper-large-v3", openrouter_modes: savedMode ? { "adult-connection": savedMode } : {},
      fallback_connection_id: "", paid_fallback_enabled: false, monthly_budget_usd: 5, max_output_tokens: 4096 },
      spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } } });
  });
  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.age").selectOption("18_plus");
  await onScreen(page, "primary_setup.continue");
  await expect(page.getByTestId("runtime_connection.model")).not.toBeVisible();
  await page.screenshot({ path: "/tmp/asp88-adult.png", fullPage: false });
  await page.getByTestId("primary_setup.continue").click();
  await expect(page.getByText("Finish signing in in your browser. This may take a moment.")).toBeVisible();
  await expect(page.getByText("Free feedback is connected. Choose Continue to practise.")).toBeVisible();
  expect(signIns).toBe(1);
  expect(freeChecks).toBe(1);
  expect(savedMode).toBe("free");
  expect(savedModel).toBe(PRIMARY_TUTOR_ROUTE.model);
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
});
