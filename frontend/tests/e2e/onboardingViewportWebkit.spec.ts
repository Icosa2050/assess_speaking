import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { expect, test } from "../fixtures";
import { testWav } from "../testAudio";
import type { Locator } from "@playwright/test";
import { PRIMARY_TUTOR_ROUTE } from "../../src/lib/setup/primaryTutorRoute";

test.use({ browserName: "webkit", launchOptions: {}, viewport: { width: 1440, height: 810 } });

const inViewport = async (locator: Locator) => {
  await expect(locator).toBeVisible();
  const bounds = await locator.boundingBox();
  expect(bounds).not.toBeNull();
  expect(bounds!.y).toBeGreaterThanOrEqual(0);
  expect(bounds!.y + bounds!.height).toBeLessThanOrEqual(810);
};

test("first setup and upload actions stay in a 1440×810 view", async ({ page }) => {
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  await page.route("**/v1/assessment-route", route => route.fulfill({ json: {
    version: 1, available: true, fingerprint: "c".repeat(64),
    audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: PRIMARY_TUTOR_ROUTE.model, connection_id: "cloud", host: "openrouter.ai", local: false, mode: "paid" },
    fallback: null,
  } }));

  await page.goto("/runtime-setup");
  await inViewport(page.getByTestId("primary_setup.connect"));
  const otherWays = page.getByText("Other ways", { exact: true }).locator("..");
  await inViewport(page.getByText("Other ways", { exact: true }));
  await expect(otherWays).not.toHaveAttribute("open");
  await expect(page.getByTestId("runtime_connection.model")).not.toBeVisible();
  await expect(page.getByText("Connection diagnostics", { exact: true })).not.toBeVisible();

  await page.goto("/session-setup");
  await inViewport(page.getByTestId("setup.recommended_start"));
  await page.getByTestId("setup.speaker_id").fill("Viewport learner");
  await page.getByTestId("setup.learning_language").selectOption("en");
  await page.getByTestId("setup.recommended_start").click();
  await inViewport(page.getByTestId("setup.continue"));
  await page.getByTestId("setup.continue").click();
  await expect(page).toHaveURL(/\/speak$/);
  await expect(page.getByTestId("speak.input_mode_upload")).toHaveAttribute("aria-pressed", "true");
  await inViewport(page.getByTestId("speak.upload_input").locator(".."));
  await page.getByTestId("speak.upload_input").setInputFiles({ name: "first-try.wav", mimeType: "audio/wav", buffer: testWav() });
  await expect(page.getByTestId("speak.submit")).toBeEnabled();
  await inViewport(page.getByTestId("speak.submit"));
  await page.getByTestId("speak.submit").click();
  await inViewport(page.getByTestId("speak-cloud-tutor-consent").getByRole("button", { name: "Agree and get Tutor feedback" }));
});

test("browser login completes the primary Tutor connection without a model step", async ({ page }) => {
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  let model = "";
  let signInStarted = false;
  let polls = 0;
  let limitChecks = 0;
  let paidModeSaved = false;
  const connection = () => ({
    connection_id: "browser-connection", provider_key: "openrouter", provider_choice: "openrouter",
    provider_label: "OpenRouter", label: "OpenRouter", model, base_url: PRIMARY_TUTOR_ROUTE.baseUrl,
    is_default: true, is_local: false, requires_api_key: true, has_api_key: true,
    secret_state: "present", last_test_status: "", last_tested_at: "", openrouter_http_referer: "",
    openrouter_app_title: "", provider_metadata: { auth: "openrouter-pkce" },
  });
  await page.route("**/v1/runtime/settings", async route => {
    if (route.request().method() === "PUT") {
      const request = route.request().postDataJSON();
      expect(paidModeSaved).toBe(true);
      expect(request.connection).toMatchObject({ provider_choice: PRIMARY_TUTOR_ROUTE.providerChoice,
        connection_id: "browser-connection", model: PRIMARY_TUTOR_ROUTE.model, api_key: "" });
      model = request.connection.model;
    }
    await route.fulfill({ json: { ui_locale: "en", whisper_model: "large-v3-turbo",
      active_connection_id: signInStarted ? "browser-connection" : "",
      connections: signInStarted ? [connection()] : [] } });
  });
  await page.route("**/v1/runtime/cloud", route => {
    if (route.request().method() === "PUT") {
      expect(route.request().postDataJSON().openrouter_modes).toMatchObject({
        "browser-connection": PRIMARY_TUTOR_ROUTE.accessMode,
      });
      paidModeSaved = true;
    }
    return route.fulfill({ json: { settings: {
      version: 1, asr_provider: "local", asr_connection_id: "", asr_model: "whisper-large-v3",
      openrouter_modes: paidModeSaved ? { "browser-connection": PRIMARY_TUTOR_ROUTE.accessMode } : {},
      fallback_connection_id: "", paid_fallback_enabled: false, monthly_budget_usd: 5, max_output_tokens: 4096,
    }, spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => {
    signInStarted = true;
    return route.fulfill({ json: { attempt_id: "fixture-login", authorization_url: "https://openrouter.ai/auth" } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/connections/browser-connection/paid-readiness", route => {
    limitChecks += 1;
    return route.fulfill({ json: { status: limitChecks === 1 ? "limit_required" : "ready" } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/attempts/fixture-login**", route => {
    if (route.request().url().endsWith("open-browser")) return route.fulfill({ json: { opened: true } });
    polls += 1;
    return route.fulfill({ json: { status: polls === 1 ? "waiting" : "connected",
      ...(polls === 1 ? {} : { connection_id: "browser-connection" }) } });
  });

  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.connect").click();
  await expect(page.getByText("Finish signing in in your browser. This may take a moment.")).toBeVisible();
  await expect(page.getByTestId("primary_setup.connect")).toBeDisabled();
  await expect(page.getByText("OpenRouter connected, but this key has no spending limit.", { exact: false })).toBeVisible();
  await expect(page.getByTestId("primary_setup.choose_practice")).toHaveCount(0);
  expect(model).toBe("");
  await expect(page.getByRole("link", { name: "Open OpenRouter key settings" }))
    .toHaveAttribute("href", "https://openrouter.ai/settings/keys");
  await inViewport(page.getByTestId("primary_setup.check_limit"));
  await page.getByTestId("primary_setup.check_limit").click();
  await inViewport(page.getByTestId("primary_setup.choose_practice"));
  expect(polls).toBeGreaterThanOrEqual(2);
  expect(limitChecks).toBe(2);
  expect(model).toBe(PRIMARY_TUTOR_ROUTE.model);
  expect(paidModeSaved).toBe(true);
  await expect(page.getByTestId("runtime_connection.model")).not.toBeVisible();
});

test("browser login retry configures the newly authorized account", async ({ page }) => {
  await backend(page, { uploads: 0, assessments: 0 });
  let signIns = 0;
  let configured = "";
  let modes: Record<string, string> = {};
  const connections = () => ["account-a", "account-b"].slice(0, signIns).map(id => ({
    connection_id: id, provider_key: "openrouter", provider_choice: "openrouter",
    provider_label: "OpenRouter", label: id, model: configured === id ? PRIMARY_TUTOR_ROUTE.model : "",
    base_url: PRIMARY_TUTOR_ROUTE.baseUrl, is_default: configured === id, is_local: false,
    requires_api_key: true, has_api_key: true, secret_state: "present", last_test_status: "",
    last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
  }));
  await page.route("**/v1/runtime/settings", route => {
    if (route.request().method() === "PUT") {
      const id = route.request().postDataJSON().connection.connection_id;
      if (id === "account-a") return route.fulfill({ status: 503, json: { detail: "Model save failed" } });
      configured = id;
    }
    return route.fulfill({ json: { ui_locale: "en", whisper_model: "large-v3-turbo",
      active_connection_id: configured, connections: connections() } });
  });
  await page.route("**/v1/runtime/cloud", route => {
    if (route.request().method() === "PUT") modes = route.request().postDataJSON().openrouter_modes;
    return route.fulfill({ json: { settings: {
      version: 1, asr_provider: "local", asr_connection_id: "", asr_model: "whisper-large-v3",
      openrouter_modes: modes, fallback_connection_id: "", paid_fallback_enabled: false,
      monthly_budget_usd: 5, max_output_tokens: 4096,
    }, spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => {
    signIns += 1;
    return route.fulfill({ json: { attempt_id: `attempt-${signIns}`, authorization_url: "https://openrouter.ai/auth" } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/connections/**/paid-readiness", route =>
    route.fulfill({ json: { status: "ready" } }));
  await page.route("**/v1/runtime/cloud/openrouter/attempts/**", route => {
    if (route.request().url().endsWith("open-browser")) return route.fulfill({ json: { opened: true } });
    return route.fulfill({ json: { status: "connected", connection_id: signIns === 1 ? "account-a" : "account-b" } });
  });

  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.connect").click();
  await expect(page.getByText("Model save failed")).toBeVisible();
  await expect(page.getByTestId("primary_setup.connect")).toBeEnabled();
  await page.getByTestId("primary_setup.connect").click();
  await expect(page.getByTestId("primary_setup.choose_practice")).toBeVisible();
  expect(configured).toBe("account-b");
  expect(modes).toMatchObject({ "account-a": "paid", "account-b": "paid" });
});

test("cancelled login does not save a model after a delayed settings read", async ({ page }) => {
  await backend(page, { uploads: 0, assessments: 0 });
  let releaseSettings: (() => void) | undefined;
  let settingsRequested = false;
  let connected = false;
  let modelSaves = 0;
  let modeSaves = 0;
  const delayedSettings = new Promise<void>(resolve => { releaseSettings = resolve; });
  await page.route("**/v1/runtime/settings", async route => {
    if (route.request().method() === "PUT") modelSaves += 1;
    if (connected && route.request().method() === "GET") {
      settingsRequested = true;
      await delayedSettings;
    }
    await route.fulfill({ json: { ui_locale: "en", whisper_model: "large-v3-turbo",
      active_connection_id: "", connections: [{
        connection_id: "account-a", provider_key: "openrouter", provider_choice: "openrouter",
        provider_label: "OpenRouter", label: "account-a", model: "", base_url: PRIMARY_TUTOR_ROUTE.baseUrl,
        is_default: false, is_local: false, requires_api_key: true, has_api_key: true,
        secret_state: "present", last_test_status: "", last_tested_at: "",
        openrouter_http_referer: "", openrouter_app_title: "", provider_metadata: {},
      }] } });
  });
  await page.route("**/v1/runtime/cloud", route => {
    if (route.request().method() === "PUT") modeSaves += 1;
    return route.fulfill({ json: { settings: { version: 1, asr_provider: "local", asr_connection_id: "",
      asr_model: "whisper-large-v3", openrouter_modes: {}, fallback_connection_id: "",
      paid_fallback_enabled: false, monthly_budget_usd: 5, max_output_tokens: 4096 },
    spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => route.fulfill({ json: {
    attempt_id: "attempt-a", authorization_url: "https://openrouter.ai/auth",
  } }));
  await page.route("**/v1/runtime/cloud/openrouter/connections/**/paid-readiness", route =>
    route.fulfill({ json: { status: "ready" } }));
  await page.route("**/v1/runtime/cloud/openrouter/attempts/attempt-a**", route => {
    if (route.request().url().endsWith("open-browser")) return route.fulfill({ json: { opened: true } });
    connected = true;
    return route.fulfill({ json: { status: "connected", connection_id: "account-a" } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/cancel", route => route.fulfill({ json: { status: "cancelled" } }));

  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.connect").click();
  await expect.poll(() => settingsRequested).toBe(true);
  await page.getByTestId("primary_setup.path").getByRole("button", { name: "Cancel" }).click();
  releaseSettings?.();
  await expect(page.getByTestId("primary_setup.connect")).toBeEnabled();
  expect(modelSaves).toBe(0);
  expect(modeSaves).toBe(0);
});
