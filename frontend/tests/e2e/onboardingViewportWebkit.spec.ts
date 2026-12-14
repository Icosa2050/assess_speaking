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
      expect(request.connection).toMatchObject({ provider_choice: PRIMARY_TUTOR_ROUTE.providerChoice,
        model: PRIMARY_TUTOR_ROUTE.model, api_key: "" });
      model = request.connection.model;
    }
    await route.fulfill({ json: { ui_locale: "en", whisper_model: "large-v3-turbo",
      active_connection_id: signInStarted ? "browser-connection" : "",
      connections: signInStarted ? [connection()] : [] } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/sign-in", route => {
    signInStarted = true;
    return route.fulfill({ json: { attempt_id: "fixture-login", authorization_url: "https://openrouter.ai/auth" } });
  });
  await page.route("**/v1/runtime/cloud/openrouter/attempts/fixture-login**", route => {
    if (route.request().url().endsWith("open-browser")) return route.fulfill({ json: { opened: true } });
    polls += 1;
    return route.fulfill({ json: { status: polls === 1 ? "waiting" : "connected" } });
  });

  await page.goto("/runtime-setup");
  await page.getByTestId("primary_setup.connect").click();
  await expect(page.getByText("Finish signing in in your browser. This may take a moment.")).toBeVisible();
  await expect(page.getByTestId("primary_setup.connect")).toBeDisabled();
  await inViewport(page.getByTestId("primary_setup.choose_practice"));
  expect(polls).toBeGreaterThanOrEqual(2);
  expect(model).toBe(PRIMARY_TUTOR_ROUTE.model);
  await expect(page.getByTestId("runtime_connection.model")).not.toBeVisible();
});
