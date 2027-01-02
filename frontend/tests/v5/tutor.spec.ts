import { expect, test } from "../fixtures";
import { injectDraftBridge } from "../draftRecoveryFixture";
import { readyReadiness } from "../readinessStub";

for (const language of ["en", "it"]) test.describe(() => {
  test.use({ locale: language, timezoneId: "UTC" });
  test(`Tutor switch keeps the account and opens its limit (${language})`, async ({ page }, info) => {
    await injectDraftBridge(page);
    const it = language === "it";
    const account = { connection_id: "school", label: "School", model: "google/gemini-4-hydrogen",
      provider_key: "openrouter", provider_label: "OpenRouter", provider_choice: "openrouter",
      provider_metadata: { auth: "openrouter-pkce" }, base_url: "https://openrouter.ai/api/v1",
      has_api_key: true, is_default: true, requires_api_key: true };
    const settings = { connections: [account], active_connection_id: "school", ui_locale: language,
      whisper_model: "large-v3-turbo", tutor_revision: 4, tutor_intent: "tutor" };
    const writes: unknown[] = [];
    let blocked = false;
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: settings }));
    await page.route("**/v1/runtime/preferences", route => {
      const body = route.request().postDataJSON();
      writes.push(body);
      settings.tutor_revision++;
      if (writes.length === 2) return route.fulfill({ status: 409, json: {} });
      settings.tutor_intent = body.tutor_intent;
      return route.fulfill({ json: settings });
    });
    await page.route("**/v1/runtime/cloud", route => route.fulfill({ json: {
      settings: { monthly_budget_usd: 8, openrouter_modes: { school: "paid" }, asr_provider: "local" },
      spending: { month: "2026-12", spent_usd: blocked ? 7.5 : 2, reserved_usd: 0.5, unresolved_requests: [] },
    } }));
    await page.route("**/v1/readiness*", route => route.fulfill({ json: {
      ...readyReadiness, checks: readyReadiness.checks.map(check => blocked && check.key === "ai_tutor"
        ? { ...check, state: "needs_setup", reason: "spending_limit" } : check), tutor_intent: settings.tutor_intent, tutor: { revision: settings.tutor_revision,
        ...(blocked ? { reason: "spending_limit", action: "review_limit", can_request: false }
          : { reason: "ready", action: "review_send", can_request: true }) },
    } }));
    if (info.project.name === "v5") {
      await page.goto("/");
      await page.getByTestId("task." + language).click();
      const prompt = await page.getByTestId("task.prompt").innerText();
      const settingsLink = page.locator('header a[href="/settings"]');
      await settingsLink.click();
      await expect(page.getByTestId("settings-feedback-mode")).toBeVisible();
      await page.getByTestId("settings.return").click();
      await expect(page.getByTestId("task.prompt")).toHaveText(prompt);
      await settingsLink.click();
    } else await page.goto("/settings");
    const toggle = page.getByRole("switch", { name: it ? "Esercitati senza feedback" : "Practise without feedback" });
    if (info.project.name === "public") {
      await expect(page.getByTestId("settings-use-tutor")).toBeVisible();
      await expect(toggle).toHaveCount(0);
      return;
    }
    const card = page.getByTestId("settings-feedback-mode");
    await expect(toggle).toBeEnabled();
    await expect(card).toContainText("School");
    await expect(card).toContainText(account.model);
    await expect(card).toContainText(it ? "5,50" : "5.50");
    await expect(card).toContainText("2027");
    await expect(card.getByRole("link")).toHaveAttribute("href", "https://openrouter.ai/settings/keys");
    await page.evaluate(() => window.dispatchEvent(new Event("offline")));
    await toggle.click();
    await expect(toggle).toBeChecked();
    await page.route("**/v1/runtime/settings", route => route.fulfill({ status: 503, json: {} }));
    await page.reload();
    await expect(toggle).toBeDisabled();
    await page.unroute("**/v1/runtime/settings");
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: settings }));
    await card.getByRole("button", { name: it ? "Controlla di nuovo" : "Check again" }).click();
    await expect(toggle).toBeChecked();
    await toggle.click();
    await expect(card.getByRole("alert")).toBeVisible();
    await expect(toggle).toBeChecked();
    await toggle.click();
    await expect(toggle).not.toBeChecked();
    await toggle.click();
    await expect(toggle).toBeChecked();
    await expect(card).toContainText("School");
    expect(writes).toEqual(["local", "tutor", "tutor", "local"].map((tutor_intent, i) => ({ tutor_intent, expected_revision: 4 + i })));
    blocked = true;
    await page.reload();
    await card.getByRole("button", { name: it ? "Controlla il limite" : "Review limit" }).click();
    await expect(page).toHaveURL(/runtime-setup#runtime-setup-cloud$/);
    await expect(page.getByRole("spinbutton").first()).toHaveValue("8");
    // No browser callback. Closing the window leaves a waiting attempt, never a successful login.
    await page.route("**/v1/runtime/cloud/openrouter/**", route => {
      const url = route.request().url();
      return route.fulfill({ json: url.endsWith("/sign-in")
        ? { attempt_id: "fixture", authorization_url: "https://example.invalid" }
        : { status: "waiting" } });
    });
    const connect = page.getByRole("button", { name: it ? "Collega OpenRouter" : "Connect OpenRouter" });
    await connect.click();
    const browser = page.getByRole("link", { name: it ? "Continua nel browser" : "Continue in your browser" });
    await expect(browser).toBeVisible();
    await expect(connect).toBeDisabled();
    await page.reload();
    await expect(browser).toHaveCount(0);
    await expect(connect).toBeEnabled();
    await expect(page.getByText(it ? /Accesso effettuato/ : /Signed in\./)).toHaveCount(0);
    await connect.click();
    await expect(browser).toBeVisible();
    expect(writes).toHaveLength(4);
  });
});
