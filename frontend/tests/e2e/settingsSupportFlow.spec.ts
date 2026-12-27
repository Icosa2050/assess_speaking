import { expect, test } from "../fixtures";

test.describe("settings support flow", () => {
  test("large third-party notices stay bounded, scrollable and keyboard accessible", async ({ page }, testInfo) => {
    const notices = "VOSTAVO THIRD-PARTY NOTICES\n--prefix=" + "a".repeat(30_000) + "\n" + "Library notice\n".repeat(300_000);
    await page.route("**/THIRD_PARTY_NOTICES.txt", route => route.fulfill({ contentType: "text/plain", body: notices }));
    await page.setViewportSize({ width: 1100, height: 760 });
    await page.goto("/settings");
    await page.getByRole("link", { name: "Third-party licenses" }).click();
    const firstPage = page.getByRole("region", { name: /^Third-party licenses: Page 1 of / });
    await expect(firstPage).toBeVisible();
    await firstPage.focus();
    await expect(firstPage).toBeFocused();
    expect(await firstPage.evaluate(element => element.textContent?.length)).toBeLessThanOrEqual(24_000);
    expect(await firstPage.evaluate(element => element.scrollHeight > element.clientHeight)).toBe(true);
    expect(await firstPage.evaluate(element => element.scrollWidth <= element.clientWidth + 1)).toBe(true);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1)).toBe(true);
    await page.screenshot({ path: testInfo.outputPath("licenses-after.png") });
    await firstPage.evaluate(element => { element.scrollTop = 100; });
    await page.getByRole("button", { name: "Next page" }).click();
    const secondPage = page.getByRole("region", { name: /^Third-party licenses: Page 2 of / });
    await expect(secondPage).toBeVisible();
    expect(await secondPage.evaluate(element => element.scrollTop)).toBe(0);
    await expect(page.getByRole("button", { name: "Previous page" })).toBeEnabled();
    await expect(page.getByRole("button", { name: "Choose a backup ZIP" })).toBeVisible();
    await expect(page.locator("#journal-restore")).toHaveAttribute("aria-hidden", "true");
  });

  test("preferences save without a provider connection", async ({ page }) => {
    const backend = process.env.VOSTAVO_FIXTURE_BACKEND_URL;
    await page.route("**/v1/runtime/settings", route => route.fulfill({ json: {
      ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "", connections: [],
    } }));
    try {
      await page.goto("/settings");
      await expect(page.getByTestId("settings.connection_id")).toHaveValue("");
      const save = page.getByTestId("settings.save_preferences");
      await expect(save).toBeEnabled();
      await page.getByTestId("settings.ui_locale").selectOption("fr");
      await expect(page.getByTestId("settings.whisper_model")).toContainText("large-v3-turbo");
      await expect(page.getByRole("combobox", { name: "Whisper model" })).toHaveCount(0);
      // Read the shared backend directly, bypassing the page's empty account fixture.
      const before = await page.request.get(`${backend}/v1/runtime/settings`);
      expect(before.ok()).toBeTruthy();
      const { tutor_intent, tutor_revision } = await before.json();
      const saved = page.waitForResponse(response => new URL(response.url()).pathname === "/v1/runtime/preferences" && response.request().method() === "PATCH");
      await save.click();
      const response = await saved;
      expect(response.ok()).toBeTruthy();
      expect(response.request().postDataJSON()).toEqual({ ui_locale: "fr" });
      expect(await response.json()).toStrictEqual({ ui_locale: "fr", whisper_model: "large-v3-turbo", tutor_intent, tutor_revision });
    } finally {
      expect((await page.request.patch(`${backend}/v1/runtime/preferences`, {
        data: { ui_locale: "en" },
      })).ok()).toBeTruthy();
    }
  });

  test("settings runs support actions against the local guest backend", async ({ page }) => {
    let supportBundleRequest: unknown = null;
    await page.route("**/v1/support-bundles", async (route) => {
      supportBundleRequest = route.request().postDataJSON();
      await route.fulfill({
        contentType: "application/json",
        json: {
          bundle_id: "bundle-runtime-health",
          filename: "support-runtime-health.zip",
          size_bytes: 128,
          expires_at: "2026-05-01T12:00:00Z",
        },
      });
    });
    await page.route("**/v1/support-bundles/bundle-runtime-health", async (route) => {
      await route.fulfill({
        body: "bundle",
        contentType: "application/zip",
      });
    });

    await page.goto("/");
    await page.getByTestId("home.open_settings").click();

    await expect(page.getByRole("heading", { name: "Settings" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "About Vostavo" })).toBeVisible();
    await expect(page.getByText("Version 0.1.0")).toBeVisible();
    await expect(page.getByText(/For provider processing, audio leaves the device only when you choose cloud transcription/)).toBeVisible();
    const licenses = page.getByRole("link", { name: "Third-party licenses" });
    await expect(licenses).toHaveAttribute("href", "/THIRD_PARTY_NOTICES.txt");
    const noticeResponse = await page.request.get("/THIRD_PARTY_NOTICES.txt");
    expect(noticeResponse.ok()).toBeTruthy();
    expect(await noticeResponse.text()).toContain("THIRD-PARTY NOTICES");
    await licenses.click();
    await expect(licenses).toHaveAttribute("aria-expanded", "true");
    await expect(page.locator("#settings-license-text pre")).toContainText("VOSTAVO THIRD-PARTY NOTICES");
    await expect
      .poll(() => page.evaluate(() => window.history.state?.usr?.from ?? null))
      .toBe("home");

    await page.getByTestId("settings.support_refresh_storage").click();
    await expect(page.getByTestId("settings.storage_row").first()).toBeVisible();

    await page.getByTestId("settings.support_cleanup_preview").click();
    await expect(page.getByText(/Files that can be removed:/)).toBeVisible();

    await page.getByTestId("settings.support_bundle_include_runtime_health").check();
    const downloadPromise = page.waitForEvent("download");
    await page.getByTestId("settings.support_create_bundle").click();
    const download = await downloadPromise;

    expect(download.suggestedFilename()).toMatch(/\.zip$/);
    expect(supportBundleRequest).toMatchObject({
      include_runtime_health: true,
    });

    await page.getByTestId("settings.open_setup").click();
    await expect(page).toHaveURL(/\/runtime-setup#runtime-setup-connection$/);
    await expect(page.getByTestId("runtime_connection.provider")).toBeVisible();
    await expect
      .poll(() => page.evaluate(() => window.history.state?.usr?.from ?? null))
      .toBe("home");

    await page.getByTestId("home.open_history").click();
    await expect(page).toHaveURL(/\/history$/);
    await page.getByTestId("home.open_settings").click();
    await expect(page).toHaveURL(/\/settings$/);
    const historyBeforeSkip = await page.evaluate(() => ({
      length: window.history.length,
      from: window.history.state?.usr?.from ?? null,
    }));
    expect(historyBeforeSkip.from).toBe("history");

    const skip = page.locator('a[href="#main-content"]');
    await skip.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("main")).toBeFocused();
    await expect(page).toHaveURL(/\/settings$/);
    expect(await page.evaluate(() => ({
      length: window.history.length,
      from: window.history.state?.usr?.from ?? null,
    }))).toEqual(historyBeforeSkip);

    await page.getByTestId("settings.return").click();
    await expect(page).toHaveURL(/\/history$/);
  });
});
