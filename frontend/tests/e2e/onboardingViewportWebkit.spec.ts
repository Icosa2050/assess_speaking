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

test("adult first-run explains why free Tutor sign-in is unavailable before the quality gate", async ({ page }) => {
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
  await expect(page.getByRole("alert").filter({ hasText: /No free Tutor model has passed the quality check yet/ })).toBeVisible();
  await expect(page.getByText("Other ways", { exact: true })).toBeVisible();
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
});
