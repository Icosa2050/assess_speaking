import { defineConfig } from "@playwright/test";
import { fixtureConfig } from "./tests/fixtureConfig";
import { skipWebKitInCodexSandbox, webkitSandboxMessage } from "./tests/webkitSandbox";

const skipWebKit = skipWebKitInCodexSandbox();
if (skipWebKit) console.log(webkitSandboxMessage);
const ciLane = process.env.VOSTAVO_DEFAULT_CI_LANE;
if (ciLane && ciLane !== "default-core" && ciLane !== "default-visual") {
  throw new Error(`Unknown default CI lane: ${ciLane}`);
}

export default defineConfig({
  ...fixtureConfig("default", 8800, 4173, ciLane || "default"),
  testDir: "./tests/e2e",
  ...(ciLane === "default-visual" ? { testMatch: "visualRefreshSmoke.spec.ts" } : {}),
  testIgnore: ["**/cloudAccountPersistence.spec.ts", "**/cloudConnections.spec.ts", "**/providerLoginMethods.spec.ts", "**/runtimeSetupRecovery.spec.ts", "**/signinTutorJourney.spec.ts",
    "**/onboardingViewportWebkit.spec.ts", "**/practiceRehearsalWebkit.spec.ts",
    ...(ciLane === "default-core" ? ["**/visualRefreshSmoke.spec.ts"] : []),
    ...(skipWebKit ? ["**/*Webkit.spec.ts", "**/minimumReviewDuration.spec.ts"] : [])],
});
