import { defineConfig } from "@playwright/test";
import { fixtureConfig } from "./tests/fixtureConfig";
import { skipWebKitInCodexSandbox, webkitSandboxMessage } from "./tests/webkitSandbox";

const skipWebKit = skipWebKitInCodexSandbox();
if (skipWebKit) console.log(webkitSandboxMessage);

export default defineConfig({
  ...fixtureConfig("default", 8800, 4173),
  testDir: "./tests/e2e",
  testIgnore: ["**/cloudAccountPersistence.spec.ts", "**/cloudConnections.spec.ts", "**/providerLoginMethods.spec.ts", "**/runtimeSetupRecovery.spec.ts", "**/signinTutorJourney.spec.ts",
    "**/onboardingViewportWebkit.spec.ts", "**/practiceRehearsalWebkit.spec.ts",
    ...(skipWebKit ? ["**/*Webkit.spec.ts", "**/minimumReviewDuration.spec.ts"] : [])],
});
