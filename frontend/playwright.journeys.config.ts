import { defineConfig } from "@playwright/test";
import { fixtureConfig } from "./tests/fixtureConfig";
import { skipWebKitInCodexSandbox, webkitSandboxMessage } from "./tests/webkitSandbox";

const skipWebKit = skipWebKitInCodexSandbox();
if (skipWebKit) console.log(webkitSandboxMessage);

export default defineConfig({
  ...fixtureConfig("journeys", 8814, 4177),
  testDir: "./tests/journeys", timeout: 360_000, expect: { timeout: 15_000 },
  testIgnore: skipWebKit ? ["**/*Webkit.spec.ts", "**/webkitPractice.spec.ts"] : [],
});
