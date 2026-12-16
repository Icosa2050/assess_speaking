import { defineConfig } from "@playwright/test";
import { fixtureConfig } from "./tests/fixtureConfig";
import { skipWebKitInCodexSandbox, webkitSandboxMessage } from "./tests/webkitSandbox";

const config = fixtureConfig("default", 8800, 4173);
const skipWebKit = skipWebKitInCodexSandbox();
if (skipWebKit) console.log(webkitSandboxMessage);

export default defineConfig({
  ...config,
  testDir: skipWebKit ? "./tests" : "./tests/e2e",
  testMatch: skipWebKit ? "webkitSandboxSkip.spec.ts" : "visualRefreshSmoke.spec.ts",
  use: { ...config.use, browserName: skipWebKit ? "chromium" : "webkit", launchOptions: {} },
  projects: skipWebKit ? [{ name: "sandbox-skip", use: { browserName: "chromium" } }] : [{ name: "webkit", use: { browserName: "webkit", launchOptions: {} } }],
  webServer: skipWebKit ? [] : config.webServer,
});
