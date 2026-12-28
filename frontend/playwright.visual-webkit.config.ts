import { defineConfig } from "@playwright/test";
import { fixtureConfig } from "./tests/fixtureConfig";
import { skipWebKitInCodexSandbox, webkitSandboxMessage } from "./tests/webkitSandbox";

const skipWebKit = skipWebKitInCodexSandbox();
if (skipWebKit) console.log(webkitSandboxMessage);

function webKitConfig() {
  const config = fixtureConfig("default", 8800, 4173, "visual-webkit");
  return defineConfig({
    ...config,
    testDir: "./tests/e2e",
    testMatch: "visualRefreshSmoke.spec.ts",
    use: { ...config.use, browserName: "webkit", launchOptions: {} },
    projects: [{ name: "webkit", use: { browserName: "webkit", launchOptions: {} } }],
  });
}

export default skipWebKit ? defineConfig({
  testDir: "./tests",
  testMatch: "webkitSandboxSkip.spec.ts",
  projects: [{ name: "sandbox-skip", use: { browserName: "chromium" } }],
  reporter: "list",
}) : webKitConfig();
