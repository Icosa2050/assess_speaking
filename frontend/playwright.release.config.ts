import { defineConfig } from "@playwright/test";
import { fixtureConfig } from "./tests/fixtureConfig";

export default defineConfig({
  ...fixtureConfig("default", 8840, 4200, "release"),
  testDir: "./tests/e2e",
  testMatch: ["onboardingViewportWebkit.spec.ts", "practiceRehearsalWebkit.spec.ts"],
});
