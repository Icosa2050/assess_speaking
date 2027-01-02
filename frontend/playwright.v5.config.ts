import { defineConfig } from "@playwright/test";
import { fixtureConfig, quote } from "./tests/fixtureConfig";

const lane = process.env.VOSTAVO_DEFAULT_CI_LANE;
if (lane && lane !== "v5-entry" && lane !== "v5-task") throw new Error("Unknown v5 CI lane: " + lane);
const fixture = fixtureConfig("default", 8824, 4194, lane || "v5");
// Keep both languages together. The two device retests alone took 47 seconds in CI.
const entry = /\bentry\.spec\.ts\b|@mic-retest/;
if (!Array.isArray(fixture.webServer)) throw new Error("Missing fixture servers");
const [backend, frontend] = fixture.webServer;
const builds = (lane === "v5-task" ? ["v5"] : ["public", "v5"]).map((name, index) => {
  const port = Number(new URL(frontend.url!).port) + index;
  const out = quote(`${fixture.metadata!.fixtureRoot}/${name}`);
  const vite = `${quote(process.execPath)} node_modules/vite/bin/vite.js`;
  const url = `http://127.0.0.1:${port}`;
  return {
    project: {
      name, use: { baseURL: url },
      ...(name === "public" ? { testIgnore: /task\.spec\.ts$/ }
        : lane === "v5-entry" ? { grep: entry } : lane === "v5-task" ? { grepInvert: entry } : {}),
    },
    server: { ...frontend, url, env: { ...frontend.env, VOSTAVO_INTERNAL_V5: name === "v5" ? "1" : "0" },
      command: `${vite} build --outDir ${out} && ${vite} preview --outDir ${out} --host 127.0.0.1 --port ${port} --strictPort` },
  };
});

export default defineConfig({
  ...fixture, testDir: "./tests/v5",
  // Before the split, 23 Chromium tests took 141 seconds in CI.
  globalTimeout: 280_000,
  projects: builds.map(build => build.project),
  webServer: [backend, ...builds.map(build => build.server)],
});
