import { defineConfig } from "@playwright/test";
import { fixtureConfig, quote } from "./tests/fixtureConfig";

const fixture = fixtureConfig("default", 8824, 4194, "v5");
if (!Array.isArray(fixture.webServer)) throw new Error("Missing fixture servers");
const [backend, frontend] = fixture.webServer;
const builds = ["public", "v5"].map((name, index) => {
  const port = Number(new URL(frontend.url!).port) + index;
  const out = quote(`${fixture.metadata!.fixtureRoot}/${name}`);
  const vite = `${quote(process.execPath)} node_modules/vite/bin/vite.js`;
  const url = `http://127.0.0.1:${port}`;
  return {
    project: { name, testIgnore: name === "public" ? /task\.spec\.ts$/ : [], use: { baseURL: url } },
    server: { ...frontend, url, env: { ...frontend.env, VOSTAVO_INTERNAL_V5: name === "v5" ? "1" : "0" },
      command: `${vite} build --outDir ${out} && ${vite} preview --outDir ${out} --host 127.0.0.1 --port ${port} --strictPort` },
  };
});

export default defineConfig({
  ...fixture, testDir: "./tests/v5",
  // The 23 Chromium tests took 141 seconds in CI.
  globalTimeout: 280_000,
  projects: builds.map(build => build.project),
  webServer: [backend, ...builds.map(build => build.server)],
});
