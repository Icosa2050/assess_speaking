import { describe, expect, it } from "vitest";
import { skipWebKitInCodexSandbox } from "../../tests/webkitSandbox";

describe("WebKit sandbox selection", () => {
  const sandbox = { CODEX_SANDBOX: "seatbelt" };

  it("excludes WebKit only in the macOS Codex sandbox", () => {
    expect(skipWebKitInCodexSandbox("darwin", sandbox)).toBe(true);
    expect(skipWebKitInCodexSandbox("linux", sandbox)).toBe(false);
    expect(skipWebKitInCodexSandbox("darwin", {})).toBe(false);
    expect(skipWebKitInCodexSandbox("darwin", { CODEX_SANDBOX_NETWORK_DISABLED: "1" })).toBe(false);
  });

  it("keeps WebKit in CI and with the explicit override", () => {
    expect(skipWebKitInCodexSandbox("darwin", { ...sandbox, CI: "true" })).toBe(false);
    expect(skipWebKitInCodexSandbox("darwin", { ...sandbox, GITHUB_ACTIONS: "true" })).toBe(false);
    expect(skipWebKitInCodexSandbox("darwin", { ...sandbox, VOSTAVO_FORCE_WEBKIT: "1" })).toBe(false);
  });
});
