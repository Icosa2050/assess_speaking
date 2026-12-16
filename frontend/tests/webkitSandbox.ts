export const webkitSandboxMessage = "Skipping WebKit: Codex sandbox on macOS blocks WebKit launch (openai/codex#30043). Run outside the sandbox or rely on CI.";

export function skipWebKitInCodexSandbox(platform: string = process.platform, env: NodeJS.ProcessEnv = process.env): boolean {
  return platform === "darwin" && env.CODEX_SANDBOX === "seatbelt" && !env.CI && !env.GITHUB_ACTIONS && env.VOSTAVO_FORCE_WEBKIT !== "1";
}
