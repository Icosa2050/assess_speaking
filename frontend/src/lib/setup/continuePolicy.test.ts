import { describe, expect, it } from "vitest";

import { decideSetupContinue, type SetupContinueDecision } from "@/lib/setup/continuePolicy";
import type { AgeBand } from "@/lib/setup/ageGate";
import { isLocalTutorConnection } from "@/lib/setup/tutorCapabilities";
vi.mock("@/lib/setup/tutorCapabilities", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/setup/tutorCapabilities")>(), LOCAL_TUTOR_ENABLED: false,
}));

const ages = [
  { label: "unset", value: null },
  { label: "16_17", value: "16_17" },
  { label: "18_plus", value: "18_plus" },
] as const satisfies readonly { label: string; value: AgeBand | null }[];
const modes = [
  { label: "none", value: null },
  { label: "openrouter", value: "openrouter" },
  { label: "chatgpt_handoff", value: "chatgpt_handoff" },
] as const;
const connections = ["none", "local", "local_groq", "local_fallback", "pkce_free", "paid_or_key"] as const;
type Connection = typeof connections[number];
const settingsStates = ["loading", "loaded"] as const;
const cases = ages.flatMap((age) =>
  modes.flatMap((mode) =>
    connections.flatMap((connection) =>
      settingsStates.map((settings) => ({ age, mode, connection, settings })),
    ),
  ),
);

const expected = (age: AgeBand | null, connection: Connection, settings: "loading" | "loaded",
  gatePassed: boolean, connectIfNeeded: boolean): SetupContinueDecision => {
  const stay = (action: SetupContinueDecision["action"]): SetupContinueDecision => ({
    action, feedbackMode: null, route: null, signIn: action === "sign_in",
  });
  const go = (mode: SetupContinueDecision["feedbackMode"]): SetupContinueDecision => ({
    action: "navigate", feedbackMode: mode, route: "/session-setup", signIn: false,
  });
  if (!age) return stay("age_required");
  if (age === "under_16") return stay("under_16");
  const local = connection === "local" || connection === "local_groq" || connection === "local_fallback";
  if (age === "16_17" || local) return go("chatgpt_handoff");
  if (!connectIfNeeded) return go(null);
  if (settings === "loading") return stay("wait");
  if (connection === "paid_or_key" || connection === "pkce_free" && gatePassed) return go("openrouter");
  return gatePassed ? stay("sign_in") : go("chatgpt_handoff");
};

describe("Setup Continue decision matrix", () => {
  it("enumerates every requested cell", () => expect(cases).toHaveLength(108));

  it.each(cases)("$age.label / $mode.label / $connection / settings $settings", ({ age, mode, connection, settings }) => {
    const local = connection === "local" || connection === "local_groq" || connection === "local_fallback";
    for (const gatePassed of [false, true]) {
      const tutorReady = local || connection === "paid_or_key" || connection === "pkce_free" && gatePassed;
      const input = {
        ageBand: age.value,
        savedFeedbackMode: mode.value,
        activeConnectionIsLocal: local,
        asrProvider: connection === "local_groq" ? "groq" : "local",
        paidFallbackEnabled: connection === "local_fallback",
        cloudSettingsPending: settings === "loading",
        // Practice-only readiness never proves that an existing Tutor works.
        savedTutorReady: mode.value === "chatgpt_handoff" ? false : tutorReady,
        savedTutorPending: false,
        normalTutorReady: tutorReady,
        normalTutorPending: false,
        hasGatedFreeTutor: gatePassed,
        primaryConnected: connection === "pkce_free" && gatePassed && settings === "loaded",
        target: "/session-setup",
      } as const;
      for (const connectIfNeeded of [true, false]) {
        expect(decideSetupContinue({ ...input, connectIfNeeded })).toEqual(
          expected(age.value, connection, settings, gatePassed, connectIfNeeded),
        );
      }
    }
  });

  it("keeps a saved local connection on the practice path even if it is ready", () => {
    const input = {
      ageBand: "16_17", savedFeedbackMode: "chatgpt_handoff",
      activeConnectionIsLocal: true, asrProvider: "local", paidFallbackEnabled: false,
      cloudSettingsPending: false, savedTutorReady: false, savedTutorPending: false,
      normalTutorReady: false, normalTutorPending: true, hasGatedFreeTutor: false,
      primaryConnected: false, connectIfNeeded: true, target: "/session-setup",
    } as const;
    expect(decideSetupContinue(input).feedbackMode).toBe("chatgpt_handoff");
    expect(decideSetupContinue({ ...input, ageBand: "18_plus" }).feedbackMode).toBe("chatgpt_handoff");
    expect(decideSetupContinue({ ...input, normalTutorReady: true, normalTutorPending: false })).toEqual({
      action: "navigate", feedbackMode: "chatgpt_handoff", route: "/session-setup", signIn: false,
    });
  });

  it("routes a custom localhost Tutor to practice and keeps Ollama Cloud available for adults", () => {
    const base = {
      ageBand: "18_plus", savedFeedbackMode: null, asrProvider: "local", paidFallbackEnabled: false,
      cloudSettingsPending: false, savedTutorReady: true, savedTutorPending: false,
      normalTutorReady: true, normalTutorPending: false, hasGatedFreeTutor: false,
      primaryConnected: false, connectIfNeeded: true, target: "/session-setup",
    } as const;
    const customLocal = isLocalTutorConnection({ provider_choice: "openai_compatible", base_url: "http://127.0.0.1:8000/v1" });
    const ollamaCloud = isLocalTutorConnection({ provider_choice: "ollama_cloud", base_url: "https://ollama.com/api" });
    expect(customLocal).toBe(true);
    expect(ollamaCloud).toBe(false);
    expect(isLocalTutorConnection({ provider_choice: "openai_compatible", base_url: "http://localhost.:8000/v1" })).toBe(true);
    expect(isLocalTutorConnection({ provider_choice: "openai_compatible", base_url: "https://models.example.test/localhost/v1" })).toBe(false);
    expect(decideSetupContinue({ ...base, activeConnectionIsLocal: customLocal }).feedbackMode).toBe("chatgpt_handoff");
    expect(decideSetupContinue({ ...base, activeConnectionIsLocal: ollamaCloud }).feedbackMode).toBe("openrouter");
  });
});
