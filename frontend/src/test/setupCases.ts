import { vi } from "vitest";
import type { SharingRoute } from "@/lib/api/types";
import type { AppStoreSeed } from "@/lib/state/appStore";
import { readyReadiness, readinessWith } from "./readinessFixtures";

const entries = {
  launch: "/runtime-setup",
  home: "/",
  task: "/session-setup",
  speak: "/speak",
  "practice review": "/review",
  "interrupted review": "/review",
  settings: "/settings",
  // Signed-in repair destination. ConnectionStatusPanel tests both links at their source.
  "key guidance": "/runtime-setup#runtime-setup-cloud",
};
const preferences = ["unset", "practice", "tutor"] as const;
const tutors = ["absent", "incomplete", "ready"] as const;
const languages = ["en", "it"] as const;

export const setupCases = languages.flatMap(language =>
  (Object.keys(entries) as (keyof typeof entries)[]).flatMap(entry =>
    preferences.flatMap(preference => tutors.map(tutor => ({ language, entry, preference, tutor }))),
  ),
);

export function setupFixture({ language, entry, preference, tutor }: typeof setupCases[number]) {
  window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
  const ready = tutor === "ready";
  const connected = tutor !== "absent";
  let intent = preference === "practice" ? "local" : preference;
  let revision = 7;
  const choices: unknown[] = [];
  let accept!: () => void;
  const accepted = new Promise<void>(resolve => { accept = resolve; });
  const model = "google/gemini-4-hydrogen";
  const base_url = "https://openrouter.ai/api/v1";
  const connection = {
    connection_id: "account", label: "Tutor", provider_key: "openrouter", provider_choice: "openrouter",
    provider_label: "OpenRouter", model, base_url, is_default: true, is_local: false,
    requires_api_key: true, has_api_key: true, secret_state: "present", last_test_status: "",
    last_tested_at: "", openrouter_http_referer: "", openrouter_app_title: "",
    provider_metadata: { auth: "openrouter-pkce" },
  };

  function readiness(local: boolean) {
    // A separate recording prerequisite sends even a ready account through Setup.
    const storageBlocked = entry === "speak" || entry === "task";
    const status = !local && ready ? readyReadiness : readinessWith("ai_tutor", "not_configured");
    const checks = status.checks.map(check => {
      if (local && check.key === "ai_tutor") {
        return { ...check, blocking: false, detail_args: { provider: "chatgpt_handoff" } };
      }
      if (storageBlocked && check.key === "storage") {
        return { ...check, state: "unavailable", reason: "storage_not_writable" };
      }
      return check;
    });
    const decision = local ? { reason: "practice_only", action: "use_tutor" }
      : ready ? { reason: "ready", action: "review_send" }
      : connected ? { reason: "access_missing", action: "choose_access" }
      : { reason: "connection_missing", action: "sign_in" };
    return { ready: !storageBlocked && (local || ready), checks, tutor_intent: intent,
      tutor: { ...decision, revision, can_request: !local && ready } };
  }

  const sharing: SharingRoute = {
    version: 1, available: ready, fingerprint: "a".repeat(64),
    audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model, connection_id: connected ? "account" : "",
      host: "openrouter.ai", local: false, mode: ready ? "paid" : "" },
    fallback: null,
  };
  const unexpectedRequests: string[] = [];
  vi.stubGlobal("fetch", async (input: string, init?: RequestInit) => {
    const url = new URL(input, "http://localhost");
    const method = init?.method ?? "GET";
    switch (method + " " + url.pathname) {
      case "GET /v1/readiness": {
        const mode = url.searchParams.get("feedback_mode");
        return Response.json(readiness(mode ? mode === "chatgpt_handoff" : intent === "local"));
      }
      case "PATCH /v1/runtime/preferences": {
        const choice = JSON.parse(String(init?.body));
        choices.push(choice);
        await accepted;
        if (choice.expected_revision !== revision) return new Response(null, { status: 409 });
        intent = choice.tutor_intent;
        return Response.json({ tutor_intent: intent, tutor_revision: ++revision, ui_locale: language, whisper_model: "large-v3-turbo" });
      }
      case "GET /v1/runtime":
        return Response.json({ configured: connected, provider: connected ? "openrouter" : "",
          model: connected ? model : "", base_url, requires_api_key: connected, has_api_key: connected });
      case "GET /v1/runtime/settings":
        return Response.json({ ui_locale: language, whisper_model: "large-v3-turbo", asr_provider: "local",
          tutor_intent: intent, tutor_revision: revision, active_connection_id: connected ? "account" : "",
          connections: connected ? [connection] : [] });
      case "GET /v1/runtime/cloud":
        return Response.json({
          settings: { version: 1, asr_provider: "local", asr_connection_id: "", asr_model: "whisper-large-v3",
            openrouter_modes: ready ? { account: "paid" } : {}, fallback_connection_id: "",
            paid_fallback_enabled: false, monthly_budget_usd: 5, max_output_tokens: 8192 },
          spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] },
        });
      case "GET /v1/runtime/whisper-models/large-v3-turbo":
        return Response.json({ model: "large-v3-turbo", cached: true, download: null });
      case "GET /v1/journal/status":
        return Response.json({ transaction: null, archived: [], completed: [] });
      case "GET /v1/history":
      case "GET /v1/diagnostics":
        return Response.json({ items: [] });
      case "GET /v1/history/take-1/resume-route":
      case "GET /v1/runtime/sharing":
      case "POST /v1/assessment-route":
        return Response.json(sharing);
      default:
        unexpectedRequests.push(method + " " + url.pathname);
        return new Response(null, { status: 404 });
    }
  });

  const handoff = entry === "practice review";
  const appState: AppStoreSeed = {
    preferences: preference === "unset" ? {} : {
      feedbackMode: preference === "practice" ? "chatgpt_handoff" : "openrouter",
    },
    draft: { speakerId: "learner", learningLanguage: language, cefrLevel: "B1", themeId: "travel",
      themeLabel: "Travel", promptId: "trip", promptText: "A trip", durationSec: 90 },
    ...(handoff || entry === "interrupted review" ? {
      review: { reportId: "take-1", transcript: "Saved transcript", payload: {
        report: { input: { provider: handoff ? "chatgpt_handoff" : "openrouter", expected_language: language },
          warnings: [handoff ? "llm_skipped_manual_handoff" : "llm_unavailable"] },
      } },
    } : {}),
  };
  return { choices, accept, unexpectedRequests, options: { appState, locale: language, initialEntries: [entries[entry]] } };
}
