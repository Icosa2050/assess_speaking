import type { Page } from "@playwright/test";

export const tutorReadinessUrl = "**/v1/readiness?feedback_mode=openrouter";

export const readyReadiness = {
  ready: true, tutor_intent: "tutor",
  tutor: { reason: "ready", action: "review_send", revision: 1, can_request: true },
  checks: ["speech_recognition", "ai_tutor", "media_decoder", "storage"].map((key) => ({
    key, state: "available", blocking: true, reason: "available", detail_args: {},
  })),
};

export const stubReadyReadiness = (page: Page) =>
  page.route(tutorReadinessUrl, (route) => route.fulfill({ json: readyReadiness }));

// Keep simulated accounts page-local. Other specs need a clean shared backend.
export async function stubLocalTutor(page: Page, fixture: string | {
  active_connection_id: string; whisper_model: string; ui_locale: string;
  connections: { connection_id: string; provider_key: string; model: string; base_url: string }[];
}) {
  const settings = typeof fixture === "string" ? {
    ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "local",
    connections: [{ connection_id: "local", provider_key: "ollama", provider_choice: "ollama_local",
      model: fixture, base_url: "http://127.0.0.1:11434/v1", label: "Local Tutor", is_default: true,
      is_local: true, requires_api_key: false, has_api_key: false, provider_metadata: {} }],
  } : fixture;
  const active = settings.connections.find(item => item.connection_id === settings.active_connection_id);
  if (!active) throw new Error("Missing local Tutor fixture account");
  const { connection_id, provider_key: provider, model, base_url } = active;
  const sharing = {
    version: 1, available: true, fingerprint: "a".repeat(64), destination_fingerprint: "b".repeat(64),
    tutor: readyReadiness.tutor,
    audio: { provider: "local", model: settings.whisper_model, connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider, model, connection_id, host: new URL(base_url).hostname, local: true, mode: "" },
    fallback: null,
  };
  await page.route("**/v1/runtime", route => route.fulfill({ json: {
    configured: true, provider, model, base_url, requires_api_key: false, has_api_key: false,
  } }));
  await page.route("**/v1/runtime/settings", route => route.fulfill({ json: { ...settings, tutor_intent: "tutor", tutor_revision: 1 } }));
  await page.route("**/v1/assessment-route", route => route.fulfill({ json: sharing }));
  await page.route("**/v1/runtime/sharing", route => route.fulfill({ json: sharing }));
}
