import freeTutorModels from "../../../../app_core/free_tutor_models.json" with { type: "json" };

/** These paid models remain available in advanced settings. */
export const TUTOR_CLOUD_MODELS = [
  { id: "google/gemini-3.8-flash", label: "Tutor · Gemini 3.8 Flash (about 1¢/session)" },
  { id: "anthropic/claude-sonnet-5.5", label: "Tutor · Claude Sonnet 5.5 (about 3¢/session)" },
] as const;

/** The shared JSON allowlist is also read by the backend. Muse Ember is only a
 * partial candidate: it has NOT passed the Tutor quality and availability gate. */
export const FREE_TUTOR_MODELS = freeTutorModels;
export const HAS_GATED_FREE_TUTOR = (FREE_TUTOR_MODELS.gate_passed as string[]).includes(FREE_TUTOR_MODELS.default);

export const PRIMARY_TUTOR_ROUTE = {
  providerChoice: "openrouter",
  model: FREE_TUTOR_MODELS.default,
  accessMode: "free",
  baseUrl: "https://openrouter.ai/api/v1",
} as const;
