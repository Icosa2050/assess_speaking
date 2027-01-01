import freeTutorModels from "../../../../app_core/free_tutor_models.json" with { type: "json" };

/** This model passed English and Italian Tutor quality gates. */
export const PAID_TUTOR_MODEL = "google/gemini-4-hydrogen";
export const HYDROGEN_GLOBAL_BASE_URL = "https://openrouter.ai/api/v1";
// Measured requests cost 5.2–6.3 cents; a 16,384-token response can reserve roughly 15 cents for similar prompts.
export const HYDROGEN_ESTIMATED_COST_CENTS = "5–7";
export const HYDROGEN_UPPER_COST_CENTS = "15";
export const TUTOR_CLOUD_MODELS = [
  { id: PAID_TUTOR_MODEL, label: "Tutor · Gemini 4 Hydrogen (English and Italian)" },
] as const;

/** The shared JSON allowlist is also read by the backend. Muse Ember is only a
 * partial candidate: it has NOT passed the Tutor quality and availability gate. */
export const FREE_TUTOR_MODELS = freeTutorModels;
export const GATED_FREE_TUTOR_MODEL = (FREE_TUTOR_MODELS.gate_passed as string[])[0] || "";
export const HAS_GATED_FREE_TUTOR = Boolean(GATED_FREE_TUTOR_MODEL);

export const PRIMARY_TUTOR_ROUTE = {
  providerChoice: "openrouter",
  model: GATED_FREE_TUTOR_MODEL,
  accessMode: "free",
  baseUrl: HYDROGEN_GLOBAL_BASE_URL,
} as const;
