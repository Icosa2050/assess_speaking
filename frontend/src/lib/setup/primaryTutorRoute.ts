import freeTutorModels from "../../../../app_core/free_tutor_models.json" with { type: "json" };

/** This model passed English and Italian Tutor quality gates. */
export const PAID_TUTOR_MODEL = "google/gemini-4-hydrogen";
export const HYDROGEN_GLOBAL_BASE_URL = "https://openrouter.ai/api/v1";
// Current text prices reserve up to about 21 US cents for a 20-minute fast-speech import.
// Measured 1 Jan 2027: 3.7–7.9 US cents across English and Italian feedback.
export const HYDROGEN_ESTIMATED_COST_CENTS = "4–8";
export const HYDROGEN_UPPER_COST_CENTS = "21";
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
