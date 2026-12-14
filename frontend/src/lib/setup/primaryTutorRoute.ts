/** The first-journey route. Keep provider and model policy here so it can be changed
 * after the Tutor gate supplies an eligible model. The advanced form uses the same list. */
export const TUTOR_CLOUD_MODELS = [
  { id: "google/gemini-3.8-flash", label: "Tutor · Gemini 3.8 Flash (about 1¢/session)" },
  { id: "anthropic/claude-sonnet-5.5", label: "Tutor · Claude Sonnet 5.5 (about 3¢/session)" },
] as const;

export const PRIMARY_TUTOR_ROUTE = {
  providerChoice: "openrouter",
  model: TUTOR_CLOUD_MODELS[0].id,
  accessMode: "paid",
  baseUrl: "https://openrouter.ai/api/v1",
} as const;
