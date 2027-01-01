export const safeSubmissionBody = (request: Record<string, unknown>): Record<string, unknown> =>
  Object.fromEntries(Object.entries(request).filter(([key]) =>
    !["llm_base_url", "llm_api_key", "openrouter_http_referer", "openrouter_app_title"].includes(key)));
