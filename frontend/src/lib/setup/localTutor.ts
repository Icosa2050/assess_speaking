import type { createTranslator } from "@/lib/i18n";
import { HAS_GATED_FREE_TUTOR, PRIMARY_TUTOR_ROUTE } from "@/lib/setup/primaryTutorRoute";

type Translate = ReturnType<typeof createTranslator>;

/** The one tutor model the app, its hint text and README.md recommend. */
export const RECOMMENDED_LOCAL_TUTOR_MODEL = "qwen3.5:4b";
export const OLLAMA_PULL_COMMAND = `ollama pull ${RECOMMENDED_LOCAL_TUTOR_MODEL}`;
export const OLLAMA_DOWNLOAD_URL = "https://ollama.com/download";
export const LM_STUDIO_DOWNLOAD_URL = "https://lmstudio.ai/download";

const LOCAL_APP_NAMES: Record<string, string> = {
  ollama_local: "Ollama",
  lmstudio_local: "LM Studio",
};

/**
 * Provider-specific starting model. Local providers never get a cloud model id:
 * Ollama starts with the recommended model, LM Studio waits for detection.
 */
export const defaultModelForProvider = (providerChoice: string): string => {
  if (providerChoice === PRIMARY_TUTOR_ROUTE.providerChoice) return HAS_GATED_FREE_TUTOR ? PRIMARY_TUTOR_ROUTE.model : "";
  if (providerChoice === "ollama_local") return RECOMMENDED_LOCAL_TUTOR_MODEL;
  if (providerChoice === "groq") return "openai/gpt-oss-120b";
  return "";
};

export type ConnectionErrorKind = "not_running" | "timeout" | "model_missing" | "format_unsupported" | "unauthorized" | "denied" | "credit" | "busy" | "redirect" | "private_route" | "unknown";

export const classifyConnectionError = (detail: string): ConnectionErrorKind => {
  const text = String(detail || "");
  if (/OPENROUTER_API_KEY is not set/i.test(text)) return "unauthorized";
  if (/errno (61|111|113|8)\b|connection refused|econnrefused|failed to establish|no route to host|nodename nor servname|name or service not known|network error|openrouter could not be reached/i.test(text)) {
    return "not_running";
  }
  if (/timed out|timeout/i.test(text)) return "timeout";
  if (/aborterror|signal is aborted|aborted without reason|operation was aborted/i.test(text)) return "timeout";
  // A status code alone is not evidence: providers also answer 404 for routing
  // or policy problems (OpenRouter "No endpoints match ..."), which must keep
  // their own message instead of being turned into "load the model".
  if (/\bmodel\b[^\n]{0,120}?\b(not found|does not exist|is not loaded)\b|not found, try pulling|model_not_found/i.test(text)) {
    return "model_missing";
  }
  if (/http 403|forbidden|openrouter denied the request/i.test(text)) return "denied";
  if (/http 401|unauthori[sz]ed|invalid api key|incorrect api key|openrouter rejected the saved key/i.test(text)) return "unauthorized";
  if (/http 402|insufficient (credit|balance)|out of credit/i.test(text)) return "credit";
  if (text === "This model cannot return the format Tutor feedback needs. Choose another model or connection.") return "format_unsupported";
  if (/^HTTP 3\d\d: The server redirected the request\. Check the server address in Settings\.$/.test(text)) return "redirect";
  if (/^(?:No private \(zero-retention\) endpoint is available|The OpenRouter workspace guardrail blocks (?:some endpoints and no private \(zero-retention\) route remains|every endpoint))\b.* Choose another model in Vostavo, or check the OpenRouter guardrail: https:\/\/openrouter\.ai\/workspaces\/default\/guardrails$/.test(text)) return "private_route";
  if (text === "OpenRouter has reached its request limit. Try later or choose another connection.") return "busy";
  if (/http (429|503)|rate limit|usage limit reached|service (is )?busy/i.test(text)) return "busy";
  return "unknown";
};

/**
 * Plain-language guidance for a failed detection or connection test, or null
 * when the error is not recognised and the caller should show it as-is.
 */
export const describeConnectionError = ({
  detail,
  providerChoice,
  model,
  translate,
}: {
  detail: string;
  providerChoice: string;
  model?: string;
  translate: Translate;
}): string | null => {
  const kind = classifyConnectionError(detail);
  const localApp = LOCAL_APP_NAMES[providerChoice];
  const app =
    localApp ?? translate(`runtime_setup.provider_options.${providerChoice}.label`, { value: providerChoice });
  const modelName = String(model || "").trim();
  if (/OPENROUTER_API_KEY is not set/i.test(detail)) return translate("tutor_access.missing_key_recovery");
  switch (kind) {
    case "not_running":
      if (providerChoice === "lmstudio_local") return translate("runtime_setup.connection_errors.lmstudio_not_running");
      return localApp
        ? translate("runtime_setup.connection_errors.local_not_running", { app })
        : translate("runtime_setup.connection_errors.remote_unreachable", { app });
    case "timeout":
      return translate("runtime_setup.connection_errors.timeout", { app });
    case "model_missing":
      if (!modelName) return null;
      return providerChoice === "ollama_local"
        ? translate("runtime_setup.connection_errors.ollama_model_missing", {
            model: modelName,
          })
        : translate("runtime_setup.connection_errors.model_missing", { app, model: modelName });
    case "format_unsupported":
      return translate("runtime_setup.connection_errors.format_unsupported");
    case "unauthorized":
      return translate("runtime_setup.connection_errors.unauthorized", { app });
    case "denied":
      return translate("runtime_setup.connection_errors.denied", { app });
    case "credit":
      return translate("runtime_setup.connection_errors.credit", { app });
    case "busy":
      return translate("runtime_setup.connection_errors.busy", { app });
    case "redirect":
      return translate("runtime_setup.connection_errors.redirect");
    case "private_route":
      return translate("runtime_setup.connection_errors.private_route");
    default:
      return null;
  }
};
