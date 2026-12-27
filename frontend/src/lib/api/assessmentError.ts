import { ApiClientError } from "@/lib/api/client";
import type { createTranslator } from "@/lib/i18n";

type Translate = ReturnType<typeof createTranslator>;
type ServiceError = { code: string; detail?: string };

export const assessmentErrorDetail = (error: ServiceError | null | undefined, translate: Translate, provider = ""): string => {
  if (!error) return "";
  if (error.code === "review_limit") return translate("tutor_access.limit_blocked");
  if (error.code === "recording_too_short") return translate("speak.recording_too_short");
  if (error.code === "media_decode_error") return translate("speak.media_decode_error");
  if (error.code === "sharing_changed") return translate("sharing.changed");
  if (/OPENROUTER_API_KEY is not set/i.test(error.detail || "")) return translate("tutor_access.missing_key_recovery");
  if (/(?:Free feedback is busy|Free feedback has reached its limit)/i.test(error.detail || "")) {
    const seconds = /Try again in (\d+) seconds/i.exec(error.detail || "")?.[1];
    return seconds ? translate("primary_setup.free_retry_seconds", { seconds }) : translate("primary_setup.free_retry_later");
  }
  if (/(?:No free feedback endpoint|free feedback model is unavailable|feedback model is no longer free)/i.test(error.detail || "")) {
    return translate("primary_setup.free_unavailable");
  }
  if (error.code === "local_provider_not_running" ||
      (error.code === "runtime_error" || error.code === "unknown_error") &&
      /ollama|lmstudio|lm studio/i.test(provider) &&
      /(?:connection refused|failed to connect|not reachable|unreachable|no route to host)/i.test(error.detail || "")) {
    const name = /lmstudio|lm studio/i.test(provider) ? "LM Studio" : "Ollama";
    return translate("speak.local_tutor_not_running", { provider: name });
  }
  const code = /^[a-z_]{1,48}$/.test(error.code) ? error.code : "unknown_error";
  return translate("speak.service_error", { code });
};

export const assessmentRequestError = (error: unknown, translate: Translate, provider = ""): string =>
  error instanceof ApiClientError
    ? assessmentErrorDetail(error, translate, provider)
    : error instanceof TypeError
      ? translate("speak.network_error")
      : translate("speak.unexpected_error");
