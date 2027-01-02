import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";

import { createTranslator } from "@/lib/i18n";
import { SUPPORTED_UI_LOCALES } from "@/lib/state/sessionDraft";

import {
  classifyConnectionError,
  defaultModelForProvider,
  describeConnectionError,
  OLLAMA_PULL_COMMAND,
  RECOMMENDED_LOCAL_TUTOR_MODEL,
} from "./localTutor";

const translate = createTranslator("en");

describe("localTutor", () => {
  it("never gives a local provider a cloud model id", () => {
    expect(defaultModelForProvider("ollama_local")).toBe(RECOMMENDED_LOCAL_TUTOR_MODEL);
    expect(defaultModelForProvider("lmstudio_local")).toBe("");
    expect(defaultModelForProvider("openai_compatible")).toBe("");
    expect(OLLAMA_PULL_COMMAND).toBe(`ollama pull ${RECOMMENDED_LOCAL_TUTOR_MODEL}`);
  });

  it.each([
    ["Network error: [Errno 61] Connection refused", "not_running"],
    ["Network error: [Errno 111] Connection refused", "not_running"],
    ["Request timed out after 1.5s", "timeout"],
    ['HTTP 404: {"error":"model \'qwen3.5:4b\' not found"}', "model_missing"],
    ["HTTP 404: The model `gpt-x` does not exist or you do not have access to it.", "model_missing"],
    ['HTTP 404: {"error":{"code":"model_not_found"}}', "model_missing"],
    ["Requested model missing-model is not loaded in LM Studio.", "model_missing"],
    ["HTTP 404: No endpoints match your zero-data-retention policy", "unknown"],
    ["HTTP 404", "unknown"],
    ["HTTP 404: The requested path does not exist", "unknown"],
    ["HTTP 401: Unauthorized", "unauthorized"],
    ["HTTP 403: Forbidden", "denied"],
    ["HTTP 402: Payment required", "credit"],
    ["HTTP 429: Too many requests", "busy"],
    ["HTTP 307: The server redirected the request. Check the server address in Settings.", "redirect"],
    ["OpenRouter has reached its request limit. Try later or choose another connection.", "busy"],
    ["This model cannot return the format Tutor feedback needs. Choose another model or connection.", "format_unsupported"],
    ["HTTP 503: Service unavailable", "busy"],
    ["Groq usage limit reached. Wait and retry.", "busy"],
    ["HTTP 502: Request rejected for a policy reason", "unknown"],
    ["OpenRouter could not be reached. Check the connection and try again.", "not_running"],
    ["OpenRouter rejected the saved key. Reconnect the account.", "unauthorized"],
    ["OpenRouter denied the request. Check the account or choose another connection.", "denied"],
    ["No private (zero-retention) endpoint is available under the paid privacy policy for vendor/model. Choose another model in Vostavo, or check the OpenRouter guardrail: https://openrouter.ai/workspaces/default/guardrails", "private_route"],
    ["Enter a model name or use a provider that exposes models in the health check.", "unknown"],
  ])("classifies %s as %s", (detail, kind) => {
    expect(classifyConnectionError(detail)).toBe(kind);
  });

  it("turns a refused local connection into plain guidance", () => {
    expect(describeConnectionError({
      detail: "Network error: [Errno 61] Connection refused",
      providerChoice: "ollama_local",
      translate,
    })).toBe("Ollama is not running. Open the Ollama app, then try again.");
    expect(describeConnectionError({
      detail: "Network error: [Errno 61] Connection refused",
      providerChoice: "lmstudio_local",
      translate,
    })).toMatch(/^The LM Studio server is not running/);
  });

  it.each(["en", "it"] as const)("translates paid connection failures instead of showing backend English (%s)", locale => {
    const t = createTranslator(locale);
    for (const [detail, expected] of [
      ["Request timed out after 10.0s", "timeout"],
      ["OpenRouter could not be reached. Check the connection and try again.", "remote_unreachable"],
      ["OpenRouter rejected the saved key. Reconnect the account.", "unauthorized"],
      ["OpenRouter denied the request. Check the account or choose another connection.", "denied"],
      ["HTTP 402: Payment required", "credit"],
      ["HTTP 429: Too many requests", "busy"],
      ["OpenRouter has reached its request limit. Try later or choose another connection.", "busy"],
    ] as const) {
      expect(describeConnectionError({ detail, providerChoice: "openrouter", translate: t }))
        .toBe(t(`runtime_setup.connection_errors.${expected}`, { app: "OpenRouter" }));
    }
  });

  it.each(["en", "it"] as const)("explains an OpenRouter private-route refusal without showing its raw message (%s)", locale => {
    const t = createTranslator(locale);
    const detail = "The OpenRouter workspace guardrail blocks every endpoint for vendor/model. Choose another model in Vostavo, or check the OpenRouter guardrail: https://openrouter.ai/workspaces/default/guardrails";
    expect(describeConnectionError({ detail, providerChoice: "openrouter", translate: t }))
      .toBe(t("runtime_setup.connection_errors.private_route"));
    expect(classifyConnectionError("HTTP 404: No endpoints match some unrelated rule")).toBe("unknown");
  });

  it("keeps the format refusal aligned with the backend and translates it in every language", () => {
    const detail = "This model cannot return the format Tutor feedback needs. Choose another model or connection.";
    expect(readFileSync("../assessment_runtime/llm_client.py", "utf8")).toContain(detail);
    for (const locale of SUPPORTED_UI_LOCALES) {
      const t = createTranslator(locale);
      expect(describeConnectionError({ detail, providerChoice: "openrouter", translate: t }))
        .toBe(t("runtime_setup.connection_errors.format_unsupported"));
    }
    expect(classifyConnectionError(`${detail} Unexpected provider text`)).toBe("unknown");
  });

  it("translates only the fixed redirect refusal in every language", () => {
    const detail = "HTTP 307: The server redirected the request. Check the server address in Settings.";
    for (const locale of SUPPORTED_UI_LOCALES) {
      expect(describeConnectionError({ detail, providerChoice: "openrouter", translate: createTranslator(locale) }))
        .toBe(createTranslator(locale)("runtime_setup.connection_errors.redirect"));
    }
    expect(classifyConnectionError(`${detail} Untrusted provider text`)).toBe("unknown");
  });

  it("points to the in-app download when Ollama lacks the model", () => {
    expect(describeConnectionError({
      detail: "HTTP 404: model 'llama3' not found, try pulling it first",
      providerChoice: "ollama_local",
      model: "llama3",
      translate,
    })).toBe("Ollama does not have llama3 yet. Download the recommended model here or choose a model already installed.");
  });
  it.each(["en", "it"] as const)("translates quota and unloaded-model guidance in %s", locale => {
    const t = createTranslator(locale);
    expect(describeConnectionError({
      detail: "Groq usage limit reached. Wait and retry.", providerChoice: "groq", translate: t,
    })).toBe(t("runtime_setup.connection_errors.busy", {
      app: t("runtime_setup.provider_options.groq.label"),
    }));
    expect(describeConnectionError({
      detail: "Requested model missing-model is not loaded in LM Studio.",
      providerChoice: "lmstudio_local", model: "missing-model", translate: t,
    })).toBe(t("runtime_setup.connection_errors.model_missing", { app: "LM Studio", model: "missing-model" }));
  });
  it.each(["en", "it"] as const)("shows model-download help for the sanitized Ollama 404 in %s", locale => {
    const t = createTranslator(locale);
    expect(describeConnectionError({
      detail: "HTTP 404: The model was not found.", providerChoice: "ollama_local",
      model: "llama3", translate: t,
    })).toBe(t("runtime_setup.connection_errors.ollama_model_missing", { model: "llama3" }));
  });

  it("keeps a provider's non-model 404 instead of blaming the model", () => {
    expect(describeConnectionError({
      detail: "HTTP 404: No endpoints match your zero-data-retention policy",
      providerChoice: "openrouter",
      model: "openai/gpt-oss-120b",
      translate,
    })).toBeNull();
  });

  it("leaves unrecognised errors to the caller", () => {
    expect(describeConnectionError({ detail: "Something odd", providerChoice: "ollama_local", translate })).toBeNull();
  });

  it.each(["en", "it"] as const)("offers key entry for a missing OpenRouter key (%s)", locale => {
    const message = describeConnectionError({detail:"OPENROUTER_API_KEY is not set", providerChoice:"openrouter",
      translate:createTranslator(locale)});
    expect(message).toContain(locale === "en" ? "Enter one in Setup" : "Inseriscila in Configurazione");
    expect(message).not.toContain("OPENROUTER_API_KEY");
  });

  it("translates the guidance in every supported language", () => {
    for (const locale of SUPPORTED_UI_LOCALES) {
      const message = describeConnectionError({
        detail: "Connection refused",
        providerChoice: "ollama_local",
        translate: createTranslator(locale),
      });
      expect(message).toContain("Ollama");
      expect(message).not.toContain("{app}");
    }
  });
});
