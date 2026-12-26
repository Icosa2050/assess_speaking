import { describe, expect, it } from "vitest";

import { createTranslator } from "@/lib/i18n";
import { assessmentErrorDetail } from "./assessmentError";

describe("assessment error guidance", () => {
  const translate = createTranslator("en");

  it("maps generic Ollama connection refusal without exposing errno", () => {
    const message = assessmentErrorDetail(
      { code: "runtime_error", detail: "[Errno 61] Connection refused" }, translate, "ollama_local",
    );
    expect(message).toContain("Open Ollama, then Resume");
    expect(message).not.toContain("Errno");
  });

  it("does not hide a specific Whisper error behind Ollama guidance", () => {
    const message = assessmentErrorDetail(
      { code: "missing_whisper_model", detail: "Whisper download failed: Network is unreachable" },
      translate, "ollama_local",
    );
    expect(message).toContain("missing_whisper_model");
    expect(message).not.toContain("Open Ollama");
    expect(message).not.toContain("unreachable");
  });

  it("gives a concrete free-tier retry time and a way to change route", () => {
    const message = assessmentErrorDetail(
      { code: "runtime_error", detail: "Free feedback is busy. Try again in 60 seconds or choose Other ways." },
      translate, "openrouter",
    );
    expect(message).toContain("60 seconds");
    expect(message).toContain("Other ways");
  });

  it.each(["en", "it"] as const)("turns a missing OpenRouter key into key-entry or sign-in guidance (%s)", locale => {
    const message = assessmentErrorDetail(
      { code: "runtime_error", detail: "OPENROUTER_API_KEY is not set" }, createTranslator(locale), "openrouter",
    );
    expect(message).toContain(locale === "en" ? "Enter one in Setup" : "Inseriscila in Configurazione");
    expect(message).toContain(locale === "en" ? "reconnect your account" : "ricollega l’account");
    expect(message).not.toContain("OPENROUTER_API_KEY");
  });
});
