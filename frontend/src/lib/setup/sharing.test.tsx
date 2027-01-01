import "@testing-library/jest-dom/vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { MemoryRouter } from "react-router-dom";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { CloudConsentDetails, SharingSummary, cloudConsentKey, rememberCloudConsent, rememberedCloudConsent, requiresCloudConsent, requiresFreshTutorConsent, tutorMayBillFromReceipt } from "./sharing";
import type { SharingRoute } from "@/lib/api/types";
import { safeSubmissionBody } from "./submissionReceipt";

const billingRoutes = JSON.parse(readFileSync(resolve(process.cwd(), "../tests/fixtures/tutor_billing_routes.json"), "utf8")) as
  { provider: string; model: string; host: string; local: boolean; billable: boolean }[];

describe("cloud consent route", () => {
  it.each([
    [{ provider: "openrouter", llm_model: "vendor/paid", cloud_feedback_consent: true }, true],
    [{ provider: "openrouter", llm_model: "vendor/free:free", cloud_feedback_consent: true }, undefined],
    [{ provider: "openrouter", llm_model: "vendor/free:free", cloud_feedback_consent: false }, false],
    [{ provider: "groq", llm_model: "vendor/paid", cloud_feedback_consent: true }, true],
    [{ provider: "xai", llm_model: "vendor/paid", cloud_feedback_consent: true }, true],
    [{ provider: "openai_compatible", llm_model: "vendor/local", llm_base_url: "http://127.0.0.1:1234/v1", cloud_feedback_consent: false }, false],
    [{ provider: "openai_compatible", llm_model: "vendor/remote", llm_base_url: "https://school.example/v1", cloud_feedback_consent: true }, undefined],
    [{ provider: "chatgpt_handoff", cloud_feedback_consent: false }, false],
    [{ provider: "chatgpt", llm_model: "gpt-test", cloud_feedback_consent: true }, undefined],
    [{ provider: "ollama", llm_model: "cloud-test", llm_base_url: "https://ollama.com", cloud_feedback_consent: true }, undefined],
    [{ cloud_feedback_consent: true }, undefined],
  ] as const)("derives saved-job billing only when the frozen request proves it (%j)", (request, expected) => {
    const stored = safeSubmissionBody(request);
    expect(stored).not.toHaveProperty("llm_base_url");
    expect(tutorMayBillFromReceipt(JSON.stringify(stored))).toBe(expected);
  });
  it.each(["openai_compatible", "ollama", "lmstudio"])("keeps %s locality unknown when the receipt loses its address", provider => {
    for (const baseUrl of ["http://127.0.0.1:1234/v1", "https://school.example/v1", ""]) {
      const body = { provider, llm_model: "vendor/paid", llm_base_url: baseUrl, cloud_feedback_consent: true };
      const stored = safeSubmissionBody(body);
      expect(tutorMayBillFromReceipt(JSON.stringify(stored)), `${provider} at ${baseUrl}`).toBeUndefined();
      expect(tutorMayBillFromReceipt(JSON.stringify(body))).toBe(baseUrl ? baseUrl.startsWith("http://127.") ? undefined : true : undefined);
      expect(tutorMayBillFromReceipt(JSON.stringify({ ...stored, cloud_feedback_consent: false }))).toBe(false);
    }
  });
  it("never stores a billed yes but remembers a plan yes", () => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "y".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" },
      fallback: null };
    window.localStorage.removeItem(cloudConsentKey(route));
    rememberCloudConsent(route);
    expect(window.localStorage.getItem(cloudConsentKey(route))).toBeNull();
    window.localStorage.setItem(cloudConsentKey(route), "yes");
    expect(rememberedCloudConsent(route)).toBe(false);
    const plan = { ...route, analysis: { ...route.analysis, provider: "chatgpt", model: "gpt-test", host: "api.openai.com" } };
    window.localStorage.removeItem(cloudConsentKey(plan));
    rememberCloudConsent(plan);
    expect(rememberedCloudConsent(plan)).toBe(true);
    window.localStorage.removeItem(cloudConsentKey(route));
    window.localStorage.removeItem(cloudConsentKey(plan));
  });
  it.each(["en", "it"] as const)("classifies every Tutor destination and a billed fallback (%s)", locale => {
    const base: SharingRoute = { version: 1, available: true, fingerprint: "p".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/free:free", connection_id: "free", host: "openrouter.ai", local: false, mode: "free" },
      fallback: null };
    const destination = (provider: string, host: string, model = "test", local = false) =>
      ({ ...base.analysis, provider, host, model, local });
    for (const { provider, host, model, local, billable } of billingRoutes) {
      expect(requiresFreshTutorConsent({ ...base, analysis: destination(provider, host, model, local) }),
        `${locale}: ${provider} at ${host}`).toBe(billable);
      expect(requiresFreshTutorConsent({ ...base, fallback: destination(provider, host, model, local) }),
        `${locale}: free primary, ${provider} fallback`).toBe(billable);
    }
  });

  it.each(["en", "it"] as const)("explains plan allowance and fresh paid consent (%s)", locale => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "p".repeat(64),
      audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "chatgpt", model: "gpt-test", connection_id: "account", host: "api.openai.com", local: false, mode: "" },
      fallback: null };
    const { rerender } = render(<CloudConsentDetails route={route} locale={locale} />);
    expect(screen.getByText(locale === "en" ? /uses your plan’s allowance/i : /quota del tuo piano/i)).toBeVisible();
    expect(screen.queryByText(locale === "en" ? /may incur a charge/i : /potrebbero esserci costi/i)).not.toBeInTheDocument();
    rerender(<CloudConsentDetails route={{ ...route, analysis: { ...route.analysis, provider: "xai", host: "api.x.ai" } }} locale={locale} />);
    expect(screen.getByText(locale === "en" ? /ask before every paid feedback/i : /prima di ogni feedback a pagamento/i)).toBeVisible();
  });
  it.each(["en", "it"] as const)("names Groq audio but shows no Tutor price for a manual paid route (%s)", locale => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "g".repeat(64),
      audio: { provider: "groq", model: "whisper-large-v3", connection_id: "audio", host: "api.groq.com", local: false, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" },
      fallback: null };
    render(<CloudConsentDetails route={route} locale={locale} />);
    expect(screen.getByText(locale === "en" ? "Your audio goes to groq for speech recognition."
      : "L’audio viene inviato a groq per il riconoscimento vocale.")).toBeVisible();
    expect(screen.getByText(locale === "en" ? /This may incur a charge/ : /Potrebbero esserci costi/)).toBeVisible();
    expect(screen.queryByText(/4–8|21/)).not.toBeInTheDocument();
  });
  it.each(["en", "it"] as const)("shows the measured Hydrogen estimate only on its global paid route (%s)", locale => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "google/gemini-4-hydrogen", connection_id: "account", host: "openrouter.ai", local: false, mode: "paid" },
      fallback: null };
    const { rerender } = render(<CloudConsentDetails route={route} locale={locale} />);
    expect(screen.getByText(locale === "en" ? "We ask before every paid feedback request." : "Ti chiediamo conferma prima di ogni feedback a pagamento.")).toBeVisible();
    expect(screen.getByText(locale === "en" ? /4–8 US cents.*21 US cents/ : /4–8 centesimi di dollaro.*21 centesimi di dollaro/)).toBeVisible();
    rerender(<CloudConsentDetails route={{ ...route, analysis: { ...route.analysis, model: "vendor/old-model" } }} locale={locale} />);
    expect(screen.queryByText(/4–8/)).not.toBeInTheDocument();
    rerender(<CloudConsentDetails route={{ ...route, analysis: { ...route.analysis, host: "eu.openrouter.ai" } }} locale={locale} />);
    expect(screen.queryByText(/4–8/)).not.toBeInTheDocument();
  });
  it("describes practice-only sharing without an empty model label", () => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "chatgpt_handoff", model: "", connection_id: "", host: "", local: true, mode: "" },
      fallback: null };
    render(<SharingSummary route={route} locale="en" />);
    expect(screen.getByText("Transcript and exercise context stay on this device. No AI Tutor is connected for feedback.")).toBeVisible();
    expect(screen.queryByText(/device \(\)/)).not.toBeInTheDocument();
  });
  it("discloses a direct provider and the configured fallback from the confirmed route", () => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "d".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "chatgpt", model: "gpt-test", connection_id: "account", host: "chatgpt.com", local: false, mode: "" },
      fallback: { provider: "openrouter", model: "vendor/fallback", connection_id: "fallback", host: "openrouter.ai", local: false, mode: "paid" },
    };
    render(<CloudConsentDetails route={route} locale="en" />);
    expect(screen.getByText(/ChatGPT \(OpenAI\) at chatgpt.com/i)).toBeVisible();
    expect(screen.getByText(/OpenRouter \(openrouter.ai\) and Vendor/i)).toBeVisible();
    expect(screen.getByText(/recording and audio stay on this Mac/i)).toBeVisible();
    expect(screen.getByText(/paid routes, a provider may keep your transcript/i)).toBeVisible();
    expect(screen.getByText(/asks providers on paid OpenRouter routes not to keep or collect your data/i)).toBeVisible();
    expect(requiresCloudConsent(route)).toBe(true);
    expect(cloudConsentKey(route)).toMatch(/^vostavo\.tutor\.cloud-consent\.v4:/);
    expect(cloudConsentKey({ ...route, fingerprint: "e".repeat(64) })).not.toBe(cloudConsentKey(route));
  });

  it.each(["free", "", "paid"])("discloses free-route data use with access mode %s", mode => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "f".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/model:free", connection_id: "free", host: "openrouter.ai", local: false, mode },
      fallback: null,
    };
    render(<><CloudConsentDetails route={route} locale="en" /><SharingSummary route={route} locale="en" /></>);
    expect(screen.getAllByText(/may store, train on, and publish (your |the )transcript and Tutor response in public datasets/i)).toHaveLength(2);
    expect(screen.queryByText(/zero-data-retention/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/asks providers on paid OpenRouter routes/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/This may incur a charge/i)).not.toBeInTheDocument();
    expect(cloudConsentKey(route)).toBe(`vostavo.tutor.cloud-consent.v3:${route.fingerprint}`);
    expect(cloudConsentKey(route)).not.toBe(`vostavo.tutor.cloud-consent.v2:${route.fingerprint}`);
  });

  it("warns about a paid fallback beside a free primary route", () => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "b".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/model:free", connection_id: "free", host: "openrouter.ai", local: false, mode: "free" },
      fallback: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" },
    };
    const { rerender } = render(<CloudConsentDetails route={route} locale="en" />);
    expect(screen.getByText(/paid fallback can charge your account/i)).toBeVisible();
    expect(screen.getByText(/asks providers on paid OpenRouter routes/i)).toBeVisible();
    expect(cloudConsentKey(route)).toBe(`vostavo.tutor.cloud-consent.v4:${route.fingerprint}`);
    rerender(<CloudConsentDetails route={{ ...route, fallback: null }} locale="en" />);
    expect(screen.queryByText(/paid fallback can charge your account/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/asks providers on paid OpenRouter routes/i)).not.toBeInTheDocument();
  });

  it("shows the paid request wording in the sharing summary and Italian consent", () => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "c".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" },
      fallback: null };
    render(<><SharingSummary route={route} locale="en" /><CloudConsentDetails route={route} locale="it" /></>);
    expect(screen.getByText(/asks providers on paid OpenRouter routes not to keep or collect your data/i)).toBeVisible();
    expect(screen.getByText(/chiede ai fornitori dei percorsi OpenRouter a pagamento di non conservare né raccogliere/i)).toBeVisible();
  });

  it("renews consent when a fallback uses a free OpenRouter route", () => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "a".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "chatgpt", model: "gpt-test", connection_id: "account", host: "chatgpt.com", local: false, mode: "" },
      fallback: { provider: "openrouter", model: "vendor/fallback:free", connection_id: "fallback", host: "openrouter.ai", local: false, mode: "paid" },
    };
    expect(cloudConsentKey(route)).toBe(`vostavo.tutor.cloud-consent.v3:${route.fingerprint}`);
  });
});

describe("spending recovery", () => {
  for (const locale of ["en", "it"] as const) {
    it("distinguishes an outage from a spending refusal in " + locale, () => {
      const { rerender } = render(<MemoryRouter>
        <SharingSummary locale={locale} reports={[{ warnings: ["llm_unavailable"], errors: ["OpenRouter request failed"] }]} />
      </MemoryRouter>);
      expect(screen.queryByRole("link")).toBeNull();
      const route: SharingRoute = { version: 1, available: false, fingerprint: "", tutor: { action: "review_limit" },
        audio: { provider: "local", model: "tiny", connection_id: "", host: "", local: true, mode: "" },
        analysis: { provider: "openrouter", model: "vendor/paid", connection_id: "paid", host: "openrouter.ai", local: false, mode: "paid" },
        fallback: null };
      rerender(<MemoryRouter><SharingSummary locale={locale} route={route} /></MemoryRouter>);
      expect(screen.getByRole("alert")).toHaveTextContent(locale === "it"
        ? /limite di spesa non copre.*confermare il prezzo del modello/i
        : /spending limit does not cover.*model price could not be confirmed/i);
      expect(screen.getByRole("link")).toHaveAttribute("href", "/runtime-setup#runtime-setup-cloud");
    });

    it.each(["failed", "saved"] as const)("keeps the " + locale + " take after a %s limit refusal", kind => {
      const report = { warnings: ["llm_unavailable"], errors: ["review_limit"] };
      render(<MemoryRouter initialEntries={["/review"]}>
        <SharingSummary locale={locale} jobError={kind === "failed" ? "review_limit" : undefined}
          reports={kind === "saved" ? [report] : []} />
      </MemoryRouter>);
      const action = screen.getByRole("link", { name: locale === "it" ? "Controlla il limite" : "Review limit" });
      expect(action).toHaveAttribute("href", "/runtime-setup#runtime-setup-cloud");
      expect(screen.getByRole("alert")).toHaveTextContent(locale === "it"
        ? /registrazione è salvata.*trascrizione.*se disponibile.*senza registrare di nuovo/i
        : /recording is saved.*transcript.*if available.*without recording again/i);
      expect(screen.queryByText(/review_limit/)).toBeNull();
    });
  }
});
