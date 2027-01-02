import { useSharingKey } from "@/lib/setup/transcriptionChoice";
import { Link, useLocation } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "@/lib/api/client";
import type { SharingDestination, SharingRoute, SharingSelection } from "@/lib/api/types";
import { routeUsesCloud } from "@/lib/setup/assessmentAgePolicy";
import { createTranslator } from "@/lib/i18n";
import type { UiLocale } from "@/lib/state/sessionDraft";
import { isLocalTutorConnection } from "@/lib/setup/tutorCapabilities";
import { HYDROGEN_ESTIMATED_COST_CENTS, HYDROGEN_UPPER_COST_CENTS, PAID_TUTOR_MODEL } from "@/lib/setup/primaryTutorRoute";

export function useSharingRoute(selection?: SharingSelection, enabled = true) {
  return useQuery({ queryKey: useSharingKey("sharing", selection ?? null), queryFn: () => apiClient.getSharingRoute(selection), enabled, retry: false });
}
export function cloudConsentKey(route: SharingRoute): string {
  const openrouterRoute = [route.analysis, route.fallback].some(destination => destination?.provider === "openrouter");
  const paidOpenrouterRoute = [route.analysis, route.fallback].some(destination =>
    destination?.provider === "openrouter" && openrouterDisclosureMode(destination) === "paid");
  return `vostavo.tutor.cloud-consent.${paidOpenrouterRoute ? "v4" : openrouterRoute ? "v3" : "v2"}:${route.fingerprint}`;
}
export function requiresCloudConsent(route?: SharingRoute): boolean {
  return routeUsesCloud(route);
}
/** A route is billed if either Tutor destination can charge per request or its cost is unknown. */
export function tutorDestinationMayBill(destination: SharingDestination | null): boolean {
    if (!destination || destination.local) return false;
    if (destination.provider === "openrouter") return !destination.model.endsWith(":free");
    if (destination.provider === "chatgpt") return false;
    // The backend's sharing destination supplies the parsed, lowercased hostname.
    if (destination.provider === "ollama" && destination.host === "ollama.com") return false;
    return true;
}
/** Old saved receipts contain only the primary destination, so an unknown backup stays unknown. */
export function tutorMayBillFromReceipt(frozenRequestBody: string): boolean | undefined {
  try {
    const body = JSON.parse(frozenRequestBody) as Record<string, unknown>;
    const provider = String(body.provider || "").toLowerCase();
    if (!provider) return undefined;
    if (body.cloud_feedback_consent === false) return false;
    const baseUrl = String(body.llm_base_url || "");
    const model = String(body.llm_model || "");
    const host = (() => { try { return new URL(baseUrl).hostname.toLowerCase(); } catch { return ""; } })();
    const local = isLocalTutorConnection({ provider_choice: provider, base_url: baseUrl });
    if (provider === "chatgpt_handoff") return undefined;
    if (["ollama", "openai_compatible", "lmstudio"].includes(provider) && !host) return undefined;
    if (tutorDestinationMayBill({ provider, model, connection_id: "", host, local, mode: "" })) return true;
    return undefined;
  } catch { return undefined; }
}
export function requiresFreshTutorConsent(route?: SharingRoute): boolean {
  if (!route?.available) return false;
  return [route.analysis, route.fallback].some(tutorDestinationMayBill);
}
export function rememberedCloudConsent(route: SharingRoute): boolean {
  if (requiresFreshTutorConsent(route)) return false;
  try { return window.localStorage.getItem(cloudConsentKey(route)) === "yes"; }
  catch { return false; }
}
export function rememberCloudConsent(route: SharingRoute): void {
  if (requiresFreshTutorConsent(route)) return;
  try { window.localStorage.setItem(cloudConsentKey(route), "yes"); }
  catch { /* Consent still applies to this submission. */ }
}
export function modelProviderName(model: string): string {
  const provider = model.split("/")[0]?.toLowerCase();
  return ({ google: "Google", anthropic: "Anthropic", openai: "OpenAI", xai: "xAI", meta: "Meta" } as Record<string, string>)[provider]
    || (provider ? provider[0].toUpperCase() + provider.slice(1) : "the model provider");
}
function openrouterDisclosureMode(destination: SharingDestination | null): "free" | "paid" {
  return destination?.model.endsWith(":free") || destination?.mode === "free" ? "free" : "paid";
}
export function CloudConsentDetails({ route, locale }: { route?: SharingRoute; locale: UiLocale }) {
  const t = createTranslator(locale);
  if (!route?.available) return <p role="status">{t(route?.reason === "online_unavailable" ? "task.online_unavailable" : "sharing.unavailable")}</p>;
  const openrouterModes = new Set([route.analysis, route.fallback]
    .filter(destination => destination?.provider === "openrouter")
    .map(openrouterDisclosureMode));
  const recipient = route.analysis.provider === "openrouter" ? modelProviderName(route.analysis.model)
    : route.analysis.provider === "chatgpt" ? "ChatGPT (OpenAI)" : route.analysis.provider;
  const provider = route.analysis.provider === "openrouter" ? "OpenRouter" : route.analysis.provider;
  return <>
    <p style={{ margin: 0 }}>{t(route.audio.local ? "tutor.consent_audio_local" : "tutor.consent_audio_groq", { provider: route.audio.provider })}</p>
    <p style={{ margin: 0 }}>{t(route.analysis.local ? "tutor.consent_text_local"
      : route.analysis.provider === "openrouter" && openrouterDisclosureMode(route.analysis) === "free" ? "tutor.consent_body_free"
        : route.analysis.provider === "chatgpt" || route.analysis.provider === "ollama" && route.analysis.host === "ollama.com"
          ? "tutor.consent_body_plan"
        : route.analysis.provider === "openrouter" ? "tutor.consent_body" : "tutor.consent_body_direct", {
      provider, host: route.analysis.host, recipient,
    })}</p>
    {requiresFreshTutorConsent(route)
      ? <p style={{ margin: 0 }}>{t("tutor.consent_every_paid_feedback")}</p>
      : [route.audio, route.analysis, route.fallback].some(item => item && !item.local && item.provider !== "chatgpt") &&
        <p style={{ margin: 0 }}>{t("tutor.consent_key_change")}</p>}
    {route.fallback && !route.fallback.local ? <p style={{ margin: 0 }}>{t("tutor.consent_fallback", {
      provider: route.fallback.provider === "openrouter" ? "OpenRouter" : route.fallback.provider, host: route.fallback.host,
      recipient: route.fallback.provider === "openrouter" ? modelProviderName(route.fallback.model) : route.fallback.provider,
    })}</p> : null}
    {route.fallback && !route.fallback.local && openrouterDisclosureMode(route.fallback) === "paid" &&
      <p style={{ margin: 0, fontWeight: 600 }}>{t("tutor.consent_fallback_charge")}</p>}
    {openrouterModes.has("free") && <p style={{ margin: 0 }}>{t("tutor.consent_openrouter_free")}</p>}
    {openrouterModes.has("paid") && <p style={{ margin: 0 }}>{t("tutor.consent_openrouter_paid")}</p>}
    {route.analysis.provider === "openrouter" && route.analysis.model === PAID_TUTOR_MODEL &&
      route.analysis.host === "openrouter.ai" && openrouterDisclosureMode(route.analysis) === "paid" &&
      <p style={{ margin: 0, fontWeight: 600 }}>{t("tutor_access.estimated_price", { cents: HYDROGEN_ESTIMATED_COST_CENTS, maximum: HYDROGEN_UPPER_COST_CENTS })}</p>}
  </>;
}
function ReviewLimit({ locale, kept }: { locale: UiLocale; kept: boolean }) {
  const t = createTranslator(locale);
  const { pathname } = useLocation();
  return <p role="alert">
    {t(kept ? "tutor_access.limit_kept" : "tutor_access.limit_blocked")}{" "}
    <Link to="/runtime-setup#runtime-setup-cloud" state={{ returnTo: pathname }}>{t("tutor_access.review_limit")}</Link>
  </p>;
}

export function SharingSummary({ route, locale, jobError, reports }: {
  route?: SharingRoute; locale: UiLocale; jobError?: string; reports?: unknown[];
}) {
  const t = createTranslator(locale);
  const kept = jobError === "review_limit" || reports?.some(report =>
    report && typeof report === "object" && "errors" in report && Array.isArray(report.errors) && report.errors.includes("review_limit"));
  if (!route?.available) return kept || route?.tutor?.action === "review_limit"
    ? <ReviewLimit locale={locale} kept={Boolean(kept)} />
    : <p role="status" data-testid="sharing-summary">{t(route?.reason === "online_unavailable" ? "task.online_unavailable" : "sharing.unavailable")}</p>;
  const lines = [t(route.audio.local ? "sharing.audio_local" : "sharing.audio_remote", { provider: route.audio.provider, host: route.audio.host, model: route.audio.model }),
    t(route.analysis.provider === "chatgpt_handoff" ? "sharing.text_practice_only" : route.analysis.local ? "sharing.text_local" : "sharing.text_remote", { provider: route.analysis.provider, host: route.analysis.host, model: route.analysis.model })];
  if (route.fallback) lines.push(t("sharing.fallback", { provider: route.fallback.provider, host: route.fallback.host, model: route.fallback.model, mode: route.fallback.mode }));
  const openrouterModes = new Set([route.analysis, route.fallback]
    .filter(destination => destination?.provider === "openrouter")
    .map(openrouterDisclosureMode));
  if (openrouterModes.size) lines.push(t("sharing.openrouter"));
  if (openrouterModes.has("free")) lines.push(t("sharing.openrouter_free"));
  if (openrouterModes.has("paid")) lines.push(t("sharing.openrouter_paid"));
  return <section aria-label={t("sharing.title")} data-testid="sharing-summary">
    {kept && <ReviewLimit locale={locale} kept />}
    <strong>{t("sharing.title")}</strong>{lines.map(line => <p key={line}>{line}</p>)}</section>;
}
export function CurrentSharingSummary({ locale }: { locale: UiLocale }) {
  const query = useSharingRoute();
  return <SharingSummary route={query.data} locale={locale} />;
}
