import { useRef, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { PhaseHeading } from "./TakePhase";
import { TakeAlert, takeFailureReason, takeStorageMessage } from "./TakeAnalysis";
import styles from "./TakeApproval.module.css";
import { cloudRequest, type CloudResponse } from "@/components/setup/CloudSettingsPanel";
import { TutorSpending } from "@/components/setup/TutorAccessCard";
import { Button } from "@/components/ui/Button";
import { apiClient, type ApiClientError, type TakeApprovalPreview, type TakePreview,
  type TakePriceUnavailable } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { AssessmentAgeError } from "@/lib/setup/assessmentAgePolicy";
import { maximumAmounts, reportedCost } from "@/lib/setup/tutorAmounts";
import { useAppStore } from "@/lib/state/appStore";

type ApprovalData = (TakeApprovalPreview | TakePriceUnavailable) & {
  cost_usd?: number | null; may_have_charged?: boolean;
  earlier?: { status?: "failed" | "cancelled" | "interrupted"; error?: string };
};

export function approvalView(data: TakePreview | undefined) {
  if (!data) return "checking";
  if (data.status === "approval_required") return "approval";
  if (data.status === "price_unavailable") return data.reason;
  return "other";
}

const service = (destination: { provider: string; model: string }) => destination.provider === "ollama" &&
  /(?:-cloud|:cloud)$/.test(destination.model.trim().toLowerCase()) ? "Ollama Cloud" : ({ openrouter: "OpenRouter", groq: "Groq", xai: "xAI",
  chatgpt: "ChatGPT", ollama: "Ollama", lmstudio: "LM Studio",
  openai_compatible: "OpenAI compatible server" } as Record<string, string>)[destination.provider] ?? destination.provider.replaceAll("_", " ");
const defaultHosts: Record<string, string> = {
  openrouter: "openrouter.ai", groq: "api.groq.com", xai: "api.x.ai", chatgpt: "api.openai.com",
};
function recipientModel(destination: { provider: string; model: string; host: string; local: boolean }) {
  const host = !destination.local && destination.host && destination.host !== defaultHosts[destination.provider]
    ? ` · ${destination.host.includes(":") ? `[${destination.host}]` : destination.host}` : "";
  return modelName(destination.model) + host;
}
function modelName(model: string) {
  const short = (model.split("/").at(-1) || model).replaceAll(/[-_]+/g, " ");
  const readable = short.charAt(0).toUpperCase() + short.slice(1);
  return readable.toLowerCase() === model.toLowerCase() ? model : `${readable} (${model})`;
}
function languageName(code: string, locale: string) {
  try { return new Intl.DisplayNames([locale], { type: "language" }).of(code) ?? code; }
  catch { return code; }
}
export function TakeApproval({ id, data, checking, readError, warning, busy, uncertain, notice: externalNotice, onApproved,
  onApprovalStart, onApprovalEnd, onDecline, refresh }: {
  id: string; data: ApprovalData; checking: boolean; readError: boolean; warning?: ReactNode;
  busy: boolean; uncertain?: boolean; notice?: string;
  onApproved: (preview: TakeApprovalPreview, requestId: string) => Promise<"busy" | void>;
  onApprovalStart: (requestId: string) => void;
  onApprovalEnd: (requestId: string) => void;
  onDecline: () => void;
  refresh: () => Promise<{ isSuccess: boolean }>;
}) {
  const locale = useAppStore(s => s.preferences.uiLocale);
  const t = createTranslator(locale);
  const inFlight = useRef(false);
  const currentPreview = useRef({ ready: false, fingerprint: "", maximum: null as string | null });
  const [confirming, setConfirming] = useState(false);
  const [notice, setNotice] = useState("");
  const view = approvalView(data);
  currentPreview.current = { ready: !readError && view === "approval",
    fingerprint: data.fingerprint, maximum: data.status === "approval_required" ? data.quote.max_usd : null };
  const destinations = [data.route.analysis, data.route.fallback].filter(destination => !!destination);
  const managedPaidRouter = data.status === "approval_required" && data.quote.max_usd != null &&
    destinations.some(destination => destination.provider === "openrouter" && destination.mode === "paid");
  const managedOnly = managedPaidRouter && destinations.every(destination =>
    destination.provider === "openrouter" && destination.mode === "paid");
  const cloud = useQuery({ queryKey: ["runtime", "cloud"], queryFn: () => cloudRequest<CloudResponse>(),
    enabled: managedPaidRouter, retry: false });
  const previous = data.cost_usd != null && data.cost_usd > 0
    ? t("take.approval_earlier_cost", { amount: reportedCost(data.cost_usd, locale) ?? "" })
    : data.may_have_charged ? t("take.approval_earlier_unknown") : "";
  const earlierReason = data.earlier?.status === "failed" ? t(takeFailureReason(data.earlier.error))
    : data.earlier?.status === "interrupted" ? t("take.wait_ended")
    : data.earlier?.status === "cancelled" ? t("take.cancelled") : "";
  const formatRefusal = data.earlier?.error === "paid_tutor_format_unsupported";
  const reviewLimit = data.earlier?.error === "review_limit";
  const hasEarlier = !!data.earlier || !!previous;

  async function confirm() {
    if (inFlight.current || data.status !== "approval_required" || view !== "approval" || busy || checking || readError) return;
    inFlight.current = true;
    setConfirming(true);
    setNotice("");
    const requestId = crypto.randomUUID();
    onApprovalStart(requestId);
    try {
      const result = await apiClient.approveTake(id, data, requestId);
      if (result.request_id !== requestId) throw new Error("Approval reply did not match the request.");
      const current = currentPreview.current;
      if (!current.ready) return;
      if (current.fingerprint !== data.fingerprint) { setNotice("take.approval_sharing_changed"); return; }
      if (current.maximum !== data.quote.max_usd) { setNotice("take.approval_price_changed"); return; }
      if (await onApproved(data, requestId) === "busy") setNotice("take.another");
    } catch (error) {
      const code = (error as ApiClientError)?.code;
      const storage = takeStorageMessage(error);
      setNotice(storage ?? (error instanceof AssessmentAgeError ? error.messageKey
        : code === "price_changed" ? "take.approval_price_changed"
        : code === "sharing_changed" ? "take.approval_sharing_changed"
          : code === "busy" ? "take.another" : "take.approval_confirm_again"));
      if (!storage) await refresh().catch(() => undefined);
    } finally { onApprovalEnd(requestId); inFlight.current = false; setConfirming(false); }
  }

  if (view === "checking") return <section data-testid="take.approval_checking">
    <PhaseHeading loading>{t("take.approval_checking")}</PhaseHeading>
    <p>{t("take.can_leave")}</p>
  </section>;

  if (view !== "approval") {
    const reason = data.status === "price_unavailable" ? data.reason : "price_unavailable";
    return <section data-testid="take.price_unavailable" className={styles.unavailable}>
      <PhaseHeading>{t("take.approval_unavailable")}</PhaseHeading>
      {earlierReason && !["price_changed", "price_unavailable"].includes(data.earlier?.error ?? "") && <p>{earlierReason}</p>}
      {reviewLimit && reason !== "review_limit" &&
        <Link to="/runtime-setup#runtime-setup-cloud">{t("take.approval_limit")}</Link>}
      {previous && <p role="note">{previous}</p>}
      {hasEarlier && <p>{t("take.approval_new_request")}</p>}
      {reason !== "price_unavailable" && <p role="alert">{t(`take.approval_${reason}`)}</p>}
      <div className={styles.actions}>
        {reason === "connect_openrouter" && <Link to="/runtime-setup#runtime-setup-cloud">{t("take.approval_connect")}</Link>}
        {reason === "review_limit" && <Link to="/runtime-setup#runtime-setup-cloud">{t("take.approval_limit")}</Link>}
        {reason === "price_unavailable" && !readError && <Button disabled={checking} onClick={() => void refresh()}>{t("task.recheck")}</Button>}
        <Link to="/runtime-setup">{t("take.approval_choose")}</Link>
      </div>
      {warning}
    </section>;
  }

  const quoted = data as TakeApprovalPreview;
  const text = quoted.shared_text;
  const primary = quoted.route.analysis;
  const fallback = quoted.route.fallback;
  return <section data-testid="take.approval" className="accentPanel">
    <PhaseHeading testId="take.approval_heading" className={styles.heading} active>{t("take.approval_title")}</PhaseHeading>
    {hasEarlier && <div className={styles.previous}>
      {earlierReason && <p>{earlierReason}</p>}
      {reviewLimit && <Link to="/runtime-setup#runtime-setup-cloud">{t("take.approval_limit")}</Link>}
      {previous && <p role="note">{previous}</p>}
      <p>{t("take.approval_new_request")}</p>
      {formatRefusal && <Link className={styles.primaryLink} to="/runtime-setup">{t("take.approval_choose")}</Link>}
    </div>}
    <p>{t("take.approval_text_only")}</p>
    <p className={styles.sharedText}>{t("take.approval_primary", { provider: primary ? service(primary) : "",
      model: primary ? recipientModel(primary) : "" })}</p>
    {fallback && <p className={styles.sharedText}>{t("take.approval_fallback", { provider: service(fallback),
      model: recipientModel(fallback) })}</p>}
    <p><strong>{t("take.approval_topic")}:</strong> <span className={styles.sharedText}>{text.theme}</span></p>
    <p>{t("take.approval_also_sent", {
      language: languageName(text.language, locale), feedback: languageName(text.feedback_language, locale),
      level: text.target_cefr, duration: t("take.approval_seconds", { seconds: text.target_duration_sec }),
    })}</p>
    {text.recent_errors.length > 0 && <div><strong>{t("take.approval_recent")}</strong>
      <ul>{text.recent_errors.map((item, index) => <li className={styles.sharedText} key={index}>{item}</li>)}</ul>
    </div>}
    {uncertain && <p className={styles.recognitionWarning}>{t("review.transcript_uncertain")}</p>}
    <strong>{t("take.approval_transcript")}</strong>
    <blockquote className={styles.transcript} lang={text.language}>{text.transcript}</blockquote>
    {managedPaidRouter && (cloud.data ? <TutorSpending data={cloud.data} locale={locale} part="balance" />
      : <p>{t(cloud.isPending ? "take.approval_spending_checking" : "take.approval_spending_unavailable")}</p>)}
    {(managedOnly || managedPaidRouter && cloud.data) && <details className={styles.details}>
      <summary>{t("take.approval_details")}</summary>
      {managedOnly && <p>{t("take.approval_retention")}</p>}
      {managedPaidRouter && cloud.data && <TutorSpending data={cloud.data} locale={locale} part="details" />}
    </details>}
    {quoted.quote.max_usd != null && <p>{t("take.approval_one_request")}</p>}
    {(notice || externalNotice) && <TakeAlert message={notice || externalNotice!} />}
    {warning}
    {notice === "take.another" && !readError && <Button variant="secondary" disabled={checking}
      onClick={() => void refresh().then(result => { if (result.isSuccess) setNotice(""); })}>{t("task.recheck")}</Button>}
    <div className={styles.actions}>
      {confirming && <p role="status">{t("take.approval_rechecking")}</p>}
      <p className={styles.actionPrice} data-testid="take.approval_action_price">{quoted.quote.max_usd != null
        ? t("take.approval_action_maximum", maximumAmounts(quoted.quote.max_usd, locale)) : t("take.approval_no_charge")}</p>
      <Button data-testid="take.approval_confirm" size="large" variant={formatRefusal ? "secondary" : "primary"}
        disabled={busy || confirming || checking || readError} onClick={() => void confirm()}>{t(quoted.quote.max_usd != null
          ? "take.approval_pay" : "take.approval_send")}</Button>
      <Link to="/history" state={{ focusRecordings: true }} onClick={onDecline}>{t("take.approval_not_now")}</Link>
    </div>
  </section>;
}
