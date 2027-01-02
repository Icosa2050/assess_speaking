import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/Button";
import type { RuntimeSettingsConnection, TutorIntent } from "@/lib/api/types";
import { createTranslator } from "@/lib/i18n";
import { HYDROGEN_GLOBAL_BASE_URL, PAID_TUTOR_MODEL } from "@/lib/setup/primaryTutorRoute";
import { deferredTutorText, refreshTutor, useTutorChoice, useTutorStatus } from "@/lib/setup/useTutorStatus";
import { useAppStore } from "@/lib/state/appStore";
import type { UiLocale } from "@/lib/state/sessionDraft";
import { cloudRequest, KeySettingsLink, type CloudResponse } from "./CloudSettingsPanel";

export function TutorSpending({ data, locale, part = "all" }: { data: CloudResponse; locale: UiLocale;
  part?: "all" | "balance" | "details" }) {
  const { spending, settings } = data;
  const t = createTranslator(locale);
  if (!("spent_usd" in spending)) return <p>{t("tutor_access.spending_unavailable")}</p>;
  const usd = new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  function amount(value: number, down = false) {
    if (value > 0 && value < 0.01) return t("tutor_access.below_cent");
    const cents = Math.round(value * 100) / 100;
    const adjust = down ? (cents > value ? -0.01 : 0) : (cents < value ? 0.01 : 0);
    return usd.format(cents + adjust);
  }
  const total = settings.monthly_budget_usd;
  const { spent_usd: spent, reserved_usd: reserved, month } = spending;
  const left = Math.max(0, Number((total - spent - reserved).toFixed(6)));
  // The ledger rolls over at midnight UTC, which can fall on a different local date.
  const reset = month && new Date(Date.UTC(Number(month.slice(0, 4)), Number(month.slice(5)), 1));
  return <>
    {part !== "details" && <strong>{t("tutor_access.card_limit", { left: amount(left, true), total: amount(total, true) })}</strong>}
    {part !== "balance" && <p>{t("tutor_access.card_spent", { spent: amount(spent), reserved: amount(reserved) })}</p>}
    {part !== "balance" && reset && <p>{t("tutor_access.card_reset", { date: reset.toLocaleString(locale, {
      dateStyle: "long", timeStyle: "short",
    }) })}</p>}
  </>;
}

export function TutorAccessCard({ active, revision, intent, locale, repair }: {
  active: RuntimeSettingsConnection | null; revision?: number; intent?: TutorIntent; locale: UiLocale;
  repair: (section: "cloud" | "connection", id: string) => void;
}) {
  const t = createTranslator(locale);
  const client = useQueryClient();
  const choice = useTutorChoice(revision, intent, active);
  const effectiveLocal = useAppStore(s => s.preferences.feedbackMode === "chatgpt_handoff");
  const local = intent === "local" || (intent !== "tutor" && effectiveLocal);
  const preview = useTutorStatus({ feedbackMode: "openrouter", enabled: Boolean(active) && revision !== undefined });
  const tutor = preview.tutorFor(active?.connection_id ?? "");
  const router = active?.provider_key === "openrouter";
  const cloud = useQuery({ queryKey: ["runtime", "cloud"], queryFn: () => cloudRequest<CloudResponse>(),
    enabled: router, retry: false });
  const paid = router && cloud.data?.settings.openrouter_modes[active.connection_id] === "paid";
  const review = tutor?.action === "review_limit";
  const recheck = tutor?.action === "check_again";
  const editor = tutor?.action === "test_connection" || tutor?.action === "edit_connection" ||
    (tutor?.action === "sign_in" && active?.provider_choice === "chatgpt");
  const unavailable = preview.isError || (active && preview.data && !tutor) || revision === undefined;
  const ready = tutor?.can_request;
  const disabled = choice.pending || revision === undefined || (local && !ready);
  const reason = choice.pending ? t("shell.loading")
    : unavailable || (router && cloud.isError) ? t("tutor_access.connection_load_failed")
    : !active ? t("settings.feedback_mode_no_tutor")
    : choice.deferred || !ready ? deferredTutorText(preview, t)
    : t(local ? "tutor_access.card_local" : "tutor_access.ready");
  return <section className="reading" data-testid="settings-feedback-mode">
    <strong>{t("tutor_access.card_title")}</strong>
    <h2>{active?.provider_label || t("tutor_access.card_connect")}</h2>
    {active ? <p>{[active.label, active.model].filter(Boolean).join(" · ")}</p> : <p>{t("tutor_access.card_intro")}</p>}
    {router && active.model === PAID_TUTOR_MODEL && active.base_url === HYDROGEN_GLOBAL_BASE_URL &&
      <p>{t("tutor_access.card_google")}</p>}
    <div className="accentPanel">
      <Button role="switch" aria-checked={local} className="practiceSwitch"
        disabled={disabled} aria-describedby="tutor-switch-status"
        onClick={() => choice.choose(local ? "tutor" : "local")}>
        {t("tutor_access.practice_only")} <span aria-hidden="true" />
      </Button>
      {choice.message && <p role="alert">{t(choice.message)}</p>}
      <p id="tutor-switch-status" role="status">{reason}</p>
      {(recheck || unavailable || (router && cloud.isError)) && <Button onClick={() => void refreshTutor(client)}>
        {t("first_run.check_again")}</Button>}
      {active && (review || paid && ready) && <Button onClick={() => repair("cloud", active.connection_id)}>
        {t("tutor_access.review_limit")}</Button>}
      {revision !== undefined && (!active || (tutor && !ready && !review && !recheck)) && <Button variant="primary"
        onClick={() => repair(editor ? "connection" : "cloud", active && tutor?.reason !== "route_disabled" ? active.connection_id : "__new__")}>
        {t(tutor?.action === "test_connection" ? "runtime_setup.test_connection" : "tutor_access.setup_feedback")}
      </Button>}
      {paid && cloud.isSuccess && !cloud.isFetching && <TutorSpending data={cloud.data} locale={locale} />}
      {paid && <KeySettingsLink label={t("primary_setup.open_key_settings")} />}
    </div>
  </section>;
}
