import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/Button";
import type { TakePreview } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { useAppStore } from "@/lib/state/appStore";
import { reportedCost } from "@/lib/setup/tutorAmounts";
import { PhaseHeading } from "./TakePhase";

type Timing = { first: number; elapsed: number; warned?: boolean };
const Timings = createContext<Map<string, Timing> | null>(null);

export function WaitProvider({ children, running }: { children: ReactNode; running?: string }) {
  const [times] = useState(() => new Map<string, Timing>());
  // A job can first appear after the learner has already left the take.
  useEffect(() => {
    if (running && !times.has(running)) times.set(running, newTiming());
  }, [times, running]);
  return <Timings.Provider value={times}>{children}</Timings.Provider>;
}

export function PhaseClock({ timing, start }: { timing: Timing; start?: string | null }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const update = () => setNow(Date.now());
    const timer = window.setInterval(update, 1000);
    window.addEventListener("visibilitychange", update);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("visibilitychange", update);
    };
  }, []);
  const from = Date.parse(start ?? "");
  const seconds = Math.max(timing.elapsed, Math.floor((now - (Number.isFinite(from) ? from : timing.first)) / 1000));
  useEffect(() => { timing.elapsed = seconds; }, [timing, seconds]);
  return <div>{t("take.elapsed")} <span role="timer" aria-live="off" className="takeClock">
    {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, "0")}
  </span></div>;
}

export const newTiming = (): Timing => ({ first: Date.now(), elapsed: 0 });

export function Charge({ job }: { job: TakePreview }) {
  const locale = useAppStore(s => s.preferences.uiLocale);
  const t = createTranslator(locale);
  const cost = reportedCost(job.cost_usd, locale);
  if (!cost && (!job.may_have_charged || job.cost_usd === 0)) return null;
  return <p data-testid="take.charge">{cost ? t("take.charged", { amount: cost }) : t("take.uncertain_charge")}</p>;
}

export function FeedbackWait({ job, cancel, check, pending, error, offline, warning, stopped }: {
  stopped: boolean;
  job: Extract<TakePreview, { status: "running" }>; cancel: () => void; check: () => Promise<boolean>;
  pending: boolean; error: ReactNode; offline: boolean; warning: ReactNode;
}) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const times = useContext(Timings)!;
  const [timing] = useState(() => times.get(job.assessment_id) ?? newTiming());
  const [dismissed, dismiss] = useState(!!timing.warned);
  const [checked, setChecked] = useState(false);
  // Only a successful GET started after a threshold can cross it. A throttled
  // window can wake directly into a completed report, even after several minutes.
  const observed = job.checkedAt ?? NaN;
  const first = Date.parse(job.dispatched_at ?? "");
  const last = Date.parse(job.last_dispatched_at ?? "");
  const ended = stopped || Number.isFinite(first) && observed - (Number.isFinite(last) ? last : first) >= 240_000;
  const slow = !ended && !dismissed && observed - first >= 75_000;
  useEffect(() => {
    times.set(job.assessment_id, timing);
    if (slow) timing.warned = true;
  }, [times, job.assessment_id, timing, slow]);
  return <section className="accentPanel">
    <PhaseHeading active testId="take.analysis">{t(ended ? "take.wait_ended" : "take.waiting")}</PhaseHeading>
    {ended ? <>
      {checked ? <p role="status">{t("take.still_waiting")}</p> : stopped && <p>{t("take.sent")}</p>}
      <Charge job={job} />
      {offline && <p role="alert">{t("take.load_error")}</p>}
      <Button data-testid="take.checkOriginal" disabled={pending} onClick={async () => {
        if (await check()) setChecked(true);
      }}>{t("take.check_original")}</Button>
    </> : <>
      {!slow && !dismissed && <p>{t("take.usual")}</p>}
      <PhaseClock timing={timing} start={job.accepted_at} />
      {slow && <div data-testid="take.slow">
        <p role="status">{t("take.slow")}</p>
        <Button onClick={event => {
          event.currentTarget.closest("section")?.querySelector("h3")?.focus({ preventScroll: true });
          dismiss(true);
        }}>{t("take.keep_waiting")}</Button>
      </div>}
      {error}
      <Button data-testid="take.cancelAnalysis" disabled={pending} onClick={cancel}>{t("common.cancel")}</Button>
      {job.dispatched_at && <p>{t("take.cancel_wait")}</p>}
      {warning}
    </>}
  </section>;
}
