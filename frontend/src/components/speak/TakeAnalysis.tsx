import { Charge, FeedbackWait } from "./TakeWait";
import { useState } from "react";
import { useMutation, useQuery, type UseQueryResult } from "@tanstack/react-query";
import { Link, useLocation } from "react-router-dom";
import { TakeReport } from "./TakeReport";
import { Button } from "@/components/ui/Button";
import { apiClient, type ApiClientError, type TakePreview } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { tutorDetailKey, tutorRepairTarget } from "@/lib/setup/readiness";
import { PhaseHeading } from "./TakePhase";
import { useStartTask } from "@/lib/setup/useStartTask";
import { useAppStore } from "@/lib/state/appStore";
import type { SessionDraft } from "@/lib/state/sessionDraft";

export const missingTake = (error: unknown) => (error as { responseStatus?: number } | null)?.responseStatus === 404;
export type TakeRead = Pick<UseQueryResult, "isError" | "isFetching" | "refetch">;

// A focus refresh can fail for several reads together. Retry just those reads.
export function ReadWarning({ reads }: { reads: TakeRead[] }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const failed = reads.filter(read => read.isError);
  if (!failed.length) return null;
  return <>
    <p role="alert">{t("take.load_error")}</p>
    <Button disabled={failed.some(read => read.isFetching)}
      onClick={() => failed.forEach(read => void read.refetch())}>{t("task.recheck")}</Button>
  </>;
}

export function takeStorageMessage(error: unknown) {
  const failure = error as ApiClientError | null;
  if (failure?.responseStatus === 409 && failure.code === "storage_error") return "take.maintenance_saved";
  if (failure?.responseStatus === 507) return "take.free_space";
}

export function TakeAlert({ message }: { message: string }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  return <p role="alert">{t(message)}{" "}
    {message === "take.maintenance_saved" && <Link to="/settings#your-data">{t("journal.check_recovery")}</Link>}
  </p>;
}

export const previewOptions = (id: string) => ({
  queryKey: ["runtime", "takeFeedback", id], gcTime: 0,
  queryFn: async () => {
    const checkedAt = Date.now();
    const result = await apiClient.previewTake(id);
    return result?.status === "running" ? { ...result, checkedAt } : result;
  },
});

export function RecordAgain({ setup, reason }: { setup: SessionDraft; reason?: string }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const { startAgain, busy, error } = useStartTask();
  return <>
    {reason && <PhaseHeading testId={"take." + reason}>{t("take." + reason)}</PhaseHeading>}
    {error && <p role="alert">{t(error)}</p>}
    <Button variant={reason ? "primary" : "secondary"} disabled={busy} onClick={() => startAgain(setup)}>{t("review.record_again")}</Button>
  </>;
}

function Report({ sessionId, setup, uncertain, reads }: {
  sessionId: string; setup: SessionDraft; uncertain?: boolean; reads: TakeRead[];
}) {
  const locale = useAppStore(s => s.preferences.uiLocale);
  const t = createTranslator(locale);
  const { state } = useLocation();
  const [open, setOpen] = useState(state?.openFeedback === sessionId);
  const detail = useQuery({ queryKey: queryKeys.historyDetail(sessionId), enabled: open,
    queryFn: () => apiClient.getHistoryDetail(sessionId) });
  return open && (!detail.isError || (detail.data && !missingTake(detail.error)))
    ? <>
      <TakeReport retry={<RecordAgain setup={setup} />} sessionId={sessionId} payload={detail.data?.payload} uncertain={uncertain} />
      <ReadWarning reads={[...reads, detail]} />
    </>
    : <>
      <PhaseHeading actionOnly>{t("take.ready")}</PhaseHeading>
      {detail.isError && <p role="alert">{t("history.details_error")}</p>}
      <Button data-testid="take.open" variant="primary" onClick={() => open ? void detail.refetch() : setOpen(true)}>
        {t("take.open")}
      </Button>
      <ReadWarning reads={reads} />
    </>;
}

const reasons: Record<string, string> = {
  llm_invalid_schema: "take.invalid_feedback", llm_context_too_long: "review.warning_codes.llm_context_too_long",
  llm_unavailable: "take.tutor_unavailable", storage_error: "take.free_space", sharing_changed: "take.changed",
};

export function OtherTake({ id }: { id: string }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  return <p role="status">{t("take.other_busy")}{" "}
    <Link to={"/history?take=" + encodeURIComponent(id)}>{t("take.return")}</Link>
  </p>;
}

export function TakeAnalysis({ id, setup, onStart, busy, other, practice, uncertain, step, notice, onChecked, sources, stopped, stopWait }: {
  stopped: ReadonlySet<string>; stopWait: (id: string) => void;
  sources: TakeRead[];
  uncertain?: boolean; practice: boolean; other?: string; notice?: string; onChecked: () => void;
  id: string; setup: SessionDraft; onStart: (preview: TakePreview) => void; busy: boolean; step?: string;
}) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const preview = useQuery({ ...previewOptions(id), refetchOnMount: false });
  const cancel = useMutation({ mutationFn: (job: string) => apiClient.cancelAssessment(job),
    onSuccess: (response, job) => {
      if (response.phase === "already_sent") stopWait(job);
    },
    onSettled: () => preview.refetch() });
  const { data } = preview;
  const reads = [...sources, preview];
  const offline = reads.some(read => read.isError);
  async function check() {
    sources.filter(read => read.isError).forEach(read => void read.refetch());
    return (await preview.refetch()).isSuccess;
  }
  if (missingTake(preview.error))
    return <RecordAgain setup={setup} reason="missing" />;
  if ((step === "unconfirmed" || notice === "take.another") && data?.status !== "running" && data?.status !== "completed") return <>
    <PhaseHeading>{t(notice ?? "take.unconfirmed")}</PhaseHeading>
    {notice && <Link to="/history">{t("nav.recordings")}</Link>}
    {offline && <p role="alert">{t("take.load_error")}</p>}
    <Button disabled={preview.isFetching} onClick={async () => {
      if (await check()) onChecked();
    }}>{t(notice ? "task.recheck" : "take.check_status")}</Button>
  </>;
  const warning = <ReadWarning reads={reads} />;
  if (preview.isError && !data) return warning;
  if (!data || step === "sending") return <><PhaseHeading loading>{t("shell.loading")}</PhaseHeading>{warning}</>;
  if (data.status === "completed") return <><Charge job={data} /><Report key={data.report_id}
    sessionId={data.report_id} setup={setup} uncertain={uncertain} reads={reads} /></>;
  const currentCancel = data.status === "running" && cancel.variables === data.assessment_id;
  if (data.status === "running") return <FeedbackWait key={data.assessment_id} job={data}
    stopped={stopped.has(data.assessment_id)} offline={offline} warning={warning} pending={currentCancel && cancel.isPending}
    error={currentCancel && cancel.isError && <TakeAlert message={takeStorageMessage(cancel.error) ?? "take.cancel_error"} />}
    cancel={() => cancel.mutate(data.assessment_id)} check={check} />;
  if (data.can_retry === false) return <>
    <PhaseHeading>{t("take.wait_ended")}</PhaseHeading>
    <p>{t("take.retry_later")}</p>
    <Charge job={data} />
    {offline && <p role="alert">{t("take.load_error")}</p>}
    <Button data-testid="take.checkOriginal" disabled={preview.isFetching}
      onClick={() => void check()}>{t("take.check_original")}</Button>
  </>;
  if (practice) return <><Charge job={data} /><p data-testid="take.practice">{t("task.practice_audio")}</p>{warning}</>;
  if (data.status === "approval_required") return <>
    <PhaseHeading testId="take.approval_required">{t(data.dispatched_at ? "take.wait_ended" : "take.next")}</PhaseHeading>
    <Charge job={data} />
    {warning}
  </>;
  if (data.status === "blocked") {
    const repair = tutorRepairTarget(data.route.tutor);
    return <div data-testid="take.blocked">
      <PhaseHeading>{t(tutorDetailKey(data.route.tutor) || "first_run.readiness_not_configured")}</PhaseHeading>
      <Charge job={data} />
      <Link to={repair?.to ?? "/runtime-setup"}>{t(repair?.label ?? "first_run.open_local_setup")}</Link>
      {warning}
    </div>;
  }
  if (["no_speech", "wrong_language", "too_few_words", "too_short"].includes(data.status))
    return <><RecordAgain setup={setup} reason={data.status === "too_short" ? "short" : data.status} />{warning}</>;
  const message = notice ?? (data.status === "failed" ? reasons[data.error ?? ""] ?? "take.feedback_failed"
    : data.status === "ready" ? "" : "take." + data.status);
  return <>
    {message === "take.maintenance_saved" ? <TakeAlert message={message} />
      : message ? <PhaseHeading testId={"take." + data.status}>{t(message)}</PhaseHeading>
      : <PhaseHeading actionOnly>{t("take.saved")}</PhaseHeading>}
    <Charge job={data} />
    {(data.may_have_charged || (data.cost_usd ?? 0) > 0) && <p>{t("take.new_request")}</p>}
    {other && <OtherTake id={other} />}
    {warning}
    <Button size="large" data-testid="take.feedback" disabled={busy || !!other || preview.isFetching || preview.isError} variant="primary"
      onClick={() => onStart(data)}>{t("take.feedback")}</Button>
  </>;
}
