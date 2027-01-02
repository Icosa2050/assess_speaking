import { newTiming, PhaseClock, WaitProvider } from "./TakeWait";
import { Link, useLocation } from "react-router-dom";
import { Fragment, createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { useIsMutating, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/Button";
import { mutationKey, shortage, TranscriptionChoice, useTransfer } from "@/components/task/TranscriptionChoice";
import { PhaseHeading, TakePhases } from "./TakePhase";
import { OtherTake, ReadWarning, RecordAgain, TakeAlert, TakeAnalysis, missingTake, previewOptions, takeStorageMessage, type TakeRead } from "./TakeAnalysis";
import { apiClient, type ApiClientError, type TakeApprovalPreview, type TakePreview, type TakeTranscript } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { pollingIntervals } from "@/lib/query/queryClient";
import { choice, remember } from "@/lib/setup/transcriptionChoice";
import { AssessmentAgeError } from "@/lib/setup/assessmentAgePolicy";
import { hasCapturePriority, isRecording, useCaptureActive, useMenuHidden } from "@/lib/setup/useTakeGuard";
import { LOCAL_WHISPER_MODEL, whisperStatusQueryOptions } from "@/lib/setup/useWhisperModelDownload";
import { useAppStore, useAppStoreApi } from "@/lib/state/appStore";
import type { SessionDraft } from "@/lib/state/sessionDraft";

const model = whisperStatusQueryOptions(LOCAL_WHISPER_MODEL);
const key = (id: string) => ["takeTranscript", id];
const working = (data?: TakeTranscript) => data?.status === "transcribing" || data?.status === "stopping";
const approvalReceiptKey = (id: string) => `vostavo.take-feedback.approved.v1:${id}`;
function savedApproval(id: string): { request_id: string; fingerprint: string } | undefined {
  try {
    const value = JSON.parse(localStorage.getItem(approvalReceiptKey(id)) ?? "null");
    return typeof value?.request_id === "string" && typeof value?.fingerprint === "string" ? value : undefined;
  } catch { return undefined; }
}
function clearApproval(id: string) { localStorage.removeItem(approvalReceiptKey(id)); }
type Attempt = { timing?: ReturnType<typeof newTiming>; id: string; step: "waiting" | "starting" | "running" | "paused" | "stopping" | "cancelled" | "failed" | "sending" | "unconfirmed" | "notice"; message?: string };

type Notice = Pick<SessionDraft, "promptText" | "learningLanguage"> & {
  id: string; assessment?: string; report?: string; message?: string;
};

// Only this window's explicit press can advance from download to transcription.
// Navigation preserves it. A new app session only reads the stored result.
function useFlow() {
  const client = useQueryClient();
  const store = useAppStoreApi();
  const [attempt, setAttempt] = useState<Attempt>();
  const [retried, setRetried] = useState<ReadonlySet<string>>(new Set());
  const current = useRef<Attempt | undefined>(undefined);
  function move(next?: Attempt) {
    if (next?.step === "failed") finish(next.id);
    current.current = next;
    setAttempt(next);
  }
  const transfer = useTransfer();
  const pending = useIsMutating({ mutationKey });
  const cancelAfterStart = useRef(false);
  useEffect(() => {
    if (!pending && cancelAfterStart.current) {
      cancelAfterStart.current = false;
      if (!client.getQueryData(model.queryKey)?.cached) transfer("cancel");
    }
  }, [pending, client, transfer]);
  const practice = useAppStore(s => s.preferences.feedbackMode === "chatgpt_handoff");
  const captureActive = useCaptureActive();
  const waiting = attempt?.step === "waiting";
  const download = useQuery({ ...model, enabled: waiting });

  const receipts = useRef(new Map<string, { request_id: string; fingerprint: string }>());
  const recovering = useRef(new Set<string>());
  const approving = useRef(new Map<string, string>());
  const [approvalPending, setApprovalPending] = useState<string>();
  function approvalEnded(id: string, requestId?: string) {
    if (requestId && approving.current.get(id) !== requestId) return;
    approving.current.delete(id);
    setApprovalPending(current => current === id ? undefined : current);
  }
  function decline(id: string) {
    approvalEnded(id);
    clearApproval(id);
    receipts.current.delete(id);
    recovering.current.delete(id);
    finish(id, "transcript");
  }
  const [active, setActive] = useState<string>();
  // A different job may be discovered while a start or preview reply is in flight.
  const activeJob = useRef<string | undefined>(undefined);
  const watch = useCallback((id?: string) => {
    activeJob.current = id;
    setActive(id);
  }, []);
  const [stopped, setStopped] = useState<ReadonlySet<string>>(new Set());
  const stopWait = useCallback((id: string) => {
    setStopped(previous => previous.has(id) ? previous : new Set(previous).add(id));
  }, []);
  const [notices, setNotices] = useState<Notice[]>([]);
  const follow = useCallback((id: string, setup: SessionDraft, assessment?: string) => {
    const item = { id, promptText: setup.promptText, learningLanguage: setup.learningLanguage, assessment };
    // Rediscovering a job must keep the other transcript's pending notice.
    const pendingId = assessment ? current.current?.id : undefined;
    setNotices(old => [...old.filter(n => n.id !== id && (n.message || n.id === pendingId)), item]);
    if (assessment) watch(id);
  }, [watch]);
  const finish = useCallback((id: string, result?: TakePreview | "transcript" | "unconfirmed") => {
    const status = typeof result === "string" ? result : result?.status;
    if (status === "cancelled") return;
    const report = typeof result === "object" && result.status === "completed" ? result.report_id : undefined;
    const message = report ? "take.ready" : status === "unconfirmed" ? "take.unconfirmed"
      : status === "approval_required" || status === "price_unavailable" || status === "blocked" || status === "transcript" ? "take.next_step"
      : "take.not_prepared";
    setNotices(old => old.map(n => n.id === id && !n.message ? { ...n, report, message } : n));
  }, []);
  const dismiss = useCallback((id: string, assessment?: string) => {
    const matches = (n: Notice) => n.message && n.id === id && (!assessment || n.assessment === assessment);
    setNotices(old => old.some(matches) ? old.filter(n => !matches(n)) : old);
  }, []);
  // Keep the worker observable on leaving the take, independently of live capture.
  const job = useQuery({ ...previewOptions(active ?? ""), enabled: !!active,
    // Attaching the background observer must not re-read the just-opened take.
    staleTime: pollingIntervals.assessmentMs, refetchInterval: pollingIntervals.assessmentMs });
  const runningId = job.data?.status === "running" ? job.data.assessment_id : undefined;
  const cancelledWait = job.data?.status === "running" && job.data.cancel_requested;
  useEffect(() => {
    if (!active) return;
    if (missingTake(job.error)) watch(undefined);
    else if (runningId) {
      if (cancelledWait) stopWait(runningId);
      setNotices(old => old.map(n => n.id === active && n.assessment !== runningId ? { ...n, assessment: runningId } : n));
    } else if (job.data) {
      finish(active, job.data);
      watch(undefined);
    }
  }, [active, job.data?.status, runningId, cancelledWait, job.error, finish, stopWait]);
  const busy = !!active || !!approvalPending || !!attempt && !["failed", "cancelled", "notice", "unconfirmed"].includes(attempt.step);

  async function analyse(id: string, accepted?: TakePreview, approvedId?: string) {
    if (current.current?.step === "sending") return;
    const defer = () => {
      if (approvedId && savedApproval(id)?.request_id === approvedId) clearApproval(id);
      if (approvedId) recovering.current.delete(id);
      finish(id, "transcript");
      move({ id, step: "notice", message: "take.another" });
    };
    if (activeJob.current) return defer();
    const pending: Attempt = { id, step: "sending" };
    move(pending);
    const options = previewOptions(id);
    const mode = () => store.getState().preferences.feedbackMode;
    let submitting = false;
    let receiptId = approvedId;
    const discard = () => {
      if (receipts.current.get(id)?.request_id === receiptId) receipts.current.delete(id);
      if (approvedId && savedApproval(id)?.request_id === approvedId) clearApproval(id);
      if (approvedId) recovering.current.delete(id);
    };
    try {
      const preview = accepted ?? await client.fetchQuery(options);
      if (!preview || current.current !== pending || mode() === "chatgpt_handoff") { discard(); return; }
      if (!accepted && preview.status !== "ready") {
        if (preview.status === "running") watch(id);
        else finish(id, preview);
        discard();
        return;
      }
      if (!("fingerprint" in preview)) { discard(); return; }
      if (activeJob.current) return defer();
      const previous = receipts.current.get(id);
      // Running or completed jobs never reach this button. A matching ID here
      // means the previous attempt ended and this press starts a new one.
      const receipt = approvedId ? { request_id: approvedId, fingerprint: preview.fingerprint }
        : previous?.fingerprint === preview.fingerprint && previous.request_id !== preview.request_id
        ? previous
        : { request_id: crypto.randomUUID(), fingerprint: preview.fingerprint };
      receiptId = receipt.request_id;
      receipts.current.set(id, receipt);
      submitting = true;
      const job = await apiClient.analyseTake(id, preview, mode, receipt.request_id);
      if (!job) { discard(); return; }
      discard();
      await client.cancelQueries(options);
      client.setQueryData<TakePreview>(options.queryKey, { status: "running", assessment_id: job.assessment_id });
      watch(id);
      void client.invalidateQueries(options);
    } catch (error) {
      if (current.current !== pending) return;
      if (!submitting) {
        if (!missingTake(error)) finish(id);
        return;
      }
      const failure = error as ApiClientError;
      const status = failure?.responseStatus;
      const storage = takeStorageMessage(error);
      if (status && (status < 500 || status === 507) || failure?.code === "storage_error") discard();
      if (status === 409 && failure.code === "completed") {
        // The take may have no mounted reader. Recover the report with one GET, never another POST.
        try {
          const result = await client.fetchQuery({ ...options, retry: false });
          if (result?.status === "completed") return finish(id, result);
        } catch (lookup) {
          if (missingTake(lookup)) return;
        }
        finish(id, "unconfirmed");
        move({ id, step: "unconfirmed" });
      } else if (error instanceof AssessmentAgeError) {
        finish(id);
        move({ id, step: "notice", message: error.messageKey });
      } else if (storage) {
        finish(id);
        move({ id, step: "notice", message: storage });
      } else if (status >= 500 || error instanceof TypeError || ["AbortError", "TimeoutError"].includes(failure?.name)) {
        finish(id, "unconfirmed");
        move({ id, step: "unconfirmed" });
      } else {
        if (!missingTake(error)) finish(id, failure?.code === "busy" ? "transcript" : undefined);
        move({ id, step: "notice", message: failure?.code === "busy" ? "take.another"
          : failure?.code === "price_changed" ? "take.approval_price_changed"
            : failure?.code === "price_unavailable" ? "take.approval_price_unavailable"
            : failure?.code === "approval_required" ? "take.approval_confirm_again"
              : status === 409 ? "take.changed" : "take.feedback_failed" });
        void client.invalidateQueries(options);
      }
    } finally {
      if (current.current === pending) move();
    }
  }

  function approvalStarted(id: string, requestId: string) {
    approving.current.set(id, requestId);
    setApprovalPending(id);
  }

  async function approved(id: string, preview: TakeApprovalPreview, requestId: string, setup: SessionDraft) {
    // Not now can win while the approval reply is still pending.
    if (approving.current.get(id) !== requestId) return;
    approvalEnded(id, requestId);
    if (current.current?.step === "sending" || activeJob.current) {
      clearApproval(id);
      recovering.current.delete(id);
      finish(id, "transcript");
      return "busy" as const;
    }
    localStorage.setItem(approvalReceiptKey(id), JSON.stringify({ request_id: requestId,
      fingerprint: preview.fingerprint }));
    recovering.current.add(id);
    follow(id, setup);
    await analyse(id, preview, requestId);
  }

  function recover(id: string, preview: TakePreview, setup: SessionDraft) {
    const receipt = savedApproval(id);
    if (!receipt || recovering.current.has(id)) return;
    if (preview.request_id === receipt.request_id) { clearApproval(id); return; }
    if (!("fingerprint" in preview) || preview.fingerprint !== receipt.fingerprint ||
        preview.status === "price_unavailable") { clearApproval(id); return; }
    if (busy || activeJob.current || store.getState().preferences.feedbackMode === "chatgpt_handoff") return;
    recovering.current.add(id);
    follow(id, setup);
    void analyse(id, preview, receipt.request_id);
  }

  function begin(id: string) {
    if (practice || active || busy || current.current !== attempt) return;
    // Count explicit attempts, never status polls or an automatic restart after capture.
    const retry = client.getQueryData<TakeTranscript>(key(id))?.status === "failed";
    setRetried(previous => {
      const next = new Set(previous);
      if (retry) next.add(id);
      else next.delete(id);
      return next;
    });
    remember("local");
    move({ id, step: "waiting", timing: newTiming() });
    const data = client.getQueryData(model.queryKey);
    if (!data?.cached && !["running", "queued"].includes(data?.download?.status ?? "") && !shortage(data)) {
      transfer("download");
    }
  }

  async function submit(id: string, action: "start" | "cancel", pause = false) {
    const request: Attempt = { id, step: action === "start" ? "starting" : "stopping" };
    move(request);
    try {
      const result = await apiClient.takeTranscript(id, action);
      await client.cancelQueries({ queryKey: key(id) });
      client.setQueryData(key(id), result);
      if (result.status === "model") void client.invalidateQueries(model);
      if (current.current !== request) return;
      if (action === "start" && result.status === "ready") return void analyse(id);
      if (pause && (working(result) || result.status === "cancelled")) move({ id, step: "paused" });
      else if (action === "start" && working(result)) move({ id, step: "running", timing: newTiming() });
      else {
        if (pause && result.status === "ready") finish(id, "transcript");
        else if (action === "start" && result.status !== "cancelled") finish(id);
        move();
      }
    } catch (error) {
      if (current.current === request) move(missingTake(error) ? undefined : { id, step: "failed", message: takeStorageMessage(error) });
      void client.invalidateQueries({ queryKey: key(id) });
    } finally {
      if (action === "start" && current.current?.id === id && current.current.step === "stopping") {
        void submit(id, "cancel");
      }
    }
  }

  // Keep the accepted request across navigation, including the stop/exit race.
  const workerId = attempt?.step === "running" || attempt?.step === "paused" ? attempt.id : "";
  const worker = useQuery({ queryKey: key(workerId), queryFn: () => apiClient.takeTranscript(workerId),
    enabled: !!workerId, refetchInterval: pollingIntervals.liveMs, gcTime: 0 });
  useEffect(() => {
    if (!workerId || current.current !== attempt) return;
    if (missingTake(worker.error)) return move();
    if (worker.isError && !working(worker.data)) return move({ id: workerId, step: "failed" });
    if (attempt?.step === "running" && hasCapturePriority()) return void submit(workerId, "cancel", true);
    if (!worker.data || working(worker.data)) return;
    if (attempt?.step === "running" && worker.data.status === "ready") return void analyse(workerId);
    if (attempt?.step === "paused" && worker.data.status === "cancelled" && !practice && choice() === "local") {
      move({ id: workerId, step: "waiting" });
    } else {
      if (worker.data.status !== "cancelled") finish(workerId, worker.data.status === "ready" ? "transcript" : undefined);
      move();
    }
  }, [attempt, workerId, captureActive, practice, worker.data, worker.error, worker.isError, finish]);

  function cancel(id: string) {
    if (current.current?.id === id && current.current.step === "waiting") {
      cancelAfterStart.current = client.isMutating({ mutationKey }) > 0;
      move({ id, step: "cancelled" });
    }
    else if (current.current?.id === id && current.current.step === "starting") move({ id, step: "stopping" });
    else void submit(id, "cancel");
  }

  useEffect(() => {
    if (!attempt || current.current !== attempt || !waiting) return;
    const { id } = attempt;
    // Cancelling on another screen already stops the transfer. Only release the wait here.
    if (choice() !== "local") return move({ id, step: "cancelled" });
    if (store.getState().preferences.feedbackMode === "chatgpt_handoff") return cancel(id);
    if (pending || download.isFetching) return;
    if (download.isError) return move({ id, step: "failed" });
    if (download.data?.cached) {
      if (!hasCapturePriority()) void submit(id, "start");
    } else if (!["running", "queued"].includes(download.data?.download?.status ?? "")) {
      move({ id, step: "failed" });
    }
  }, [attempt, waiting, practice, captureActive, pending, download.data, download.isFetching, download.isError]);

  function forget(id: string) {
    if (current.current?.id === id) move();
    approvalEnded(id);
    recovering.current.delete(id);
    clearApproval(id);
    receipts.current.delete(id);
    if (active === id) watch(undefined);
    dismiss(id);
    client.removeQueries(previewOptions(id));
    client.removeQueries({ queryKey: key(id) });
  }
  function checked(id: string) {
    recovering.current.delete(id);
    if (current.current?.id === id && ["notice", "unconfirmed"].includes(current.current.step)) move();
  }
  return { attempt, begin, cancel, forget, practice, pending, retried, busy, analyse, checked,
    active, runningId, follow, notices, dismiss, liveRead: active ? job : workerId ? worker : undefined,
    stopped, stopWait, approvalStarted, approvalEnded,
    approvalPending, approved, recover, decline };
}

const Feedback = createContext<ReturnType<typeof useFlow> | null>(null);
export function FeedbackProvider({ children }: { children: ReactNode }) {
  const flow = useFlow();
  const here = useCurrentTake();
  useEffect(() => {
    if (here) flow.dismiss(here);
  }, [here, flow.notices, flow.dismiss]);
  return <WaitProvider running={flow.runningId}><Feedback.Provider value={flow}>{children}</Feedback.Provider></WaitProvider>;
}
export const useFeedbackFlow = () => useContext(Feedback)!;

function useCurrentTake() {
  const { pathname, search } = useLocation();
  return pathname === "/history" ? new URLSearchParams(search).get("take") : null;
}

export function FeedbackStrip() {
  const { active, attempt, busy, notices, dismiss, liveRead, stopped } = useFeedbackFlow();
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const hidden = useMenuHidden();
  const capture = useCaptureActive();
  const here = useCurrentTake();
  const running = active ?? (busy ? attempt?.id : undefined);
  // A cancelled wait can still produce a report. Announce only that result.
  const visible = (n: Notice) => !n.assessment || !stopped.has(n.assessment) || !!n.report;
  const live = running !== here && notices.find(n => n.id === running && !n.message && visible(n));
  const item = live || notices.find(n => n.message && n.id !== here && visible(n));
  if (!item || hidden || capture) return null;
  const text = item.message ?? (active || attempt?.step === "sending" ? "take.waiting"
    : attempt?.step === "waiting" ? "task.downloading" : "take.transcribing");
  return <aside key={item.assessment ?? item.id} className="feedbackStrip" data-testid="take.strip">
    <strong role="status">{t(text)}</strong>
    <span lang={item.learningLanguage}>{item.promptText}</span>
    <Link to={"/history?take=" + encodeURIComponent(item.id)} state={{ openFeedback: item.report }}>
      {t(item.report ? "take.open" : "take.return")}
    </Link>
    {live && liveRead && !missingTake(liveRead.error) && <ReadWarning reads={[liveRead]} />}
    {!live && <Button data-testid="take.dismiss" variant="quiet" onClick={() => dismiss(item.id, item.assessment)}>
      {t("primary_setup.dismiss_notice")}
    </Button>}
  </aside>;
}

type FeedbackProps = { id: string; setup: SessionDraft; sources?: TakeRead[]; audioReady?: boolean };
export function TakeFeedback(props: FeedbackProps) {
  return <TakePhases key={props.id}><FeedbackSteps {...props} /></TakePhases>;
}

function FeedbackSteps({ id, setup, sources = [], audioReady = true }: FeedbackProps) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const { active: request, attempt, begin, cancel, practice, pending, retried, busy, analyse, checked, follow,
    stopped, stopWait, approvalStarted, approvalEnded, approvalPending, approved, recover, decline } = useFeedbackFlow();
  const owner = request ?? approvalPending ?? attempt?.id;
  const other = busy && owner !== id ? owner : undefined;
  const step = attempt?.id === id ? attempt.step : undefined;
  const storage = step === "failed" ? attempt?.message : undefined;
  const transcriptRead = useQuery({
    queryKey: key(id), queryFn: () => apiClient.takeTranscript(id), gcTime: 0,
    refetchInterval: q => working(q.state.data) ? pollingIntervals.liveMs : false,
  });
  const { data, error, isError, isPending } = transcriptRead;
  const reads = [...sources, transcriptRead];
  const warning = <ReadWarning reads={reads} />;
  // Observe priority without mounting a second reader when the order changes.
  const preview = useQuery({ ...previewOptions(id), enabled: false });
  const openingReport = useLocation().state?.openFeedback;
  const status = missingTake(preview.error) ? undefined : preview.data?.status;
  const assessment = !missingTake(preview.error) && preview.data?.status === "running" ? preview.data.assessment_id : undefined;
  useEffect(() => {
    if (assessment && !request) follow(id, setup, assessment);
  }, [id, setup, assessment, request, follow]);
  const [observed] = useState(newTiming);
  useEffect(() => {
    if (step === "unconfirmed" && (status === "running" || status === "completed")) checked(id);
  }, [id, step, status, checked]);
  const online = choice() === "online";
  const download = useQuery({ ...model, enabled: audioReady && !practice && !!data && data.status !== "ready" && data.status !== "no_speech",
    refetchInterval: false });
  const cancelButton = <Button data-testid="take.cancel" disabled={step === "stopping" || data?.status === "stopping"}
    onClick={() => cancel(id)}>{t(step === "waiting" && !download.data?.cached ? "task.cancel_download" : "common.cancel")}</Button>;
  if (missingTake(error) || missingTake(preview.error)) return <RecordAgain setup={setup} reason="missing" />;
  if (step === "starting" || step === "stopping" || working(data)) return <div>
    <PhaseHeading active loading={step === "starting"} testId="take.transcribing">{t(step === "stopping" || data?.status === "stopping"
      ? "take.stopping" : "take.transcribing")}</PhaseHeading>
    {step !== "stopping" && data?.status === "transcribing" && <>
      <PhaseClock timing={attempt?.id === id ? attempt.timing ?? observed : observed} start={data.started_at} />
      <p>{t("take.can_leave")}</p>
    </>}
    {warning}
    {storage && <TakeAlert message={storage} />}
    {cancelButton}
  </div>;
  // A known job or report can be read independently of a fresh transcript.
  const ready = data?.status === "ready";
  const known = status === "running" || status === "completed" || status === "approval_required" ||
    status === "price_unavailable" || status === "storage_error";
  if (known || (!data && openingReport) || (ready && step !== "waiting")) {
    const collapse = known || step === "sending";
    const priority = status !== "ready" || preview.isError || preview.data?.earlier_unknown || step || other;
    const transcript = ready && <>
      <p data-testid="take.transcript" lang={setup.learningLanguage}>{data.text}</p>
      {data.uncertain && <p>{t("review.transcript_uncertain")}</p>}
    </>;
    const analysis = <TakeAnalysis uncertain={data?.uncertain} id={id} setup={setup} practice={practice}
      busy={busy || !audioReady || !ready} other={other} step={step}
      sources={reads}
      stopped={stopped} stopWait={stopWait}
      notice={step === "notice" ? attempt?.message : undefined} onChecked={() => checked(id)}
      onApproved={(preview, requestId) => approved(id, preview, requestId, setup)}
      onApprovalStart={requestId => approvalStarted(id, requestId)}
      onApprovalEnd={requestId => approvalEnded(id, requestId)}
      onDecline={() => decline(id)} onRecover={preview => recover(id, preview, setup)}
      onStart={data => { follow(id, setup); if (data.status === "transcribe_first") begin(id); else void analyse(id, data); }} />;
    const approvalShowsCharge = ["approval_required", "price_unavailable"].includes(preview.data?.status ?? "") &&
      ((preview.data?.cost_usd ?? 0) > 0 || preview.data?.may_have_charged);
    const analysisNode = <Fragment key="analysis">
      {preview.data?.earlier_unknown && preview.data.can_retry !== false && !approvalShowsCharge &&
        <p role="status">{t("take.unknown")}</p>}
      {analysis}
    </Fragment>;
    const transcriptNode = !ready ? null : !collapse ? <Fragment key="transcript">{transcript}</Fragment> : <details key="transcript">
        <summary data-testid="take.transcriptSummary">{t("review.transcript_title")}</summary>
        {transcript}
      </details>;
    return <section>
      {priority ? [analysisNode, transcriptNode] : [transcriptNode, analysisNode]}
    </section>;
  }
  if (isError && !data) return warning;
  if (isPending) return <><p role="status">{t("shell.loading")}</p>{warning}</>;
  if (practice) return <><p data-testid="take.practice">{t("task.practice_audio")}</p>{warning}</>;
  if (data?.status === "no_speech") return <><RecordAgain setup={setup} reason="no_speech" />{warning}</>;
  const active = !download.data?.cached && ["running", "queued"].includes(download.data?.download?.status ?? "");
  if (step === "waiting") return <>{active
    ? <><TranscriptionChoice saved onCancel={() => cancel(id)} /><PhaseClock timing={attempt?.timing ?? observed} /></>
    : <div><p role="status">{t(isRecording() ? "take.after_recording" : "shell.loading")}</p>{cancelButton}</div>}{warning}</>;
  // Follow already accepted work independently of playback. A new request still needs the file.
  if (!audioReady) return warning;
  const transferFailed = !download.data?.cached && download.data?.download?.status === "failed";
  const failed = (step === "failed" || data?.status === "failed") && !transferFailed && !download.isError;
  const recheck = (shortage(download.data) > 0 || download.isError) && !download.data?.cached;
  return <div className="accentPanel">
    {warning}
    {(step === "cancelled" || data?.status === "cancelled") &&
      <p role="status" data-testid="take.cancelled">{t("take.cancelled")}</p>}
    {online && <p data-testid="take.online">{t("task.online_unavailable")}</p>}
    {storage && <TakeAlert message={storage} />}
    {(!online || recheck) && !storage && <>
      {data?.status === "load" && <p role="alert">{t("take.load_model")}</p>}
      {data?.status === "model" && <p role="alert">{t("take.model")}</p>}
      {data?.status === "storage" && <p role="alert">{t("task.disk")}</p>}
      {failed && <p role="alert">{t("take.tx_failed")}</p>}
      <TranscriptionChoice saved />
    </>}
    {other && <OtherTake id={other} />}
    {!recheck && download.data && !download.data.cached && !active && <p>{t("take.download_first")}</p>}
    <Button size="large" data-testid="take.feedback" variant="primary"
      disabled={!!pending || download.isPending || !!other}
      onClick={() => { if (recheck) return void download.refetch(); follow(id, setup); begin(id); }}>
      {t(recheck ? "task.recheck" : online ? "task.mac" : transferFailed ? "runtime_setup.whisper_download_retry" :
        data?.status === "model" ? "task.download" :
        failed || data?.status === "load" || data?.status === "storage" ? "speak.recording_try_again" : "take.feedback")}
    </Button>
    {failed && data?.status === "failed" && retried.has(id) && <RecordAgain setup={setup} />}
  </div>;
}
