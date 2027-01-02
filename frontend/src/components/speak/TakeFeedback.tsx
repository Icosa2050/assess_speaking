import { Link } from "react-router-dom";
import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { useIsMutating, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/Button";
import { mutationKey, shortage, TranscriptionChoice, useTransfer } from "@/components/task/TranscriptionChoice";
import { apiClient, type TakeTranscript } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { pollingIntervals } from "@/lib/query/queryClient";
import { choice, remember } from "@/lib/setup/transcriptionChoice";
import { useStartTask } from "@/lib/setup/useStartTask";
import { hasCapturePriority, isRecording, useCaptureActive } from "@/lib/setup/useTakeGuard";
import { LOCAL_WHISPER_MODEL, whisperStatusQueryOptions } from "@/lib/setup/useWhisperModelDownload";
import { useAppStore, useAppStoreApi } from "@/lib/state/appStore";
import type { SessionDraft } from "@/lib/state/sessionDraft";

const model = whisperStatusQueryOptions(LOCAL_WHISPER_MODEL);
const key = (id: string) => ["takeTranscript", id];
const working = (data?: TakeTranscript) => data?.status === "transcribing" || data?.status === "stopping";
type Attempt = { id: string; step: "waiting" | "starting" | "running" | "paused" | "stopping" | "cancelled" | "failed" };

// Only this window's explicit press can advance from download to transcription.
// Navigation preserves it. A new app session only reads the stored result.
function useFlow() {
  const client = useQueryClient();
  const store = useAppStoreApi();
  const [attempt, setAttempt] = useState<Attempt>();
  const [retried, setRetried] = useState<ReadonlySet<string>>(new Set());
  const current = useRef<Attempt | undefined>(undefined);
  function move(next?: Attempt) {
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

  function begin(id: string) {
    if (practice || current.current && !["failed", "cancelled"].includes(current.current.step)) return;
    // Count explicit attempts, never status polls or an automatic restart after capture.
    const retry = client.getQueryData<TakeTranscript>(key(id))?.status === "failed";
    setRetried(previous => {
      const next = new Set(previous);
      if (retry) next.add(id);
      else next.delete(id);
      return next;
    });
    remember("local");
    move({ id, step: "waiting" });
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
      if (pause && (working(result) || result.status === "cancelled")) move({ id, step: "paused" });
      else if (action === "start" && working(result)) move({ id, step: "running" });
      else move();
    } catch {
      if (current.current === request) move({ id, step: "failed" });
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
    if (worker.isError) return move({ id: workerId, step: "failed" });
    if (attempt?.step === "running" && hasCapturePriority()) return void submit(workerId, "cancel", true);
    if (!worker.data || working(worker.data)) return;
    if (attempt?.step === "paused" && worker.data.status === "cancelled" && !practice && choice() === "local") {
      move({ id: workerId, step: "waiting" });
    } else move();
  }, [attempt, workerId, captureActive, practice, worker.data, worker.isError]);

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
    client.removeQueries({ queryKey: key(id) });
  }
  return { attempt, begin, cancel, forget, practice, pending, retried };
}

const Feedback = createContext<ReturnType<typeof useFlow> | null>(null);
export function FeedbackProvider({ children }: { children: ReactNode }) {
  const flow = useFlow();
  return <Feedback.Provider value={flow}>{children}</Feedback.Provider>;
}
export const useFeedbackFlow = () => useContext(Feedback)!;

function RecordAgain({ setup, silent = false }: { setup: SessionDraft; silent?: boolean }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const { startAgain, busy, error } = useStartTask();
  return <>
    {silent && <p role="status">{t("take.no_speech")}</p>}
    {error && <p role="alert">{t(error)}</p>}
    <Button variant={silent ? "primary" : "secondary"} disabled={busy} onClick={() => startAgain(setup)}>{t("review.record_again")}</Button>
  </>;
}

function OtherTake({ id }: { id: string }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  return <p role="status">{t("take.other_busy")}{" "}
    <Link to={"/history?take=" + encodeURIComponent(id)}>{t("take.return")}</Link>
  </p>;
}

export function TakeFeedback({ id, setup }: { id: string; setup: SessionDraft }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const { attempt, begin, cancel, practice, pending, retried } = useFeedbackFlow();
  const other = attempt && attempt.id !== id && !["failed", "cancelled"].includes(attempt.step) ? attempt.id : undefined;
  const step = attempt?.id === id ? attempt.step : undefined;
  const { data, isError, isPending, refetch } = useQuery({
    queryKey: key(id), queryFn: () => apiClient.takeTranscript(id), gcTime: 0,
    refetchInterval: q => working(q.state.data) ? pollingIntervals.liveMs : false,
  });
  const online = choice() === "online";
  const download = useQuery({ ...model, enabled: !practice && !!data && data.status !== "ready" && data.status !== "no_speech",
    refetchInterval: false });
  const cancelButton = <Button data-testid="take.cancel" disabled={step === "stopping" || data?.status === "stopping"}
    onClick={() => cancel(id)}>{t(step === "waiting" && !download.data?.cached ? "task.cancel_download" : "common.cancel")}</Button>;
  if (step === "starting" || step === "stopping" || working(data)) return <div>
    <p role="status" data-testid="take.transcribing">{t(step === "stopping" || data?.status === "stopping"
      ? "take.stopping" : "take.transcribing")}</p>
    {isError && <p role="alert">{t("take.load_error")}</p>}
    {cancelButton}
  </div>;
  if (isError) return <Button onClick={() => void refetch()}>{t("task.recheck")}</Button>;
  if (isPending) return <p role="status">{t("shell.loading")}</p>;
  if (data?.status === "ready") return <section>
    <p data-testid="take.transcript" lang={setup.learningLanguage}>{data.text}</p>
    {data.uncertain && <p>{t("review.transcript_uncertain")}</p>}
    {!practice && <p role="status">{t("take.next")}</p>}
  </section>;
  if (practice) return <p data-testid="take.practice">{t("task.practice_audio")}</p>;
  if (data?.status === "no_speech") return <RecordAgain silent setup={setup} />;
  const active = !download.data?.cached && ["running", "queued"].includes(download.data?.download?.status ?? "");
  if (step === "waiting") return active
    ? <TranscriptionChoice saved onCancel={() => cancel(id)} />
    : <div><p role="status">{t(isRecording() ? "take.after_recording" : "shell.loading")}</p>{cancelButton}</div>;
  const transferFailed = !download.data?.cached && download.data?.download?.status === "failed";
  const failed = (step === "failed" || data?.status === "failed") && !transferFailed && !download.isError;
  const recheck = (shortage(download.data) > 0 || download.isError) && !download.data?.cached;
  return <div className="accentPanel">
    {(step === "cancelled" || data?.status === "cancelled") &&
      <p role="status" data-testid="take.cancelled">{t("take.cancelled")}</p>}
    {online && <p data-testid="take.online">{t("task.online_unavailable")}</p>}
    {(!online || recheck) && <>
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
      onClick={() => recheck ? void download.refetch() : begin(id)}>
      {t(recheck ? "task.recheck" : online ? "task.mac" : transferFailed ? "runtime_setup.whisper_download_retry" :
        data?.status === "model" ? "task.download" :
        failed || data?.status === "load" || data?.status === "storage" ? "speak.recording_try_again" : "take.feedback")}
    </Button>
    {failed && data?.status === "failed" && retried.has(id) && <RecordAgain setup={setup} />}
  </div>;
}
