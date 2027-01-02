import { missingTake, previewOptions, ReadWarning, type TakeRead } from "./TakeAnalysis";
import { TakeFeedback, useFeedbackFlow } from "./TakeFeedback";
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import shell from "@/components/shell/AppShell.module.css";
import { Icon } from "@/components/ui/Icon";
import { Button } from "@/components/ui/Button";
import { apiClient, ApiClientError, type RetainedTake } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { preparedTopic, useStartTask } from "@/lib/setup/useStartTask";
import { isReviewableTake, MIN_REVIEW_SECONDS } from "@/lib/recordingPolicy";
import { usePlaybackReady } from "@/lib/recording/playbackGate";
import { readDesktopRuntimeBridge } from "@/lib/runtime/desktopBridge";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { recordingBack } from "@/lib/setup/useTakeGuard";
import type { SessionDraft } from "@/lib/state/sessionDraft";
import { useAppStore } from "@/lib/state/appStore";

function useText() {
  return createTranslator(useAppStore(state => state.preferences.uiLocale));
}

export interface PendingTake {
  id: string;
  file: File;
  context: string | null; // No context for untrimmed audio. It can only be copied out.
  copied?: boolean;
}

function Player({ audio, download }: { audio: Blob; download?: string }) {
  const t = useText();
  const ready = usePlaybackReady();
  const [url, setUrl] = useState("");
  useEffect(() => {
    const source = URL.createObjectURL(audio);
    setUrl(source);
    return () => URL.revokeObjectURL(source);
  }, [audio]);
  return url ? <>
    {ready ? <audio controls style={{ width: "100%" }} src={url} /> : <>
      <Button type="button" disabled data-testid="speak.playback_waiting">{t("speak.playback_play")}</Button>
      <p role="status">{t("speak.playback_preparing")}</p>
    </>}
    {download && audio instanceof File && <a href={url} download={audio.name}>{download}</a>}
  </> : null;
}

export function SaveTake({ take, release, onCopied }: {
  take: PendingTake; release: () => Promise<void>; onCopied: () => void;
}) {
  const t = useText();
  const navigate = useNavigate();
  const modal = useRef<HTMLDialogElement>(null);
  const started = useRef(false);
  const mayBeStored = useRef(false);
  const [discarding, setDiscarding] = useState(false);
  const [discardFailed, setDiscardFailed] = useState(false);
  const title = useRef<HTMLHeadingElement>(null);
  const [failure, setFailure] = useState("");
  const [copy, setCopy] = useState<"idle" | "saving" | "error">("idle");
  const saveCopy = readDesktopRuntimeBridge().saveTakeCopy;
  const copying = copy === "saving";
  const canRetry = !discardFailed && (failure === "take.full" || failure === "take.maintenance" || failure === "take.retry_help");
  const heading = !failure ? "rehearsal.saving" : take.copied ? "take.copy_done"
    : discardFailed ? "take.discard_unconfirmed"
    : failure === "take.retry_help" ? failure : "take.keep";
  const [retriedCopy, setRetriedCopy] = useState(false);
  const help = !take.copied ? failure : retriedCopy ? "take.retry_failed" : canRetry ? "take.copied" : "";
  useEffect(() => { if (failure) title.current?.focus(); }, [failure, take.copied]);
  async function exportAudio() {
    if (!saveCopy || copying || started.current) return;
    setCopy("saving");
    try {
      const ext = take.file.name.split(".").pop()!.toLowerCase();
      const result = await saveCopy(await take.file.arrayBuffer(), ext);
      if (result === "saved") onCopied();
      setCopy("idle");
    } catch { setCopy("error"); }
  }

  useLayoutEffect(() => {
    const index = history.state?.idx;
    recordingBack.current = event => {
      event.stopImmediatePropagation();
      const delta = index - event.state?.idx;
      if (Number.isFinite(delta) && delta) history.go(delta);
    };
    const dialog = modal.current!;
    dialog.showModal();
    return () => {
      dialog.close();
      recordingBack.current = null;
    };
  }, []);

  async function leave(path: string) {
    await release();
    navigate(path, { replace: true, state: take.copied && path === "/" ? { focusTask: true } : null });
  }
  async function discard() {
    if (!await confirmLocalDraft(t("take.discard_confirm"), undefined, {
      title: t("task.confirm"), cancel: t("common.cancel"), accept: t("task.discard"),
    })) return;
    setDiscarding(true);
    if (mayBeStored.current) {
      try { await apiClient.deleteTake(take.id); }
      catch (error) {
        if (!(error instanceof ApiClientError && error.responseStatus === 404)) {
          setDiscardFailed(true);
          setDiscarding(false);
          return;
        }
      }
    }
    await leave("/");
  }
  async function save() {
    if (!take.context) { setFailure("take.untrimmed"); return; }
    if (started.current) return;
    started.current = true;
    setFailure("");
    setCopy("idle");
    try {
      await apiClient.saveTake(take.id, take.context, take.file);
    } catch (e) {
      started.current = false;
      setRetriedCopy(!!take.copied);
      const error = e instanceof ApiClientError ? e : null;
      const status = error?.responseStatus;
      // Even a 507 or maintenance conflict can follow an earlier publication.
      if (status === 409 && error?.code !== "storage_error") mayBeStored.current = false;
      else if (status !== 400) mayBeStored.current = true;
      setFailure(status === 400 || (status === 409 && error?.code !== "storage_error") ? "take.invalid"
        : status === 409 ? "take.maintenance"
        : status === 413 || status === 507 ? "take.full" : "take.retry_help");
      return;
    }
    await leave(`/history?take=${take.id}`);
  }
  useEffect(() => { void save(); }, []);

  return <dialog ref={modal} className="pendingTake" aria-labelledby="saving" onCancel={e => e.preventDefault()}>
    <header className={shell.top}><h1><span><Icon name="microphone" size={21} /></span>{t("home.title")}</h1></header>
    <section className="reading">
      {failure && !take.copied && !discardFailed && <strong>{t("take.failed")}</strong>}
      <h2 ref={title} tabIndex={-1} id="saving" aria-live="polite" aria-atomic="true">{t(heading)}</h2>
      {discardFailed ? <p role="alert">{t("take.discard_uncertain")}</p> : help && help !== heading && <p>{t(help)}</p>}
      {failure && retriedCopy && <p role="alert">{t(failure === "take.full" ? "take.free_space" : failure)}</p>}
      {copy === "error" && <p role="alert" data-testid="take.copy_error">{t("take.copy_error")}</p>}
      {/* Browsers cannot verify download completion. Only a native save releases the guard. */}
      <Player audio={take.file} download={!saveCopy && failure ? t("take.copy") : undefined} />
      {failure && <div className="micActions">
        {canRetry && <Button data-testid="take.retry" disabled={copying || discarding} variant="primary" onClick={save}>{t("take.retry")}</Button>}
        {(take.copied || discardFailed) && <Button data-testid="take.leave" disabled={copying || discarding} onClick={() => leave("/")}>
          {t(take.copied ? "take.leave" : "take.leave_anyway")}</Button>}
        {!take.copied && saveCopy && <Button data-testid="take.copy" variant={canRetry ? "secondary" : "primary"} disabled={copying || discarding} onClick={exportAudio}>
            {t(copying ? "rehearsal.saving" : "take.copy")}
          </Button>}
        {!take.copied && <Button data-testid="take.discard" disabled={copying || discarding} variant="quiet" className="discardTake" onClick={discard}>
          {t("task.discard")}</Button>}
      </div>}
    </section>
  </dialog>;
}

// Keep the clock time at capture, even when the learner changes time zones.
function takeLabel(item: RetainedTake, t: ReturnType<typeof useText>) {
  const local = item.context?.recordedAt;
  const when = local ? local.slice(0, 19).replace("T", " ") : item.localDate;
  const name = item.context?.setup.speakerId;
  return [when, name === "Learner" ? t("task.learner") : name].filter(Boolean).join(" · ");
}

function takeInfo(item: RetainedTake, t: ReturnType<typeof useText>) {
  const language = item.context?.setup.learningLanguage;
  const seconds = Math.floor(item.duration);
  const duration = Number.isFinite(seconds) && !item.unavailable
    ? Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0") : "";
  return [takeLabel(item, t), language && t(`locale.${language}`), duration].filter(Boolean).join(" · ");
}

function ShortTake({ duration, setup }: { duration: number; setup: SessionDraft }) {
  const locale = useAppStore(s => s.preferences.uiLocale);
  const t = createTranslator(locale);
  const { startAgain, busy, error } = useStartTask();
  // Never round a short recording up to the review boundary.
  const seconds = Math.floor(duration);
  const measured = seconds < 1 ? t("take.fraction") : seconds === 1 ? t("take.second")
    : t("take.measured", { seconds: seconds.toLocaleString(locale) });
  return <div className="accentPanel shortTake">
    <strong data-testid="take.measured">{measured} {t("task.target", { minimum: MIN_REVIEW_SECONDS, goal: setup.durationSec })}</strong>
    <p data-testid="take.hint">{t(`task.${preparedTopic(setup) ?? "custom"}_aim`)}</p>
    {error && <p role="alert">{t(error)}</p>}
    <Button size="large" data-testid="take.again" variant="primary" disabled={busy} onClick={() => startAgain(setup)}>
      <Icon name="microphone" size={18} />{t("review.record_again")}
    </Button>
  </div>;
}

function SavedTake({ item: entry, list }: { item: RetainedTake; list: TakeRead }) {
  // A list refresh can return just the ID when this entry is temporarily unreadable.
  const [lastReadable, setLastReadable] = useState(entry);
  useEffect(() => { if (!entry.unavailable) setLastReadable(entry); }, [entry]);
  const item = entry.unavailable ? lastReadable : entry;
  const stale = entry.unavailable && !item.unavailable;
  const t = useText();
  const navigate = useNavigate();
  const [error, setError] = useState("");
  const title = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    // A cached job can focus its waiting heading on the very first render.
    if (!title.current?.parentElement?.contains(document.activeElement)) title.current?.focus();
  }, []);
  const [deleting, setDeleting] = useState(false);
  const { id, context } = item;
  const flow = useFeedbackFlow();
  const { data: phase } = useQuery({ ...previewOptions(id), enabled: false, select: result => result.status });
  useEffect(() => {
    if (flow.active !== id && error === "take.in_use") setError("");
  }, [flow.active, id]);
  const audio = useQuery({ queryKey: ["retainedAudio", id], queryFn: () => apiClient.takeAudio(id),
    enabled: !item.unavailable, gcTime: 0, staleTime: Infinity });
  async function remove() {
    if (!await confirmLocalDraft(t("take.delete_confirm"), undefined, {
      title: t("take.delete_title"), cancel: t("common.cancel"), accept: t("settings.delete"),
    })) return;
    setDeleting(true);
    try {
      await apiClient.deleteTake(id);
      flow.forget(id);
      navigate("/history", { replace: true });
    } catch (e) {
      setError(e instanceof ApiClientError && e.responseStatus === 409 ? "take.in_use" : "take.delete_error");
      setDeleting(false);
    }
  }
  const unavailable = item.unavailable || missingTake(audio.error);
  const reads = unavailable ? [list] : [stale ? { isError: true, isFetching: list.isFetching, refetch: list.refetch } : list, audio];
  const short = !unavailable && context && !isReviewableTake(item.duration);
  const controls = <>
    <p>{t("take.retention")}</p>
    <div className="micActions">
      <Link to="/">{t("nav.practice")}</Link>
      <Link to="/history">{t("nav.recordings")}</Link>
      <Button data-testid="take.delete" disabled={deleting} variant="quiet" className="discardTake" onClick={remove}>{t("settings.delete")}</Button>
    </div>
  </>;
  return <section className="reading">
    <strong>{takeLabel(item, t)}</strong>
    {context?.stopReason && <p role="status">{t(context.stopReason)}</p>}
    <h2 ref={title} tabIndex={-1} aria-live="polite" data-testid="take.saved">
      {t(unavailable ? "take.unavailable" : short ? "take.short" : phase === "completed" ? "take.ready" : "take.saved")}
    </h2>
    {short && <>
      <p>{t("take.short_saved")}</p>
      <ShortTake duration={item.duration} setup={context.setup} />
    </>}
    {!short && context && <p data-testid="take.prompt" lang={context.setup.learningLanguage}>{context.setup.promptText}</p>}
    {!unavailable && audio.data && <Player audio={audio.data} />}
    {!unavailable && !short && context
      ? <TakeFeedback id={id} setup={context.setup} sources={reads} audioReady={!!audio.data && !stale} />
      : <ReadWarning reads={reads} />}
    {audio.isPending && !unavailable && <p role="status">{t("shell.loading")}</p>}
    {error && <p role="alert">{t(error)}</p>}
    {short ? <details>
      <summary data-testid="take.more">{t("take.more")}</summary>
      <p data-testid="take.prompt" lang={context.setup.learningLanguage}>{context.setup.promptText}</p>
      {controls}
    </details> : controls}
  </section>;
}

export function Recordings({ children }: { children: (hasTakes: boolean) => ReactNode }) {
  const t = useText();
  const location = useLocation();
  const listTitle = useRef<HTMLHeadingElement>(null);
  const focused = useRef<string | null>(null);
  const [params] = useSearchParams();
  const id = params.get("take");
  const list = useQuery({ queryKey: ["retainedTakes", id], queryFn: () => apiClient.takes(), gcTime: 0 });
  useEffect(() => {
    if (location.state?.focusRecordings && !id && !list.isPending && focused.current !== location.key) {
      listTitle.current?.focus();
      focused.current = location.key;
    }
  }, [location.state, location.key, id, list.isPending]);
  if (list.isError && (!list.data || missingTake(list.error))) return <><ReadWarning reads={[list]} />{children(false)}</>;
  if (list.isPending) return <p role="status">{t("shell.loading")}</p>;
  const selected = list.data.find(item => item.id === id);
  if (selected) return <SavedTake key={id} item={selected} list={list} />;
  return <>
    <ReadWarning reads={[list]} />
    {id && <p role="alert">{t("take.unavailable")}</p>}
    {list.data.length > 0 && <section className="reading">
      <h2 ref={listTitle} tabIndex={-1} data-testid="take.recordings-heading">{t("nav.recordings")}</h2>
      {list.data.map(item => <Link className="takeRow" key={item.id} to={`/history?take=${item.id}`}>
        <span>{takeInfo(item, t)}</span>
        {item.unavailable ? t("take.unavailable") :
          <span lang={item.context?.setup.learningLanguage}>{item.context?.setup.promptText}</span>}
      </Link>)}
    </section>}
    {children(list.data.length > 0)}
  </>;
}
