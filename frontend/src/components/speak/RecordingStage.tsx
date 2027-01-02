import { useLayoutEffect, useRef, type RefObject } from "react";
import { recordingBack } from "@/lib/setup/useTakeGuard";
import { Button } from "@/components/ui/Button";
import { Icon } from "@/components/ui/Icon";
import { MIN_REVIEW_SECONDS } from "@/lib/recordingPolicy";

const silenceKey = "vostavo.stop-on-silence.v1";
let sessionChoice: boolean | undefined;
export function stopOnSilence() {
  try { return sessionChoice ?? (localStorage.getItem(silenceKey) !== "off"); }
  catch { return sessionChoice ?? true; }
}
export function chooseSilenceStop(on: boolean) {
  try { localStorage.setItem(silenceKey, on ? "on" : "off"); sessionChoice = undefined; }
  catch { sessionChoice = on; }
}

export interface LiveTask {
  stage?: RefObject<HTMLDivElement | null>;
  language: string;
  prompt: string;
  goal?: string;
  number: number;
  onDiscard?: () => void;
}

export function RecordingStage({ task, t, clock, seconds, target, level, signal, warning, keep, stop, paused, pause, resume, discard, auto }: {
  task: LiveTask;
  t: (key: string, vars?: Record<string, string | number>) => string;
  clock: (value: number) => string;
  seconds: number; target: number; level: number;
  auto: boolean; paused: boolean; pause: () => void; resume: () => void; discard: () => void;
  signal: string; warning: number; keep: () => void; stop: () => void;
}) {
  const entry = useRef(history.state?.idx);
  const area = useRef<HTMLDivElement>(null);
  const action = useRef<HTMLButtonElement>(null);
  const stopButton = useRef<HTMLButtonElement>(null);
  const warningVisible = warning > 0;
  useLayoutEffect(() => {
    const button = stopButton.current;
    if (!button) return;
    // Keep the same keyboard target, even when the prompt or download panel scrolls.
    const place = () => {
      const top = button.parentElement!.getBoundingClientRect().top;
      const bottom = window.innerHeight - button.offsetHeight - 12;
      button.style.translate = `0 ${Math.max(12, Math.min(top, bottom)) - top}px`;
    };
    place();
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(place) : null;
    observer?.observe(document.body);
    window.addEventListener("scroll", place, true);
    window.addEventListener("resize", place);
    return () => {
      observer?.disconnect();
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
    };
  }, [paused, warningVisible, signal]);
  useLayoutEffect(() => {
    if (!paused) (warningVisible ? action : area).current?.focus();
  }, [paused, warningVisible]);
  useLayoutEffect(() => {
    // BrowserRouter observes popstate after the history position has moved.
    // Restore the same entry before it can unmount the active recorder.
    const back = (event: PopStateEvent) => {
      event.stopImmediatePropagation();
      const delta = entry.current - event.state?.idx;
      if (Number.isFinite(delta) && delta) history.go(delta);
      if (delta !== 0 && !paused) pause();
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.repeat) (paused ? resume : pause)();
    };
    recordingBack.current = back;
    window.addEventListener("keydown", escape);
    return () => {
      recordingBack.current = null;
      window.removeEventListener("keydown", escape);
    };
  }, [paused, pause, resume]);
  if (paused) return <section className="reading">
    <strong role="status">{t("task.paused")}</strong>
    <h2>{t("task.confirm")}</h2>
    <span role="timer" aria-live="off">{clock(seconds)}</span>
    <p>{t("task.before_discard")}</p>
    <div className="micActions">
      <Button variant="primary" data-testid="record.resume" onClick={resume} autoFocus>{t("task.resume")}</Button>
      <Button variant="danger" data-testid="record.confirm" onClick={discard}>{t("task.discard")}</Button>
    </div>
  </section>;
  const scale = Math.max(MIN_REVIEW_SECONDS, target);
  return <section className="reading">
    <strong>{t("task.take", { n: task.number })}</strong>
    <h2 data-testid="record.question" lang={task.language}>{task.prompt}</h2>
    {task.goal && <p>{task.goal}</p>}
    <div className="recordStage" ref={area} tabIndex={-1} role="group" aria-label={t("task.live")} data-testid="record.area">
      <h3 role="status"><i />{t("task.live")}</h3>
      <span className="recordClock" role="timer" aria-live="off">{clock(seconds)}</span>
      <div className="recordLevel">
        <Icon name="microphone" size={18} />
        <span role="meter" aria-label={t("runtime_setup.microphone_test_level")} aria-valuenow={Math.round(level * 100)}>
          <i style={{ transform: `scaleX(${level})` }} />
        </span>
      </div>
      <div className="recordTrack">
        <progress value={Math.min(scale, seconds)} max={scale} aria-label={t("speak.timer_label")} />
        <i style={{ left: Math.min(99, 100 * MIN_REVIEW_SECONDS / scale) + "%" }} />
        <div><span>{clock(MIN_REVIEW_SECONDS)} · {t("task.minimum")}</span>
          <span>{clock(target)} · {t("task.aim")}</span></div>
      </div>
      {signal && <p role="status">{signal}</p>}
      {warning > 0 && <div role="alert" data-testid="speak.silence_warning">
        <p>{t("speak.recording_silence_warning", { seconds: 5 })}</p>
        <span aria-hidden="true">{warning} s</span>
        <button type="button" ref={action} onClick={keep} data-testid="speak.keep_recording">{t("speak.recording_keep_recording")}</button>
      </div>}
      <div className="stopAnchor">
        <button ref={stopButton} type="button" className="recordStop" onClick={stop} data-testid="speak.record_stop">
          <Icon name="stop" size={18} />{t("speak.recording_stop")}
        </button>
      </div>
      <p aria-live="polite">{t(seconds >= target ? "task.reached" : auto ? "task.auto" : "task.cap")}</p>
    </div>
    <Button variant="quiet" className="discardTake" data-testid="record.discard" onClick={pause}>{t("task.discard")}</Button>
  </section>;
}
