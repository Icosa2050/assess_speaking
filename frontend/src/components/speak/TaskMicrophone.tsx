import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { MicrophonePrivacyButton, useMicrophoneTest } from "@/components/setup/MicrophoneTestPanel";
import { Button } from "@/components/ui/Button";
import { Select } from "@/components/ui/Field";
import { createTranslator, resolveUiLocale } from "@/lib/i18n";
import { useAppStore } from "@/lib/state/appStore";
import { forgetInlineCheck, listAudioInputs, readInlineCheck, readMicrophoneCheck, rememberedInputMissing, rememberInlineCheck } from "@/lib/setup/microphoneCheck";
import { useCapturePriority, useTakeGuard } from "@/lib/setup/useTakeGuard";
import { watchStart } from "@/lib/setup/windowVisibility";

export type CheckedInput = { deviceId: string; groupId?: string; passedAt?: number; at: number; remembered?: boolean };
export type CheckStep = "check" | "recheck" | "interrupted" | "problem";
export type MicStep = CheckStep | CheckedInput | null;

export function useMicCue(phase?: string) {
  const cue = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (phase) cue.current?.scrollIntoView?.({ block: "nearest" });
  }, [phase]);
  return cue;
}

export function TaskMicrophone({ initial, onReady, onExit }: {
  initial: CheckStep;
  onReady: (input: CheckedInput) => void;
  onExit: (action: "cancel" | "file") => void;
}) {
  const test = useMicrophoneTest(true);
  const setStatus = useAppStore(s => s.setMicrophoneStatus);
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const language = resolveUiLocale(useAppStore(s => s.draft.learningLanguage));
  const [step, setStep] = useState(initial);
  const testing = useRef(false);
  const current = useRef(test);
  current.current = test;
  const running = step === "check" || step === "recheck";
  const cue = useMicCue(running ? test.phase : undefined);
  useCapturePriority(running);
  useTakeGuard(test.phase === "warming" || test.phase === "listening");
  const denied = test.status === "denied";
  const [levels, setLevels] = useState(Array<number>(50).fill(0));
  useEffect(() => {
    if (test.phase !== "listening") return;
    const timer = window.setInterval(() => setLevels(values => [...values.slice(1), current.current.level]), 100);
    return () => window.clearInterval(timer);
  }, [test.phase]);
  const exit = (action: "cancel" | "file") => { test.stop(); onExit(action); };

  useEffect(() => {
    if (!running) return;
    let live = true;
    testing.current = false;
    const interrupt = () => {
      if (!live) return;
      live = false;
      current.current.stop();
      setStep("interrupted");
    };
    const cleanup = watchStart(interrupt);
    const start = window.setTimeout(async () => {
      const { deviceId, voiceProcessing, passed } = current.current;
      const permission = await navigator.permissions?.query?.({ name: "microphone" as PermissionName }).catch(() => undefined);
      if (!live) return;
      if (permission?.state === "denied") {
        forgetInlineCheck();
        setStatus("denied");
        setStep("problem");
        return;
      }
      const saved = readInlineCheck(deviceId, voiceProcessing);
      const confirmed = passed && deviceId && deviceId !== "default" && readMicrophoneCheck();
      const prior = saved || (confirmed && confirmed.deviceId === deviceId && confirmed.voiceProcessing === voiceProcessing
        ? { deviceId, groupId: "" } : undefined);
      if (step === "check" && (prior || deviceId)) {
        const inputs = await listAudioInputs();
        if (!live) return;
        if (rememberedInputMissing(deviceId, inputs)) {
          current.current.selectDevice("");
          setStep("recheck");
          return;
        }
        // A WebView can hide IDs. The actual track must still match before the cue.
        if (prior && (!inputs?.some(d => d.deviceId) || inputs.some(d => d.deviceId === prior.deviceId))) {
          onReady({ deviceId: prior.deviceId, groupId: prior.groupId, passedAt: saved?.passedAt, remembered: true, at: Date.now() });
          return;
        }
      }
      forgetInlineCheck();
      if (live) { testing.current = true; current.current.start(); }
    }, 0);
    return () => { live = false; window.clearTimeout(start); cleanup(); };
  }, [running, step, onReady, setStatus]);

  useEffect(() => {
    if (!running || !testing.current || test.phase !== "idle") return;
    if (test.status === "needs_review" && test.preview) {
      const deviceId = test.inUse?.deviceId || "", groupId = test.inUse?.groupId || "";
      test.stop();
      rememberInlineCheck({ deviceId, groupId, selectedId: test.deviceId, voiceProcessing: test.voiceProcessing, passedAt: Date.now() });
      onReady({ deviceId, groupId, at: Date.now() });
    } else setStep("problem");
  }, [test.phase, test.status, test.preview, running, onReady]);

  return <section className="reading">
    {!running && <strong>{test.inUse?.label || t("runtime_setup.microphone_device")}</strong>}
    <h2 role="status" aria-live="polite" aria-atomic="true" data-testid="mic.title">
      {t(running ? "task.check" : step === "interrupted" ? "task.interrupted"
        : denied ? "task.allow" : "task.adjust")}
    </h2>
    {!running && <p>{step === "interrupted" ? t("task.visible")
      : denied ? t("runtime_setup.microphone_permission_blocked_help") : t("runtime_setup.microphone_distance")}</p>}
    <div ref={cue} className={running ? "accentPanel micCue" : "accentPanel"}
      data-timed={running && test.phase === "listening" || undefined}>
      {running ? <>
        <strong lang={language} data-testid="mic.example">{createTranslator(language)("task.example")}</strong>
        <div className="micWave" role="meter" aria-valuenow={test.level} aria-label={t("runtime_setup.microphone_test_level")}>
          {levels.map((level, i) => <i key={i} style={{ height: Math.min(100, 12 + level * 2) + "%", opacity: level ? 1 : .18 }} />)}
        </div>
        {test.phase === "listening" ? <strong className="micClock" role="timer"
          aria-label={t("runtime_setup.microphone_test_countdown", { seconds: test.remaining })}>0:0{test.remaining}</strong> :
          <span role="status">{t(test.phase === "requesting" ? "runtime_setup.microphone_permission_waiting_help"
            : test.phase === "finalizing" ? "runtime_setup.microphone_test_finalizing" : "runtime_setup.microphone_test_warming")}</span>}
        <Button data-testid="mic.cancel" onClick={() => exit("cancel")}>{t("task.stop_check")}</Button>
      </> : <>
        {step === "problem" && !denied && <p>{t(`runtime_setup.microphone_test_${test.status === "quiet" ? "quiet_settings" : test.status}`)}</p>}
        {!denied && <Select label={t("runtime_setup.microphone_device")} id="mic-device" value={test.deviceId}
          onChange={event => test.selectDevice(event.target.value)}>
          <option value="">{t("runtime_setup.microphone_default_device")}</option>
          {test.devices.filter(d => d.deviceId).map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || i + 1}</option>)}
        </Select>}
        <div className="micActions">
          {denied && <MicrophonePrivacyButton open={test.openPrivacy} translate={t} />}
          <Button data-testid="mic.retry" variant={denied && test.openPrivacy ? "secondary" : "primary"}
            onClick={() => { test.stop(); setLevels(Array(50).fill(0)); setStep("check"); }}>
            {t(denied ? "runtime_setup.microphone_test_retry" : "task.restart")}
          </Button>
        </div>
      </>}
    </div>
    {running && <p>{t("task.after_check")} {test.inUse?.label}</p>}
    <div className="micActions">
      {!running && <Button variant="quiet" onClick={() => exit("cancel")}>{t("common.cancel")}</Button>}
      <Button variant="quiet" data-testid="mic.file" onClick={() => exit("file")}>{t("task.file")}</Button>
    </div>
  </section>;
}
