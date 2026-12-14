import { boundedAudioGraphClose, connectInputMeter, microphoneContext, rememberInputSettings } from "@/lib/setup/audioMeter";
import { useCallback, useEffect, useRef, useState } from "react";

import { useAppStore, useAppStoreApi } from "@/lib/state/appStore";
import { microphoneConstraints, microphoneErrorStatus, type MicrophoneStatus } from "@/lib/setup/microphone";
import { deviceChangeInvalidates, listAudioInputs, MICROPHONE_CHECK_MAX_AGE_DAYS } from "@/lib/setup/microphoneCheck";
import { Button } from "@/components/ui/Button";
import { Select } from "@/components/ui/Field";
import { capturedAudioSeconds, preferredRecordingMimeType } from "@/lib/setup/audioCapture";
import { visibleDeadline } from "@/lib/setup/windowVisibility";
import styles from "./SetupReadinessPanel.module.css";
import panelStyles from "./MicrophoneTestPanel.module.css";

const AUDIO_GRAPH_CLOSE_TIMEOUT_MS = 8_000;

export const useMicrophoneTest = () => {
  const status = useAppStore(state => state.microphoneStatus);
  const passed = useAppStore(state => state.microphoneSetupPassed);
  const deviceId = useAppStore(state => state.microphoneDeviceId);
  const voiceProcessing = useAppStore(state => state.microphoneVoiceProcessing);
  const setDeviceId = useAppStore(state => state.setMicrophoneDeviceId);
  const setVoiceProcessing = useAppStore(state => state.setMicrophoneVoiceProcessing);
  const setStatus = useAppStore(state => state.setMicrophoneStatus);
  const setPassed = useAppStore(state => state.setMicrophoneSetupPassed);
  const storeApi = useAppStoreApi();
  const [phase, setPhase] = useState<"idle" | "requesting" | "warming" | "listening" | "finalizing">("idle");
  const [level, setLevel] = useState(0);
  const [peak, setPeak] = useState(0);
  const [remaining, setRemaining] = useState(5);
  const [playbackReady, setPlaybackReady] = useState(true);
  const [preview, setPreview] = useState("");
  const [listened, setListened] = useState(false);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [windowCovered, setWindowCovered] = useState(false);
  const generation = useRef(0);
  const mounted = useRef(true);
  const previewRef = useRef("");
  const playbackTimer = useRef<number | null>(null);
  const pendingClose = useRef<Promise<void>>(Promise.resolve());
  const retryNoDataRef = useRef<() => void>(() => undefined);
  const resources = useRef<{
    stream?: MediaStream; context?: AudioContext; recorder?: MediaRecorder;
    meter?: ReturnType<typeof connectInputMeter>; onEnded?: () => void;
    deadline?: number; interval?: number; onVisibility?: () => void;
    requestDeadline?: ReturnType<typeof visibleDeadline>;
  }>({});

  const clearPreview = useCallback(() => {
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    previewRef.current = "";
    setPreview("");
    setListened(false);
  }, []);

  const release = useCallback((preparePlayback = false) => {
    generation.current += 1;
    if (playbackTimer.current !== null) window.clearTimeout(playbackTimer.current);
    playbackTimer.current = null;
    const { stream, context, recorder, meter, onEnded, deadline, interval, onVisibility, requestDeadline } = resources.current;
    resources.current = {};
    window.clearTimeout(deadline);
    window.clearInterval(interval);
    requestDeadline?.dispose();
    if (onVisibility) document.removeEventListener("visibilitychange", onVisibility);
    if (stream && onEnded) stream.getAudioTracks()[0]?.removeEventListener?.("ended", onEnded);
    if (recorder) {
      recorder.onstop = null; recorder.onerror = null; recorder.ondataavailable = null;
      if (recorder.state !== "inactive") { try { recorder.stop(); } catch { /* Already stopped. */ } }
    }
    meter?.disconnect();
    stream?.getTracks().forEach(track => track.stop());
    if (context && context.state !== "closed") {
      const closing = context.close().catch(() => undefined);
      pendingClose.current = boundedAudioGraphClose(pendingClose.current, closing, AUDIO_GRAPH_CLOSE_TIMEOUT_MS);
    }
    const closed = pendingClose.current;
    if (stream && preparePlayback) {
      const prepared = generation.current;
      void closed.then(() => {
        if (!mounted.current || prepared !== generation.current) return;
        playbackTimer.current = window.setTimeout(() => {
          if (mounted.current && prepared === generation.current) setPlaybackReady(true);
        }, 3_500);
      });
    }
    return closed;
  }, []);

  // Permission-free enumeration can be unavailable; the default input still works.
  const refreshDevices = useCallback(async () => {
    const inputs = await listAudioInputs();
    if (mounted.current && inputs) setDevices(inputs);
    return inputs;
  }, []);

  const stop = useCallback(() => {
    release(); clearPreview();
    setPhase("idle"); setLevel(0); setPeak(0);
    setStatus("unknown"); setPassed(false);
  }, [release, clearPreview, setStatus, setPassed]);

  useEffect(() => {
    mounted.current = true;
    void refreshDevices();
    const changed = () => {
      // Permission grants may expose input labels and trigger devicechange while
      // a test is starting. Its live track is checked by the ended listener.
      // Unrelated hardware changes keep a pass for a still-connected input.
      // A late list must not judge a test or selection that started after it was requested.
      const requested = generation.current;
      const selected = storeApi.getState().microphoneDeviceId;
      void refreshDevices().then(inputs => {
        if (mounted.current && requested === generation.current && !resources.current.context &&
          selected === storeApi.getState().microphoneDeviceId && deviceChangeInvalidates(selected, inputs)) stop();
      });
    };
    navigator.mediaDevices?.addEventListener?.("devicechange", changed);
    return () => {
      mounted.current = false;
      if (playbackTimer.current !== null) window.clearTimeout(playbackTimer.current);
      navigator.mediaDevices?.removeEventListener?.("devicechange", changed);
      release();
      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
      previewRef.current = "";
    };
  }, [release, refreshDevices, stop, storeApi]);

  const start = useCallback(async (retrying = false) => {
    const previousClosed = release(); clearPreview();
    const current = generation.current;
    setLevel(0); setPeak(0); setRemaining(5); setPlaybackReady(false); setStatus("unknown"); setPassed(false);
    const finish = (result: MicrophoneStatus, lastLevel = 0, lastPeak = 0) => {
      if (current !== generation.current) return;
      release(true); setPhase("idle"); setLevel(lastLevel); setPeak(lastPeak); setStatus(result);
    };
    if (!navigator.mediaDevices?.getUserMedia || typeof AudioContext === "undefined" || typeof MediaRecorder === "undefined") {
      finish("unsupported"); return;
    }
    setPhase("requesting");
    const requestDeadline = visibleDeadline(15_000, setWindowCovered);
    resources.current.requestDeadline = requestDeadline;
    const timedOut = requestDeadline.timeout;
    try {
      const context = microphoneContext();
      resources.current.context = context;
      const resumed = context.resume();
      void resumed.catch(() => undefined);
      // Avoid overlapping WebKit voice-processing captures during rapid retries.
      await Promise.race([previousClosed, timedOut]);
      if (current !== generation.current) return;
      const streamPromise = navigator.mediaDevices.getUserMedia(microphoneConstraints(deviceId, voiceProcessing));
      let staleStreamStopped = false;
      const stopStaleStream = (stream: MediaStream) => {
        if (current !== generation.current && !staleStreamStopped) {
          staleStreamStopped = true;
          stream.getTracks().forEach(track => track.stop());
        }
      };
      void streamPromise.then(stopStaleStream, () => undefined);
      const stream = await Promise.race([streamPromise, timedOut]);
      if (current !== generation.current) { stopStaleStream(stream); return; }
      resources.current.stream = stream;
      // WebKit's voice-processing capture can remain empty when its recorder starts
      // before the audio graph is running. Keep the RC2 start order.
      await Promise.race([resumed, timedOut]);
      if (current !== generation.current) return;
      requestDeadline.dispose();
      resources.current.requestDeadline = undefined;
      setWindowCovered(false);
      const track = stream.getAudioTracks()[0];
      if (!track) { finish("missing"); return; }
      const actualDeviceId = track.getSettings?.().deviceId;
      if (actualDeviceId && actualDeviceId !== deviceId) setDeviceId(actualDeviceId);
      void refreshDevices();
      rememberInputSettings(stream);
      const meter = connectInputMeter(context, stream);
      resources.current.meter = meter;
      let signalSamples = 0; let hotSamples = 0; let maxRms = 0; let maxPeak = 0; let maxLevel = 0;
      let captureStartedAt = 0; let captureDeadline = 0;
      const mimeType = preferredRecordingMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      resources.current.recorder = recorder;
      const chunks: Blob[] = [];
      const retryNoData = (lastLevel = 0, lastPeak = 0) => {
        if (current !== generation.current) return;
        if (retrying) { finish("no_data", lastLevel, lastPeak); return; }
        const closed = release();
        setPhase("warming");
        void closed.then(() => {
          if (mounted.current && generation.current === current + 1) retryNoDataRef.current();
        });
      };
      const finishCapture = () => {
        if (current !== generation.current || recorder.state === "inactive") return;
        window.clearInterval(resources.current.interval);
        setPhase("finalizing");
        resources.current.deadline = window.setTimeout(() => finish("error"), 2_000);
        try { recorder.stop(); } catch { finish("error"); }
      };
      const captureReady = () => {
        if (captureStartedAt || current !== generation.current || recorder.state !== "recording") return;
        captureStartedAt = context.currentTime || 0.000001;
        captureDeadline = Date.now() + 5_000;
        setRemaining(5);
        setPhase("listening");
        window.clearTimeout(resources.current.deadline);
        resources.current.deadline = window.setTimeout(finishCapture, 5_000);
      };
      recorder.ondataavailable = event => { if (event.data.size) { chunks.push(event.data); captureReady(); } };
      recorder.onerror = () => finish("error");
      recorder.onstop = async () => {
        if (current !== generation.current) return;
        window.clearTimeout(resources.current.deadline);
        const result = !captureStartedAt || context.currentTime - captureStartedAt < 0.5 ? "error"
          : hotSamples >= 3 ? "clipping" : signalSamples >= 10 ? "needs_review" : maxRms > 0.001 ? "quiet" : "silent";
        if (!chunks.length) { retryNoData(maxLevel, maxPeak); return; }
        const blob = new File(chunks, "microphone-test.webm", { type: recorder.mimeType || mimeType || "audio/webm" });
        const decodedSeconds = await capturedAudioSeconds(blob, true);
        if (current !== generation.current) return;
        if (decodedSeconds === undefined || decodedSeconds < 4.5) { finish("short", maxLevel, maxPeak); return; }
        const url = URL.createObjectURL(blob);
        previewRef.current = url; setPreview(url);
        finish(result, maxLevel, maxPeak);
      };
      const onEnded = () => finish("missing");
      resources.current.onEnded = onEnded;
      track.addEventListener("ended", onEnded, { once: true });
      window.clearTimeout(resources.current.deadline);
      setPhase("warming"); recorder.start(1000);
      const readMeter = () => {
        if (context.state !== "running") { void context.resume().catch(() => undefined); return; }
        const { rms, peak: samplePeak } = meter.read();
        maxRms = Math.max(maxRms, rms); maxPeak = Math.max(maxPeak, samplePeak);
        const liveLevel = Math.min(100, Math.round(rms * 500));
        maxLevel = Math.max(maxLevel, liveLevel);
        setLevel(liveLevel); setPeak(samplePeak);
        if (rms >= 0.01) signalSamples += 1;
        if (samplePeak >= 0.98) hotSamples += 1;
        if (rms >= 0.001) captureReady();
        if (captureDeadline) setRemaining(Math.max(0, Math.ceil((captureDeadline - Date.now()) / 1000)));
      };
      resources.current.interval = window.setInterval(readMeter, 100);
      resources.current.onVisibility = () => { if (!document.hidden) readMeter(); };
      document.addEventListener("visibilitychange", resources.current.onVisibility);
      resources.current.deadline = window.setTimeout(() => retryNoData(maxLevel, maxPeak), 8_000);
    } catch (error) {
      if (current !== generation.current) return;
      // A remembered input can be gone after a restart: fall back to the system default for the retry.
      if (deviceId && (error as { name?: string } | null)?.name === "OverconstrainedError") {
        if (current === generation.current) setDeviceId("");
        finish("missing"); return;
      }
      finish(error instanceof Error && error.name === "TimeoutError" ? "timeout" : microphoneErrorStatus(error));
    }
  }, [release, clearPreview, setStatus, setPassed, deviceId, voiceProcessing, setDeviceId, refreshDevices]);
  retryNoDataRef.current = () => { void start(true); };

  const confirm = () => {
    if (status !== "needs_review" || !preview || !listened) return;
    setStatus("ready"); setPassed(true);
  };
  const reject = () => { setPassed(false); setStatus("distorted"); setListened(false); };
  const selectDevice = (id: string) => { stop(); setDeviceId(id); };
  const changeProcessing = (enabled: boolean) => { stop(); setVoiceProcessing(enabled); };
  return { status, passed, phase, windowCovered, level, peak, remaining, playbackReady, preview, listened, devices, deviceId, voiceProcessing,
    start: () => { void start(false); }, stop, confirm, reject, selectDevice, changeProcessing, markListened: () => setListened(true) };
};

const RETRY_STATUSES: ReadonlySet<MicrophoneStatus> = new Set(["denied", "timeout", "busy", "missing", "short", "no_data", "error", "unsupported"]);
const PERMISSION_STATUSES: ReadonlySet<MicrophoneStatus> = new Set(["denied", "timeout"]);

export const MicrophoneTestPanel = ({ test, translate }: {
  test: ReturnType<typeof useMicrophoneTest>;
  translate: (key: string, vars?: Record<string, string | number>) => string;
}) => {
  const active = test.phase !== "idle";
  const reviewable = !active && Boolean(test.preview) && test.status === "needs_review";
  const awaitingPlayback = reviewable && !test.listened;
  const startLabel = active ? "microphone_test_stop"
    : RETRY_STATUSES.has(test.status) ? "microphone_test_retry"
    : test.preview || test.status !== "unknown" ? "microphone_test_again"
    : null;
  // One filled button at a time: confirming a sample outranks testing again, and a pass needs no action.
  const startVariant = active || reviewable || test.passed ? "secondary" : "primary";
  const help = test.phase === "requesting" && test.windowCovered ? translate("runtime_setup.microphone_window_covered")
    : test.phase === "requesting" ? translate("runtime_setup.microphone_permission_waiting_help")
    : !active && PERMISSION_STATUSES.has(test.status) ? translate("runtime_setup.microphone_permission_blocked_help")
    : !active && test.passed ? translate("runtime_setup.microphone_test_remembered", { days: MICROPHONE_CHECK_MAX_AGE_DAYS })
    : "";
  return (
    <section id="runtime-setup-microphone" className={styles.panel} aria-labelledby="microphone-test-title">
      <div className={styles.header}>
        <h2 id="microphone-test-title" className={styles.title}>{translate("runtime_setup.microphone_test_title")}</h2>
        <p className={styles.body}>{translate("runtime_setup.microphone_test_body")}</p>
      </div>
      <div className={styles.microphoneControls}>
        <Select label={translate("runtime_setup.microphone_device")} id="microphone-device" data-testid="microphone-device" value={test.deviceId} disabled={active}
          onChange={event => test.selectDevice(event.target.value)}>
          <option value="">{translate("runtime_setup.microphone_default_device")}</option>
          {test.devices.filter(device => device.deviceId).map((device, index) => (
            <option key={device.deviceId} value={device.deviceId}>{device.label || `${translate("runtime_setup.microphone_device")} ${index + 1}`}</option>
          ))}
        </Select>
        <label><input type="checkbox" data-testid="microphone-processing" checked={test.voiceProcessing} disabled={active}
          onChange={event => test.changeProcessing(event.target.checked)} /> {translate("runtime_setup.microphone_processing")}</label>
        <label htmlFor="microphone-input-level">{translate("runtime_setup.microphone_test_level")}</label>
        <meter id="microphone-input-level" min={0} max={100} value={test.level}
          style={{ width: "100%", height: "1.5rem", accentColor: test.peak >= 0.98 ? "var(--color-recording)" : "var(--color-brand)" }} />
        <p data-testid="microphone-level-guidance">{translate(test.peak >= 0.98 ? "runtime_setup.microphone_test_clipping" : "runtime_setup.microphone_adjustment")}</p>
        {test.preview ? <div className={panelStyles.playback}>
          <p>{translate("runtime_setup.microphone_listen")}</p>
          <audio data-testid="microphone-test-playback" controls={test.playbackReady} aria-disabled={!test.playbackReady} src={test.preview} onEnded={test.markListened} />
          {!test.playbackReady ? <p role="status">{translate("runtime_setup.microphone_playback_preparing")}</p> : null}
        </div> : null}
        <div className={panelStyles.result}>
          <p role="status" className={panelStyles.status} data-testid="microphone-test-status">
            {translate(test.phase === "requesting" && test.windowCovered ? "runtime_setup.microphone_test_covered"
              : `runtime_setup.microphone_test_${active ? test.phase : test.status}`)}
          </p>
          {test.phase === "listening" ? <p data-testid="microphone-test-countdown" role="timer">{translate("runtime_setup.microphone_test_countdown", { seconds: test.remaining })}</p> : null}
          {help ? <p className={panelStyles.help} data-testid="microphone-test-help">{help}</p> : null}
          <div className={panelStyles.actions}>
            {reviewable ? <>
              <Button variant="primary" type="button" data-testid="microphone-test-confirm" disabled={!test.listened}
                aria-describedby={awaitingPlayback ? "microphone-confirm-hint" : undefined} onClick={test.confirm}>
                {translate("runtime_setup.microphone_confirm")}
              </Button>
              <Button type="button" data-testid="microphone-test-reject" onClick={test.reject}>
                {translate("runtime_setup.microphone_reject")}
              </Button>
            </> : null}
            <Button variant={startVariant} type="button" data-testid="microphone-test-start" onClick={active ? test.stop : test.start}>
              {translate(startLabel ? `runtime_setup.${startLabel}` : "runtime_setup.setup_guide_check_microphone")}
            </Button>
          </div>
          {awaitingPlayback ? <p id="microphone-confirm-hint" className={panelStyles.hint} data-testid="microphone-confirm-hint">
            {translate("runtime_setup.microphone_confirm_hint")}
          </p> : null}
        </div>
      </div>
    </section>
  );
};
