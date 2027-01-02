import { boundedAudioGraphClose, connectInputMeter, microphoneContext, rememberInputSettings } from "@/lib/setup/audioMeter";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { useAppStore, useAppStoreApi } from "@/lib/state/appStore";
import { INTERNAL_V5 } from "@/lib/navigation";
import { microphoneConstraints, microphoneErrorStatus, type MicrophoneStatus } from "@/lib/setup/microphone";
import { deviceChangeInvalidates, listAudioInputs, MICROPHONE_CHECK_MAX_AGE_DAYS, persistMicrophoneChoice, readMicrophoneChoice } from "@/lib/setup/microphoneCheck";
import { Icon } from "@/components/ui/Icon";
import { Button } from "@/components/ui/Button";
import { Select } from "@/components/ui/Field";
import { createMicrophonePcmCapture, preferredRecordingMimeType, selectMicrophoneTestSample, trimRecordedTake } from "@/lib/setup/audioCapture";
import { rememberMicrophoneCapture, type MicrophoneCaptureDiagnostic } from "@/lib/setup/microphoneDiagnostics";
import { addSettledRead, emptyLevels, inputSettled, rememberRead, SETTLE_MAX_MS, settledVerdict, SIGNAL_RMS } from "@/lib/setup/inputSettle";
import { visibleDeadline } from "@/lib/setup/windowVisibility";
import { desktopBridge, type MicrophoneInputVolume } from "@/lib/runtime/desktopBridge";
import styles from "./SetupReadinessPanel.module.css";
import panelStyles from "./MicrophoneTestPanel.module.css";

const AUDIO_GRAPH_CLOSE_TIMEOUT_MS = 8_000;

export const useMicrophoneTest = (inline = false) => {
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
  const [inUse, setInUse] = useState<{ label: string; fellBack: boolean; deviceId?: string; groupId?: string } | null>(null);
  const [captureDiagnostic, setCaptureDiagnostic] = useState<MicrophoneCaptureDiagnostic | null>(null);
  const generation = useRef(0);
  const mounted = useRef(true);
  const previewRef = useRef("");
  const playbackTimer = useRef<number | null>(null);
  const pendingClose = useRef<Promise<void>>(Promise.resolve());
  const retryNoDataRef = useRef<() => void>(() => undefined);
  const resources = useRef<{
    stream?: MediaStream; context?: AudioContext; recorder?: MediaRecorder;
    meter?: ReturnType<typeof connectInputMeter>; pcm?: ReturnType<typeof createMicrophonePcmCapture>; onEnded?: () => void;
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
    const { stream, context, recorder, meter, pcm, onEnded, deadline, interval, onVisibility, requestDeadline } = resources.current;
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
    pcm?.disconnect();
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
    setCaptureDiagnostic(null);
    setPhase("idle"); setLevel(0); setPeak(0);
    setStatus("unknown"); if (!inline) setPassed(false);
  }, [inline, release, clearPreview, setStatus, setPassed]);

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
    setCaptureDiagnostic(null);
    setLevel(0); setPeak(0); setRemaining(5); setPlaybackReady(false); setStatus("unknown"); if (!inline) setPassed(false);
    const finish = (result: MicrophoneStatus, lastLevel = 0, lastPeak = 0) => {
      if (current !== generation.current) return;
      release(true); setPhase("idle"); setLevel(lastLevel); setPeak(lastPeak); setStatus(result);
    };
    if (!navigator.mediaDevices?.getUserMedia || typeof AudioContext === "undefined" || typeof MediaRecorder === "undefined") {
      finish("unsupported"); return;
    }
    setPhase("requesting");
    // In v5 the learner can take as long as needed to answer the permission prompt.
    const requestDeadline = visibleDeadline(15_000, setWindowCovered, INTERNAL_V5);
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
      requestDeadline.resume();
      // WebKit's voice-processing capture can remain empty when its recorder starts
      // before the audio graph is running. Keep the RC2 start order.
      await Promise.race([resumed, timedOut]);
      if (current !== generation.current) return;
      requestDeadline.dispose();
      resources.current.requestDeadline = undefined;
      setWindowCovered(false);
      const track = stream.getAudioTracks()[0];
      if (!track) { finish("missing"); return; }
      // Keep the learner's pick. Only when the opened input differs from it is
      // the pick unavailable; then follow the input in use and say which it is.
      const actualDeviceId = track.getSettings?.().deviceId;
      const fellBack = Boolean(deviceId && actualDeviceId && actualDeviceId !== deviceId);
      if (fellBack) setDeviceId(actualDeviceId!);
      setInUse({ label: track.label || "", fellBack, deviceId: actualDeviceId, groupId: track.getSettings?.().groupId });
      if (track.label && (deviceId || fellBack)) persistMicrophoneChoice({
        deviceId: fellBack ? actualDeviceId! : deviceId, voiceProcessing, label: track.label,
      });
      void refreshDevices();
      rememberInputSettings(stream);
      const meter = connectInputMeter(context, stream);
      resources.current.meter = meter;
      const pcm = createMicrophonePcmCapture(context, stream);
      resources.current.pcm = pcm;
      let levels = emptyLevels(); let maxPeak = 0; let maxLevel = 0; let recentRms: number[] = [];
      let settleStartedAt = 0; let captureStartedAt = 0; let captureDeadline = 0; let listenStartedAt = 0; let stopRequestedAt = 0;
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
        stopRequestedAt = Date.now();
        resources.current.deadline = window.setTimeout(() => finish("error"), 2_000);
        try { recorder.stop(); } catch { finish("error"); }
      };
      // The five-second sample starts only after the input's gain ramp is over.
      const beginListening = () => {
        if (captureStartedAt || current !== generation.current || recorder.state !== "recording") return;
        captureStartedAt = context.currentTime || 0.000001;
        listenStartedAt = Date.now();
        pcm?.begin();
        captureDeadline = listenStartedAt + 5_000;
        setRemaining(5);
        setPhase("listening");
        window.clearTimeout(resources.current.deadline);
        resources.current.deadline = window.setTimeout(finishCapture, 5_000);
      };
      const captureReady = () => {
        if (settleStartedAt || current !== generation.current || recorder.state !== "recording") return;
        settleStartedAt = Date.now();
        // Only voice processing (VPIO) adapts its gain; a raw input is judged at once.
        if (!voiceProcessing) { beginListening(); return; }
        window.clearTimeout(resources.current.deadline);
        resources.current.deadline = window.setTimeout(beginListening, SETTLE_MAX_MS);
      };
      recorder.ondataavailable = event => { if (event.data.size) { chunks.push(event.data); captureReady(); } };
      recorder.onerror = () => finish("error");
      recorder.onstop = async () => {
        if (current !== generation.current) return;
        window.clearTimeout(resources.current.deadline);
        const result = !captureStartedAt || context.currentTime - captureStartedAt < 0.5 ? "error" : settledVerdict(levels);
        const blob = new File(chunks, "microphone-test.webm", { type: recorder.mimeType || mimeType || "audio/webm" });
        const pcmSample = pcm?.finish();
        const wallSeconds = listenStartedAt ? Math.max(0, ((stopRequestedAt || Date.now()) - listenStartedAt) / 1000) : 0;
        const settings = track.getSettings?.();
        let decodedSeconds: number | undefined;
        let outcome: "encoded" | "pcm" | "short" | "error" = "error";
        const diagnostic = () => {
          const fact: MicrophoneCaptureDiagnostic = { decodedSeconds: decodedSeconds ?? null, pcmSeconds: pcmSample?.seconds ?? null, wallSeconds,
            blobBytes: blob.size, mimeType: blob.type, chunkCount: chunks.length,
            sampleRate: settings?.sampleRate, channelCount: settings?.channelCount, outcome };
          rememberMicrophoneCapture(fact);
          setCaptureDiagnostic(fact);
        };
        // Play and judge only the settled five seconds, never the warm-up and gain
        // ramp before them. Sample-counted PCM is the fallback when WebKit's
        // encoded container is truncated or cannot be decoded for this input.
        let encoded: { file: File; duration: number } | undefined;
        if (chunks.length) {
          try {
            const trimmed = await trimRecordedTake(blob, wallSeconds);
            if (current !== generation.current) return;
            decodedSeconds = trimmed.decodedSeconds;
            encoded = trimmed;
          } catch { /* The independent PCM capture may still contain the full sample. */ }
        }
        if (current !== generation.current) return;
        const selected = selectMicrophoneTestSample(encoded, pcmSample ?? undefined, wallSeconds);
        if (!selected) {
          outcome = wallSeconds < 4.5 || (pcmSample && pcmSample.seconds < 4.5) ||
            (encoded && encoded.duration < 4.5) || (decodedSeconds !== undefined && decodedSeconds < 4.5)
            ? "short" : "error";
          diagnostic();
          if (!chunks.length && !pcmSample?.seconds) { retryNoData(maxLevel, maxPeak); return; }
          finish(outcome === "short" ? "short" : "error", maxLevel, maxPeak); return;
        }
        outcome = selected.source;
        diagnostic();
        const url = URL.createObjectURL(selected.file);
        previewRef.current = url; setPreview(url);
        // Practice takes depend on MediaRecorder and the same decoder. A full
        // live PCM sample is useful to listen to, but cannot prove that path
        // works when the encoded test file could not be trimmed at all.
        finish(selected.source === "pcm" && !encoded ? "error" : result, maxLevel, maxPeak);
      };
      const onEnded = () => finish("missing");
      resources.current.onEnded = onEnded;
      track.addEventListener("ended", onEnded, { once: true });
      window.clearTimeout(resources.current.deadline);
      setPhase("warming"); recorder.start(1000);
      const readMeter = () => {
        if (context.state !== "running") { void context.resume().catch(() => undefined); return; }
        const { rms, peak: samplePeak } = meter.read();
        const liveLevel = Math.min(100, Math.round(rms * 500));
        setLevel(liveLevel); setPeak(samplePeak);
        if (captureStartedAt) {
          levels = addSettledRead(levels, rms, samplePeak);
          maxPeak = Math.max(maxPeak, samplePeak); maxLevel = Math.max(maxLevel, liveLevel);
        } else if (settleStartedAt) {
          recentRms = rememberRead(recentRms, rms);
          if (inputSettled(recentRms, Date.now() - settleStartedAt)) beginListening();
        }
        if (rms >= SIGNAL_RMS) captureReady();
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
      finish(error instanceof Error && error.name === "TimeoutError" ? (INTERNAL_V5 ? "error" : "timeout") : microphoneErrorStatus(error));
    }
  }, [inline, release, clearPreview, setStatus, setPassed, deviceId, voiceProcessing, setDeviceId, refreshDevices]);
  retryNoDataRef.current = () => { void start(true); };

  // The macOS level of the selected input. It is read here and written only by
  // the learner's own slider move; the app never changes it by itself.
  const bridge = useMemo(() => desktopBridge.readRuntime(), []);
  const rememberedChoice = readMicrophoneChoice();
  const selectedLabel = deviceId ? devices.find(device => device.deviceId === deviceId)?.label ||
    (rememberedChoice?.deviceId === deviceId ? rememberedChoice.label : undefined) : null;
  // A level belongs to the input it was read for. After a new pick the slider
  // stays hidden until that input's own read arrives, so it can never move
  // one input while still showing another's level.
  const [volumeState, setVolumeState] = useState<{ label: string | null | undefined; volume: MicrophoneInputVolume | null }>(
    { label: undefined, volume: null });
  const inputVolume = volumeState.label === selectedLabel ? volumeState.volume : null;
  const setInputVolume = (label: string | null | undefined, volume: MicrophoneInputVolume | null) => setVolumeState({ label, volume });
  const volumeRequest = useRef(0);
  useEffect(() => {
    const request = ++volumeRequest.current;
    const read = bridge.microphoneInputVolume;
    // An input whose name is unknown cannot be matched; it gets the Sound settings fallback.
    if (!read || selectedLabel === undefined) { setInputVolume(selectedLabel, null); return; }
    void read(selectedLabel).then(
      volume => { if (mounted.current && request === volumeRequest.current) setInputVolume(selectedLabel, volume ?? null); },
      () => { if (mounted.current && request === volumeRequest.current) setInputVolume(selectedLabel, null); },
    );
    // `devices` is refreshed on every devicechange, so a new system default
    // input (same null label) is re-read too.
  }, [bridge, selectedLabel, devices]);
  // Writes go out one at a time, in the learner's order. Moves made while a
  // write is in flight collapse to the newest one, so the last move always
  // sets the final level and an older write can never land after it.
  const pendingVolumeWrite = useRef<{ label: string | null; volume: number; request: number } | null>(null);
  const volumeWriting = useRef(false);
  const drainVolumeWrites = async (write: NonNullable<typeof bridge.setMicrophoneInputVolume>) => {
    volumeWriting.current = true;
    try {
      while (pendingVolumeWrite.current) {
        const { label, volume, request } = pendingVolumeWrite.current;
        pendingVolumeWrite.current = null;
        let applied: MicrophoneInputVolume | null;
        try { applied = (await write(label, volume)) ?? null; } catch { applied = null; }
        // Only the newest request may update the slider, and only once no newer move waits.
        if (mounted.current && request === volumeRequest.current && !pendingVolumeWrite.current) setInputVolume(label, applied);
      }
    } finally {
      volumeWriting.current = false;
    }
  };
  const changeInputVolume = (volume: number) => {
    const write = bridge.setMicrophoneInputVolume;
    if (!write || selectedLabel === undefined || !inputVolume || !Number.isFinite(volume)) return;
    // A new level makes any sample or pass stale: the learner must test again.
    stop();
    const request = ++volumeRequest.current;
    setInputVolume(selectedLabel, { ...inputVolume, volume });
    pendingVolumeWrite.current = { label: selectedLabel, volume: Math.min(1, Math.max(0, volume)), request };
    if (!volumeWriting.current) void drainVolumeWrites(write);
  };
  const openSoundSettings = bridge.openSoundInputSettings
    ? () => { void bridge.openSoundInputSettings!().catch(() => undefined); } : undefined;

  const confirm = () => {
    if (status !== "needs_review" || !preview || !listened) return;
    setStatus("ready"); setPassed(true);
  };
  const reject = () => { setPassed(false); setStatus("distorted"); setListened(false); };
  const selectDevice = (id: string) => {
    stop(); setInUse(null);
    persistMicrophoneChoice({ deviceId: id, voiceProcessing, label: devices.find(device => device.deviceId === id)?.label });
    setDeviceId(id);
  };
  const changeProcessing = (enabled: boolean) => { stop(); setVoiceProcessing(enabled); };
  const enableProcessing = () => changeProcessing(true);
  return { status, passed, phase, windowCovered, level, peak, remaining, playbackReady, preview, listened, devices, deviceId, voiceProcessing,
    selectedLabel, captureDiagnostic,
    inUse, inputVolume, changeInputVolume, enableProcessing, openSoundSettings, openPrivacy: bridge.openMicrophonePrivacy,
    start: () => { void start(false); }, stop, confirm, reject, selectDevice, changeProcessing, markListened: () => setListened(true) };
};

const RETRY_STATUSES: ReadonlySet<MicrophoneStatus> = new Set(["denied", "timeout", "busy", "missing", "short", "no_data", "error", "unsupported"]);
const PERMISSION_STATUSES: ReadonlySet<MicrophoneStatus> = new Set(["denied", "timeout"]);
const LEVEL_STATUSES: ReadonlySet<MicrophoneStatus> = new Set(["quiet", "silent"]);

export function MicrophonePrivacyButton({ open, translate }: {
  open?: () => Promise<void>;
  translate: (key: string) => string;
}) {
  const [failed, setFailed] = useState(false);
  if (!open) return null;
  if (failed) return <p role="alert">{translate("runtime_setup.microphone_privacy_manual")}</p>;
  return <Button variant="primary" onClick={async () => {
    try { await open(); } catch { setFailed(true); }
  }}><Icon name="settings" size={18} />{translate("runtime_setup.microphone_open_privacy")}</Button>;
}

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
  const processingRecovery = !active && !test.voiceProcessing && ["short", "error", "no_data"].includes(test.status) &&
    (test.status !== "error" || Boolean(test.captureDiagnostic));
  const captureDiagnostic = !active && ["short", "error", "no_data"].includes(test.status)
    ? test.captureDiagnostic : null;
  const denied = INTERNAL_V5 && !active && test.status === "denied";
  const startVariant = active || reviewable || test.passed || processingRecovery || (denied && test.openPrivacy) ? "secondary" : "primary";
  const help = test.phase === "requesting" && test.windowCovered ? translate("runtime_setup.microphone_window_covered")
    : test.phase === "requesting" ? translate("runtime_setup.microphone_permission_waiting_help")
    : !active && PERMISSION_STATUSES.has(test.status) ? translate("runtime_setup.microphone_permission_blocked_help")
    : !active && test.passed ? translate("runtime_setup.microphone_test_remembered", { days: MICROPHONE_CHECK_MAX_AGE_DAYS })
    : "";
  const volumePercent = test.inputVolume ? Math.round(test.inputVolume.volume * 100) : 0;
  const tooQuiet = !active && LEVEL_STATUSES.has(test.status);
  // Too quiet says what to change: the level slider when this input has one, else Sound settings.
  const statusKey = test.phase === "requesting" && test.windowCovered ? "runtime_setup.microphone_test_covered"
    : active ? `runtime_setup.microphone_test_${test.phase}`
    : processingRecovery ? "runtime_setup.microphone_test_recover_processing"
    : test.status === "quiet" && !test.inputVolume ? "runtime_setup.microphone_test_quiet_settings"
    : `runtime_setup.microphone_test_${test.status}`;
  const showSoundSettings = !denied && Boolean(test.openSoundSettings) && (!test.inputVolume || tooQuiet);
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
          {test.deviceId && !test.devices.some(device => device.deviceId === test.deviceId) ?
            <option value={test.deviceId}>{test.selectedLabel || translate("runtime_setup.microphone_saved_device")}</option> : null}
          {test.devices.filter(device => device.deviceId).map((device, index) => (
            <option key={device.deviceId} value={device.deviceId}>{device.label || `${translate("runtime_setup.microphone_device")} ${index + 1}`}</option>
          ))}
        </Select>
        {test.inUse?.label ? <p data-testid="microphone-in-use" className={panelStyles.hint}>
          {translate(test.inUse.fellBack ? "runtime_setup.microphone_pick_unavailable" : "runtime_setup.microphone_in_use", { device: test.inUse.label })}
        </p> : null}
        <label><input type="checkbox" data-testid="microphone-processing" checked={test.voiceProcessing} disabled={active}
          onChange={event => test.changeProcessing(event.target.checked)} /> {translate("runtime_setup.microphone_processing")}</label>
        <label htmlFor="microphone-input-level">{translate("runtime_setup.microphone_test_level")}</label>
        <meter id="microphone-input-level" min={0} max={100} value={test.level}
          style={{ width: "100%", height: "1.5rem", accentColor: test.peak >= 0.98 ? "var(--color-recording)" : "var(--color-brand)" }} />
        {test.inputVolume ? <div className={panelStyles.inputVolume} data-testid="microphone-input-volume-control">
          <label htmlFor="microphone-input-volume">{translate("runtime_setup.microphone_input_volume")}</label>
          <input id="microphone-input-volume" data-testid="microphone-input-volume" type="range" min={0} max={100} step={1}
            value={volumePercent} aria-valuetext={`${volumePercent}%`} aria-describedby="microphone-input-volume-device"
            onChange={event => test.changeInputVolume(Number(event.target.value) / 100)} />
          <output htmlFor="microphone-input-volume" data-testid="microphone-input-volume-value">{volumePercent}%</output>
          <p id="microphone-input-volume-device" className={panelStyles.hint}>
            {translate("runtime_setup.microphone_input_volume_device", { device: test.inputVolume.device })}
          </p>
        </div> : null}
        {!denied && <p data-testid="microphone-level-guidance">{translate(INTERNAL_V5 ? "runtime_setup.microphone_distance"
          : test.peak >= 0.98 ? "runtime_setup.microphone_test_clipping" : "runtime_setup.microphone_adjustment")}</p>}
        {test.preview ? <div className={panelStyles.playback}>
          <p>{translate("runtime_setup.microphone_listen")}</p>
          <audio data-testid="microphone-test-playback" controls={test.playbackReady} aria-disabled={!test.playbackReady} src={test.preview} onEnded={test.markListened} />
          {!test.playbackReady ? <p role="status">{translate("runtime_setup.microphone_playback_preparing")}</p> : null}
        </div> : null}
        <div className={panelStyles.result}>
          <p role="status" className={panelStyles.status} data-testid="microphone-test-status">
            {translate(statusKey)}
          </p>
          {test.phase === "listening" ? <p data-testid="microphone-test-countdown" role="timer">{translate("runtime_setup.microphone_test_countdown", { seconds: test.remaining })}</p> : null}
          {help ? <p className={panelStyles.help} data-testid="microphone-test-help">{help}</p> : null}
          {captureDiagnostic ? <details data-testid="microphone-capture-details">
            <summary>{translate("runtime_setup.microphone_capture_details")}</summary>
            <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{JSON.stringify(captureDiagnostic, null, 2)}</pre>
          </details> : null}
          <div className={panelStyles.actions}>
            {processingRecovery ? <Button variant="primary" type="button" data-testid="microphone-enable-processing" onClick={test.enableProcessing}>
              {translate("runtime_setup.microphone_enable_processing")}
            </Button> : null}
            {reviewable ? <>
              <Button variant="primary" type="button" data-testid="microphone-test-confirm" disabled={!test.listened}
                aria-describedby={awaitingPlayback ? "microphone-confirm-hint" : undefined} onClick={test.confirm}>
                {translate("runtime_setup.microphone_confirm")}
              </Button>
              <Button type="button" data-testid="microphone-test-reject" onClick={test.reject}>
                {translate("runtime_setup.microphone_reject")}
              </Button>
            </> : null}
            {denied && <MicrophonePrivacyButton open={test.openPrivacy} translate={translate} />}
            {showSoundSettings ? <Button type="button" data-testid="microphone-open-sound-settings" onClick={test.openSoundSettings}>
              {translate("runtime_setup.microphone_open_sound_settings")}
            </Button> : null}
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
