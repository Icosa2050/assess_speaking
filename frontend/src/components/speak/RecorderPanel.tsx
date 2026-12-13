import { connectInputMeter, microphoneContext, rememberInputSettings, RecordingSignal } from "@/lib/setup/audioMeter";
import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";

import { microphoneConstraints, microphoneErrorStatus, type MicrophoneStatus } from "@/lib/setup/microphone";
import { capturedAudioSeconds, preferredRecordingMimeType } from "@/lib/setup/audioCapture";
import { normalizeTakeMime } from "@/lib/state/draftStore";
import { MIN_CAPTURE_SECONDS, MIN_REVIEW_SECONDS, isReviewableTake } from "@/lib/recordingPolicy";
import { Icon } from "@/components/ui/Icon";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import type { RecordingInputMethod } from "@/lib/state/sessionDraft";

import styles from "./RecorderPanel.module.css";

type Translate = (key: string, vars?: Record<string, string | number>) => string;
type RecorderPhase = "idle" | "requesting" | "warming" | "recording" | "finalizing" | "error";
type VisualizerState = "idle" | "requesting" | "recording" | "ready" | "upload" | "error";

const MAX_RECORDING_SECONDS = 5 * 60;
const MEDIA_PERMISSION_TIMEOUT_MS = 8_000;

const recordingMimeExtension = (mimeType: string): string => {
  if (mimeType.includes("mp4")) {
    return "m4a";
  }
  if (mimeType.includes("ogg")) {
    return "ogg";
  }
  return "webm";
};


const isLocalRecordingHost = (): boolean => {
  if (typeof window === "undefined") {
    return true;
  }

  return ["localhost", "127.0.0.1", "[::1]", "::1"].includes(window.location.hostname);
};

const recordingErrorMessage = (translate: Translate, error: unknown): string => {
  if (error instanceof DOMException) {
    if (error.name === "NotAllowedError" || error.name === "SecurityError") {
      return translate("speak.recording_permission_denied");
    }
    if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
      return translate("speak.recording_device_missing");
    }
    if (error.name === "NotReadableError" || error.name === "TrackStartError") {
      return translate("speak.recording_device_busy");
    }
  }
  if (error instanceof Error && error.name === "TimeoutError") {
    return translate("speak.recording_permission_timeout");
  }

  return translate("speak.recording_failed");
};

const hiddenFileInputStyle = {
  position: "absolute",
  width: "1px",
  height: "1px",
  margin: "-1px",
  padding: 0,
  border: 0,
  overflow: "hidden",
  opacity: 0,
  clip: "rect(0 0 0 0)",
  clipPath: "inset(50%)",
  whiteSpace: "nowrap",
} as const;

const idleLevels = Array<number>(9).fill(0);

const formatClock = (totalSeconds: number): string => {
  const seconds = Math.max(0, Math.floor(totalSeconds));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
};

/** Live take length against the review minimum and the task's goal. */
const RecordingTimer = ({ elapsedSeconds, goalSeconds, recording, translate }: {
  elapsedSeconds: number;
  goalSeconds: number;
  recording: boolean;
  translate: Translate;
}) => {
  const scale = Math.max(goalSeconds, MIN_CAPTURE_SECONDS);
  const percent = (value: number) => `${Math.min(100, (value / scale) * 100)}%`;
  // Live wall-clock time runs about one encoder margin ahead of the decoded
  // take. While recording, require that margin so a take stopped the moment the
  // caption changes still decodes to the minimum. An attached take is already
  // its decoded length: judge it like the submit check, with the same margin
  // at the goal so a take stopped on "Goal reached" keeps that state.
  const margin = MIN_CAPTURE_SECONDS - MIN_REVIEW_SECONDS;
  const minimumAt = recording ? MIN_CAPTURE_SECONDS : MIN_REVIEW_SECONDS;
  const goalAt = recording ? scale : scale - margin;
  const state = elapsedSeconds >= goalAt ? "goal" : elapsedSeconds >= minimumAt ? "minimum" : "target";
  const caption = state === "goal" ? translate("speak.timer_goal_reached")
    : state === "minimum" ? translate("speak.timer_minimum_reached", { goal: goalSeconds })
      : translate("speak.timer_target", { minimum: MIN_REVIEW_SECONDS, goal: goalSeconds });
  return (
    <div className={styles.timer} data-testid="speak.recording_timer" data-timer-state={state} data-recording={recording || undefined}>
      <p className={styles.timerRow}>
        <span className={styles.timerValue} role="timer" aria-label={translate("speak.timer_label")}>{formatClock(elapsedSeconds)}</span>
        <span className={styles.timerGoal} aria-hidden="true">{`/ ${formatClock(goalSeconds)}`}</span>
      </p>
      <div className={styles.timerTrack} aria-hidden="true">
        <span className={styles.timerFill} style={{ width: percent(elapsedSeconds) }} />
        <span className={styles.timerMinimum} style={{ insetInlineStart: percent(MIN_REVIEW_SECONDS) }} />
      </div>
      <p className={styles.timerCaption} data-testid="speak.recording_timer_caption">{caption}</p>
    </div>
  );
};

export const RecorderPanel = ({
  canRemove,
  takeChangesDisabled = false,
  maxSeconds = MAX_RECORDING_SECONDS,
  goalSeconds,
  takeSeconds = null,
  hint,
  allowUpload = true,
  onRecordingActiveChange,
  onRecordingStarted,
  onPlaybackChange,
  onMicrophoneStatusChange,
  microphoneSetupPassed = false,
  microphoneDeviceId = "",
  microphoneVoiceProcessing = true,
  onSetupMicrophone,
  downloadName,
  inputMode,
  onFileSelected,
  onInputModeChange,
  onBeforeReplace,
  onPrepareRecording,
  onBeforeRemove,
  onRemove,
  previewUrl,
  preferStatusMessage = false,
  showReadyCheckpoint,
  statusMessage,
  statusTone,
  translate,
}: {
  canRemove: boolean;
  takeChangesDisabled?: boolean;
  onMicrophoneStatusChange?: (status: MicrophoneStatus) => void;
  microphoneSetupPassed?: boolean;
  microphoneDeviceId?: string;
  microphoneVoiceProcessing?: boolean;
  onSetupMicrophone?: () => void;
  maxSeconds?: number;
  /** Target take length; when set, record mode shows a timer against it. */
  goalSeconds?: number;
  /** Length of the attached take (also after draft recovery); shown on the timer when not recording. */
  takeSeconds?: number | null;
  /** Short recording rules shown under the recorder controls. */
  hint?: string;
  allowUpload?: boolean;
  onRecordingActiveChange?: (active: boolean) => void;
  onRecordingStarted?: () => void;
  onPlaybackChange?: (playing: boolean) => void;
  downloadName?: string;
  inputMode: RecordingInputMethod;
  onFileSelected: (file: File | null, durationSec?: number) => void | Promise<void>;
  onInputModeChange: (mode: RecordingInputMethod) => void;
  onBeforeReplace?: () => boolean | Promise<boolean>;
  onPrepareRecording?: () => boolean | Promise<boolean>;
  onBeforeRemove?: () => boolean | Promise<boolean>;
  onRemove: () => void;
  previewUrl: string;
  preferStatusMessage?: boolean;
  showReadyCheckpoint: boolean;
  statusMessage: string;
  statusTone: "error" | "info" | "success" | "warning";
  translate: Translate;
}) => {
  const [recorderPhase, setRecorderPhase] = useState<RecorderPhase>("idle");
  const [recorderMessage, setRecorderMessage] = useState("");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [levels, setLevels] = useState(idleLevels);
  const [signalWarning, setSignalWarning] = useState("");
  const [playbackReady, setPlaybackReady] = useState(true);
  const playbackTimer = useRef<number | null>(null);
  const playbackGeneration = useRef(0);
  const playbackNotBefore = useRef(0);
  const pendingClose = useRef<Promise<void>>(Promise.resolve());
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const meterContext = useRef<AudioContext | null>(null);
  const meterTimer = useRef<number | null>(null);
  const signal = useRef<RecordingSignal | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const discardStopRef = useRef(false);
  const recorderFailedRef = useRef(false);
  const elapsedSecondsRef = useRef(0);
  const mountedRef = useRef(true);
  const recordingMimeTypeRef = useRef("audio/webm");
  const recorderRef = useRef<MediaRecorder | null>(null);
  const requestIdRef = useRef(0);
  const startAttemptRef = useRef(0);
  const inputModeRef = useRef(inputMode);
  const takeChangesDisabledRef = useRef(takeChangesDisabled);
  const previousInputModeRef = useRef(inputMode);
  inputModeRef.current = inputMode;
  takeChangesDisabledRef.current = takeChangesDisabled;
  const confirmationPendingRef = useRef(false);
  const startedAtRef = useRef(0);
  const stoppedAtRef = useRef(0);
  const stopFallbackRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const captureReadyRef = useRef(false);

  useEffect(() => {
    onRecordingActiveChange?.(recorderPhase === "requesting" || recorderPhase === "warming" || recorderPhase === "recording" || recorderPhase === "finalizing");
  }, [onRecordingActiveChange, recorderPhase]);

  useEffect(() => {
    onPlaybackChange?.(false);
    return () => onPlaybackChange?.(false);
  }, [onPlaybackChange, previewUrl]);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const clearStopFallback = useCallback(() => {
    if (stopFallbackRef.current !== null) {
      window.clearTimeout(stopFallbackRef.current);
      stopFallbackRef.current = null;
    }
  }, []);

  const stopStream = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
  }, []);

  const cleanupRecorder = useCallback(() => {
    if (meterTimer.current !== null) window.clearInterval(meterTimer.current);
    meterTimer.current = null;
    if (meterContext.current) {
      const closing = meterContext.current.close().catch(() => undefined);
      pendingClose.current = Promise.all([pendingClose.current, closing]).then(() => undefined);
    }
    const closed = pendingClose.current;
    meterContext.current = null;
    clearTimer();
    clearStopFallback();
    const hadStream = Boolean(streamRef.current);
    stopStream();
    if (hadStream) playbackNotBefore.current = Date.now() + 3_500;
    if (playbackTimer.current !== null) window.clearTimeout(playbackTimer.current);
    const generation = ++playbackGeneration.current;
    // WebKit can reconfigure voice-processing output after capture stops. A
    // failed replacement attempt still needs to honor the earlier deadline.
    void closed.then(() => {
      if (!mountedRef.current || generation !== playbackGeneration.current) return;
      const delay = Math.max(0, playbackNotBefore.current - Date.now());
      playbackTimer.current = window.setTimeout(() => {
        if (mountedRef.current && generation === playbackGeneration.current) setPlaybackReady(true);
      }, delay);
    });
    recorderRef.current = null;
    captureReadyRef.current = false;
    startedAtRef.current = 0;
    stoppedAtRef.current = 0;
  }, [clearStopFallback, clearTimer, stopStream]);

  const finalizeRecording = useCallback(
    async (recorder: MediaRecorder) => {
      if (recorderRef.current !== recorder && chunksRef.current.length === 0) {
        return;
      }

      const finalizationId = requestIdRef.current;
      const chunks = [...chunksRef.current];
      const shouldDiscard = discardStopRef.current;
      const captureEndedAt = stoppedAtRef.current || Date.now();
      const recordedSeconds = startedAtRef.current
        ? Math.floor((Date.now() - startedAtRef.current) / 1000)
        : elapsedSecondsRef.current;
      const selectedMimeType = normalizeTakeMime(recorder.mimeType) || normalizeTakeMime(recordingMimeTypeRef.current);
      chunksRef.current = [];
      cleanupRecorder();

      if (!mountedRef.current) {
        return;
      }

      if (recorderFailedRef.current) {
        setRecorderPhase("error");
        return;
      }
      setRecorderPhase("idle");
      elapsedSecondsRef.current = recordedSeconds;
      setElapsedSeconds(recordedSeconds);

      if (shouldDiscard) {
        return;
      }

      if (chunks.length === 0) {
        setRecorderPhase("error");
        setRecorderMessage(translate("speak.recording_empty"));
        return;
      }

      if (!selectedMimeType) {
        setRecorderPhase("error");
        setRecorderMessage(translate("speak.recording_failed"));
        return;
      }

      const extension = recordingMimeExtension(selectedMimeType);
      const timestamp = new Date().toISOString().replace(/[^0-9]/g, "").slice(0, 14);
      const file = new File(chunks, `recording-${timestamp}.${extension}`, {
        type: selectedMimeType,
        lastModified: captureEndedAt,
      });
      // Saving a file cannot grant setup calibration. Preserve the take even if
      // the input needs attention, and require a new setup sample next time.
      if (signal.current) onMicrophoneStatusChange?.(signal.current.result);
      setRecorderPhase("finalizing");
      const decodedSeconds = await capturedAudioSeconds(file);
      if (!mountedRef.current || requestIdRef.current !== finalizationId) return;
      setRecorderPhase("idle");
      const duration = decodedSeconds ?? Math.max(0, recordedSeconds - (MIN_CAPTURE_SECONDS - MIN_REVIEW_SECONDS));
      setElapsedSeconds(Math.floor(duration));
      await onFileSelected(file, duration);
      if (mountedRef.current) setRecorderMessage(!isReviewableTake(duration) ? translate("speak.recording_too_short") : "");
    },
    [cleanupRecorder, maxSeconds, onFileSelected, onMicrophoneStatusChange, translate],
  );

  const stopRecording = useCallback(
    ({ discard = false } = {}) => {
      startAttemptRef.current += 1;
      confirmationPendingRef.current = false;
      requestIdRef.current += 1;
      discardStopRef.current = discard;
      const recorder = recorderRef.current;

      if (recorder && recorder.state !== "inactive") {
        try {
          recorder.requestData();
        } catch {
          // Some browsers throw if data is not ready yet; stopping still finalizes below.
        }
        stoppedAtRef.current = Date.now();
        recorder.stop();
        stopFallbackRef.current = window.setTimeout(() => {
          if (recorderRef.current === recorder) {
            finalizeRecording(recorder);
          }
        }, 1_500);
        return;
      }

      cleanupRecorder();
      if (mountedRef.current) {
        setRecorderPhase("idle");
      }
    },
    [cleanupRecorder, finalizeRecording],
  );

  useEffect(() => {
    mountedRef.current = true;

    return () => {
      mountedRef.current = false;
      if (playbackTimer.current !== null) window.clearTimeout(playbackTimer.current);
      startAttemptRef.current += 1;
      confirmationPendingRef.current = false;
      requestIdRef.current += 1;
      discardStopRef.current = true;
      const recorder = recorderRef.current;
      if (recorder && recorder.state !== "inactive") {
        try {
          recorder.stop();
        } catch {
          // The component is unmounting, so cleanup below is enough.
        }
      }
      cleanupRecorder();
    };
  }, [cleanupRecorder]);

  useEffect(() => {
    if (previousInputModeRef.current !== inputMode && inputMode !== "record") {
      stopRecording({ discard: true });
    }
    previousInputModeRef.current = inputMode;
  }, [inputMode, stopRecording]);

  // A removed take must not leave its length on the goal timer.
  useEffect(() => {
    if (goalSeconds && !previewUrl && recorderPhase === "idle") {
      elapsedSecondsRef.current = 0;
      setElapsedSeconds(0);
    }
    // Only a cleared preview resets the timer; phase changes keep the last take.
  }, [previewUrl, goalSeconds]);

  const afterConfirmation = (confirm: (() => boolean | Promise<boolean>) | undefined, accepted: () => void, denied?: () => void) => {
    const acceptIfUnlocked = () => { if (!takeChangesDisabledRef.current) accepted(); else denied?.(); };
    const decision = confirm?.() ?? true;
    if (typeof decision === "boolean") {
      if (decision) acceptIfUnlocked(); else denied?.();
      return;
    }
    void decision.then(allowed => { if (allowed) acceptIfUnlocked(); else denied?.(); }).catch(() => denied?.());
  };

  const handleModeChange = (mode: RecordingInputMethod) => {
    if (takeChangesDisabledRef.current) return;
    afterConfirmation(mode !== inputMode ? onBeforeReplace : undefined, () => {
      if (mode !== inputMode) {
        stopRecording({ discard: true });
        setRecorderMessage("");
        elapsedSecondsRef.current = 0;
        setElapsedSeconds(0);
      }
      onInputModeChange(mode);
    });
  };

  const handleStartRecording = async () => {
    if (confirmationPendingRef.current) return;
    if (takeChangesDisabledRef.current) return;
    if (inputModeRef.current !== "record" || !mountedRef.current) return;
    if (!microphoneSetupPassed) {
      setRecorderMessage(translate("speak.microphone_setup_required"));
      return;
    }
    if (typeof window !== "undefined" && window.isSecureContext === false && !isLocalRecordingHost()) {
      onMicrophoneStatusChange?.("unsupported");
      setRecorderPhase("error");
      setRecorderMessage(translate("speak.recording_secure_context_required"));
      return;
    }

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices?.getUserMedia ||
      typeof MediaRecorder === "undefined"
    ) {
      onMicrophoneStatusChange?.("unsupported");
      setRecorderPhase("error");
      setRecorderMessage(translate("speak.recording_unsupported"));
      return;
    }

    setSignalWarning("");
    const attempt = ++startAttemptRef.current;
    // Start the meter in the Record gesture. A native replacement dialog can
    // consume transient activation before microphone permission is requested.
    if (typeof AudioContext !== "undefined") {
      try { meterContext.current = microphoneContext(); void meterContext.current.resume().catch(() => undefined); }
      catch { setSignalWarning(translate("speak.meter_unavailable")); }
    }
    const armedMeter = meterContext.current;
    const attemptIsCurrent = () => mountedRef.current && startAttemptRef.current === attempt && inputModeRef.current === "record" && !takeChangesDisabledRef.current;
    const cancelStart = () => {
      if (startAttemptRef.current === attempt) {
        startAttemptRef.current += 1;
        confirmationPendingRef.current = false;
      }
      if (armedMeter && meterContext.current === armedMeter) {
        cleanupRecorder();
        if (mountedRef.current) setSignalWarning("");
      }
    };
    if (onBeforeReplace) {
      confirmationPendingRef.current = true;
      let allowed = false;
      try {
        const decision = onBeforeReplace();
        allowed = typeof decision === "boolean" ? decision : await decision;
      } catch { /* A failed dialog is a cancelled replacement. */ }
      if (!allowed || !attemptIsCurrent()) { cancelStart(); return; }
      confirmationPendingRef.current = false;
    }
    if (onPrepareRecording) {
      confirmationPendingRef.current = true;
      let prepared = false;
      try {
        prepared = await onPrepareRecording();
      } catch { /* Storage failed; keep the microphone closed. */ }
      if (!prepared || !attemptIsCurrent()) { cancelStart(); return; }
      confirmationPendingRef.current = false;
    }

    if (!attemptIsCurrent()) { cancelStart(); return; }

    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
      onPlaybackChange?.(false);
    }
    playbackGeneration.current += 1;
    if (playbackTimer.current !== null) window.clearTimeout(playbackTimer.current);
    playbackTimer.current = null;
    setPlaybackReady(false);
    setRecorderPhase("requesting");
    setRecorderMessage("");
    elapsedSecondsRef.current = 0;
    setElapsedSeconds(0);
    chunksRef.current = [];
    setLevels(idleLevels); signal.current = null;
    let requestTimeoutId: number | null = null;
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    if (!attemptIsCurrent()) { cancelStart(); return; }
    const streamPromise = navigator.mediaDevices.getUserMedia(microphoneConstraints(microphoneDeviceId, microphoneVoiceProcessing));
    streamPromise.then(
      (stream) => {
        if (requestIdRef.current !== requestId) {
          stream.getTracks().forEach((track) => track.stop());
        }
      },
      () => undefined,
    );

    try {
      const stream = await Promise.race([
        streamPromise,
        new Promise<never>((_, reject) => {
          requestTimeoutId = window.setTimeout(() => {
            const error = new Error("Microphone permission did not resolve.");
            error.name = "TimeoutError";
            reject(error);
          }, MEDIA_PERMISSION_TIMEOUT_MS);
        }),
      ]);
      if (requestTimeoutId !== null) {
        window.clearTimeout(requestTimeoutId);
      }
      if (requestIdRef.current !== requestId) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      const mimeType = preferredRecordingMimeType();
      streamRef.current = stream;
      rememberInputSettings(stream);
      captureReadyRef.current = false;
      const markCaptureReady = () => {
        if (captureReadyRef.current || requestIdRef.current !== requestId || recorderRef.current?.state !== "recording") return;
        captureReadyRef.current = true;
        startedAtRef.current = Date.now();
        setRecorderPhase("recording");
        setRecorderMessage(translate("speak.recording_speak_now"));
        timerRef.current = window.setInterval(() => {
          const nextElapsed = Math.floor((Date.now() - startedAtRef.current) / 1000);
          elapsedSecondsRef.current = nextElapsed;
          setElapsedSeconds(nextElapsed);
          if (nextElapsed >= maxSeconds && recorderRef.current?.state === "recording") {
            stoppedAtRef.current = Date.now();
            recorderRef.current.stop();
          }
        }, 1000);
      };
      if (meterContext.current) {
        const meter = connectInputMeter(meterContext.current, stream);
        const monitor = new RecordingSignal(); signal.current = monitor;
        meterTimer.current = window.setInterval(() => {
          if (meterContext.current?.state !== "running") {
            signal.current = null;
            setSignalWarning(translate("speak.meter_unavailable"));
            return;
          }
          signal.current = monitor;
          const { rms, peak } = meter.read();
          if (rms >= 0.001) markCaptureReady();
          setLevels(previous => [...previous.slice(1), Math.min(1, rms * 5)]);
          const warning = monitor.update(rms, peak);
          setSignalWarning(warning ? translate(`speak.recording_${warning}_warning`) : "");
        }, 100);
      }
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      recorderRef.current = recorder;
      recordingMimeTypeRef.current = recorder.mimeType || mimeType;
      discardStopRef.current = false;
      recorderFailedRef.current = false;

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
          markCaptureReady();
        }
      };
      recorder.onerror = (event) => {
        recorderFailedRef.current = true;
        cleanupRecorder();
        if (!mountedRef.current) {
          return;
        }
        const error = "error" in event ? event.error : undefined;
        setRecorderPhase("error");
        onMicrophoneStatusChange?.(microphoneErrorStatus(error));
        setRecorderMessage(recordingErrorMessage(translate, error));
      };
      recorder.onstop = () => { void finalizeRecording(recorder); };

      setRecorderPhase("warming");
      recorder.start(1_000);
      onRecordingStarted?.();
    } catch (error) {
      if (requestTimeoutId !== null) {
        window.clearTimeout(requestTimeoutId);
      }
      if (requestIdRef.current !== requestId) {
        cleanupRecorder();
        return;
      }
      requestIdRef.current += 1;
      cleanupRecorder();
      if (!mountedRef.current) {
        return;
      }
      setRecorderPhase("error");
      onMicrophoneStatusChange?.(error instanceof Error && error.name === "TimeoutError" ? "timeout" : microphoneErrorStatus(error));
      setRecorderMessage(recordingErrorMessage(translate, error));
    }
  };

  const visibleStatusMessage =
    inputMode === "upload"
      ? statusMessage
      : recorderPhase === "finalizing"
      ? translate("speak.recording_checking")
      : recorderPhase === "requesting"
      ? translate("speak.recording_requesting")
      : recorderPhase === "warming"
      ? translate("speak.recording_warming")
      : recorderPhase === "recording"
        ? elapsedSeconds === 0 ? translate("speak.recording_speak_now") : translate("speak.recording_live", { seconds: elapsedSeconds })
        : preferStatusMessage && recorderPhase === "idle" ? statusMessage : recorderMessage || statusMessage;
  const visibleStatusTone =
    inputMode === "upload"
      ? statusTone
      : recorderPhase === "error"
        ? "error"
        : recorderPhase === "recording"
          ? "warning"
          : statusTone;
  const visualizerState: VisualizerState =
    inputMode === "upload"
      ? "upload"
      : recorderPhase === "recording"
        ? "recording"
        : recorderPhase === "requesting" || recorderPhase === "warming"
          ? "requesting"
          : recorderPhase === "error" || visibleStatusTone === "error"
            ? "error"
            : previewUrl || visibleStatusTone === "success"
              ? "ready"
              : "idle";

  return (
    <Card as="section"
      className={styles.panel}
      data-testid="speak.recording_panel"
      data-semantic-id="speak.recording_panel"
    >
      <h2 className={styles.title}>
        {translate("speak.recording_title")}
      </h2>
      <p className={styles.body}>
        {translate("speak.recording_body")}
      </p>
      <div
        role="img"
        aria-label={visibleStatusMessage}
        className={styles.visualizer}
        data-recording-state={visualizerState}
        data-testid="speak.recording_visualizer"
        data-semantic-id="speak.recording_visualizer"
      >
        <div className={styles.visualizerBars} aria-hidden="true">
          {levels.map((scale, index) => (
            <span
              key={index}
              className={styles.visualizerBar}
              style={
                {
                  "--bar-delay": `${index * 90}ms`,
                  "--bar-height": `${0.15 + scale * 4}rem`,
                } as CSSProperties
              }
            />
          ))}
        </div>
      </div>
      {goalSeconds && inputMode === "record" ? (
        <RecordingTimer goalSeconds={goalSeconds}
          elapsedSeconds={recorderPhase === "recording" || takeSeconds === null ? elapsedSeconds : takeSeconds}
          recording={recorderPhase === "recording"} translate={translate} />
      ) : null}
      {signalWarning && <p role="status" data-testid="speak.signal_warning">{signalWarning}</p>}
      <div
        aria-label={translate("speak.input_method")}
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "0.625rem",
        }}
      >
        <Button
          type="button"
          onClick={() => handleModeChange("record")}
          disabled={takeChangesDisabled}
          className={`${styles.controlButton} ${inputMode === "record" ? styles.modeSelected : ""}`}
          aria-pressed={inputMode === "record"}
          data-testid="speak.input_mode_record"
          data-semantic-id="speak.input_mode_record"
        >
          <Icon className={styles.controlIcon} name="microphone" size={18} />
          {translate("speak.input_method_record")}
        </Button>
        {allowUpload && <Button
          type="button"
          onClick={() => handleModeChange("upload")}
          disabled={takeChangesDisabled}
          className={`${styles.controlButton} ${inputMode === "upload" ? styles.modeSelected : ""}`}
          aria-pressed={inputMode === "upload"}
          data-testid="speak.input_mode_upload"
          data-semantic-id="speak.input_mode_upload"
        >
          <Icon className={styles.controlIcon} name="upload" size={18} />
          {translate("speak.input_method_upload")}
        </Button>}
      </div>
      {inputMode === "record" ? (
        <div
          style={{
            display: "grid",
            gap: "0.625rem",
          }}
        >
          {!microphoneSetupPassed ? <div data-testid="speak.microphone_setup_required">
            <p>{translate("speak.microphone_setup_required")}</p>
            {onSetupMicrophone ? <Button type="button" data-testid="speak.microphone_setup" onClick={onSetupMicrophone} disabled={takeChangesDisabled}>
              {translate("runtime_setup.setup_guide_check_microphone")}
            </Button> : null}
          </div> : null}
          <Button
            type="button"
            variant="primary"
            size="large"
            onClick={handleStartRecording}
            disabled={takeChangesDisabled || !microphoneSetupPassed || recorderPhase === "requesting" || recorderPhase === "warming" || recorderPhase === "recording" || recorderPhase === "finalizing"}
            aria-pressed={recorderPhase === "recording"}
            className={styles.controlButton}
            data-testid="speak.record_start"
            data-semantic-id="speak.record_start"
          >
            <Icon className={styles.controlIcon} name="microphone" size={18} />
            {translate("speak.recording_start")}
          </Button>
          {recorderPhase === "recording" || recorderPhase === "warming" ? (
            <Button
              type="button"
              variant="primary"
              size="large"
              onClick={() => stopRecording()}
              className={`${styles.controlButton} ${styles.stopControl}`}
              data-testid="speak.record_stop"
              data-semantic-id="speak.record_stop"
            >
              <Icon className={styles.controlIcon} name="stop" size={18} />
              {translate("speak.recording_stop")}
            </Button>
          ) : null}
        </div>
      ) : (
        <label
          htmlFor="speak-upload-input"
          className={styles.uploadControl}
        >
          <span>{translate("speak.upload")}</span>
          <span className={styles.uploadChoose}>
            <Icon className={styles.controlIcon} name="upload" size={18} />
            {translate("speak.upload_choose")}
          </span>
          <input
            id="speak-upload-input"
            type="file"
            disabled={takeChangesDisabled}
            accept="audio/*,video/mp4,.mp4"
            aria-label={translate("speak.upload")}
            onChange={(event) => {
              const input = event.currentTarget;
              if (takeChangesDisabledRef.current) { input.value = ""; return; }
              const file = input.files?.[0] ?? null;
              afterConfirmation(onBeforeReplace, () => { void onFileSelected(file); }, () => { input.value = ""; });
            }}
            style={hiddenFileInputStyle}
            data-testid="speak.upload_input"
            data-semantic-id="speak.upload_input"
          />
        </label>
      )}
      {inputMode === "upload" ? (
        <p className={styles.body}>
          {translate("speak.upload_help")}
          {" "}{translate("speak.upload_mp4_hint")}
        </p>
      ) : null}
      {hint ? (
        <p className={styles.hint} data-testid="speak.minimum_duration" data-semantic-id="speak.minimum_duration">
          {hint}
        </p>
      ) : null}
      <p
        id="speak-recording-status"
        aria-live="polite"
        className={styles.status}
        data-tone={visibleStatusTone}
        data-testid="speak.recording_status"
        data-semantic-id="speak.recording_status"
      >
        {visibleStatusMessage}
      </p>
      {previewUrl ? (
        <>
        <audio
          ref={audioRef}
          controls={playbackReady}
          aria-disabled={!playbackReady}
          src={previewUrl}
          onPlay={() => onPlaybackChange?.(true)}
          onPause={() => onPlaybackChange?.(false)}
          onEnded={() => onPlaybackChange?.(false)}
          style={{
            width: "100%",
          }}
        />
        {!playbackReady ? <p role="status">{translate("speak.playback_preparing")}</p> : null}
        <a href={previewUrl} download={downloadName || "practice-recording.webm"} data-testid="speak.download_recording">
          {translate("speak.download_recording")}
        </a>
        </>
      ) : null}
      {showReadyCheckpoint ? (
        <div
          className={styles.readyCheckpoint}
          data-testid="speak.recording_ready_checkpoint"
          data-semantic-id="speak.recording_ready_checkpoint"
        >
          <strong className={styles.readyTitle}>
            <Icon name="check" size={17} />
            {translate("speak.recording_ready_checkpoint_title")}
          </strong>
          <p className={styles.body}>
            {translate("speak.recording_ready_checkpoint_body")}
          </p>
        </div>
      ) : null}
      {canRemove ? (
        <Button
          type="button"
          disabled={takeChangesDisabled}
          onClick={() => afterConfirmation(onBeforeRemove ?? onBeforeReplace, onRemove)}
          {...{
            "data-testid": "speak.remove_recording",
            "data-semantic-id": "speak.remove_recording",
          }}
        >
          {translate("speak.remove_recording")}
        </Button>
      ) : null}
    </Card>
  );
};
