import { boundedAudioGraphClose, connectInputMeter, microphoneContext, rememberInputSettings, RecordingSignal } from "@/lib/setup/audioMeter";
import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";

import { microphoneConstraints, microphoneErrorStatus, type MicrophoneStatus } from "@/lib/setup/microphone";
import { capturedAudioSeconds, preferredRecordingMimeType, trimRecordedTake } from "@/lib/setup/audioCapture";
import { INTERNAL_V5 } from "@/lib/navigation";
import { bindInlineGroup, forgetInlineCheck, listAudioInputs, rememberedInputMissing } from "@/lib/setup/microphoneCheck";
import { addSettledRead, emptyLevels, settledVerdict, SETTLE_MIN_MS } from "@/lib/setup/inputSettle";
import { normalizeTakeMime } from "@/lib/state/draftStore";
import { MIN_CAPTURE_SECONDS, MIN_REVIEW_SECONDS, isReviewableTake } from "@/lib/recordingPolicy";
import { reportPlaybackGate } from "@/lib/recording/playbackGate";
import { createPortal } from "react-dom";
import { RecordingStage, stopOnSilence, type LiveTask } from "./RecordingStage";
import { useCapturePriority, useHideMenu } from "@/lib/setup/useTakeGuard";
import type { CheckedInput } from "./TaskMicrophone";
import { visibleDeadline, watchStart, windowIsCovered } from "@/lib/setup/windowVisibility";
import { Icon } from "@/components/ui/Icon";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import type { RecordingInputMethod } from "@/lib/state/sessionDraft";

import styles from "./RecorderPanel.module.css";

type Translate = (key: string, vars?: Record<string, string | number>) => string;
type Interruption = "lost" | "muted" | "gap" | "denied";
const interruptionMessage = (reason: Interruption) => reason === "gap" ? "task.interrupted_take"
  : reason === "denied" ? "task.withdrawn" : `speak.recording_input_${reason}_saved`;
type RecorderPhase = "idle" | "requesting" | "warming" | "recording" | "finalizing" | "error";
type VisualizerState = "idle" | "requesting" | "recording" | "ready" | "upload" | "error";

const MAX_RECORDING_SECONDS = 5 * 60;
const RECORDER_TIMESLICE_MS = 1_000;
const MAX_CAPTURE_BYTES = 32 * 1024 * 1024;
const SILENCE_BEFORE_SPEECH_MS = 30_000;
const SILENCE_AFTER_SPEECH_MS = 20_000;
const SILENCE_WARNING_MS = 5_000;
const METER_SAMPLE_STALE_MS = 1_000;
const MEDIA_PERMISSION_TIMEOUT_MS = 8_000;
const AUDIO_GRAPH_RESUME_TIMEOUT_MS = 8_000;
// VPIO can take about three seconds to deliver input on macOS. Probe the
// encoder after that startup window, then fail before an empty take runs on.
const FIRST_CHUNK_PROBE_MS = 4_000;
const FIRST_CHUNK_GRACE_MS = 1_500;
const CAPTURE_READY_TIMEOUT_MS = 10_000;
/** Defensive bound: the settle wait must never run into the empty-capture retry. */
const SETTLE_CAP_MARGIN_MS = 1_000;
const INPUT_MUTED_TIMEOUT_MS = 6_000;
const ENCODED_FRAME_SPAN_MS = 750;
const RECENT_ENCODED_FRAME_MS = 1_500;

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
  // at the aim so a take stopped when the caption changes keeps that state.
  const margin = MIN_CAPTURE_SECONDS - MIN_REVIEW_SECONDS;
  const minimumAt = recording ? MIN_CAPTURE_SECONDS : MIN_REVIEW_SECONDS;
  const goalAt = recording ? scale : scale - margin;
  const state = elapsedSeconds >= goalAt ? "goal" : elapsedSeconds >= minimumAt ? "minimum" : "target";
  const caption = state === "goal" ? translate("speak.timer_aim_met")
    : state === "minimum" ? translate("speak.timer_minimum_reached", { minimum: MIN_REVIEW_SECONDS, goal: goalSeconds })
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
  task, automatic, onAutomatic, onCountdown,
  onMicrophoneStatusChange,
  microphoneSetupPassed = false,
  microphoneDeviceId = "",
  microphoneVoiceProcessing = true,
  onSetupMicrophone,
  downloadName,
  inputMode,
  onFileSelected,
  onCopyOnly,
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
  task?: LiveTask;
  automatic?: CheckedInput;
  onCountdown?: (count: number) => void;
  onAutomatic?: (result: "interrupted" | "problem" | "recheck" | null) => void;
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
  onCopyOnly?: (file: File) => void;
  onFileSelected: (file: File | null, durationSec?: number, stopReason?: string) => void | Promise<void>;
  onInputModeChange: (mode: RecordingInputMethod) => void;
  onBeforeReplace?: (switchingMode?: boolean) => boolean | Promise<boolean>;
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
  const [interruptedTake, setInterruptedTake] = useState<Interruption | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [levels, setLevels] = useState(idleLevels);
  const [fileError, setFileError] = useState("");
  const [checkingFile, setCheckingFile] = useState(false);
  const upload = useRef({ onBeforeReplace, onFileSelected, previewUrl, canRemove });
  upload.current = { onBeforeReplace, onFileSelected, previewUrl, canRemove };
  const [signalWarning, setSignalWarning] = useState("");
  const [paused, setPaused] = useState(false);
  const pausedAt = useRef(0);
  const resumedAt = useRef(0);
  const resumeClocks = useRef<((paused: number, resumed: number) => void) | null>(null);
  const silenceEnabled = useRef(true);
  const [silenceWarning, setSilenceWarning] = useState(false);
  const takeLevels = useRef(emptyLevels());
  const [nothingHeard, setNothingHeard] = useState(false);
  const [playbackReady, setPlaybackReady] = useState(true);
  const [windowCovered, setWindowCovered] = useState(false);
  const playbackTimer = useRef<number | null>(null);
  const playbackGeneration = useRef(0);
  const playbackNotBefore = useRef(0);
  const pendingClose = useRef<Promise<void>>(Promise.resolve());
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const playbackActiveRef = useRef(false);
  const meterContext = useRef<AudioContext | null>(null);
  const meterGraph = useRef<ReturnType<typeof connectInputMeter> | null>(null);
  const meterTimer = useRef<number | null>(null);
  const firstChunkTimer = useRef<number | null>(null);
  const signalTimer = useRef<number | null>(null);
  const detachTrackEnd = useRef<(() => void) | null>(null);
  const signal = useRef<RecordingSignal | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const discardStopRef = useRef(false);
  const recorderFailedRef = useRef(false);
  const inputInterruptionRef = useRef<Interruption | null>(null);
  const elapsedSecondsRef = useRef(0);
  const mountedRef = useRef(true);
  const recordingMimeTypeRef = useRef("audio/webm");
  const recorderRef = useRef<MediaRecorder | null>(null);
  const requestIdRef = useRef(0);
  const requestDeadlineRef = useRef<ReturnType<typeof visibleDeadline> | null>(null);
  const startAttemptRef = useRef(0);
  const inputModeRef = useRef(inputMode);
  const takeChangesDisabledRef = useRef(takeChangesDisabled);
  const previousInputModeRef = useRef(inputMode);
  inputModeRef.current = inputMode;
  takeChangesDisabledRef.current = takeChangesDisabled;
  const confirmationPendingRef = useRef(false);
  const startedAtRef = useRef(0);
  const captureStartedAtRef = useRef(0);
  const autoStopReasonRef = useRef<"silence" | "empty" | "limit" | "part_limit" | "pause" | null>(null);
  const silenceRef = useRef({ heardSpeech: false, lastSpeechAt: 0, aboveSince: 0, warningAt: 0 });
  const stoppedAtRef = useRef(0);
  const stopFallbackRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const captureReadyRef = useRef(false);

  useEffect(() => {
    onRecordingActiveChange?.(recorderPhase === "requesting" || recorderPhase === "warming" || recorderPhase === "recording" || recorderPhase === "finalizing");
  }, [onRecordingActiveChange, recorderPhase]);

  useEffect(() => {
    playbackActiveRef.current = false;
    onPlaybackChange?.(false);
    const poll = window.setInterval(() => {
      const player = audioRef.current;
      if (playbackActiveRef.current && player && Number.isFinite(player.duration) && player.duration > 0 &&
        (player.ended || player.currentTime >= player.duration - 0.1)) {
        playbackActiveRef.current = false;
        onPlaybackChange?.(false);
      }
    }, 250);
    return () => {
      window.clearInterval(poll);
      playbackActiveRef.current = false;
      onPlaybackChange?.(false);
    };
  }, [onPlaybackChange, previewUrl]);

  useEffect(() => {
    if (!previewUrl && !canRemove) setInterruptedTake(null);
  }, [canRemove, previewUrl]);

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

  const clearCaptureWatchdogs = useCallback(() => {
    if (firstChunkTimer.current !== null) window.clearTimeout(firstChunkTimer.current);
    if (signalTimer.current !== null) window.clearTimeout(signalTimer.current);
    firstChunkTimer.current = null;
    signalTimer.current = null;
  }, []);

  const stopStream = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
  }, []);

  const cleanupRecorder = useCallback(() => {
    requestDeadlineRef.current?.dispose();
    requestDeadlineRef.current = null;
    clearCaptureWatchdogs();
    detachTrackEnd.current?.();
    detachTrackEnd.current = null;
    if (meterTimer.current !== null) window.clearInterval(meterTimer.current);
    meterTimer.current = null;
    meterGraph.current?.disconnect();
    meterGraph.current = null;
    if (meterContext.current) {
      const closing = meterContext.current.close().catch(() => undefined);
      pendingClose.current = boundedAudioGraphClose(pendingClose.current, closing, AUDIO_GRAPH_RESUME_TIMEOUT_MS);
    }
    const closed = pendingClose.current;
    meterContext.current = null;
    clearTimer();
    clearStopFallback();
    const hadStream = Boolean(streamRef.current);
    stopStream();
    if (mountedRef.current) setSignalWarning("");
    if (hadStream) playbackNotBefore.current = Date.now() + 3_500;
    if (INTERNAL_V5 && hadStream) reportPlaybackGate(closed, playbackNotBefore.current);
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
    if (mountedRef.current) setSilenceWarning(false);
    inputInterruptionRef.current = null;
    startedAtRef.current = 0;
    stoppedAtRef.current = 0;
    pausedAt.current = resumedAt.current = 0;
    resumeClocks.current = null;
    if (mountedRef.current) setPaused(false);
    return closed;
  }, [clearCaptureWatchdogs, clearStopFallback, clearTimer, stopStream]);

  const finalizeRecording = useCallback(
    async (recorder: MediaRecorder) => {
      // A late stop from a failed take must never consume the next take's chunks.
      if (recorderRef.current !== recorder) {
        return;
      }

      const finalizationId = requestIdRef.current;
      const chunks = [...chunksRef.current];
      const shouldDiscard = discardStopRef.current;
      const autoStopReason = autoStopReasonRef.current;
      const captureEndedAt = stoppedAtRef.current || pausedAt.current || Date.now();
      const postCueSeconds = startedAtRef.current ? (captureEndedAt - startedAtRef.current) / 1000 : 0;
      // A late callback can stop capture after either deadline. Keep the
      // shorter of the part's post-cue budget and the remaining safety budget.
      const allowedAnswerSeconds = Math.max(
        0, Math.min(maxSeconds, MAX_RECORDING_SECONDS - (startedAtRef.current - captureStartedAtRef.current) / 1000),
      );
      const inputTrack = streamRef.current?.getAudioTracks?.()[0] ?? streamRef.current?.getTracks()[0];
      const interruption = inputInterruptionRef.current ?? (!stoppedAtRef.current && captureReadyRef.current && inputTrack?.readyState === "ended" ? "lost"
        : !stoppedAtRef.current && captureReadyRef.current && inputTrack?.muted ? "muted" : null);
      const emptyReason = inputTrack?.readyState === "ended" ? "speak.recording_input_lost"
        : inputTrack?.muted ? "speak.recording_input_muted" : "speak.recording_no_data";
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
      if (shouldDiscard) {
        elapsedSecondsRef.current = takeSeconds ?? 0;
        setElapsedSeconds(takeSeconds ?? 0);
        if (autoStopReason === "empty" || autoStopReason === "limit" || autoStopReason === "part_limit") {
          if (INTERNAL_V5) forgetInlineCheck();
          setNothingHeard(true);
          setRecorderPhase("error");
          setRecorderMessage(translate("speak.recording_nothing_heard"));
        }
        return;
      }
      if (INTERNAL_V5 && signal.current && settledVerdict(takeLevels.current) !== "needs_review") forgetInlineCheck();
      elapsedSecondsRef.current = Math.floor(postCueSeconds);
      setElapsedSeconds(Math.floor(postCueSeconds));

      if (chunks.length === 0) {
        setRecorderPhase("error");
        setRecorderMessage(translate(emptyReason));
        return;
      }

      if (!selectedMimeType) {
        setRecorderPhase("error");
        setRecorderMessage(translate("speak.recording_failed"));
        return;
      }

      if (allowedAnswerSeconds <= 0) {
        setRecorderPhase("error");
        if (INTERNAL_V5) forgetInlineCheck();
        setNothingHeard(true);
        setRecorderMessage(translate("speak.recording_nothing_heard"));
        setElapsedSeconds(takeSeconds ?? 0);
        return;
      }

      const extension = recordingMimeExtension(selectedMimeType);
      const timestamp = new Date().toISOString().replace(/[^0-9]/g, "").slice(0, 14);
      const encodedFile = new File(chunks, `recording-${timestamp}.${extension}`, {
        type: selectedMimeType,
        lastModified: captureEndedAt,
      });
      // A meter-based silence stop does not prove setup failed. Preserve setup
      // so a quiet take can be retried while decoded speech can still be saved.
      // Explicit input interruptions and manual stops retain their status checks.
      if (autoStopReason !== "empty" && autoStopReason !== "silence") {
        if (interruption) onMicrophoneStatusChange?.(interruption === "denied" ? "denied" : interruption === "lost" ? "missing" : "silent");
        else if (signal.current) onMicrophoneStatusChange?.(signal.current.result);
      }
      if (interruption) setRecorderMessage(translate(interruptionMessage(interruption)));
      setRecorderPhase("finalizing");
      let trimmed: Awaited<ReturnType<typeof trimRecordedTake>>;
      try {
        trimmed = await trimRecordedTake(encodedFile, postCueSeconds, 0.05, 0.15, allowedAnswerSeconds);
      } catch {
        if (mountedRef.current && requestIdRef.current === finalizationId) {
          // Untrimmed bytes can contain microphone warm-up. Never hand them
          // to storage or analysis, even on retry.
          if (task && onCopyOnly && encodedFile.size) {
            onCopyOnly(encodedFile);
            return;
          }
          setRecorderPhase("error");
          setRecorderMessage(translate("speak.recording_trim_failed"));
          setElapsedSeconds(takeSeconds ?? 0);
        }
        return;
      }
      if (!mountedRef.current || requestIdRef.current !== finalizationId) return;
      // For task recordings under one second, any non-zero sample counts as signal.
      if (!trimmed.hasSpeech && !(task && trimmed.hasSignal && trimmed.duration < 1)) {
        setRecorderPhase("error");
        if (INTERNAL_V5) forgetInlineCheck();
        setNothingHeard(true);
        setRecorderMessage(translate("speak.recording_nothing_heard"));
        setElapsedSeconds(takeSeconds ?? 0);
        return;
      }
      const duration = trimmed.duration;
      setElapsedSeconds(Math.floor(duration));
      if (task) await onFileSelected(trimmed.file, duration,
        interruption ? interruptionMessage(interruption) : autoStopReason === "limit" ? "speak.recording_limit_reached"
          : autoStopReason === "pause" ? "task.pause_timeout" : autoStopReason ? "task.silence_stop" : "");
      else await onFileSelected(trimmed.file, duration);
      if (mountedRef.current) {
        setRecorderPhase("idle");
        const shortNotice = !isReviewableTake(duration) ? translate("speak.recording_too_short") : "";
        setInterruptedTake(interruption);
        const endReason = autoStopReason === "pause" ? "task.pause_timeout"
          : task && (autoStopReason === "empty" || autoStopReason === "silence") ? "task.silence_stop" : "";
        setRecorderMessage(endReason ? [translate(endReason), shortNotice].filter(Boolean).join(" ")
          : autoStopReason === "limit" ? translate("speak.recording_limit_reached")
          : autoStopReason === "part_limit" ? translate("speak.recording_part_limit_reached")
          : interruption
          ? `${translate(interruptionMessage(interruption))}${shortNotice ? ` ${shortNotice}` : ""}`
          : shortNotice);
      }
    },
    [cleanupRecorder, maxSeconds, onFileSelected, onCopyOnly, task, onMicrophoneStatusChange, takeSeconds, translate],
  );

  const stopRecording = useCallback(
    ({ discard = false, endedAt = Date.now() } = {}) => {
      clearCaptureWatchdogs();
      if (meterTimer.current !== null) window.clearInterval(meterTimer.current);
      meterTimer.current = null;
      setSignalWarning("");
      setSilenceWarning(false);
      startAttemptRef.current += 1;
      confirmationPendingRef.current = false;
      requestIdRef.current += 1;
      discardStopRef.current = discard;
      const recorder = recorderRef.current;

      if (recorder) {
        stoppedAtRef.current = pausedAt.current || endedAt;
        clearTimer();
        setRecorderPhase("finalizing");
        if (recorder.state !== "inactive") {
          try {
            recorder.requestData();
          } catch {
            // Some browsers throw if data is not ready yet; stopping still finalizes below.
          }
          try { recorder.stop(); }
          catch { /* The browser may have stopped as the input ended; await its final event. */ }
        }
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
    [clearCaptureWatchdogs, clearTimer, cleanupRecorder, finalizeRecording],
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
    if (previousInputModeRef.current !== inputMode) {
      setFileError("");
      setCheckingFile(false);
      if (inputMode !== "record") stopRecording({ discard: true });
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
    afterConfirmation(mode !== inputMode && onBeforeReplace ? () => onBeforeReplace(true) : undefined, () => {
      if (mode !== inputMode) {
        stopRecording({ discard: true });
        setRecorderMessage("");
        elapsedSecondsRef.current = 0;
        setElapsedSeconds(0);
      }
      onInputModeChange(mode);
    });
  };

  const handleStartRecording = async (retrying = false) => {
    const releaseAutomatic = () => {
      if (automatic && mountedRef.current) onAutomatic?.(null);
    };
    if (confirmationPendingRef.current || takeChangesDisabledRef.current ||
        inputModeRef.current !== "record" || !mountedRef.current) return releaseAutomatic();
    if (!microphoneSetupPassed) {
      setRecorderMessage(translate("speak.microphone_setup_required"));
      return releaseAutomatic();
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
    setSilenceWarning(false);
    setNothingHeard(false);
    autoStopReasonRef.current = null;
    silenceRef.current = { heardSpeech: false, lastSpeechAt: 0, aboveSince: 0, warningAt: 0 };
    const attempt = ++startAttemptRef.current;
    // Start the meter in the Record gesture. A native replacement dialog can
    // consume transient activation before microphone permission is requested.
    let resumedMeter: Promise<void> | null = null;
    if (typeof AudioContext !== "undefined") {
      try {
        meterContext.current = microphoneContext();
        resumedMeter = meterContext.current.resume();
        void resumedMeter.catch(() => undefined);
      }
      catch { setSignalWarning(translate("speak.meter_unavailable")); }
    }
    const armedMeter = meterContext.current;
    const attemptIsCurrent = () => mountedRef.current && startAttemptRef.current === attempt && inputModeRef.current === "record" && !takeChangesDisabledRef.current;
    const cancelStart = (preparationFailed = false) => {
      if (startAttemptRef.current === attempt) {
        startAttemptRef.current += 1;
        confirmationPendingRef.current = false;
        if (automatic && preparationFailed) setRecorderMessage(translate("speak.recording_failed"));
        releaseAutomatic();
      }
      if (armedMeter && meterContext.current === armedMeter) {
        cleanupRecorder();
        if (mountedRef.current) setSignalWarning("");
      }
    };
    if (!retrying && onBeforeReplace) {
      confirmationPendingRef.current = true;
      let allowed = false;
      try {
        const decision = onBeforeReplace();
        allowed = typeof decision === "boolean" ? decision : await decision;
      } catch { /* A failed dialog is a cancelled replacement. */ }
      if (!allowed || !attemptIsCurrent()) { cancelStart(); return; }
      confirmationPendingRef.current = false;
    }
    if (!retrying && onPrepareRecording) {
      confirmationPendingRef.current = true;
      let prepared = false;
      try {
        prepared = await onPrepareRecording();
      } catch { /* Storage failed; keep the microphone closed. */ }
      if (!prepared || !attemptIsCurrent()) { cancelStart(!prepared); return; }
      confirmationPendingRef.current = false;
    }

    if (!attemptIsCurrent()) { cancelStart(); return; }

    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
      playbackActiveRef.current = false;
      onPlaybackChange?.(false);
    }
    playbackGeneration.current += 1;
    if (playbackTimer.current !== null) window.clearTimeout(playbackTimer.current);
    playbackTimer.current = null;
    setPlaybackReady(false);
    setRecorderPhase("requesting");
    setRecorderMessage("");
    setInterruptedTake(null);
    elapsedSecondsRef.current = 0;
    setElapsedSeconds(0);
    chunksRef.current = [];
    setLevels(idleLevels); signal.current = null;
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    if (!attemptIsCurrent()) { cancelStart(); return; }
    const previousClose = pendingClose.current;
    try {
      let closeTimeoutId: number | null = null;
      try {
        await Promise.race([
          previousClose,
          new Promise<never>((_, reject) => {
            closeTimeoutId = window.setTimeout(() => {
              const error = new Error("Previous audio graph did not close.");
              error.name = "TimeoutError";
              reject(error);
            }, AUDIO_GRAPH_RESUME_TIMEOUT_MS);
          }),
        ]);
      } finally {
        if (closeTimeoutId !== null) window.clearTimeout(closeTimeoutId);
      }
      if (requestIdRef.current !== requestId) return;
      const requestDeadline = visibleDeadline(MEDIA_PERMISSION_TIMEOUT_MS, setWindowCovered, Boolean(automatic));
      requestDeadlineRef.current = requestDeadline;
      if (!retrying) captureStartedAtRef.current = Date.now();
      const streamPromise = navigator.mediaDevices.getUserMedia(microphoneConstraints(microphoneDeviceId, microphoneVoiceProcessing));
      streamPromise.then(
        (stream) => {
          if (requestIdRef.current !== requestId) stream.getTracks().forEach((track) => track.stop());
        },
        () => undefined,
      );
      const stream = await Promise.race([streamPromise, requestDeadline.timeout]);
      if (requestIdRef.current !== requestId) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      requestDeadline.dispose();
      requestDeadlineRef.current = null;
      setWindowCovered(false);
      const mimeType = preferredRecordingMimeType();
      streamRef.current = stream;
      rememberInputSettings(stream);
      const track = stream.getAudioTracks?.()[0] ?? stream.getTracks()[0];
      if (!track || track.readyState === "ended") throw new DOMException("Microphone input ended", "NotFoundError");
      // After a reload, bind this document's group only after matching the specific input.
      const group = automatic?.groupId || (automatic?.passedAt ? track.getSettings?.().groupId : undefined);
      const inputChanged = () => automatic && ((automatic.deviceId && track.getSettings?.().deviceId !== automatic.deviceId) ||
        (group && track.getSettings?.().groupId !== group));
      if (automatic && inputChanged()) {
        // The default can move without the selected setting changing. Recheck once.
        if (automatic.remembered) {
          cleanupRecorder();
          onAutomatic?.("recheck");
          return;
        }
        throw new DOMException("Microphone changed", "NotFoundError");
      }
      if (automatic?.passedAt && group) bindInlineGroup(automatic.deviceId, automatic.passedAt, group);
      // WebKit's VPIO recorder can receive no bytes when it starts before the
      // graph has resumed. Keep the same startup barrier as the mic test.
      if (resumedMeter) {
        let resumeTimeoutId: number | null = null;
        try {
          await Promise.race([
            resumedMeter,
            new Promise<never>((_, reject) => {
              resumeTimeoutId = window.setTimeout(() => reject(new Error("Audio graph did not resume")), AUDIO_GRAPH_RESUME_TIMEOUT_MS);
            }),
          ]);
        } catch {
          const error = new Error("Audio graph did not resume");
          error.name = "AudioGraphError";
          throw error;
        } finally {
          if (resumeTimeoutId !== null) window.clearTimeout(resumeTimeoutId);
        }
      }
      // Stop or a mode change has already released this attempt. Shared refs
      // may now belong to a newer recording.
      if (requestIdRef.current !== requestId) return;
      captureReadyRef.current = false;
      let hasEncodedData = false;
      let firstEncodedAt = 0;
      let latestEncodedAt = 0;
      let recorderStartedAt = 0;
      let encodedBytes = 0;
      const enforceCaptureLimit = () => {
        if (stoppedAtRef.current || recorderRef.current?.state !== "recording") return false;
        const safetyDeadline = captureStartedAtRef.current + MAX_RECORDING_SECONDS * 1_000;
        const partDeadline = startedAtRef.current ? startedAtRef.current + maxSeconds * 1_000 : Infinity;
        if (Date.now() < Math.min(safetyDeadline, partDeadline)) return false;
        autoStopReasonRef.current = partDeadline < safetyDeadline ? "part_limit" : "limit";
        stopRecording({ discard: !captureReadyRef.current });
        return true;
      };
      let lastMeterReadAt: number | null = null;
      let meterUnavailableAfterCue = false;
      let silenceWaitPaused = false;
      const pauseSilenceWait = () => {
        if (!captureReadyRef.current) return;
        meterUnavailableAfterCue = true;
        silenceWaitPaused = true;
        silenceRef.current.aboveSince = 0;
        silenceRef.current.warningAt = 0;
        setSilenceWarning(false);
      };
      silenceEnabled.current = !task || stopOnSilence();
      const checkSilence = () => {
        if (!silenceEnabled.current || pausedAt.current) return;
        if (!captureReadyRef.current || stoppedAtRef.current || recorderRef.current?.state !== "recording") return;
        const now = Date.now();
        if (!meterGraph.current || meterContext.current?.state !== "running" || track.muted ||
          lastMeterReadAt === null || now - lastMeterReadAt >= METER_SAMPLE_STALE_MS) {
          pauseSilenceWait();
          return;
        }
        if (silenceWaitPaused) {
          silenceWaitPaused = false;
          silenceRef.current.lastSpeechAt = now;
          return;
        }
        const quietFor = now - silenceRef.current.lastSpeechAt;
        const threshold = task ? 10_000 : silenceRef.current.heardSpeech ? SILENCE_AFTER_SPEECH_MS : SILENCE_BEFORE_SPEECH_MS;
        if (quietFor < threshold) return;
        if (!silenceRef.current.warningAt) {
          silenceRef.current.warningAt = now;
          setSilenceWarning(true);
        } else if (now - silenceRef.current.warningAt >= SILENCE_WARNING_MS) {
          const mayContainSpeech = silenceRef.current.heardSpeech || meterUnavailableAfterCue;
          autoStopReasonRef.current = mayContainSpeech ? "silence" : "empty";
          // Meter readings can miss short speech bursts. Decode the captured
          // take before deciding it is empty.
          stopRecording();
        }
      };
      const fallbackWarmupMs = microphoneVoiceProcessing ? 4_000 : 1_500;
      // VPIO adapts its gain for a second or two after audio starts to flow,
      // which can begin after the encoder clock. With voice processing on, the
      // cue waits for that much live input (bounded), so the saved take never
      // starts on the ramp. Without VPIO there is no automatic gain to settle.
      let liveSince = 0;
      const inputSettledForCue = () => {
        if (!microphoneVoiceProcessing || !liveSince) return true;
        const now = Date.now();
        return now - liveSince >= SETTLE_MIN_MS || now - recorderStartedAt >= CAPTURE_READY_TIMEOUT_MS - SETTLE_CAP_MARGIN_MS;
      };
      let counting = false;
      const markCaptureReady = () => {
        if (counting) return;
        if (captureReadyRef.current || stoppedAtRef.current || requestIdRef.current !== requestId || recorderRef.current?.state !== "recording" ||
          !hasEncodedData || track.muted || track.readyState === "ended" || !inputSettledForCue()) return;
        // VPIO suppresses room noise, so a learner who waits for this cue may
        // have near-zero RMS. Require sustained, recent encoded output instead
        // of a speech-level meter reading.
        if (Date.now() - recorderStartedAt < fallbackWarmupMs ||
          (microphoneVoiceProcessing && latestEncodedAt - firstEncodedAt < ENCODED_FRAME_SPAN_MS) ||
          Date.now() - latestEncodedAt > RECENT_ENCODED_FRAME_MS) return;
        // Warm-up is trimmed from the take. Count down only when the encoder is ready.
        if (automatic) {
          counting = true;
          if (signalTimer.current !== null) window.clearTimeout(signalTimer.current);
          let last = Date.now();
          const tick = (count: number) => {
            if (requestIdRef.current !== requestId || recorderRef.current !== recorder) return;
            if (interrupted.current || windowIsCovered() || Date.now() - last > 2000 || (!count && inputChanged()) ||
                track.readyState === "ended" || track.muted || Date.now() - latestEncodedAt > RECENT_ENCODED_FRAME_MS) {
              onAutomatic?.("interrupted");
              return;
            }
            if (!count) { onAutomatic?.(null); beginTake(); return; }
            onCountdown?.(count);
            last = Date.now();
            signalTimer.current = window.setTimeout(() => tick(count - 1), 1000);
          };
          tick(3);
        } else beginTake();
      };
      const beginTake = () => {
        takeLevels.current = emptyLevels();
        captureReadyRef.current = true;
        onRecordingStarted?.();
        if (signalTimer.current !== null) window.clearTimeout(signalTimer.current);
        signalTimer.current = null;
        startedAtRef.current = Date.now();
        silenceRef.current.lastSpeechAt = startedAtRef.current;
        setRecorderPhase("recording");
        setRecorderMessage(translate("speak.recording_speak_now"));
        timerRef.current = window.setInterval(() => {
          if (pausedAt.current || enforceCaptureLimit()) return;
          checkSilence();
          const nextElapsed = Math.floor((Date.now() - startedAtRef.current) / 1000);
          elapsedSecondsRef.current = nextElapsed;
          setElapsedSeconds(nextElapsed);
        }, 1000);
      };
      const meter = meterContext.current ? connectInputMeter(meterContext.current, stream) : null;
      meterGraph.current = meter;
      const monitor = meter ? new RecordingSignal() : null;
      signal.current = monitor;
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      recorderRef.current = recorder;
      recordingMimeTypeRef.current = recorder.mimeType || mimeType;
      discardStopRef.current = false;
      recorderFailedRef.current = false;
      inputInterruptionRef.current = null;
      const failCapture = (message: string, status?: MicrophoneStatus) => {
        // Stop advances the request ID before the final data event. Recorder
        // ownership still rejects callbacks from an older capture.
        if (recorderRef.current !== recorder || recorderFailedRef.current) return;
        recorderFailedRef.current = true;
        discardStopRef.current = true;
        chunksRef.current = [];
        setRecorderPhase("error");
        setRecorderMessage(translate(message));
        setSignalWarning("");
        if (status) onMicrophoneStatusChange?.(status);
        try { if (recorder.state !== "inactive") recorder.stop(); } catch { /* The encoder is already stopped. */ }
        cleanupRecorder();
      };
      const retryEmptyCapture = (message: string) => {
        if (requestIdRef.current !== requestId || captureReadyRef.current) return;
        if (retrying || automatic) { failCapture(message, automatic ? "silent" : undefined); return; }
        // This attempt never reached Speak now, so discard it and reopen the
        // input once after VPIO and the audio graph have fully closed.
        recorderFailedRef.current = true;
        discardStopRef.current = true;
        try { if (recorder.state !== "inactive") recorder.stop(); } catch { /* Already stopped. */ }
        const closed = cleanupRecorder();
        setRecorderPhase("warming");
        setRecorderMessage("");
        void closed.then(() => {
          if (mountedRef.current && startAttemptRef.current === attempt && inputModeRef.current === "record" &&
            !takeChangesDisabledRef.current) void handleStartRecording(true);
        });
      };
      const inputInterrupted = (reason: Interruption) => {
        if (requestIdRef.current !== requestId || recorderRef.current !== recorder) return;
        if (!captureReadyRef.current) {
          if (reason === "denied") failCapture("task.withdrawn", "denied");
          else failCapture(`speak.recording_input_${reason}`, reason === "lost" ? "missing" : "silent");
          return;
        }
        inputInterruptionRef.current = reason;
        stopRecording(reason === "gap" ? { endedAt: latestEncodedAt } : {});
      };
      const inputEnded = () => inputInterrupted("lost");
      track.addEventListener?.("ended", inputEnded);
      const initial = track.getSettings?.();
      let permission: PermissionStatus | undefined;
      const changed = () => { if (permission?.state === "denied") inputInterrupted("denied"); };
      if (task) void navigator.permissions?.query?.({ name: "microphone" as PermissionName }).then(result => {
        if (recorderRef.current !== recorder) return;
        permission = result;
        permission.addEventListener?.("change", changed);
        changed();
      }).catch(() => undefined);
      detachTrackEnd.current = () => {
        track.removeEventListener?.("ended", inputEnded);
        permission?.removeEventListener?.("change", changed);
      };
      let mutedSince = 0;
      resumeClocks.current = (paused, resumed) => {
        // A final chunk can arrive during pause. It represents audio only up to the pause.
        const gap = resumed - paused;
        const shift = (at: number) => at ? Math.min(at, paused) + gap : 0;
        startedAtRef.current = shift(startedAtRef.current);
        captureStartedAtRef.current = shift(captureStartedAtRef.current);
        latestEncodedAt = shift(latestEncodedAt);
        if (lastMeterReadAt !== null) lastMeterReadAt = shift(lastMeterReadAt);
        mutedSince = track.muted ? shift(mutedSince) || resumed : 0;
        silenceRef.current.lastSpeechAt = shift(silenceRef.current.lastSpeechAt);
        silenceRef.current.warningAt = shift(silenceRef.current.warningAt);
        silenceRef.current.aboveSince = 0;
      };
      meterTimer.current = window.setInterval(() => {
        if (pausedAt.current) {
          if (!stoppedAtRef.current && Date.now() - pausedAt.current >= 60_000) {
            autoStopReasonRef.current = "pause";
            stopRecording();
          }
          return;
        }
        if (task && captureReadyRef.current) {
          const actual = track.getSettings?.();
          if ((initial?.deviceId && initial.deviceId !== actual?.deviceId) ||
              (initial?.groupId && initial.groupId !== actual?.groupId)) return inputEnded();
          // Occlusion alone is harmless. Stop only when encoded audio stops arriving.
          if (!track.muted && Date.now() - Math.max(latestEncodedAt, resumedAt.current) > INPUT_MUTED_TIMEOUT_MS) return inputInterrupted("gap");
        }
        if (enforceCaptureLimit()) return;
        if (track.readyState === "ended") { inputEnded(); return; }
        if (track.muted) {
          pauseSilenceWait();
          if (!mutedSince) mutedSince = Date.now();
          setSignalWarning(translate("speak.recording_input_muted_warning"));
          if (Date.now() - mutedSince >= INPUT_MUTED_TIMEOUT_MS) inputInterrupted("muted");
          return;
        }
        mutedSince = 0;
        if (!meter || !monitor) { pauseSilenceWait(); return; }
        if (meterContext.current?.state !== "running") {
          lastMeterReadAt = null;
          pauseSilenceWait();
          signal.current = null;
          setSignalWarning(translate("speak.meter_unavailable"));
          markCaptureReady();
          return;
        }
        signal.current = monitor;
        const { rms, peak } = meter.read();
        const now = Date.now();
        if (!Number.isFinite(rms) || !Number.isFinite(peak)) {
          lastMeterReadAt = null;
          pauseSilenceWait();
          setSignalWarning(translate("speak.meter_unavailable"));
          return;
        }
        if (lastMeterReadAt === null || now - Math.max(lastMeterReadAt, resumedAt.current) >= METER_SAMPLE_STALE_MS) pauseSilenceWait();
        lastMeterReadAt = now;
        if (captureReadyRef.current) {
          if (INTERNAL_V5) takeLevels.current = addSettledRead(takeLevels.current, rms, peak);
          if (rms >= 0.001) {
            if (!silenceRef.current.aboveSince) silenceRef.current.aboveSince = now;
            if (now - silenceRef.current.aboveSince >= 300) {
              silenceRef.current.heardSpeech = true;
              silenceRef.current.lastSpeechAt = now;
              silenceRef.current.warningAt = 0;
              setSilenceWarning(false);
            }
          } else silenceRef.current.aboveSince = 0;
          checkSilence();
        }
        if (!captureReadyRef.current) {
          if (!liveSince && rms > 0) liveSince = Date.now();
          if (liveSince && Date.now() - recorderStartedAt >= fallbackWarmupMs) markCaptureReady();
        }
        setLevels(previous => [...previous.slice(1), Math.min(1, rms * 5)]);
        const warning = monitor.update(rms, peak);
        setSignalWarning(warning ? translate(`speak.recording_${warning}_warning`) : "");
      }, 100);

      recorder.ondataavailable = (event) => {
        // Stop advances the request ID before its final data event, but an old
        // recorder must not put a late chunk into a replacement take.
        if (recorderRef.current !== recorder) return;
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
          encodedBytes += event.data.size;
          if (encodedBytes > MAX_CAPTURE_BYTES) {
            failCapture("speak.recording_too_large");
            return;
          }
          hasEncodedData = true;
          const receivedAt = Date.now();
          if (stoppedAtRef.current && inputInterruptionRef.current === "gap") {
            // Both requestData and stop can flush buffered audio. Keep the same
            // pre-stop origin so end-aligned trimming allows only one extra slice.
            stoppedAtRef.current = Math.min(latestEncodedAt + RECORDER_TIMESLICE_MS, receivedAt);
            return;
          }
          if (!firstEncodedAt) firstEncodedAt = receivedAt;
          latestEncodedAt = receivedAt;
          if (firstChunkTimer.current !== null) window.clearTimeout(firstChunkTimer.current);
          firstChunkTimer.current = null;
        }
        if (enforceCaptureLimit()) return;
        markCaptureReady();
        checkSilence();
      };
      recorder.onerror = (event) => {
        if (recorderRef.current !== recorder) return;
        if (inputInterruptionRef.current) return; // A track interruption is already stopping this saved take.
        if (track.readyState === "ended" || track.muted) {
          inputInterrupted(track.readyState === "ended" ? "lost" : "muted");
          return;
        }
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

      if (automatic && (windowIsCovered() || interrupted.current)) {
        cleanupRecorder();
        onAutomatic?.("interrupted");
        return;
      }
      setRecorderPhase("warming");
      recorder.start(RECORDER_TIMESLICE_MS);
      recorderStartedAt = Date.now();
      enforceCaptureLimit();
      if (recorder.state !== "recording") { retryEmptyCapture("speak.recording_no_data"); return; }
      firstChunkTimer.current = window.setTimeout(() => {
        if (enforceCaptureLimit()) return;
        if (requestIdRef.current !== requestId || hasEncodedData || recorder.state !== "recording") return;
        try { recorder.requestData(); } catch { /* Wait for the encoder's normal data callback. */ }
        if (hasEncodedData) return;
        firstChunkTimer.current = window.setTimeout(() => {
          if (enforceCaptureLimit()) return;
          if (requestIdRef.current !== requestId || hasEncodedData) return;
          if (track.readyState === "ended" || track.muted) inputInterrupted(track.readyState === "ended" ? "lost" : "muted");
          else retryEmptyCapture("speak.recording_no_data");
        }, FIRST_CHUNK_GRACE_MS);
      }, FIRST_CHUNK_PROBE_MS);
      signalTimer.current = window.setTimeout(() => {
        if (enforceCaptureLimit()) return;
        markCaptureReady();
        if (counting || captureReadyRef.current || requestIdRef.current !== requestId) return;
        if (hasEncodedData) {
          try { recorder.requestData(); } catch { /* Wait for the next regular chunk. */ }
        }
        signalTimer.current = window.setTimeout(() => {
          if (enforceCaptureLimit()) return;
          if (captureReadyRef.current || requestIdRef.current !== requestId) return;
          if (track.muted) failCapture("speak.recording_input_muted", "silent");
          else retryEmptyCapture("speak.recording_no_data");
        }, CAPTURE_READY_TIMEOUT_MS - fallbackWarmupMs);
      }, fallbackWarmupMs);
    } catch (error) {
      if (requestIdRef.current !== requestId) {
        return;
      }
      requestDeadlineRef.current?.dispose();
      requestDeadlineRef.current = null;
      const graphFailed = error instanceof Error && error.name === "AudioGraphError";
      requestIdRef.current += 1;
      const closed = cleanupRecorder();
      if (automatic) {
        onMicrophoneStatusChange?.(microphoneErrorStatus(error));
        onAutomatic?.("problem");
        return;
      }
      if (graphFailed && !retrying) {
        setRecorderPhase("warming");
        void closed.then(() => {
          if (mountedRef.current && startAttemptRef.current === attempt && inputModeRef.current === "record" &&
            !takeChangesDisabledRef.current) void handleStartRecording(true);
        });
        return;
      }
      if (!mountedRef.current) {
        return;
      }
      setRecorderPhase("error");
      onMicrophoneStatusChange?.(error instanceof Error && error.name === "TimeoutError" ? "timeout" : microphoneErrorStatus(error));
      setRecorderMessage(graphFailed ? translate("speak.recording_no_signal") : recordingErrorMessage(translate, error));
    }
  };

  const interrupted = useRef(false);
  useEffect(() => {
    if (!automatic) return;
    const interrupt = () => {
      if (captureReadyRef.current) return;
      interrupted.current = true;
      onAutomatic?.("interrupted");
    };
    const cleanup = watchStart(interrupt);
    let live = true;
    const changed = async () => {
      // Permission can reveal labels and IDs. Only a visible list can prove
      // removal. The live track itself identifies a changed system default.
      const inputs = await listAudioInputs();
      if (live && inputs?.some(input => input.deviceId) && rememberedInputMissing(automatic.deviceId, inputs)) interrupt();
    };
    navigator.mediaDevices?.addEventListener?.("devicechange", changed);
    const timer = window.setTimeout(() => {
      if (interrupted.current || Date.now() - automatic.at > 2000) return interrupt();
      void handleStartRecording();
    }, 0);
    return () => {
      window.clearTimeout(timer);
      live = false;
      // A late confirmation must not start capture for a superseded automatic input.
      if (confirmationPendingRef.current) {
        startAttemptRef.current += 1;
        confirmationPendingRef.current = false;
        cleanupRecorder();
      }
      navigator.mediaDevices?.removeEventListener?.("devicechange", changed);
      cleanup();
    };
  }, [automatic, cleanupRecorder]);

  useEffect(() => {
    if (automatic && recorderPhase === "error") onAutomatic?.("problem");
  }, [recorderPhase, automatic]);

  const silentRetry = nothingHeard && recorderPhase === "error" && (microphoneSetupPassed || Boolean(task));
  const visibleStatusMessage =
    inputMode === "upload"
      ? statusMessage
      : recorderPhase === "finalizing"
      ? translate("speak.recording_checking")
      : recorderPhase === "requesting"
      ? translate(windowCovered ? "speak.recording_window_covered" : "speak.recording_requesting")
      : recorderPhase === "warming"
      ? translate("speak.recording_warming")
      : recorderPhase === "recording"
        ? elapsedSeconds === 0 ? translate("speak.recording_speak_now") : translate("speak.recording_live", { seconds: elapsedSeconds })
        : preferStatusMessage && recorderPhase === "idle"
          ? [statusMessage, recorderMessage || (interruptedTake ? translate(interruptionMessage(interruptedTake)) : "")].filter(Boolean).join(" ")
          : recorderMessage || statusMessage;
  const visibleStatusTone =
    inputMode === "upload"
      ? statusTone
      : recorderPhase === "error"
        ? "error"
        : recorderPhase === "recording"
          ? "warning"
          : interruptedTake && recorderPhase === "idle"
            ? "warning"
          : statusTone;
  const keepRecording = () => {
    silenceRef.current.lastSpeechAt = Date.now();
    silenceRef.current.aboveSince = 0;
    silenceRef.current.warningAt = 0;
    setSilenceWarning(false);
  };
  useCapturePriority(INTERNAL_V5 && Boolean(automatic));
  useHideMenu(INTERNAL_V5 && recorderPhase === "recording", "recording");
  if (task && recorderPhase === "recording") {
    const stop = (discard = false) => {
      if (!recorderRef.current || stoppedAtRef.current) return;
      stopRecording({ discard });
      if (discard) task.onDiscard?.();
    };
    const pause = () => {
      const recorder = recorderRef.current;
      if (recorder?.state !== "recording" || stoppedAtRef.current) return;
      try { recorder.pause(); } catch { stop(); return; }
      pausedAt.current = Date.now();
      setPaused(true);
    };
    const resume = () => {
      const recorder = recorderRef.current;
      if (recorder?.state !== "paused" || !pausedAt.current) return;
      try { recorder.resume(); } catch { stop(); return; }
      resumedAt.current = Date.now();
      resumeClocks.current?.(pausedAt.current, resumedAt.current);
      pausedAt.current = 0;
      setPaused(false);
    };
    const stage = <RecordingStage task={task} t={translate} clock={formatClock}
      seconds={elapsedSeconds} target={goalSeconds ?? 90} level={levels[levels.length - 1]}
      signal={signalWarning} auto={silenceEnabled.current} keep={keepRecording} stop={() => stop()}
      warning={silenceWarning ? Math.ceil((silenceRef.current.warningAt + SILENCE_WARNING_MS - Date.now()) / 1000) : 0}
      paused={paused} pause={pause} resume={resume} discard={() => stop(true)} />;
    return task.stage?.current ? createPortal(stage, task.stage.current) : stage;
  }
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
          elapsedSeconds={recorderPhase === "requesting" || recorderPhase === "warming" || recorderPhase === "recording" || takeSeconds === null
            ? elapsedSeconds : takeSeconds}
          recording={recorderPhase === "recording"} translate={translate} />
      ) : null}
      {signalWarning && <p role="status" data-testid="speak.signal_warning">{signalWarning}</p>}
      {silenceWarning && recorderPhase === "recording" ? <div role="alert" data-testid="speak.silence_warning">
        <p>{translate("speak.recording_silence_warning", { seconds: SILENCE_WARNING_MS / 1_000 })}</p>
        <Button type="button" data-testid="speak.keep_recording" onClick={keepRecording}>{translate("speak.recording_keep_recording")}</Button>
      </div> : null}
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
          {!microphoneSetupPassed && !silentRetry ? <div data-testid="speak.microphone_setup_required">
            <p>{translate("speak.microphone_setup_required")}</p>
            {onSetupMicrophone ? <Button type="button" data-testid="speak.microphone_setup" onClick={onSetupMicrophone} disabled={takeChangesDisabled}>
              {translate("runtime_setup.setup_guide_check_microphone")}
            </Button> : null}
          </div> : null}
          <Button
            type="button"
            variant="primary"
            size="large"
            onClick={() => { void handleStartRecording(false); }}
            disabled={Boolean(automatic) || takeChangesDisabled || !microphoneSetupPassed || recorderPhase === "requesting" || recorderPhase === "warming" || recorderPhase === "recording" || recorderPhase === "finalizing"}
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
              onClick={() => stopRecording({ discard: !captureReadyRef.current })}
              className={`${styles.controlButton} ${styles.stopControl}`}
              data-testid="speak.record_stop"
              data-semantic-id="speak.record_stop"
            >
              <Icon className={styles.controlIcon} name="stop" size={18} />
              {translate("speak.recording_stop")}
            </Button>
          ) : null}
          {silentRetry ? <div className={styles.retryActions}>
            <Button type="button" data-testid="speak.try_again" onClick={() => { if (task) onSetupMicrophone?.(); else void handleStartRecording(false); }}>
              {translate(task ? "review.record_again" : "speak.recording_try_again")}
            </Button>
            {onSetupMicrophone ? <Button type="button" data-testid="speak.test_microphone" onClick={onSetupMicrophone}>
              {translate(task ? "task.adjust" : "speak.recording_test_microphone")}
            </Button> : null}
          </div> : null}
        </div>
      ) : (
        <label
          htmlFor="speak-upload-input"
          className={styles.uploadControl}
        >
          <span>{translate("speak.upload")}</span>
          {checkingFile && <span role="status">{translate("speak.upload_duration_checking")}</span>}
          {fileError && <span role="alert">{translate(fileError)}</span>}
          <span className={styles.uploadChoose}>
            <Icon className={styles.controlIcon} name="upload" size={18} />
            {translate(fileError ? "task.another" : "speak.upload_choose")}
          </span>
          <input
            id="speak-upload-input"
            type="file"
            disabled={takeChangesDisabled}
            accept="audio/*,video/mp4,.mp4"
            aria-label={translate(fileError ? "task.another" : "speak.upload")}
            onChange={async (event) => {
              const input = event.currentTarget;
              if (takeChangesDisabledRef.current) { input.value = ""; return; }
              const file = input.files?.[0] ?? null;
              if (INTERNAL_V5 && !file) return;
              if (!task) return afterConfirmation(onBeforeReplace, () => { void onFileSelected(file); }, () => { input.value = ""; });
              if (!file) return;
              input.value = "";
              const mime = normalizeTakeMime(file.type, file.name);
              const error = !file.size || file.size > 100 * 1024 * 1024 ? "speak.upload_size_error"
                : !mime ? "draft.format_error" : mime === "audio/x-caf" ? "draft.format_caf_error" : "";
              const selection = ++requestIdRef.current;
              setFileError("");
              setCheckingFile(!error);
              const duration = error ? undefined : await capturedAudioSeconds(file, true);
              const current = () => input.isConnected && selection === requestIdRef.current;
              if (!current()) return;
              setCheckingFile(false);
              if (takeChangesDisabledRef.current) return;
              // A new file can still be decoded locally from its frames. Never
              // replace an existing take until the webview has verified the import.
              const latest = upload.current;
              const problem = error || (!duration && (latest.previewUrl || latest.canRemove) ? "speak.upload_duration_unknown" : "");
              setFileError(problem);
              if (!problem) afterConfirmation(latest.onBeforeReplace, () => {
                if (current() && upload.current.previewUrl === latest.previewUrl && upload.current.canRemove === latest.canRemove)
                  void upload.current.onFileSelected(file, duration);
              });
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
      {recorderPhase === "finalizing" || (!playbackReady && previewUrl) ? <>
        <Button type="button" disabled data-testid="speak.playback_waiting">
          {translate("speak.playback_play")}
        </Button>
        <p role="status">{translate("speak.playback_preparing")}</p>
      </> : null}
      {previewUrl ? (
        <>
        <audio
          ref={audioRef}
          controls={playbackReady}
          aria-disabled={!playbackReady}
          src={previewUrl}
          onPlay={() => { playbackActiveRef.current = true; onPlaybackChange?.(true); }}
          onPause={() => { playbackActiveRef.current = false; onPlaybackChange?.(false); }}
          onEnded={() => { playbackActiveRef.current = false; onPlaybackChange?.(false); }}
          onError={() => { playbackActiveRef.current = false; onPlaybackChange?.(false); }}
          onTimeUpdate={event => {
            const player = event.currentTarget;
            if (playbackActiveRef.current && Number.isFinite(player.duration) && player.duration > 0 &&
              player.currentTime >= player.duration - 0.1) {
              playbackActiveRef.current = false;
              onPlaybackChange?.(false);
            }
          }}
          style={{
            width: "100%",
            display: playbackReady ? undefined : "none",
          }}
        />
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
