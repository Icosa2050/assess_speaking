import type { MicrophoneStatus } from "./microphone";

/**
 * macOS voice processing (VPIO) adapts its gain for the first one to two
 * seconds after the input opens, so a sample that starts at once sounds quiet
 * and then rises. The mic test and the recorder discard that ramp before the
 * cue and judge only the settled input.
 */
export const SETTLE_MIN_MS = 1_500;
/** Bound on the settle wait, so a steadily changing room never blocks the cue. */
export const SETTLE_MAX_MS = 3_000;
/** Meter reads (100 ms apart) that must agree before the input counts as settled. */
export const SETTLE_WINDOW_READS = 5;
/** Below this RMS (-50 dBFS) the input is treated as quiet room, whatever its spread. */
const SETTLE_FLOOR_RMS = 0.003;

/** Speech-level RMS for one meter read (-46 dBFS); about one second of reads above it passes. */
export const SPEECH_RMS = 0.005;
export const SPEECH_READS = 10;
/** Anything above this is a signal, even if too quiet to judge. */
export const SIGNAL_RMS = 0.001;
export const CLIPPING_PEAK = 0.98;
export const CLIPPING_READS = 3;

/**
 * Whether the gain ramp is over: after the minimum wait, the last reads are
 * either all room noise or within a factor of two of each other. Always true
 * once the bounded wait has passed.
 */
export const inputSettled = (recentRms: readonly number[], elapsedMs: number): boolean => {
  if (elapsedMs >= SETTLE_MAX_MS) return true;
  if (elapsedMs < SETTLE_MIN_MS || recentRms.length < SETTLE_WINDOW_READS) return false;
  const window = recentRms.slice(-SETTLE_WINDOW_READS);
  const low = Math.min(...window);
  const high = Math.max(...window);
  return high < SETTLE_FLOOR_RMS || high <= low * 2 + SETTLE_FLOOR_RMS;
};

/** Keeps the most recent reads for `inputSettled`. */
export const rememberRead = (recentRms: number[], rms: number): number[] =>
  [...recentRms, rms].slice(-SETTLE_WINDOW_READS);

export interface SettledLevels {
  speechReads: number;
  hotReads: number;
  maxRms: number;
}

export const emptyLevels = (): SettledLevels => ({ speechReads: 0, hotReads: 0, maxRms: 0 });

/** Adds one settled meter read. Reads from the ramp must not be passed in. */
export const addSettledRead = (levels: SettledLevels, rms: number, peak: number): SettledLevels => ({
  speechReads: levels.speechReads + (rms >= SPEECH_RMS ? 1 : 0),
  hotReads: levels.hotReads + (peak >= CLIPPING_PEAK ? 1 : 0),
  maxRms: Math.max(levels.maxRms, rms),
});

/** The sample verdict, judged on settled reads only. */
export const settledVerdict = (levels: SettledLevels): Extract<MicrophoneStatus, "clipping" | "needs_review" | "quiet" | "silent"> =>
  levels.hotReads >= CLIPPING_READS ? "clipping"
    : levels.speechReads >= SPEECH_READS ? "needs_review"
    : levels.maxRms > SIGNAL_RMS ? "quiet"
    : "silent";
