import { describe, expect, it } from "vitest";
import {
  addSettledRead, emptyLevels, inputSettled, rememberRead, settledVerdict,
  SETTLE_MAX_MS, SETTLE_MIN_MS, SETTLE_WINDOW_READS, SPEECH_READS, SPEECH_RMS,
} from "./inputSettle";

const reads = (...values: number[]) => values.reduce<number[]>(rememberRead, []);
const judge = (rms: number[], peak = 0.1) => settledVerdict(rms.reduce((levels, value) => addSettledRead(levels, value, peak), emptyLevels()));

describe("input settle", () => {
  it("never settles before the minimum wait, even when the level is flat", () => {
    expect(inputSettled(reads(0.02, 0.02, 0.02, 0.02, 0.02), SETTLE_MIN_MS - 1)).toBe(false);
    expect(inputSettled(reads(0.02, 0.02, 0.02, 0.02, 0.02), SETTLE_MIN_MS)).toBe(true);
  });

  it("waits while the gain is still rising", () => {
    expect(inputSettled(reads(0.004, 0.008, 0.016, 0.03, 0.05), SETTLE_MIN_MS + 500)).toBe(false);
    expect(inputSettled(reads(0.04, 0.045, 0.05, 0.048, 0.05), SETTLE_MIN_MS + 500)).toBe(true);
  });

  it("treats a quiet room as settled and needs a full window of reads", () => {
    expect(inputSettled(reads(0, 0.0004, 0.002, 0.0001, 0.001), SETTLE_MIN_MS)).toBe(true);
    expect(inputSettled(reads(0.02, 0.02), SETTLE_MIN_MS)).toBe(false);
  });

  it("is bounded so a changing room never blocks the sample", () => {
    expect(inputSettled(reads(0.004, 0.03, 0.004, 0.03, 0.004), SETTLE_MAX_MS)).toBe(true);
    expect(inputSettled([], SETTLE_MAX_MS)).toBe(true);
  });

  it("keeps only the most recent reads", () => {
    expect(reads(1, 2, 3, 4, 5, 6, 7)).toEqual([3, 4, 5, 6, 7]);
    expect(reads(1, 2, 3, 4, 5, 6, 7)).toHaveLength(SETTLE_WINDOW_READS);
  });
});

describe("settled verdict", () => {
  const speech = Array(SPEECH_READS).fill(SPEECH_RMS);

  it("passes about one second of speech-level input to the learner's own review", () => {
    expect(judge([...speech, ...Array(40).fill(0.001)])).toBe("needs_review");
    expect(judge([...speech.slice(1), ...Array(41).fill(0.004)])).toBe("quiet");
  });

  it("separates quiet from silent input", () => {
    expect(judge(Array(50).fill(0.003))).toBe("quiet");
    expect(judge(Array(50).fill(0.0005))).toBe("silent");
  });

  it("reports clipping before anything else", () => {
    expect(judge(Array(50).fill(0.3), 0.99)).toBe("clipping");
    // Two hot reads are below the clipping limit and are left to the learner's ears.
    const twoHot = [0.99, 0.99].reduce(levels => addSettledRead(levels, 0.3, 0.99), emptyLevels());
    expect(settledVerdict(Array(48).fill(0.3).reduce((levels, value) => addSettledRead(levels, value, 0.5), twoHot))).toBe("needs_review");
  });
});
