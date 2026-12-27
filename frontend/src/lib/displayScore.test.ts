import { describe, expect, it } from "vitest";
import { displayedChange, displayedChangeFromRaw, formatDisplayedScore } from "./displayScore";

describe("displayed score changes", () => {
  it("subtracts displayed tenths for increases and decreases", () => {
    expect(displayedChange(3.56, 3.14)).toBe(0.5);
    expect(displayedChange(3.14, 3.56)).toBe(-0.5);
    expect(displayedChangeFromRaw(3.56, 0.42)).toBe(0.5);
  });

  it("returns zero when both displayed scores match", () => {
    expect(displayedChange(3.14, 3.11)).toBe(0);
    expect(displayedChangeFromRaw(3.14, 0.03)).toBe(0);
  });

  it("uses the same rounding for an exact hundredth halfway between tenths", () => {
    expect(formatDisplayedScore(3.15)).toBe("3.2");
    expect(formatDisplayedScore(3.25)).toBe("3.3");
    expect(displayedChange(3.25, 3.15)).toBe(0.1);
  });

  it("does not invent a change without both finite values", () => {
    expect(displayedChange(3.14, null)).toBeNull();
    expect(displayedChangeFromRaw(3.14, null)).toBeNull();
    expect(displayedChangeFromRaw(Number.NaN, 0.5)).toBeNull();
  });
});
