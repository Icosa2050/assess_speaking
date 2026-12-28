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
    expect(formatDisplayedScore(3.15, "en")).toBe("3.2");
    expect(formatDisplayedScore(3.25, "en")).toBe("3.3");
    expect(displayedChange(3.25, 3.15)).toBe(0.1);
  });

  it.each([
    ["en", "0.5"], ["de", "0,5"], ["it", "0,5"], ["fr", "0,5"], ["es", "0,5"],
  ] as const)("formats score changes in the %s interface locale", (locale, expected) => {
    expect(formatDisplayedScore(0.5, locale)).toBe(expected);
  });

  it("agrees with displayed scores for every hundredth from 1.00 to 5.00", () => {
    const formatter = new Intl.NumberFormat("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    for (let currentHundredths = 100; currentHundredths <= 500; currentHundredths += 1) {
      const current = currentHundredths / 100;
      expect(formatDisplayedScore(current, "en")).toBe(formatter.format(current));
      for (let previousHundredths = 100; previousHundredths <= 500; previousHundredths += 1) {
        const previous = previousHundredths / 100;
        expect(displayedChangeFromRaw(current, current - previous)).toBe(displayedChange(current, previous));
      }
    }
  });

  it("does not invent a change without both finite values", () => {
    expect(displayedChange(3.14, null)).toBeNull();
    expect(displayedChangeFromRaw(3.14, null)).toBeNull();
    expect(displayedChangeFromRaw(Number.NaN, 0.5)).toBeNull();
  });
});
