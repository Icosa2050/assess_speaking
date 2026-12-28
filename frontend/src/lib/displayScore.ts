/** Subtract the tenths the learner sees, rather than rounding a raw difference. */
export const displayedTenths = (value: number | null | undefined): number | null =>
  typeof value === "number" && Number.isFinite(value) ? Math.round(value * 10) : null;

export const formatDisplayedScore = (value: number, locale: string, fractionDigits: 1 | 2 = 1,
  rounding: "score" | "fixed" = "score"): string => {
  const rounded = rounding === "fixed" ? Number(value.toFixed(fractionDigits))
    : Math.round(value * 10) / 10;
  return new Intl.NumberFormat(locale, { minimumFractionDigits: fractionDigits,
    maximumFractionDigits: fractionDigits, useGrouping: false }).format(rounded);
};

export const displayedChange = (current: number | null | undefined, previous: number | null | undefined): number | null => {
  const currentTenths = displayedTenths(current);
  const previousTenths = displayedTenths(previous);
  return currentTenths === null || previousTenths === null ? null : (currentTenths - previousTenths) / 10;
};

export const displayedChangeFromRaw = (current: number | null | undefined, rawChange: number | null | undefined): number | null =>
  typeof current === "number" && Number.isFinite(current) && typeof rawChange === "number" && Number.isFinite(rawChange)
    ? displayedChange(current, Math.round((current - rawChange) * 100) / 100)
    : null;
