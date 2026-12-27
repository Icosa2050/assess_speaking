/** Subtract the tenths the learner sees, rather than rounding a raw difference. */
export const displayedTenths = (value: number | null | undefined): number | null =>
  typeof value === "number" && Number.isFinite(value) ? Math.round(value * 10) : null;

export const formatDisplayedScore = (value: number, locale = "en"): string =>
  new Intl.NumberFormat(locale, { minimumFractionDigits: 1, maximumFractionDigits: 1, useGrouping: false })
    .format(Math.round(value * 10) / 10);

export const displayedChange = (current: number | null | undefined, previous: number | null | undefined): number | null => {
  const currentTenths = displayedTenths(current);
  const previousTenths = displayedTenths(previous);
  return currentTenths === null || previousTenths === null ? null : (currentTenths - previousTenths) / 10;
};

export const displayedChangeFromRaw = (current: number | null | undefined, rawChange: number | null | undefined): number | null =>
  typeof current === "number" && Number.isFinite(current) && typeof rawChange === "number" && Number.isFinite(rawChange)
    ? displayedChange(current, Math.round((current - rawChange) * 100) / 100)
    : null;
