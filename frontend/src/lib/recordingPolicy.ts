/** Minimum recording duration for a speaking review; enforced again by the backend. */
export const MIN_REVIEW_SECONDS = 30;

/** One-second encoder margin; the backend checks at least 30 decoded seconds. */
export const MIN_CAPTURE_SECONDS = 31;

/** Use decoded duration for review eligibility wherever a take is presented or submitted. */
export const isReviewableTake = (durationSec: number): boolean =>
  Number.isFinite(durationSec) && durationSec >= MIN_REVIEW_SECONDS;

/** Interpret a saved duration check using recorded length when it is available. */
export const resolvedDurationPass = (durationSec: number | null, savedPass: boolean | null): boolean | null =>
  durationSec !== null && Number.isFinite(durationSec) ? isReviewableTake(durationSec) : savedPass;
