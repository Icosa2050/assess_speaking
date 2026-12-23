export type AgeBand = "under_18" | "18_plus";

const KEY = "vostavo.setup.age-band.v1";
export const AGE_WORDING_VERSION = 2;
let sessionAgeBand: AgeBand | null = null;

type AgeConfirmation = { band: AgeBand; confirmedAt: number; wordingVersion: number };

const isBand = (value: unknown): value is AgeBand => value === "under_18" || value === "18_plus";

export const readAgeBand = (): AgeBand | null => {
  let raw: string | null;
  try {
    raw = window.localStorage.getItem(KEY);
  } catch {
    return sessionAgeBand;
  }
  if (!raw) return sessionAgeBand;
  if (raw === "18_plus" || raw === "under_18" || raw === "under_16" || raw === "16_17") {
    const band = raw === "18_plus" ? "18_plus" : "under_18";
    saveAgeBand(band);
    return band;
  }
  let value: unknown;
  try { value = JSON.parse(raw); } catch { return null; }
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const record = value as Partial<AgeConfirmation>;
    if (isBand(record.band) && typeof record.confirmedAt === "number" && Number.isFinite(record.confirmedAt) &&
      record.confirmedAt > 0 && record.wordingVersion === AGE_WORDING_VERSION) return record.band;
  }
  return null;
};

export const saveAgeBand = (band: AgeBand): void => {
  const record: AgeConfirmation = { band, confirmedAt: Date.now(), wordingVersion: AGE_WORDING_VERSION };
  try {
    window.localStorage.setItem(KEY, JSON.stringify(record));
    sessionAgeBand = null;
  } catch {
    sessionAgeBand = band;
  }
  window.dispatchEvent(new Event("vostavo:age-change"));
};

export const clearAgeBand = (): void => {
  sessionAgeBand = null;
  try { window.localStorage.removeItem(KEY); } catch { /* The question remains available. */ }
  window.dispatchEvent(new Event("vostavo:age-change"));
};

export const mayUseAccountRoutes = (value: AgeBand | null): boolean => value === "18_plus";
