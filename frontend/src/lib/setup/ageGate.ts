export type AgeBand = "under_16" | "16_17" | "18_plus";

const KEY = "vostavo.setup.age-band.v1";
let sessionAgeBand: AgeBand | null = null;

export const readAgeBand = (): AgeBand | null => {
  if (sessionAgeBand) return sessionAgeBand;
  try {
    const value = window.localStorage.getItem(KEY);
    return value === "under_16" || value === "16_17" || value === "18_plus" ? value : sessionAgeBand;
  } catch {
    return sessionAgeBand;
  }
};

export const saveAgeBand = (value: AgeBand): void => {
  try {
    window.localStorage.setItem(KEY, value);
    sessionAgeBand = null;
  } catch {
    sessionAgeBand = value;
  }
};

/** This is a UI gate, not identity verification. Future on-device routes can
 * use the same age band without granting a cloud-account route. */
export const mayUseAccountRoutes = (value: AgeBand | null): boolean => value === "18_plus";
