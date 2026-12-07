const STORAGE_KEY = "assess-speaking.session-setup.practice-language";

const storage = (): Storage | null => {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
};

/** The practice language the learner last saved a session with, or "" when they have not chosen one yet. */
export const readLastPracticeLanguage = (): string => {
  try {
    return String(storage()?.getItem(STORAGE_KEY) ?? "").trim().toLowerCase();
  } catch {
    return "";
  }
};

export const rememberPracticeLanguage = (languageCode: string): void => {
  const code = languageCode.trim().toLowerCase();
  if (!code) return;
  try {
    storage()?.setItem(STORAGE_KEY, code);
  } catch {
    // Storage can be full or blocked; the learner is simply asked again next time.
  }
};

/** First explicit choice that is still offered: the current draft, then the last saved session. */
export const initialPracticeLanguage = (available: readonly string[], draftLanguage: string): string =>
  [draftLanguage, readLastPracticeLanguage()].find((code) => Boolean(code) && available.includes(code)) ?? "";
