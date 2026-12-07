import { afterEach, describe, expect, it, vi } from "vitest";

import {
  initialPracticeLanguage,
  readLastPracticeLanguage,
  rememberPracticeLanguage,
} from "@/lib/setup/practiceLanguagePreference";

describe("practice language preference", () => {
  afterEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  it("has no preselection before the learner chooses a language", () => {
    expect(readLastPracticeLanguage()).toBe("");
    expect(initialPracticeLanguage(["en", "it"], "")).toBe("");
  });

  it("prefers the current draft, then the last saved language, when still offered", () => {
    rememberPracticeLanguage(" EN ");
    expect(readLastPracticeLanguage()).toBe("en");
    expect(initialPracticeLanguage(["en", "it"], "it")).toBe("it");
    expect(initialPracticeLanguage(["en", "it"], "")).toBe("en");
    expect(initialPracticeLanguage(["it"], "de")).toBe("");
  });

  it("ignores blank choices and blocked storage", () => {
    rememberPracticeLanguage("  ");
    expect(readLastPracticeLanguage()).toBe("");
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("quota");
    });
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(() => rememberPracticeLanguage("en")).not.toThrow();
    expect(readLastPracticeLanguage()).toBe("");
  });
});
