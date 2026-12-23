import { afterEach, expect, it, vi } from "vitest";

import { AGE_WORDING_VERSION, clearAgeBand, readAgeBand, saveAgeBand } from "@/lib/setup/ageGate";

const key = "vostavo.setup.age-band.v1";

afterEach(() => {
  vi.restoreAllMocks();
  clearAgeBand();
});

it("asks on first run and for corrupt stored values", () => {
  clearAgeBand();
  expect(readAgeBand()).toBeNull();
  window.localStorage.setItem(key, "bad data");
  expect(readAgeBand()).toBeNull();
  window.localStorage.setItem(key, JSON.stringify({ band: "18_plus", confirmedAt: 1, wordingVersion: 1 }));
  expect(readAgeBand()).toBeNull();
});

it.each([
  ["18_plus", "18_plus"], ["under_16", "under_18"], ["16_17", "under_18"],
] as const)("migrates the old %s value to %s", (oldValue, expected) => {
  window.localStorage.setItem(key, oldValue);
  expect(readAgeBand()).toBe(expected);
  expect(JSON.parse(window.localStorage.getItem(key) || "null")).toEqual({
    band: expected, confirmedAt: expect.any(Number), wordingVersion: AGE_WORDING_VERSION,
  });
  expect(readAgeBand()).toBe(expected);
});

it.each(["under_18", "18_plus"] as const)("persists %s across reads with only the required fields", band => {
  saveAgeBand(band);
  expect(readAgeBand()).toBe(band);
  const saved = JSON.parse(window.localStorage.getItem(key) || "null");
  expect(Object.keys(saved).sort()).toEqual(["band", "confirmedAt", "wordingVersion"]);
  expect(saved).toEqual({ band, confirmedAt: expect.any(Number), wordingVersion: AGE_WORDING_VERSION });
});

it("keeps the answer for this session when browser storage rejects a write", () => {
  window.localStorage.setItem(key, "corrupt stored answer");
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("storage unavailable"); });
  saveAgeBand("under_18");
  expect(readAgeBand()).toBe("under_18");
  saveAgeBand("18_plus");
  expect(readAgeBand()).toBe("18_plus");
});

it("does not broadcast recursively when a legacy value cannot be migrated", () => {
  window.localStorage.setItem(key, "16_17");
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("storage unavailable"); });
  const listener = vi.fn(() => readAgeBand());
  window.addEventListener("vostavo:age-change", listener);
  try {
    expect(readAgeBand()).toBe("under_18");
    expect(listener).not.toHaveBeenCalled();
    expect(readAgeBand()).toBe("under_18");
  } finally {
    window.removeEventListener("vostavo:age-change", listener);
  }
});

it("keeps the correction path open if browser storage cannot remove a blocked answer", () => {
  window.localStorage.setItem(key, "under_16");
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("storage unavailable"); });
  vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => { throw new Error("storage unavailable"); });
  expect(readAgeBand()).toBe("under_18");
  clearAgeBand();
  expect(readAgeBand()).toBeNull();
  saveAgeBand("18_plus");
  expect(readAgeBand()).toBe("18_plus");
});
