import { afterEach, expect, it, vi } from "vitest";

import { readAgeBand, saveAgeBand } from "@/lib/setup/ageGate";

afterEach(() => {
  vi.restoreAllMocks();
  saveAgeBand("18_plus");
  window.localStorage.removeItem("vostavo.setup.age-band.v1");
});

it("keeps the selected age for the session when browser storage rejects a write", () => {
  window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("storage unavailable"); });
  saveAgeBand("16_17");
  expect(readAgeBand()).toBe("16_17");
  saveAgeBand("under_16");
  expect(readAgeBand()).toBe("under_16");
});
