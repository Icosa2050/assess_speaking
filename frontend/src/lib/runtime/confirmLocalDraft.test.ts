import { afterEach, expect, it, vi } from "vitest";
import { confirmLocalDraft, registerLocalDraftConfirmation } from "./confirmLocalDraft";

afterEach(() => vi.restoreAllMocks());

it("fails closed without an in-app confirmation host", async () => {
  const browserConfirm = vi.spyOn(window, "confirm").mockReturnValue(true);
  expect(await confirmLocalDraft("Replace saved take?")).toBe(false);
  expect(browserConfirm).not.toHaveBeenCalled();
});

it("delivers the request to the in-app host", async () => {
  const browserConfirm = vi.spyOn(window, "confirm").mockReturnValue(true);
  const unregister = registerLocalDraftConfirmation((request) => {
    expect(request.message).toBe("Replace saved take?");
    request.resolve(true);
  });
  try {
    expect(await confirmLocalDraft("Replace saved take?")).toBe(true);
    expect(browserConfirm).not.toHaveBeenCalled();
  } finally {
    unregister();
  }
});
