import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { apiClient, ApiClientError } from "@/lib/api/client";
import { AppStoreProvider, createAppStore } from "@/lib/state/appStore";
import { LocalDraftConfirmation } from "@/components/ui/LocalDraftConfirmation";
import { SaveTake } from "./SavedTake";

const id = "a".repeat(32);
const error = (status: number) => new ApiClientError(status, { code: "backend_unavailable", detail: "test" });
beforeEach(() => {
  vi.stubGlobal("URL", class extends URL { static createObjectURL() { return "blob:test"; } static revokeObjectURL() {} });
  Object.assign(HTMLDialogElement.prototype, {
    showModal(this: HTMLDialogElement) { this.open = true; },
    close(this: HTMLDialogElement) { this.open = false; },
  });
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks(); vi.unstubAllGlobals();
  Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
  Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
});

function show(locale: "en" | "it", failure: unknown, context: string | null = "{}") {
  const release = vi.fn().mockResolvedValue(undefined);
  const save = vi.spyOn(apiClient, "saveTake").mockRejectedValue(failure);
  const remove = vi.spyOn(apiClient, "deleteTake").mockResolvedValue({});
  const take = { id, file: new File(["audio"], "take.wav"), context };
  render(<MemoryRouter><AppStoreProvider store={createAppStore({ preferences: { uiLocale: locale } })}>
    <SaveTake take={take} release={release} onCopied={vi.fn()} />
    <LocalDraftConfirmation locale={locale} />
  </AppStoreProvider></MemoryRouter>);
  return { release, save, remove };
}

async function discard() {
  fireEvent.click(await screen.findByTestId("take.discard"));
  fireEvent.click(await screen.findByTestId("local-confirm-accept"));
}

for (const locale of ["en", "it"] as const) {
  it.each([400, 409, 413, 507, 500, "timeout", "lost reply", "untrimmed"])(
    locale + " reconciles Discard after %s", async status => {
      const { release, save, remove } = show(locale, typeof status === "number" ? error(status)
        : status === "timeout" ? new DOMException("timeout", "TimeoutError") : new TypeError("fetch"),
        status === "untrimmed" ? null : "{}");
      await screen.findByTestId("take.discard");
      expect(save).toHaveBeenCalledTimes(status === "untrimmed" ? 0 : 1);
      if (status === 409) expect(screen.queryByTestId("take.retry")).toBeNull();
      if (status === 413 || status === 507) {
        expect(screen.getByRole("dialog")).toHaveTextContent(locale === "it" ? "Lo spazio sul Mac" : "enough space");
      }
      if (status === 500) remove.mockRejectedValueOnce(error(404));
      await discard();
      await waitFor(() => expect(release).toHaveBeenCalledOnce());
      if ([400, 409, "untrimmed"].includes(status)) expect(remove).not.toHaveBeenCalled();
      else {
        expect(remove).toHaveBeenCalledExactlyOnceWith(id);
        expect(remove).toHaveBeenCalledBefore(release);
      }
    });

  it(locale + " deletes once after a lost reply and a maintenance conflict on retry", async () => {
    const { release, save, remove } = show(locale, new TypeError("lost reply"));
    const retry = await screen.findByTestId("take.retry");
    save.mockRejectedValueOnce(new ApiClientError(409, { code: "storage_error", detail: "maintenance" }));
    fireEvent.click(retry);
    expect(await screen.findByTestId("take.retry")).toBeEnabled();
    const dialog = screen.getByRole("dialog");
    expect(dialog).toHaveTextContent(locale === "it" ? "backup o il ripristino in Impostazioni" : "backup or recovery in Settings");
    expect(dialog).not.toHaveTextContent(locale === "it" ? "spazio" : "space");
    await discard();
    await waitFor(() => expect(release).toHaveBeenCalledOnce());
    expect(save).toHaveBeenCalledTimes(2);
    expect(remove).toHaveBeenCalledExactlyOnceWith(id);
    expect(remove).toHaveBeenCalledBefore(release);
  });

  it(locale + " keeps the player and offers Leave when deletion cannot be confirmed", async () => {
    const { release, remove } = show(locale, new TypeError("lost reply"));
    remove.mockRejectedValueOnce(error(503));
    await discard();
    expect(await screen.findByRole("alert")).toHaveTextContent(locale === "it" ? "Registrazioni" : "Recordings");
    expect(release).not.toHaveBeenCalled();
    expect(document.querySelector("audio[controls]")).toBeVisible();
    fireEvent.click(screen.getByTestId("take.leave"));
    await waitFor(() => expect(release).toHaveBeenCalledOnce());
  });
}
