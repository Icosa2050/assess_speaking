import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { apiClient, ApiClientError } from "@/lib/api/client";
import { createQueryClient } from "@/lib/query/queryClient";
import { reportPlaybackGate } from "@/lib/recording/playbackGate";
import { boundedAudioGraphClose } from "@/lib/setup/audioMeter";
import { renderWithProviders } from "@/test/renderWithProviders";
import { AppStoreProvider, createAppStore } from "@/lib/state/appStore";
import { LocalDraftConfirmation } from "@/components/ui/LocalDraftConfirmation";
import { Recordings, SaveTake } from "./SavedTake";
import { FeedbackProvider } from "./TakeFeedback";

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
  vi.useRealTimers();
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

const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

it("waits for the bounded close even past the output deadline, then allows playback", async () => {
  vi.useFakeTimers({ now: 0 });
  const closed = boundedAudioGraphClose(Promise.resolve(), new Promise(() => {}), 8_000);
  reportPlaybackGate(closed, 3_500);
  show("en", error(507));
  await advance(7_999);
  expect(screen.getByTestId("speak.playback_waiting")).toBeDisabled();
  expect(screen.getByTestId("take.discard")).toBeEnabled();
  await advance(1);
  expect(document.querySelector("audio[controls]")).toBeVisible();
});

it.each(["list", "audio", "both"])("keeps the selected take and playback on a failed %s refresh", async source => {
  const list = vi.spyOn(apiClient, "takes").mockResolvedValue([{ id, duration: 90 }]);
  const audio = vi.spyOn(apiClient, "takeAudio").mockResolvedValue(new File(["audio"], "take.wav"));
  const view = renderWithProviders(<FeedbackProvider><Recordings>{() => null}</Recordings></FeedbackProvider>,
    { initialEntries: ["/history?take=" + id] });
  const title = await screen.findByTestId("take.saved");
  await waitFor(() => expect(document.querySelector("audio")).toBeVisible());
  const player = document.querySelector("audio");
  const original = title.textContent;
  if (source !== "audio") list.mockRejectedValueOnce(error(503)).mockRejectedValueOnce(error(503));
  if (source !== "list") audio.mockRejectedValueOnce(error(503)).mockRejectedValueOnce(error(503));
  await act(() => view.queryClient.invalidateQueries());
  await screen.findByRole("alert");
  expect(screen.getByTestId("take.saved")).toHaveTextContent(original!);
  expect(player).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  expect(document.querySelector("audio")).toBe(player);
});

for (const locale of ["en", "it"] as const) {
  it(locale + " carries only the remaining playback delay through a quick save without moving focus", async () => {
    vi.useFakeTimers({ now: 0 });
    const file = new File(["audio"], "take.wav");
    const item = { id, duration: 1 };
    const save = vi.spyOn(apiClient, "saveTake").mockImplementation(() =>
      new Promise(resolve => setTimeout(() => resolve(item), 1_000)));
    vi.spyOn(apiClient, "takes").mockResolvedValue([item]);
    vi.spyOn(apiClient, "takeAudio").mockResolvedValue(file);
    const queryClient = createQueryClient();
    const seed = () => {
      queryClient.setQueryData(["retainedTakes", id], [item]);
      queryClient.setQueryData(["retainedAudio", id], file);
    };
    seed();
    reportPlaybackGate(Promise.resolve(), 3_500);
    const saved = <FeedbackProvider><Recordings>{() => null}</Recordings></FeedbackProvider>;
    const view = renderWithProviders(<Routes>
      <Route path="/" element={<SaveTake take={{ id, file, context: "{}" }} release={async () => {}} onCopied={vi.fn()} />} />
      <Route path="/history" element={saved} />
    </Routes>, { locale, queryClient });
    const preparing = locale === "it" ? "Preparazione della tua registrazione…" : "Getting your take ready…";
    await advance(0);
    expect(save).toHaveBeenCalledOnce();
    expect(screen.getByText(preparing)).toBeVisible();
    expect(screen.getByTestId("speak.playback_waiting")).toBeDisabled();
    await advance(1_000);
    expect(screen.getByTestId("take.saved")).toBeVisible();
    expect(screen.getByText(preparing)).toBeVisible();
    const button = screen.getByTestId("take.delete");
    button.focus();
    await advance(2_499);
    expect(document.querySelector("audio[controls]")).toBeNull();
    await advance(1);
    expect(document.querySelector("audio[controls]")).toBeVisible();
    expect(button).toHaveFocus();
    view.unmount();
    seed();
    renderWithProviders(saved, { locale, queryClient, initialEntries: ["/history?take=" + id] });
    expect(screen.queryByText(preparing)).toBeNull();
    expect(document.querySelector("audio[controls]")).toBeVisible();
  });

  it(locale + " offers imported audio immediately without a microphone close", async () => {
    show(locale, error(507));
    await screen.findByTestId("take.retry");
    expect(screen.queryByTestId("speak.playback_waiting")).toBeNull();
    expect(document.querySelector("audio[controls]")).toBeVisible();
  });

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
