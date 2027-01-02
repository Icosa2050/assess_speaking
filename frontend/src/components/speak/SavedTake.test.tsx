import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useNavigate } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { apiClient, ApiClientError } from "@/lib/api/client";
import { createQueryClient } from "@/lib/query/queryClient";
import { reportPlaybackGate } from "@/lib/recording/playbackGate";
import { boundedAudioGraphClose } from "@/lib/setup/audioMeter";
import { renderWithProviders } from "@/test/renderWithProviders";
import { AppStoreProvider, createAppStore } from "@/lib/state/appStore";
import type { WhisperModelStatusResponse } from "@/lib/api/types";
import { buildSessionDraft } from "@/lib/state/sessionDraft";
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

function openRecording(locale: "en" | "it", duration = 90) {
  const setup = buildSessionDraft({ learningLanguage: locale, promptText: "Roma" });
  const context = { setup, stopReason: "", recordedAt: "2027-01-01T10:00:00Z" };
  vi.spyOn(apiClient, "takes").mockResolvedValue([{ id, duration, context }]);
  return renderWithProviders(<FeedbackProvider><Recordings>{() => null}</Recordings></FeedbackProvider>,
    { locale, initialEntries: ["/history?take=" + id] });
}

function ReturnToRecordings() {
  const navigate = useNavigate();
  return <button onClick={() => navigate("/history", { state: { focusRecordings: true } })}>Return to recordings</button>;
}

it.each(["en", "it"] as const)("focuses the recordings heading on each Not now navigation (%s)", async locale => {
  vi.spyOn(apiClient, "takes").mockResolvedValue([{ id, duration: 90 }]);
  const view = renderWithProviders(<Recordings>{() => <ReturnToRecordings />}</Recordings>,
    { locale, initialEntries: ["/history"] });
  const heading = await screen.findByTestId("take.recordings-heading");
  const again = screen.getByRole("button", { name: "Return to recordings" });
  fireEvent.click(again);
  await waitFor(() => expect(heading).toHaveFocus());
  again.focus();
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["retainedTakes", null] }));
  expect(again).toHaveFocus();
  fireEvent.click(again);
  await waitFor(() => expect(heading).toHaveFocus());
});

for (const locale of ["en", "it"] as const) {
  const italian = locale === "it";
  it(locale + " leaves focus on the known waiting phase when reopening before the transcript loads", async () => {
    vi.spyOn(apiClient, "takeAudio").mockResolvedValue(new File(["audio"], "take.wav"));
    vi.spyOn(apiClient, "takeTranscript").mockReturnValue(new Promise(() => {}));
    const job = { status: "running", assessment_id: "one", checkedAt: Date.now() } as const;
    vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
    const view = openRecording(locale);
    view.queryClient.setQueryData(["runtime", "takeFeedback", id], job);
    expect(await screen.findByTestId("take.analysis")).toHaveFocus();
  });

  it(locale + " retains a readable entry through an unavailable list refresh until an audio 404", async () => {
    const audio = vi.spyOn(apiClient, "takeAudio").mockResolvedValue(new File(["audio"], "take.wav"));
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "ready", text: "Roma" });
    vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "running", assessment_id: "one" });
    const view = openRecording(locale);
    const cancel = await screen.findByTestId("take.cancelAnalysis");
    const player = document.querySelector("audio[controls]");
    const refresh = async () => {
      vi.mocked(apiClient.takes).mockResolvedValueOnce([{ id, duration: 0, unavailable: true }]);
      await act(() => view.queryClient.invalidateQueries({ queryKey: ["retainedTakes", id] }));
    };
    await refresh();
    expect(await screen.findByRole("alert")).toHaveTextContent(italian ? /Impossibile aprire/ : /open your recordings/);
    expect(screen.getByTestId("take.saved")).toHaveTextContent(italian ? "Registrazione salvata" : "Recording saved");
    expect(screen.getByTestId("take.prompt")).toHaveTextContent("Roma");
    expect(player).toBeVisible();
    expect(cancel).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: italian ? "Controlla di nuovo" : "Check again" }));
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
    expect(apiClient.takes).toHaveBeenCalledTimes(3);
    expect(audio).toHaveBeenCalledOnce();
    await refresh();
    audio.mockRejectedValue(error(404));
    await act(() => view.queryClient.invalidateQueries({ queryKey: ["retainedAudio", id] }));
    await screen.findByText(italian ? "Registrazione non disponibile" : "Recording unavailable");
    expect(player).not.toBeInTheDocument();
    expect(cancel).not.toBeInTheDocument();
  });

  it(locale + " keeps a never-readable entry unavailable", async () => {
    vi.spyOn(apiClient, "takes").mockResolvedValue([{ id, duration: 0, unavailable: true }]);
    const audio = vi.spyOn(apiClient, "takeAudio");
    renderWithProviders(<FeedbackProvider><Recordings>{() => null}</Recordings></FeedbackProvider>,
      { locale, initialEntries: ["/history?take=" + id] });
    await screen.findByText(italian ? "Registrazione non disponibile" : "Recording unavailable");
    expect(audio).not.toHaveBeenCalled();
    expect(screen.queryByTestId("take.feedback")).toBeNull();
  });

  it(locale + " can cancel or open existing feedback while the first audio read is pending or fails", async () => {
    let reject!: (error: Error) => void;
    const pending = new Promise<Blob>((_, fail) => { reject = fail; });
    const audio = vi.spyOn(apiClient, "takeAudio").mockReturnValueOnce(pending)
      .mockRejectedValueOnce(error(503)).mockResolvedValue(new File(["audio"], "take.wav"));
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "ready", text: "Roma" });
    const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "running", assessment_id: "one" });
    const send = vi.spyOn(apiClient, "analyseTake");
    const view = openRecording(locale);
    const cancel = await screen.findByTestId("take.cancelAnalysis");
    expect(cancel).toBeEnabled();
    expect(document.querySelector("audio")).toBeNull();
    reject(error(503));
    expect(await screen.findByRole("alert", {}, { timeout: 2500 })).toHaveTextContent(
      italian ? /Impossibile aprire le registrazioni/ : /open your recordings/);
    expect(screen.getByTestId("take.saved")).toHaveTextContent(italian ? "Registrazione salvata" : "Recording saved");
    expect(screen.getByTestId("take.prompt")).toHaveTextContent("Roma");
    expect(screen.getByTestId("take.analysis")).toHaveTextContent(italian ? "In attesa del feedback" : "Waiting for feedback");
    expect(cancel).toBeEnabled();
    expect(screen.getByTestId("take.delete")).toBeEnabled();
    read.mockResolvedValue({ status: "completed", report_id: "original" });
    await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", id] }));
    const open = await screen.findByTestId("take.open");
    expect(open).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: italian ? "Controlla di nuovo" : "Check again" }));
    await waitFor(() => expect(document.querySelector("audio[controls]")).toBeVisible());
    expect(open).toBeVisible();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(audio).toHaveBeenCalledTimes(3);
    expect(read).toHaveBeenCalledTimes(2);
    expect(send).not.toHaveBeenCalled();
  });

  it(locale + " still marks a confirmed missing recording unavailable and allows deletion", async () => {
    vi.spyOn(apiClient, "takeAudio").mockRejectedValue(error(404));
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "ready", text: "Roma" });
    vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "running", assessment_id: "one" });
    openRecording(locale);
    await screen.findByText(italian ? "Registrazione non disponibile" : "Recording unavailable");
    expect(screen.queryByTestId("take.analysis")).toBeNull();
    expect(screen.queryByTestId("take.feedback")).toBeNull();
    expect(screen.getByTestId("take.delete")).toBeEnabled();
  });
}

it("keeps the short-take actions under an audio error without asking for feedback", async () => {
  vi.spyOn(apiClient, "takeAudio").mockRejectedValue(error(503));
  const read = vi.spyOn(apiClient, "takeTranscript");
  openRecording("en", 25);
  await screen.findByRole("alert", {}, { timeout: 2500 });
  expect(screen.getByTestId("take.saved")).toHaveTextContent("Too short for feedback");
  expect(screen.getByTestId("take.again")).toBeEnabled();
  expect(screen.getByTestId("take.delete")).not.toBeVisible();
  fireEvent.click(screen.getByTestId("take.more"));
  expect(screen.getByTestId("take.delete")).toBeVisible();
  expect(screen.getByTestId("take.prompt")).toHaveTextContent("Roma");
  expect(read).not.toHaveBeenCalled();
});

it.each(["idle", "ready"])("does not start a new request before playback loads (%s)", async status => {
  vi.spyOn(apiClient, "takeAudio").mockRejectedValueOnce(error(503)).mockRejectedValueOnce(error(503))
    .mockResolvedValue(new File(["audio"], "take.wav"));
  const transcript = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(
    status === "idle" ? { status: "idle" } : { status: "ready", text: "Roma" });
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue({ cached: true } as WhisperModelStatusResponse);
  let finishPreview!: () => void;
  const pending = new Promise<void>(resolve => { finishPreview = resolve; });
  vi.spyOn(apiClient, "previewTake").mockImplementation(async () => {
    await pending;
    return { status: "transcribe_first" };
  });
  const send = vi.spyOn(apiClient, "analyseTake");
  openRecording("en");
  await screen.findByRole("alert", {}, { timeout: 2500 });
  finishPreview();
  if (status === "ready") expect(await screen.findByTestId("take.feedback")).toBeDisabled();
  else expect(screen.queryByTestId("take.feedback")).toBeNull();
  expect(transcript).toHaveBeenCalledWith(id);
  expect(transcript).not.toHaveBeenCalledWith(id, "start");
  expect(send).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await waitFor(() => expect(document.querySelector("audio[controls]")).toBeVisible());
  await waitFor(() => expect(screen.getByTestId("take.feedback")).toBeEnabled());
  expect(send).not.toHaveBeenCalled();
});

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
