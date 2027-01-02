import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { TranscriptionChoice } from "@/components/task/TranscriptionChoice";
import { apiClient, type TakeTranscript } from "@/lib/api/client";
import type { WhisperModelStatusResponse } from "@/lib/api/types";
import { isRecording, useCapturePriority, useHideMenu } from "@/lib/setup/useTakeGuard";
import { LOCAL_WHISPER_MODEL, whisperModelQueryKey, resetTrackedWhisperDownloads } from "@/lib/setup/useWhisperModelDownload";
import type { SessionDraft } from "@/lib/state/sessionDraft";
import { renderWithProviders } from "@/test/renderWithProviders";
import { FeedbackProvider, TakeFeedback } from "./TakeFeedback";

afterEach(() => { cleanup(); resetTrackedWhisperDownloads(); vi.restoreAllMocks(); });
const key = whisperModelQueryKey(LOCAL_WHISPER_MODEL);
const model = (cached: boolean) => ({ cached, download: cached ? null : { status: "running" } }) as WhisperModelStatusResponse;
const question = { learningLanguage: "en" } as SessionDraft;
function Capture({ on, preparing = false }: { on: boolean; preparing?: boolean }) {
  useCapturePriority(preparing);
  useHideMenu(on, "recording");
  return null;
}
const page = (on = false) => <FeedbackProvider>
  <Capture on={on} />
  <TakeFeedback id="test" setup={question} />
</FeedbackProvider>;
async function press() {
  const button = await screen.findByTestId("take.feedback");
  await waitFor(() => expect(button).toBeEnabled());
  fireEvent.click(button);
}

it.each(["stop", "restart", "cancel", "practice"])("waits for capture, then respects %s", async end => {
  let cached = false;
  vi.spyOn(apiClient, "getWhisperModelStatus").mockImplementation(async () => model(cached));
  const calls = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "idle" });
  const control = vi.spyOn(apiClient, "controlWhisperDownload");
  const view = renderWithProviders(page());
  await press();
  view.rerender(page(true));
  cached = true;
  await act(() => view.queryClient.invalidateQueries({ queryKey: key }));
  expect(await screen.findByText(/waits until you finish recording/)).toBeVisible();
  expect(calls).not.toHaveBeenCalledWith("test", "start");
  if (end === "cancel") fireEvent.click(screen.getByTestId("take.cancel"));
  if (end === "practice") act(() => view.store.getState().setFeedbackMode("chatgpt_handoff"));
  if (end === "restart") { view.unmount(); renderWithProviders(page()); }
  else view.rerender(page());
  if (end === "stop") await waitFor(() => expect(calls).toHaveBeenCalledWith("test", "start"));
  else await screen.findByTestId(end === "practice" ? "take.practice" : "take.feedback");
  expect(calls.mock.calls.filter(([, action]) => action === "start")).toHaveLength(end === "stop" ? 1 : 0);
  expect(control).not.toHaveBeenCalled();
});

it("cancels a late worker start only after it has reached the backend", async () => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  let release!: (data: TakeTranscript) => void;
  const calls = vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (_, action) =>
    action === "start" ? new Promise<TakeTranscript>(resolve => { release = resolve; })
      : { status: action === "cancel" ? "cancelled" : "idle" });
  renderWithProviders(page());
  await press();
  fireEvent.click(await screen.findByTestId("take.cancel"));
  expect(calls).not.toHaveBeenCalledWith("test", "cancel");
  release({ status: "transcribing" });
  expect(await screen.findByTestId("take.cancelled")).toBeVisible();
  expect(calls).toHaveBeenCalledWith("test", "cancel");
});

it("keeps a silent take without treating it as an error or starting another analysis", async () => {
  const calls = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "no_speech" });
  renderWithProviders(page());
  expect(await screen.findByText(/Nothing was sent or charged/)).toBeVisible();
  expect(screen.getByText("Record again")).toBeEnabled();
  expect(screen.queryByRole("alert")).toBeNull();
  expect(calls).toHaveBeenCalledTimes(1);
});

it("cancels the download even if its start reply arrives late", async () => {
  const absent = { cached: false } as WhisperModelStatusResponse;
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(absent);
  let release!: (data: WhisperModelStatusResponse) => void;
  const control = vi.spyOn(apiClient, "controlWhisperDownload").mockImplementation(async (_, action) =>
    action === "download" ? new Promise<WhisperModelStatusResponse>(resolve => { release = resolve; }) : absent);
  const calls = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "idle" });
  renderWithProviders(page());
  await press();
  fireEvent.click(await screen.findByRole("button", { name: "Cancel download" }));
  release(model(false));
  await waitFor(() => expect(control).toHaveBeenCalledWith(LOCAL_WHISPER_MODEL, "cancel"));
  expect(calls).not.toHaveBeenCalledWith("test", "start");
});

it("offers Download after model failure and retry after interrupted transcription", async () => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (_, action) =>
    ({ status: action === "start" ? "failed" : "model" }));
  renderWithProviders(page());
  expect(await screen.findByTestId("take.feedback")).toHaveTextContent("Download model");
  await press();
  expect(await screen.findByTestId("take.feedback")).toHaveTextContent("Try again");
});

it("shows a download failure once, without saying transcription failed", async () => {
  const absent = { cached: false } as WhisperModelStatusResponse;
  let data = absent;
  vi.spyOn(apiClient, "getWhisperModelStatus").mockImplementation(async () => data);
  vi.spyOn(apiClient, "controlWhisperDownload").mockImplementation(async () => data = { ...absent,
    download: { status: "failed", error: { code: "runtime_error" } } } as WhisperModelStatusResponse);
  const calls = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "idle" });
  renderWithProviders(page());
  await press();
  await screen.findByTestId("take.feedback");
  await waitFor(() => expect(screen.getByText(/Download stopped/)).toBeVisible());
  expect(screen.queryByText(/finish transcription/)).toBeNull();
  expect(screen.getByTestId("take.feedback")).toHaveTextContent("Retry download");
  expect(calls).not.toHaveBeenCalledWith("test", "start");
});

it("pauses the running worker off-page and restarts only after capture and worker exit", async () => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  let status: TakeTranscript["status"] = "idle";
  const actions: string[] = [];
  let polledStopping = false;
  vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (_, action) => {
    if (!action && status === "stopping") polledStopping = true;
    if (action) {
      actions.push(action);
      status = action === "start" ? "transcribing" : "stopping";
    }
    return { status };
  });
  const view = renderWithProviders(page());
  await press();
  await waitFor(() => expect(actions).toEqual(["start"]));
  view.rerender(<FeedbackProvider><Capture on={false} preparing /></FeedbackProvider>);
  await waitFor(() => expect(actions).toEqual(["start", "cancel"]));
  expect(isRecording()).toBe(false);
  view.rerender(<FeedbackProvider><Capture on /></FeedbackProvider>);
  view.rerender(<FeedbackProvider><Capture on={false} /></FeedbackProvider>);
  // The cancel POST starts before the off-page observer is mounted again.
  await waitFor(() => expect(polledStopping).toBe(true));
  expect(actions).toHaveLength(2);
  status = "cancelled";
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["takeTranscript"] }));
  await waitFor(() => expect(actions).toEqual(["start", "cancel", "start"]));
});

it("releases the attempt when the previous take disappears while running", async () => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  let removed = false;
  const started = new Set<string>();
  const calls = vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (id, action) => {
    if (removed && id === "test") throw Object.assign(new Error("gone"), { responseStatus: 404 });
    if (action === "start") started.add(id);
    return { status: started.has(id) ? "transcribing" : "idle" };
  });
  const view = renderWithProviders(page());
  await press();
  await screen.findByTestId("take.transcribing");
  view.rerender(<FeedbackProvider><TakeFeedback id="another" setup={question} /></FeedbackProvider>);
  removed = true;
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["takeTranscript", "test"] }));
  await press();
  await waitFor(() => expect(calls).toHaveBeenCalledWith("another", "start"));
});

it.each(["en", "it"] as const)("returns to the take being transcribed (%s)", async locale => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  let active = false;
  vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (id, action) => {
    if (action) active = true;
    return { status: active && id === "test" ? "transcribing" : "idle" };
  });
  const view = renderWithProviders(page(), { locale });
  await press();
  await screen.findByTestId("take.transcribing");
  view.rerender(<FeedbackProvider><TakeFeedback id="two" setup={question} /></FeedbackProvider>);
  expect(await screen.findByTestId("take.feedback")).toBeDisabled();
  expect(screen.getByText(locale === "it" ? /un’altra registrazione/ : /another recording/)).toBeVisible();
  expect(screen.getByRole("link", { name: locale === "it" ? "Torna alla registrazione" : "Return to take" }))
    .toHaveAttribute("href", "/history?take=test");
});

it.each(["en", "it"] as const)("explains the download before starting and cancels both steps once (%s)", async locale => {
  let data = { cached: false, download: { status: "cancelled" } } as WhisperModelStatusResponse;
  const stopped = data;
  vi.spyOn(apiClient, "getWhisperModelStatus").mockImplementation(async () => data);
  const control = vi.spyOn(apiClient, "controlWhisperDownload").mockImplementation(async (_, action) =>
    data = action === "download" ? model(false) : stopped);
  const calls = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "idle" });
  const view = renderWithProviders(page(), { locale });
  const size = locale === "it" ? /1,6 GB/ : /1\.6 GB/;
  expect(await screen.findByText(size)).toBeVisible();
  expect(control).not.toHaveBeenCalled();
  await press();
  fireEvent.click(await screen.findByTestId("transcription.cancel"));
  await waitFor(() => expect(control).toHaveBeenLastCalledWith(LOCAL_WHISPER_MODEL, "cancel"));
  expect(await screen.findByText(size)).toBeVisible();
  expect(screen.getAllByRole("status")).toEqual([screen.getByTestId("take.cancelled")]);
  data = model(true);
  await act(() => view.queryClient.invalidateQueries({ queryKey: key }));
  expect(calls).not.toHaveBeenCalledWith("test", "start");
});

it.each(["en", "it"] as const)("offers recording again after two failed attempts, not repeated reads (%s)", async locale => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  let status: TakeTranscript["status"] = "idle";
  const calls = vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (_, action) => {
    if (action === "start") status = "transcribing";
    return { status };
  });
  const view = renderWithProviders(page(), { locale });
  const read = () => act(() => view.queryClient.invalidateQueries({ queryKey: ["takeTranscript"] }));
  const again = locale === "it" ? "Registra di nuovo" : "Record again";
  for (const n of [1, 2]) {
    await press();
    await screen.findByTestId("take.transcribing");
    status = "failed";
    await read();
    await read();
    expect(await screen.findByTestId("take.feedback")).toHaveTextContent(locale === "it" ? "Riprova" : "Try again");
    if (n === 1) expect(screen.queryByText(again)).toBeNull();
    else expect(await screen.findByText(again)).toBeEnabled();
    expect(calls.mock.calls.filter(([, action]) => action === "start")).toHaveLength(n);
  }
  // An outdated transcript returns to idle. Only another explicit press starts work.
  status = "idle";
  await read();
  await waitFor(() => expect(screen.queryByText(again)).toBeNull());
  await press();
  await screen.findByTestId("take.transcribing");
  expect(calls.mock.calls.filter(([, action]) => action === "start")).toHaveLength(3);
});

it("cancels the waiting request once from a live recording without touching capture", async () => {
  let data = model(false);
  vi.spyOn(apiClient, "getWhisperModelStatus").mockImplementation(async () => data);
  let release!: () => void;
  const control = vi.spyOn(apiClient, "controlWhisperDownload").mockImplementation(async () => {
    await new Promise<void>(resolve => { release = resolve; });
    return data = { cached: false, download: { status: "cancelled" } } as WhisperModelStatusResponse;
  });
  const calls = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue({ status: "idle" });
  const view = renderWithProviders(page());
  await press();
  view.rerender(<FeedbackProvider><Capture on /><TranscriptionChoice compact /></FeedbackProvider>);
  fireEvent.click(await screen.findByTestId("transcription.cancel"));
  await waitFor(() => expect(control).toHaveBeenCalledTimes(1));
  release();
  await screen.findByText(/Download cancelled/);
  expect(isRecording()).toBe(true);
  view.rerender(page());
  await screen.findByTestId("take.cancelled");
  expect(control).toHaveBeenCalledTimes(1);
  expect(calls).not.toHaveBeenCalledWith("test", "start");
});
