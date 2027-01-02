import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { TranscriptionChoice } from "@/components/task/TranscriptionChoice";
import { apiClient, type TakePreview, type TakeTranscript } from "@/lib/api/client";
import running from "../../../../tests/fixtures/take_feedback_running.json" with { type: "json" };
import type { WhisperModelStatusResponse } from "@/lib/api/types";
import { isRecording, useCapturePriority, useHideMenu } from "@/lib/setup/useTakeGuard";
import { LOCAL_WHISPER_MODEL, whisperModelQueryKey, resetTrackedWhisperDownloads } from "@/lib/setup/useWhisperModelDownload";
import type { SessionDraft } from "@/lib/state/sessionDraft";
import { renderWithProviders } from "@/test/renderWithProviders";
import { FeedbackProvider, FeedbackStrip, TakeFeedback } from "./TakeFeedback";

afterEach(() => { cleanup(); resetTrackedWhisperDownloads(); vi.restoreAllMocks(); });
const key = whisperModelQueryKey(LOCAL_WHISPER_MODEL);
const model = (cached: boolean) => ({ cached, download: cached ? null : { status: "running" } }) as WhisperModelStatusResponse;
const question = { promptText: "A day in Rome", learningLanguage: "en" } as SessionDraft;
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
  expect(await screen.findByRole("timer")).toBeVisible();
  expect(screen.getByRole("progressbar")).not.toHaveAttribute("value");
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

const ready = { status: "ready", text: "A trip to Rome" } as const;
const preview = { status: "ready", fingerprint: "a".repeat(64), route: {
  available: true, analysis: { local: true }, audio: { local: true }, fallback: null,
} } as Extract<import("@/lib/api/client").TakePreview, {fingerprint: string}>;

it.each(["en", "it"] as const)("keeps two takes separate and reopens the right feedback (%s)", async locale => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const old = vi.spyOn(apiClient, "createAssessment");
  const read = vi.spyOn(apiClient, "previewTake").mockImplementation(async id => id === "test"
    ? { status: "running", assessment_id: "first" } : { ...preview, status: "interrupted" });
  const start = vi.spyOn(apiClient, "analyseTake").mockResolvedValue({ assessment_id: "second", status: "queued" });
  const view = renderWithProviders(page(), { locale });
  await screen.findByTestId("take.analysis");
  view.rerender(<FeedbackProvider><TakeFeedback id="two" setup={question} /></FeedbackProvider>);
  await screen.findByText(locale === "it" ? /feedback è stato interrotto/i : /feedback was interrupted/i);
  const button = screen.getByTestId("take.feedback");
  expect(button).toBeDisabled();
  expect(screen.getByRole("link")).toHaveAttribute("href", "/history?take=test");
  read.mockImplementation(async id => id === "test" ? { status: "completed", report_id: "report-one" }
    : { ...preview, status: "interrupted" });
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "test"] }));
  await waitFor(() => expect(button).toBeEnabled());
  fireEvent.click(button);
  fireEvent.click(button);
  await waitFor(() => expect(start).toHaveBeenCalledTimes(1));
  expect(start.mock.calls[0][0]).toBe("two");
  expect(old).not.toHaveBeenCalled();
  read.mockResolvedValue({ status: "completed", report_id: "report-one" });
  const detail = vi.spyOn(apiClient, "getHistoryDetail").mockResolvedValue({ payload: {} });
  view.rerender(page());
  fireEvent.click(await screen.findByTestId("take.open"));
  await waitFor(() => expect(detail).toHaveBeenCalledWith("report-one"));
  expect(start).toHaveBeenCalledTimes(1);
});

it.each(["too_few_words", "wrong_language", "approval_required", "blocked"] as const)(
  "does not submit %s", async status => {
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    vi.spyOn(apiClient, "previewTake").mockResolvedValue({ ...preview, status });
    const send = vi.spyOn(apiClient, "analyseTake");
    renderWithProviders(page());
    await screen.findByTestId("take." + status);
    expect(screen.queryByTestId("take.feedback")).toBeNull();
    expect(send).not.toHaveBeenCalled();
  });

it("continues once from transcription and cancels the existing analysis", async () => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValueOnce({ status: "idle" }).mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const start = vi.spyOn(apiClient, "analyseTake").mockImplementation(async () => {
    read.mockResolvedValue({ status: "running", assessment_id: "started" });
    return { status: "queued", assessment_id: "started" };
  });
  const cancel = vi.spyOn(apiClient, "cancelAssessment").mockImplementation(async () => {
    read.mockResolvedValue({ ...preview, status: "cancelled" });
    return { status: "cancelled", assessment_id: "started", phase: "cancelled", progress: 1 };
  });
  renderWithProviders(page());
  await press();
  fireEvent.click(await screen.findByTestId("take.cancelAnalysis"));
  await screen.findByTestId("take.feedback");
  expect(cancel).toHaveBeenCalledWith("started");
  expect(start).toHaveBeenCalledTimes(1);
});

it("checks effective practice only again immediately before POST", async () => {
  localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
  const post = vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("network"));
  let practice = false;
  const sending = apiClient.analyseTake("test", preview, () => practice ? "chatgpt_handoff" : "openrouter", "pending");
  practice = true;
  await expect(sending).resolves.toBeUndefined();
  expect(post).not.toHaveBeenCalled();
});

it("distinguishes missing audio from missing words", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "transcribe_first" });
  const view = renderWithProviders(page());
  await screen.findByTestId("take.transcribe_first");
  read.mockRejectedValue(Object.assign(new Error("gone"), { responseStatus: 404 }));
  await act(() => view.queryClient.invalidateQueries());
  await screen.findByTestId("take.missing");
  expect(screen.getByRole("button", { name: "Record again" })).toBeEnabled();
  expect(screen.queryByTestId("take.feedback")).toBeNull();
});

it.each(["llm_context_too_long", "llm_unavailable", "llm_invalid_schema", "storage_error"])(
  "keeps the transcript and retries feedback after %s", async error => {
    const words = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({ ...preview, status: "failed", error });
    const send = vi.spyOn(apiClient, "analyseTake").mockImplementation(async () => {
      read.mockResolvedValue({ status: "running", assessment_id: "retry" });
      return { status: "queued", assessment_id: "retry" };
    });
    renderWithProviders(page());
    expect(await screen.findByTestId("take.failed")).toHaveTextContent({
      llm_context_too_long: /too long/, llm_unavailable: /didn’t respond/, llm_invalid_schema: /couldn’t be read/,
      storage_error: /Free up space/,
    }[error]!);
    await press();
    await screen.findByTestId("take.analysis");
    expect(send).toHaveBeenCalledTimes(1);
    expect(words).not.toHaveBeenCalledWith("test", "start");
  });

it.each([
  ["busy", 409, /working on other feedback/i, "en"],
  ["busy", 409, /preparando un altro feedback/i, "it"],
  ["storage_error", 507, /free up space/i, "en"],
] as const)("distinguishes %s from a changed preview (%s %s %s)", async (code, status, message, locale) => {
  localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  vi.spyOn(globalThis, "fetch").mockImplementation(async () => Response.json({ detail: { code } }, { status }));
  renderWithProviders(page(), { locale });
  await press();
  await screen.findByText(message);
  if (code === "busy") {
    expect(screen.getByRole("link", { name: locale === "it" ? "Registrazioni" : "Recordings" })).toHaveAttribute("href", "/history");
    fireEvent.click(screen.getByRole("button", { name: locale === "it" ? "Controlla di nuovo" : "Check again" }));
  }
  await waitFor(() => expect(screen.getByTestId("take.feedback")).toBeEnabled());
});

it("asks again after a preview changed and never replays automatically", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const next = { ...preview, fingerprint: "b".repeat(64) };
  const send = vi.spyOn(apiClient, "analyseTake").mockImplementationOnce(async () => {
    read.mockResolvedValue(next);
    throw Object.assign(new Error("conflict"), { responseStatus: 409 });
  }).mockResolvedValue({ assessment_id: "retry", status: "queued" });
  renderWithProviders(page());
  await press();
  await screen.findByText(/Tutor settings changed/);
  expect(send).toHaveBeenCalledTimes(1);
  await press();
  expect(send.mock.calls[1][1]).toEqual(next);
});

it("shows missing recording when the first transcript read returns 404", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockRejectedValue(Object.assign(new Error("gone"), { responseStatus: 404 }));
  renderWithProviders(page());
  await screen.findByTestId("take.missing");
  expect(screen.getByRole("button", { name: "Record again" })).toBeEnabled();
  expect(screen.queryByTestId("take.feedback")).toBeNull();
});

it.each(["offline", "timeout", "503", "changed"])("checks a lost reply before retrying (%s)", async failure => {
  localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const post = vi.spyOn(globalThis, "fetch").mockImplementationOnce(async () => {
    if (failure === "503") return new Response(null, { status: 503 });
    if (failure === "timeout") throw new DOMException("timeout", "AbortError");
    throw new TypeError("network");
  }).mockResolvedValue(Response.json({ assessment_id: "ok", status: "queued" }));
  renderWithProviders(page());
  await press();
  const check = await screen.findByRole("button", { name: "Check status" });
  expect(screen.queryByTestId("take.feedback")).toBeNull();
  const before = read.mock.calls.length;
  if (failure === "changed") read.mockResolvedValue({ ...preview, fingerprint: "b".repeat(64) });
  fireEvent.click(check);
  await screen.findByTestId("take.feedback");
  expect(read.mock.calls.length).toBeGreaterThan(before);
  expect(post).toHaveBeenCalledTimes(1);
  await press();
  await waitFor(() => expect(post).toHaveBeenCalledTimes(2));
  const [first, retry] = post.mock.calls.map(([, options]) => JSON.parse(String(options?.body)));
  expect(first.request_id).toBeTruthy();
  expect(first.request_id === retry.request_id).toBe(failure !== "changed");
});

it("finds the completed job after a lost reply without submitting again", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const post = vi.spyOn(apiClient, "analyseTake").mockRejectedValue(new TypeError("network"));
  renderWithProviders(page());
  await press();
  const check = await screen.findByRole("button", { name: "Check status" });
  read.mockResolvedValue({ status: "completed", report_id: "done" });
  fireEvent.click(check);
  await screen.findByTestId("take.open");
  expect(post).toHaveBeenCalledTimes(1);
});

it("shows the age restriction without suggesting the request was sent", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const post = vi.spyOn(globalThis, "fetch");
  renderWithProviders(page());
  localStorage.setItem("vostavo.setup.age-band.v1", "under_18");
  await press();
  await screen.findByText(/Vostavo is for adults/);
  expect(screen.queryByText(/confirm the request/)).toBeNull();
  expect(post).not.toHaveBeenCalled();
});

it.each([
  ["en", "credential_missing", "sign_in", "needs sign-in", "Set up Tutor feedback", ""],
  ["it", "credential_missing", "sign_in", "richiede l’accesso", "Configura il feedback del Tutor", ""],
  ["en", "spending_limit", "review_limit", "spending limit", "Review limit", "cloud"],
  ["en", undefined, "review_limit", "spending limit", "Review limit", "cloud"],
  ["it", "spending_limit", "review_limit", "limite di spesa", "Controlla il limite", "cloud"],
  ["en", "test_failed", "test_connection", "Last test failed", "Test connection", "connection"],
  ["en", "access_missing", "choose_access", "needs a Tutor access choice", "Set up Tutor feedback", "cloud"],
  ["en", "credential_missing", "edit_connection", "saved account key", "Enter a key in Connection details", "connection"],
  ["en", "model_not_selected", "edit_connection", "model", "Check Tutor setup", "connection"],
] as const)("uses the shared repair for %s %s %s", async (locale, reason, action, detail, name, section) => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "blocked", route: {
    ...preview.route, available: false, tutor: { reason, action },
  } });
  renderWithProviders(page(), { locale });
  expect(await screen.findByTestId("take.blocked")).toHaveTextContent(detail);
  expect(screen.getByRole("link", { name })).toHaveAttribute("href",
    "/runtime-setup" + (section && "#runtime-setup-" + section));
});

it.each(["ready", "blocked"] as const)("reads one preview when checking moves to %s", async status => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({ ...preview, status });
  renderWithProviders(page());
  const action = await screen.findByTestId(status === "ready" ? "take.feedback" : "take.blocked");
  expect(!!(action.compareDocumentPosition(screen.getByTestId("take.transcript")) &
    Node.DOCUMENT_POSITION_FOLLOWING)).toBe(status === "blocked");
  expect(read).toHaveBeenCalledTimes(1);
});

it.each(["check", "record"])("keeps feedback running during %s and announces only afterwards", async stage => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "running", assessment_id: "job" });
  const cancel = vi.spyOn(apiClient, "cancelAssessment");
  const view = renderWithProviders(page());
  await screen.findByTestId("take.analysis");
  view.rerender(<FeedbackProvider><FeedbackStrip /><Capture on={stage === "record"} preparing={stage === "check"} /></FeedbackProvider>);
  expect(isRecording()).toBe(stage === "record");
  read.mockResolvedValue({ status: "completed", report_id: "result" });
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "test"] }));
  expect(screen.queryByText("Feedback ready")).toBeNull();
  expect(isRecording()).toBe(stage === "record");
  view.rerender(elsewhere());
  expect(await screen.findByRole("link", { name: "Open feedback" })).toHaveAttribute("href", "/history?take=test");
  expect(cancel).not.toHaveBeenCalled();
});

it.each(["stale_request", "sharing_changed", "completed"])("checks %s without resending", async code => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const send = vi.spyOn(apiClient, "analyseTake").mockImplementation(async () => {
    if (code === "completed") read.mockResolvedValue({ status: "completed", report_id: "report" });
    throw Object.assign(new Error("conflict"), { responseStatus: 409, code });
  });
  renderWithProviders(page());
  await press();
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2));
  expect(send).toHaveBeenCalledOnce();
  if (code === "completed") return void await screen.findByTestId("take.open");
  await screen.findByText(/settings changed/);
  await press();
  expect(send.mock.calls[1][3]).not.toBe(send.mock.calls[0][3]);
});

it.each(["cancelled", "failed"] as const)("never replays a lost receipt already %s", async status => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const send = vi.spyOn(apiClient, "analyseTake").mockRejectedValue(new TypeError("lost"));
  renderWithProviders(page());
  await press();
  const check = await screen.findByText("Check status");
  read.mockResolvedValue({ ...preview, status, request_id: send.mock.calls[0][3] });
  fireEvent.click(check);
  await press();
  expect(send.mock.calls[1][3]).not.toBe(send.mock.calls[0][3]);
});

it("only checks after restart, with an unknown outcome ahead of the transcript", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const send = vi.spyOn(apiClient, "analyseTake").mockRejectedValue(new TypeError("lost"));
  const view = renderWithProviders(page());
  await press();
  await screen.findByText("Check status");
  view.unmount();
  read.mockResolvedValue({ ...preview, earlier_unknown: true });
  renderWithProviders(page());
  const notice = await screen.findByText(/previous request ended/);
  expect(notice.compareDocumentPosition(screen.getByTestId("take.transcript")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(send).toHaveBeenCalledOnce();
});

const job = { status: "running", assessment_id: "live" } as const;

it.each(["start", "poll", "preview"] as const)("releases a ready transcript when a lost job is found during %s", async stage => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  const send = vi.spyOn(apiClient, "analyseTake").mockRejectedValue(new TypeError("lost"));
  let release!: () => void;
  const pending = new Promise<void>(resolve => { release = resolve; });
  let started = false;
  let finished = false;
  const transcript = vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (id, action) => {
    if (id === "B") return ready;
    if (action === "start") {
      started = true;
      if (stage === "start") await pending;
      if (stage === "poll") return { status: "transcribing" };
    } else if (stage === "poll" && started) await pending;
    return started ? ready : { status: "idle" };
  });
  const read = vi.spyOn(apiClient, "previewTake").mockImplementation(async id => {
    if (id === "A" && stage === "preview") await pending;
    if (id !== "B" || !send.mock.calls.length) return preview;
    return finished ? { status: "completed", report_id: "original" } : job;
  });
  const take = (id: string) => <FeedbackProvider><TakeFeedback id={id} setup={question} /></FeedbackProvider>;
  const view = renderWithProviders(take("B"), { initialEntries: ["/history?take=B"] });
  await press();
  await screen.findByText("Check status");
  view.rerender(take("A"));
  await press();
  await waitFor(() => expect(transcript).toHaveBeenCalledWith("A", "start"));
  if (stage === "preview") await waitFor(() => expect(read).toHaveBeenCalledWith("A"));
  if (stage === "poll") await waitFor(() => expect(transcript.mock.calls.filter(([id]) => id === "A")).toHaveLength(3));
  view.rerender(take("B"));
  await screen.findByTestId("take.analysis");
  await act(async () => release());
  view.rerender(elsewhere());
  expect(await screen.findByText(nextStep)).toBeVisible();
  expect(screen.getByRole("link")).toHaveAttribute("href", "/history?take=A");
  view.rerender(take("A"));
  expect(await screen.findByTestId("take.transcript")).toHaveTextContent(ready.text);
  await screen.findByText(/still working on other feedback/);
  const check = screen.getByRole("button", { name: "Check again" });
  finished = true;
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "B"] }));
  await waitFor(() => expect(check).toBeEnabled());
  fireEvent.click(check);
  await waitFor(() => expect(screen.getByTestId("take.feedback")).toBeEnabled());
  view.rerender(take("C"));
  await waitFor(() => expect(screen.getByTestId("take.feedback")).toBeEnabled());
  view.rerender(take("A"));
  expect(send).toHaveBeenCalledOnce();
  await press();
  expect(send.mock.calls.map(([id]) => id)).toEqual(["B", "A"]);
});

it.each(["running", "completed"] as const)("forgets the lost reply when a read shows %s", async status => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const send = vi.spyOn(apiClient, "analyseTake").mockRejectedValue(new TypeError("lost"));
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const view = renderWithProviders(page());
  await press();
  await screen.findByText("Check status");
  const poll = () => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "test"] });
  read.mockResolvedValue(status === "running" ? job : { status, report_id: "original" });
  await act(poll);
  await screen.findByTestId(status === "running" ? "take.analysis" : "take.open");
  if (status === "running") {
    vi.spyOn(apiClient, "cancelAssessment").mockImplementation(async () => {
      read.mockResolvedValue({ ...preview, status: "cancelled" });
      return { status: "cancelled", assessment_id: "live", phase: "cancelled", progress: 1 };
    });
    fireEvent.click(screen.getByTestId("take.cancelAnalysis"));
    await screen.findByTestId("take.cancelled");
  } else {
    read.mockResolvedValue(preview); // The learner subsequently removed the report.
    await act(poll);
  }
  await screen.findByTestId("take.feedback");
  expect(screen.queryByText("Check status")).toBeNull();
  expect(send).toHaveBeenCalledOnce();
});

const maintenance = Object.assign(new Error(), { responseStatus: 409, code: "storage_error" });
it.each(["en", "it"] as const)("shows recovery for transcription and feedback, then allows retry (%s)", async locale => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  let blocked = true;
  vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (_, action) => {
    if (action === "start" && blocked) throw maintenance;
    return blocked ? { status: "idle" } : ready;
  });
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const send = vi.spyOn(apiClient, "analyseTake").mockRejectedValueOnce(maintenance).mockImplementation(async () => {
    read.mockResolvedValue(job);
    return { status: "queued", assessment_id: "live" };
  });
  const recovery = async () => {
    expect(await screen.findByRole("link", { name: locale === "it" ? /Controlla recupero/ : /Check recovery/ }))
      .toHaveAttribute("href", "/settings#your-data");
    expect(screen.getByText(locale === "it" ? /backup.*Impostazioni/ : /backup.*Settings/)).toBeVisible();
    expect(screen.queryByText(/Free up space|Libera spazio|Save a copy|Salva una copia/i)).toBeNull();
  };
  renderWithProviders(page(), { locale });
  await press();
  await recovery();
  expect(send).not.toHaveBeenCalled();
  blocked = false;
  await press();
  await waitFor(() => expect(send).toHaveBeenCalledOnce());
  await recovery();
  await press();
  await screen.findByTestId("take.analysis");
  expect(send).toHaveBeenCalledTimes(2);
});

it.each(["transcription", "feedback"])("keeps %s and Cancel visible during recovery", async phase => {
  const tx = phase === "transcription";
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (_, action) => {
    if (action === "cancel") throw maintenance;
    return tx ? { status: "transcribing" } : ready;
  });
  vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  vi.spyOn(apiClient, "cancelAssessment").mockRejectedValue(maintenance);
  renderWithProviders(page());
  const cancel = await screen.findByTestId(tx ? "take.cancel" : "take.cancelAnalysis");
  fireEvent.click(cancel);
  expect(await screen.findByRole("link", { name: /Check recovery/ })).toHaveAttribute("href", "/settings#your-data");
  expect(screen.getByTestId(tx ? "take.transcribing" : "take.analysis")).toBeVisible();
  expect(cancel).toBeEnabled();
});

it("keeps 507 on transcription start distinct from maintenance", async () => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (_, action) => {
    if (action) throw Object.assign(new Error(), { responseStatus: 507 });
    return { status: "idle" };
  });
  renderWithProviders(page());
  await press();
  await screen.findByText(/Free up space/);
  expect(screen.queryByRole("link")).toBeNull();
});
it.each(["entry", "start", "scroll", "focus", "failure"])("moves to the active phase once unless the learner moved away (%s)", async action => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(action === "entry" ? job : preview);
  let finish!: () => void;
  vi.spyOn(apiClient, "analyseTake").mockImplementation(() => new Promise(resolve => {
    finish = () => { read.mockResolvedValue(job); resolve({ assessment_id: "live", status: "queued" }); };
  }));
  const view = renderWithProviders(<>{page()}<button>Elsewhere</button></>);
  const away = screen.getByText("Elsewhere");
  if (action !== "entry") {
    await press();
    await waitFor(() => expect(finish).toBeDefined());
    expect(document.activeElement).not.toBe(document.body);
    if (action === "focus") away.focus();
    if (action === "scroll") {
      const initial = window.scrollY;
      window.scrollY = initial + 120;
      fireEvent.scroll(window);
      window.scrollY = initial;
    }
    await act(async () => finish());
  }
  const heading = await screen.findByTestId("take.analysis");
  if (action === "focus" || action === "scroll") expect(heading).not.toHaveFocus();
  else expect(heading).toHaveFocus();
  if (action === "focus") expect(away).toHaveFocus();
  away.focus();
  read.mockResolvedValue(action === "failure" ? { ...preview, status: "failed", error: "llm_unavailable" }
    : { status: "completed", report_id: "one" });
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "test"] }));
  await screen.findByTestId(action === "failure" ? "take.failed" : "take.open");
  expect(away).toHaveFocus();
});

const offline = Object.assign(new Error("offline"), { responseStatus: 503 });

it("continues the accepted transcription after a temporary polling error", async () => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  const transcript = vi.spyOn(apiClient, "takeTranscript").mockResolvedValueOnce({ status: "idle" })
    .mockResolvedValue({ status: "transcribing" });
  const send = vi.spyOn(apiClient, "analyseTake").mockResolvedValue({ assessment_id: "live", status: "queued" });
  vi.spyOn(apiClient, "previewTake").mockImplementation(async () => send.mock.calls.length ? job : preview);
  const view = renderWithProviders(page());
  await press();
  await screen.findByTestId("take.transcribing");
  transcript.mockRejectedValue(offline);
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["takeTranscript", "test"] }));
  await screen.findByRole("alert");
  expect(screen.getByTestId("take.cancel")).toBeEnabled();
  expect(send).not.toHaveBeenCalled();
  transcript.mockResolvedValue(ready);
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await screen.findByTestId("take.analysis");
  expect(screen.queryByRole("alert")).toBeNull();
  expect(send).toHaveBeenCalledOnce();
});

it("keeps Cancel working through a failed transcript refresh", async () => {
  const transcript = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  const cancel = vi.spyOn(apiClient, "cancelAssessment").mockResolvedValue({
    status: "cancelled", assessment_id: "live", phase: "cancelled", progress: 1,
  });
  const view = renderWithProviders(page());
  const button = await screen.findByTestId("take.cancelAnalysis");
  button.focus();
  transcript.mockRejectedValue(offline);
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["takeTranscript", "test"] }));
  await screen.findByRole("alert");
  expect(screen.getByTestId("take.analysis")).toBeVisible();
  expect(screen.getByTestId("take.transcript")).toHaveTextContent(ready.text);
  expect(button).toHaveFocus();
  fireEvent.click(button);
  await waitFor(() => expect(cancel).toHaveBeenCalledWith("live"));
  transcript.mockRejectedValue(Object.assign(new Error(), { responseStatus: 404 }));
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await screen.findByTestId("take.missing");
  expect(button).not.toBeInTheDocument();
});

it.each(["transcript", "preview", "detail", "all"])("keeps an open report through a failed %s refresh", async source => {
  const transcript = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "completed", report_id: "one", cost_usd: 0.0309 });
  const detail = vi.spyOn(apiClient, "getHistoryDetail").mockResolvedValue({ payload: {} });
  const send = vi.spyOn(apiClient, "analyseTake");
  const view = renderWithProviders(page(), { locale: "it" });
  fireEvent.click(await screen.findByTestId("take.open"));
  const details = await screen.findByTestId("take.details");
  fireEvent.click(details);
  details.focus();
  for (const [name, spy] of Object.entries({ transcript, preview: read, detail })) {
    if (source === name || source === "all") spy.mockRejectedValueOnce(offline).mockRejectedValueOnce(offline);
  }
  await act(() => view.queryClient.invalidateQueries());
  expect(await screen.findByRole("alert")).toHaveTextContent("Impossibile aprire le registrazioni");
  expect(details).toHaveFocus();
  expect(details.parentElement).toHaveAttribute("open");
  expect(screen.getByTestId("take.report")).toBeVisible();
  expect(screen.getByTestId("take.charge")).toHaveTextContent("3,09 centesimi di dollaro USA");
  fireEvent.click(screen.getByRole("button", { name: "Controlla di nuovo" }));
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  expect(details.parentElement).toHaveAttribute("open");
  expect(screen.getByTestId("take.details")).toBe(details);
  expect(send).not.toHaveBeenCalled();
});

it("keeps an earlier failed result while its next status read fails", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({ ...preview, status: "failed", error: "llm_unavailable" });
  const view = renderWithProviders(page());
  const reason = await screen.findByTestId("take.failed");
  read.mockRejectedValueOnce(offline).mockRejectedValueOnce(offline);
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "test"] }));
  await screen.findByRole("alert");
  expect(reason).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  expect(screen.getByTestId("take.feedback")).toBeEnabled();
});

it("keeps the active phase, collapsed transcript and Cancel through a failed status poll", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  const cancel = vi.spyOn(apiClient, "cancelAssessment").mockResolvedValue({
    status: "cancelled", assessment_id: "live", phase: "cancelled", progress: 1,
  });
  const view = renderWithProviders(page());
  const phase = await screen.findByTestId("take.analysis");
  const button = screen.getByTestId("take.cancelAnalysis");
  const transcript = screen.getByTestId("take.transcriptSummary");
  transcript.focus();
  const poll = () => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "test"] });
  expect(read).toHaveBeenCalledOnce();
  read.mockRejectedValue(Object.assign(new Error("offline"), { responseStatus: 503 }));
  await act(poll);
  await screen.findByRole("alert");
  expect(phase).toBeVisible();
  expect(button).toBeEnabled();
  expect(transcript).toHaveFocus();
  expect(screen.getByTestId("take.transcript")).not.toBeVisible();
  expect(read).toHaveBeenCalledTimes(3); // Opening, poll and its one normal retry.
  read.mockResolvedValue(job);
  fireEvent.click(button);
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  expect(cancel).toHaveBeenCalledWith("live");
  expect(read).toHaveBeenCalledTimes(4); // Cancel checks the job once.
  expect(transcript).toHaveFocus();
  read.mockResolvedValue({ ...preview, status: "cancelled" });
  await act(poll);
  await screen.findByTestId("take.cancelled");
  expect(read).toHaveBeenCalledTimes(5);
});

it("holds the second take during a poll outage and releases it on a confirmed 404", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const post = vi.spyOn(apiClient, "analyseTake");
  let failure = 0;
  vi.spyOn(apiClient, "previewTake").mockImplementation(async id => {
    if (id !== "test") return preview;
    if (failure) throw Object.assign(new Error(), { responseStatus: failure });
    return job;
  });
  const view = renderWithProviders(page());
  await screen.findByTestId("take.analysis");
  view.rerender(<FeedbackProvider><TakeFeedback id="two" setup={question} /></FeedbackProvider>);
  const button = await screen.findByTestId("take.feedback");
  const check = () => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "test"] });
  failure = 503;
  await act(check);
  expect(button).toBeDisabled();
  failure = 404;
  await act(check);
  await waitFor(() => expect(button).toBeEnabled());
  expect(post).not.toHaveBeenCalled();
});

it("can open an answer already requested before switching to practice only", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const post = vi.spyOn(apiClient, "analyseTake");
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  const detail = vi.spyOn(apiClient, "getHistoryDetail").mockResolvedValue({ payload: {} });
  const view = renderWithProviders(page());
  await screen.findByTestId("take.analysis");
  act(() => view.store.getState().setFeedbackMode("chatgpt_handoff"));
  read.mockResolvedValue({ status: "completed", report_id: "original" });
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", "test"] }));
  fireEvent.click(await screen.findByTestId("take.open"));
  await waitFor(() => expect(detail).toHaveBeenCalledWith("original"));
  expect(post).not.toHaveBeenCalled();
});

it.each(["blocked", "approval_required"] as const)("focuses %s after the explicit transcription action", async status => {
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValueOnce({ status: "idle" }).mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue({ ...preview, status });
  const send = vi.spyOn(apiClient, "analyseTake");
  renderWithProviders(page());
  await press();
  const result = await screen.findByTestId("take." + status);
  expect(result.contains(document.activeElement)).toBe(true);
  expect(send).not.toHaveBeenCalled();
});

const feedbackKey = ["runtime", "takeFeedback", "test"];
const epoch = Date.parse("2027-01-01T10:00:00Z");
const at = (seconds: number) => new Date(epoch + seconds * 1000).toISOString();
// Full GET responses checked by test_running_feedback_matches_window_fixtures.
const { accepted, dispatched, fallback } = running as Record<keyof typeof running, Extract<TakePreview, { status: "running" }>>;
const sentJob = { ...dispatched, ...job };

it.each(["en", "it"] as const)("keeps legacy waits honest and elapsed monotone across revisits (%s)", async locale => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  const now = vi.spyOn(Date, "now").mockReturnValue(epoch);
  const view = renderWithProviders(page(), { locale });
  const timer = await screen.findByRole("timer");
  expect(timer.closest("[aria-live=polite], [role=status]")).toBeNull();
  expect(timer).toHaveTextContent("0:00");
  view.rerender(<FeedbackProvider>{null}</FeedbackProvider>);
  now.mockReturnValue(epoch + 301000);
  view.rerender(page());
  expect(await screen.findByRole("timer")).toHaveTextContent("5:01");
  now.mockReturnValue(epoch - 1000);
  fireEvent(window, new Event("visibilitychange"));
  expect(screen.getByRole("timer")).toHaveTextContent("5:01");
  expect(screen.queryByTestId("take.slow")).toBeNull();
  expect(screen.queryByTestId("take.checkOriginal")).toBeNull();
  expect(screen.getByTestId("take.cancelAnalysis")).toBeEnabled();
});

it("uses acceptance for elapsed, first dispatch for a single notice, latest dispatch for the limit", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(accepted);
  const now = vi.spyOn(Date, "now").mockReturnValue(epoch + 74000);
  const view = renderWithProviders(page());
  const check = () => act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
  expect(await screen.findByRole("timer")).toHaveTextContent("1:24");
  expect(screen.queryByTestId("take.slow")).toBeNull();
  read.mockResolvedValue(dispatched);
  await check();
  expect(screen.queryByTestId("take.slow")).toBeNull();
  now.mockReturnValue(epoch + 75000);
  await check();
  fireEvent.click((await screen.findByTestId("take.slow")).querySelector("button")!);
  view.rerender(<FeedbackProvider>{null}</FeedbackProvider>);
  now.mockReturnValue(epoch + 250000);
  read.mockResolvedValue(fallback);
  await check();
  view.rerender(page());
  expect(await screen.findByRole("timer")).toHaveTextContent("4:20");
  expect(screen.queryByTestId("take.slow")).toBeNull();
  now.mockReturnValue(epoch + 440000);
  await check();
  expect(await screen.findByTestId("take.checkOriginal")).toBeEnabled();
  expect(screen.queryByTestId("take.feedback")).toBeNull();
  read.mockResolvedValue({ ...fallback, assessment_id: "next", accepted_at: at(350), dispatched_at: at(365), last_dispatched_at: at(365) });
  await check();
  expect(await screen.findByTestId("take.slow")).toBeVisible();
  expect(screen.getByRole("timer")).toHaveTextContent("1:30");
});

it.each([76, 241])("waits for the GET after waking at %is and goes straight to the report", async seconds => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(dispatched);
  const now = vi.spyOn(Date, "now").mockReturnValue(epoch);
  const view = renderWithProviders(page());
  await screen.findByRole("timer");
  let finish!: () => void;
  read.mockImplementation(() => new Promise(resolve => {
    finish = () => resolve({ status: "completed", report_id: "done" });
  }));
  now.mockReturnValue(epoch + seconds * 1000);
  fireEvent(window, new Event("visibilitychange"));
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2));
  expect(screen.queryByTestId("take.slow")).toBeNull();
  expect(screen.queryByTestId("take.checkOriginal")).toBeNull();
  expect(screen.getByTestId("take.cancelAnalysis")).toBeEnabled();
  finish();
  expect(await screen.findByTestId("take.open")).toBeEnabled();
  view.unmount();
});

it("uses the transcription start without a slow notice and hides elapsed while stopping", async () => {
  vi.spyOn(Date, "now").mockReturnValue(epoch + 188000);
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  const live = { status: "transcribing", started_at: at(0) } as const;
  vi.spyOn(apiClient, "takeTranscript").mockImplementation(async (_, action) =>
    action === "cancel" ? { status: "stopping" } : live);
  renderWithProviders(page());
  expect(await screen.findByRole("timer")).toHaveTextContent("3:08");
  expect(screen.queryByTestId("take.slow")).toBeNull();
  fireEvent.click(screen.getByTestId("take.cancel"));
  expect(screen.queryByRole("timer")).toBeNull();
});

const elsewhere = () => <FeedbackProvider><FeedbackStrip /></FeedbackProvider>;
it.each(["missing", "ready"])("does not offer a fresh request without a transcript when a known job becomes %s", async outcome => {
  vi.spyOn(apiClient, "takeTranscript").mockReturnValue(new Promise(() => {}));
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  const send = vi.spyOn(apiClient, "analyseTake");
  const view = renderWithProviders(elsewhere());
  view.queryClient.setQueryData(feedbackKey, job);
  view.rerender(page());
  await screen.findByTestId("take.cancelAnalysis");
  if (outcome === "missing") read.mockRejectedValue(Object.assign(new Error("gone"), { responseStatus: 404 }));
  else read.mockResolvedValue(preview);
  await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
  if (outcome === "missing") await screen.findByTestId("take.missing");
  await waitFor(() => expect(screen.queryByTestId("take.cancelAnalysis")).toBeNull());
  expect(screen.queryByTestId("take.feedback")).toBeNull();
  expect(send).not.toHaveBeenCalled();
});

for (const locale of ["en", "it"] as const) {
  const italian = locale === "it";
  it.each(["pending", "failed"])(locale + " scopes a %s cancellation to the original assessment", async state => {
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
    let finish!: () => void;
    const pending = new Promise<void>(resolve => { finish = resolve; });
    const cancel = vi.spyOn(apiClient, "cancelAssessment").mockImplementation(async () => {
      if (state === "failed") throw offline;
      await pending;
      return { ...job, phase: "already_sent", progress: 0 };
    });
    const view = renderWithProviders(page(), { locale });
    const refresh = () => act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
    fireEvent.click(await screen.findByTestId("take.cancelAnalysis"));
    await waitFor(() => expect(cancel).toHaveBeenCalledWith("live"));
    await refresh();
    if (state === "failed") expect(await screen.findByRole("alert")).toHaveTextContent(
      italian ? /confermare l’annullamento/ : /confirm cancellation/);
    else expect(screen.getByTestId("take.cancelAnalysis")).toBeDisabled();
    read.mockResolvedValue({ ...job, assessment_id: "second" });
    await refresh();
    await waitFor(() => expect(screen.getByTestId("take.cancelAnalysis")).toBeEnabled());
    expect(screen.queryByRole("alert")).toBeNull();
    await act(async () => { finish(); await pending; });
    expect(screen.getByTestId("take.cancelAnalysis")).toBeEnabled();
    expect(screen.queryByTestId("take.checkOriginal")).toBeNull();
    expect(cancel).toHaveBeenCalledOnce();
  });

  it(locale + " reopens known feedback through a pending and failed first transcript read", async () => {
    const transcript = vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
    const send = vi.spyOn(apiClient, "analyseTake");
    const view = renderWithProviders(page(), { locale });
    await screen.findByTestId("take.cancelAnalysis");
    view.rerender(elsewhere());
    await screen.findByTestId("take.strip");
    view.queryClient.removeQueries({ queryKey: ["takeTranscript", "test"] });
    let fail!: (error: Error) => void;
    transcript.mockReturnValueOnce(new Promise((_, reject) => { fail = reject; })).mockRejectedValueOnce(offline);
    view.rerender(page());
    expect(screen.getByTestId("take.cancelAnalysis")).toBeEnabled();
    fail(offline);
    expect(await screen.findByRole("alert", {}, { timeout: 2500 })).toHaveTextContent(
      italian ? /Impossibile aprire/ : /open your recordings/);
    expect(screen.getByTestId("take.cancelAnalysis")).toBeEnabled();
    read.mockResolvedValue({ status: "completed", report_id: "original" });
    await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
    expect(await screen.findByTestId("take.open")).toBeEnabled();
    expect(screen.queryByTestId("take.feedback")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: italian ? "Controlla di nuovo" : "Check again" }));
    await screen.findByTestId("take.transcript");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(send).not.toHaveBeenCalled();
  });

  it(locale + " opens a known report from the strip before the transcript loads", async () => {
    vi.spyOn(apiClient, "takeTranscript").mockReturnValue(new Promise(() => {}));
    vi.spyOn(apiClient, "previewTake").mockResolvedValue({ status: "completed", report_id: "one" });
    vi.spyOn(apiClient, "getHistoryDetail").mockResolvedValue({ payload: { report: {} } });
    renderWithProviders(page(), { locale, initialEntries: [{ pathname: "/history", search: "?take=test", state: { openFeedback: "one" } }] });
    expect(await screen.findByTestId("take.report")).toBeVisible();
    expect(screen.queryByTestId("take.feedback")).toBeNull();
  });
}

it("keeps the return link and rechecks the running strip after a failed poll", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  const send = vi.spyOn(apiClient, "analyseTake");
  const view = renderWithProviders(page());
  await screen.findByTestId("take.analysis");
  view.rerender(elsewhere());
  const link = await screen.findByRole("link");
  link.focus();
  read.mockRejectedValueOnce(offline).mockRejectedValueOnce(offline);
  await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
  await screen.findByRole("alert");
  expect(link).toHaveFocus();
  expect(screen.getByTestId("take.strip")).toHaveTextContent("Waiting for feedback");
  read.mockResolvedValue({ status: "completed", report_id: "one" });
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await screen.findByRole("link", { name: "Open feedback" });
  expect(screen.queryByRole("alert")).toBeNull();
  expect(send).not.toHaveBeenCalled();
});

it.each(["failed", "interrupted", "too_few_words", "wrong_language", "cancelled", "deleted"] as const)(
  "keeps one polite off-page outcome for %s unless cancelled or deleted", async status => {
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
    const view = renderWithProviders(page());
    await screen.findByTestId("take.analysis");
    view.rerender(elsewhere());
    const strip = await screen.findByTestId("take.strip");
    expect(strip).toHaveTextContent("Waiting for feedback");
    expect(strip).toHaveTextContent("A day in Rome");
    if (status === "deleted") read.mockRejectedValue(Object.assign(new Error(), { responseStatus: 404 }));
    else read.mockResolvedValue({ ...preview, status });
    await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
    if (status === "cancelled" || status === "deleted") {
      await waitFor(() => expect(screen.queryByTestId("take.strip")).toBeNull());
      return;
    }
    expect(await screen.findByText("Feedback could not be prepared")).toHaveAttribute("role", "status");
    expect(screen.getByRole("link")).toHaveAttribute("href", "/history?take=test");
    fireEvent.click(screen.getByTestId("take.dismiss"));
    expect(screen.queryByTestId("take.strip")).toBeNull();
  });

it("allows only one strip and dismisses each finished report independently", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake");
  const view = renderWithProviders(elsewhere());
  for (const id of ["one", "two"]) {
    read.mockResolvedValue({ ...job, assessment_id: "job-" + id });
    view.rerender(<FeedbackProvider><TakeFeedback id={id} setup={question} /></FeedbackProvider>);
    await screen.findByTestId("take.analysis");
    view.rerender(elsewhere());
    await waitFor(() => expect(screen.getByTestId("take.strip")).toHaveTextContent("Waiting for feedback"));
    read.mockResolvedValue({ status: "completed", report_id: "report-" + id });
    await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", id] }));
    await screen.findByText("Feedback ready");
  }
  expect(screen.getByTestId("take.strip")).toBeVisible();
  expect(screen.getByRole("link")).toHaveAttribute("href", "/history?take=one");
  fireEvent.click(screen.getByTestId("take.dismiss"));
  expect(screen.getByRole("link")).toHaveAttribute("href", "/history?take=two");
  fireEvent.click(screen.getByRole("link"));
  expect(screen.queryByTestId("take.strip")).toBeNull();
});

const nextStep = "Transcript ready. Return to the recording for the next step.";
const notConfirmed = /couldn’t confirm the request/;
it.each(["wrong_language", "approval_required", "blocked", "pause", "stopping"] as const)(
  "reports %s after leaving transcription without sending", async status => {
    vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
    const read = vi.spyOn(apiClient, "takeTranscript").mockResolvedValueOnce({ status: "idle" })
      .mockResolvedValue({ status: "transcribing" });
    const check = vi.spyOn(apiClient, "previewTake");
    const post = vi.spyOn(apiClient, "analyseTake");
    const view = renderWithProviders(page());
    await press();
    await screen.findByTestId("take.transcribing");
    view.rerender(elsewhere());
    expect(await screen.findByTestId("take.strip")).toHaveTextContent("Transcribing");
    if (status === "pause" || status === "stopping") {
      read.mockResolvedValue(status === "pause" ? ready : { status: "stopping" });
      view.rerender(<FeedbackProvider><FeedbackStrip /><Capture on /></FeedbackProvider>);
      await waitFor(() => expect(read).toHaveBeenCalledWith("test", "cancel"));
      read.mockResolvedValue(ready);
      await act(() => view.queryClient.invalidateQueries({ queryKey: ["takeTranscript", "test"] }));
      expect(screen.queryByTestId("take.strip")).toBeNull();
      view.rerender(elsewhere());
      expect(check).not.toHaveBeenCalled();
    } else {
      check.mockResolvedValue({ ...preview, status });
      read.mockResolvedValue(ready);
      await act(() => view.queryClient.invalidateQueries({ queryKey: ["takeTranscript", "test"] }));
    }
    expect(await screen.findByText(status === "wrong_language" ? "Feedback could not be prepared" : nextStep))
      .toHaveAttribute("role", "status");
    expect(post).not.toHaveBeenCalled();
  });

it.each([
  ["busy", 409, nextStep], ["completed", 409, "Feedback ready"], ["lookup-failed", 409, notConfirmed],
  ["network", 0, notConfirmed], ["timeout", 0, notConfirmed], ["server", 503, notConfirmed],
  ["stale_request", 409, "Feedback could not be prepared"], ["storage_error", 507, "Feedback could not be prepared"],
] as const)("shows the off-page POST outcome for %s without resending", async (code, responseStatus, expected) => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  let reject!: (error: Error) => void;
  const post = vi.spyOn(apiClient, "analyseTake").mockImplementation(() => new Promise((_, fail) => { reject = fail; }));
  const view = renderWithProviders(page());
  await press();
  view.rerender(elsewhere());
  if (code === "lookup-failed") read.mockRejectedValue(new TypeError());
  else read.mockResolvedValue({ status: "completed", report_id: "result" });
  await act(async () => reject(code === "network" ? new TypeError() : code === "timeout" ? new DOMException("", "TimeoutError")
    : Object.assign(new Error(), { responseStatus, code: code === "lookup-failed" ? "completed" : code })));
  expect(await screen.findByText(expected)).toHaveAttribute("role", "status");
  expect(screen.getByRole("link")).toHaveAttribute("href", "/history?take=test");
  if (code === "completed" || code === "lookup-failed") expect(read).toHaveBeenCalledTimes(2);
  if (code === "network") {
    read.mockResolvedValue(job);
    view.rerender(page());
    expect(await screen.findByTestId("take.analysis")).toBeVisible();
    view.rerender(elsewhere());
    expect(await screen.findByText("Waiting for feedback")).toBeVisible();
  }
  expect(post).toHaveBeenCalledOnce();
});

it("keeps a failed transcription notice through approval and clears it on a normal visit", async () => {
  function Approval() { useHideMenu(true, "approval"); return null; }
  vi.spyOn(apiClient, "getWhisperModelStatus").mockResolvedValue(model(true));
  const read = vi.spyOn(apiClient, "takeTranscript").mockResolvedValueOnce({ status: "idle" })
    .mockResolvedValue({ status: "transcribing" });
  const view = renderWithProviders(page());
  await press();
  await screen.findByTestId("take.transcribing");
  view.rerender(<FeedbackProvider><FeedbackStrip /><Approval /></FeedbackProvider>);
  read.mockResolvedValue({ status: "failed" });
  await act(() => view.queryClient.invalidateQueries({ queryKey: ["takeTranscript", "test"] }));
  expect(screen.queryByTestId("take.strip")).toBeNull();
  view.rerender(elsewhere());
  expect(await screen.findByText("Feedback could not be prepared")).toBeVisible();
  fireEvent.click(screen.getByRole("link"));
  expect(screen.queryByTestId("take.strip")).toBeNull();
});

it("starts the legacy clock when the job first arrives off-page", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(preview);
  const now = vi.spyOn(Date, "now").mockReturnValue(epoch);
  let accept!: () => void;
  vi.spyOn(apiClient, "analyseTake").mockImplementation(() => new Promise(resolve => {
    accept = () => resolve({ status: "queued", assessment_id: job.assessment_id });
  }));
  const view = renderWithProviders(page());
  await press();
  view.rerender(elsewhere());
  read.mockResolvedValue(job);
  await act(async () => accept());
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2));
  now.mockReturnValue(epoch + 92000);
  view.rerender(page());
  expect(await screen.findByRole("timer")).toHaveTextContent("1:32");
  expect(screen.queryByTestId("take.slow")).toBeNull();
});

for (const locale of ["en", "it"] as const) {
  it.each(["not sent", "paid 429", "free before fallback", "paid lost", "paid zero"])(
    "asks the server to settle Cancel from a queued screen (%s, " + locale + ")", async outcome => {
      vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
      const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
      const cancel = vi.spyOn(apiClient, "cancelAssessment").mockImplementation(async () => {
        if (outcome === "not sent") {
          read.mockResolvedValue({ ...preview, status: "cancelled", may_have_charged: false });
          return { ...job, status: "cancelled", phase: "cancelled", progress: 1 };
        }
        read.mockResolvedValue({ ...sentJob, may_have_charged: outcome === "paid lost" });
        return { ...job, phase: "already_sent", progress: 0 };
      });
      renderWithProviders(page(), { locale });
      fireEvent.click(await screen.findByTestId("take.cancelAnalysis"));
      const sent = locale === "it" ? /già stata inviata/ : /already been sent/;
      if (outcome === "not sent") {
        await screen.findByTestId("take.cancelled");
        expect(screen.queryByText(sent)).toBeNull();
      } else {
        expect(await screen.findByText(sent)).toBeVisible();
        expect(await screen.findByTestId("take.checkOriginal")).toBeEnabled();
        expect(screen.queryByTestId("take.cancelled")).toBeNull();
      }
      expect(!!screen.queryByText(locale === "it" ? /potrebbe essere stato addebitato/ : /may have been charged/))
        .toBe(outcome === "paid lost");
      expect(cancel).toHaveBeenCalledTimes(1);
    });
}

it("checks the original charge before offering another attempt", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({
    ...preview, status: "interrupted", may_have_charged: true, can_retry: false,
  });
  const post = vi.spyOn(apiClient, "analyseTake");
  renderWithProviders(page());
  expect(await screen.findByText(/may have been charged/)).toBeVisible();
  expect(screen.queryByTestId("take.feedback")).toBeNull();
  expect(screen.getByText(/Check again in a few minutes/)).toBeVisible();
  const check = screen.getByTestId("take.checkOriginal");
  read.mockRejectedValueOnce(offline).mockRejectedValueOnce(offline);
  fireEvent.click(check);
  await waitFor(() => expect(screen.getByRole("alert")).toBeVisible(), { timeout: 2500 });
  expect(screen.getByTestId("take.charge")).toHaveTextContent(/may have been charged/);
  expect(check).toBeEnabled();
  read.mockResolvedValue({ ...preview, status: "interrupted", can_retry: true, cost_usd: .05234567 });
  fireEvent.click(check);
  expect(await screen.findByTestId("take.feedback")).toBeEnabled();
  expect(screen.queryByRole("alert")).toBeNull();
  expect(screen.getByText(/5\.23 US cents/)).toBeVisible();
  expect(screen.queryByText(/new request that may cost money/)).toBeNull();
  expect(screen.queryByText(/may have been charged/)).toBeNull();
  expect(post).not.toHaveBeenCalled();
});

it("keeps a sent request recoverable when maintenance blocks Cancel", async () => {
  vi.spyOn(Date, "now").mockReturnValue(epoch + 9000);
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue({
    ...sentJob, may_have_charged: true,
  });
  const send = vi.spyOn(apiClient, "analyseTake");
  const cancel = vi.spyOn(apiClient, "cancelAssessment").mockRejectedValueOnce(maintenance)
    .mockResolvedValue({ ...job, phase: "already_sent", progress: 0 });
  renderWithProviders(page());
  const button = await screen.findByTestId("take.cancelAnalysis");
  fireEvent.click(button);
  expect(await screen.findByRole("link", { name: /Check recovery/ })).toHaveAttribute("href", "/settings#your-data");
  expect(button).toBeEnabled();
  expect(screen.queryByTestId("take.checkOriginal")).toBeNull();
  fireEvent.click(button);
  const check = await screen.findByTestId("take.checkOriginal");
  expect(screen.queryByRole("alert")).toBeNull();
  expect(screen.getByTestId("take.charge")).toBeVisible();
  await waitFor(() => expect(check).toBeEnabled());
  read.mockResolvedValue({ status: "completed", report_id: "original", cost_usd: .031 });
  fireEvent.click(check);
  await screen.findByTestId("take.open");
  expect(screen.getByTestId("take.charge")).toHaveTextContent("3.1 US cents");
  expect(cancel.mock.calls.map(([id]) => id)).toEqual(["live", "live"]);
  expect(send).not.toHaveBeenCalled();
});

it("does not describe a sent but uncharged request as unsent", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  vi.spyOn(apiClient, "previewTake").mockResolvedValue({
    ...preview, status: "approval_required", dispatched_at: at(250), cost_usd: 0, may_have_charged: false,
  });
  renderWithProviders(page());
  expect(await screen.findByTestId("take.approval_required")).toHaveTextContent("Feedback interrupted");
  expect(screen.queryByText(/nothing was sent|may have been charged/i)).toBeNull();
});

for (const locale of ["en", "it"] as const) {
  const itLocale = locale === "it";
  it.each(["unsent", "sent", "legacy"])("shows interruption and only genuine uncertainty after restart (%s, " + locale + ")", async state => {
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    vi.spyOn(apiClient, "previewTake").mockResolvedValue({ ...preview, status: "interrupted",
      dispatched_at: state === "sent" ? at(0) : null, earlier_unknown: state !== "unsent" });
    const send = vi.spyOn(apiClient, "analyseTake");
    renderWithProviders(page(), { locale });
    expect(await screen.findByTestId("take.interrupted")).toHaveTextContent(
      itLocale ? /Riprova con la trascrizione salvata/ : /Try again with the saved transcript/);
    const warning = screen.queryByText(itLocale ? /Non sappiamo come/ : /previous request ended/);
    expect(!!warning).toBe(state !== "unsent");
    expect(send).not.toHaveBeenCalled();
  });

  it("shows a restored charge before the transcript loads despite an earlier pending cancel (" + locale + ")", async () => {
    vi.spyOn(Date, "now").mockReturnValue(epoch + 10000);
    vi.spyOn(apiClient, "takeTranscript").mockReturnValue(new Promise(() => {}));
    const send = vi.spyOn(apiClient, "analyseTake");
    const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
    let finish!: () => void;
    const pending = new Promise<void>(resolve => { finish = resolve; });
    const cancel = vi.spyOn(apiClient, "cancelAssessment").mockImplementation(async () => {
      await pending;
      return { ...job, phase: "already_sent", progress: 0 };
    });
    const view = renderWithProviders(elsewhere(), { locale });
    view.queryClient.setQueryData(feedbackKey, job);
    view.rerender(page());
    fireEvent.click(await screen.findByTestId("take.cancelAnalysis"));
    await waitFor(() => expect(screen.getByTestId("take.cancelAnalysis")).toBeDisabled());

    read.mockResolvedValue({ ...sentJob, assessment_id: "stopped",
      cancel_requested: true, may_have_charged: true });
    await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
    expect(await screen.findByTestId("take.checkOriginal")).toBeEnabled();
    expect(screen.getByTestId("take.charge")).toHaveTextContent(
      itLocale ? /potrebbe essere stato addebitato/ : /may have been charged/);
    expect(screen.queryByTestId("take.cancelAnalysis")).toBeNull();
    expect(screen.queryByTestId("take.transcript")).toBeNull();

    read.mockResolvedValue({ ...job, assessment_id: "fresh" });
    await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
    expect(await screen.findByTestId("take.cancelAnalysis")).toBeEnabled();
    finish();
    await waitFor(() => expect(view.queryClient.isMutating()).toBe(0));
    expect(screen.getByTestId("take.cancelAnalysis")).toBeEnabled();
    expect(screen.queryByTestId("take.checkOriginal")).toBeNull();
    expect(screen.queryByTestId("take.charge")).toBeNull();
    expect(cancel).toHaveBeenCalledOnce();
    expect(send).not.toHaveBeenCalled();
  });

  it("restores a stopped wait on reload and opens a late report only on request (" + locale + ")", async () => {
    vi.spyOn(Date, "now").mockReturnValue(epoch + 10000);
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    const sent = { ...sentJob, may_have_charged: true };
    const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(sent);
    const detail = vi.spyOn(apiClient, "getHistoryDetail").mockResolvedValue({ payload: {} });
    const send = vi.spyOn(apiClient, "analyseTake");
    const cancel = vi.spyOn(apiClient, "cancelAssessment").mockImplementation(async () => {
      read.mockResolvedValue({ ...sent, cancel_requested: true });
      return { ...job, phase: "already_sent", progress: 0 };
    });
    const original = renderWithProviders(page(), { locale });
    fireEvent.click(await screen.findByTestId("take.cancelAnalysis"));
    await screen.findByTestId("take.checkOriginal");
    original.unmount();
    const view = renderWithProviders(page(), { locale });
    expect(await screen.findByTestId("take.analysis")).toHaveTextContent(itLocale ? "Feedback interrotto" : "Feedback interrupted");
    expect(screen.getByText(itLocale ? /La richiesta è già stata inviata/ : /request has already been sent/)).toBeVisible();
    expect(screen.getByTestId("take.charge")).toBeVisible();
    expect(screen.getByRole("button", { name: itLocale ? "Verifica la richiesta originale" : "Check original request" })).toBeEnabled();
    expect(screen.queryByTestId("take.cancelAnalysis")).toBeNull();
    view.rerender(elsewhere());
    expect(screen.queryByTestId("take.strip")).toBeNull();
    read.mockResolvedValue({ status: "completed", report_id: "late" });
    await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
    const open = await screen.findByRole("link", { name: itLocale ? "Apri il feedback" : "Open feedback" });
    expect(detail).not.toHaveBeenCalled();
    fireEvent.click(open);
    view.rerender(page());
    await screen.findByTestId("take.report");
    expect(detail).toHaveBeenCalledWith("late");
    expect(send).not.toHaveBeenCalled();
    expect(cancel).toHaveBeenCalledOnce();
  });
}

it("observes a stop in a second window without cancelling again", async () => {
  vi.spyOn(Date, "now").mockReturnValue(epoch + 10000);
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(sentJob);
  const cancel = vi.spyOn(apiClient, "cancelAssessment");
  const view = renderWithProviders(page());
  await screen.findByTestId("take.cancelAnalysis");
  view.rerender(elsewhere());
  await screen.findByTestId("take.strip");
  read.mockResolvedValue({ ...sentJob, cancel_requested: true });
  await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
  await waitFor(() => expect(screen.queryByTestId("take.strip")).toBeNull());
  view.rerender(page());
  expect(await screen.findByTestId("take.checkOriginal")).toBeEnabled();
  expect(cancel).not.toHaveBeenCalled();
});

it.each(["failed", "completed"] as const)("remembers already_sent across visits and only announces a late report (%s)", async status => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  const detail = vi.spyOn(apiClient, "getHistoryDetail");
  const cancel = vi.spyOn(apiClient, "cancelAssessment").mockResolvedValue({ ...job, phase: "already_sent", progress: 0 });
  const view = renderWithProviders(page());
  fireEvent.click(await screen.findByTestId("take.cancelAnalysis"));
  await screen.findByTestId("take.checkOriginal");
  view.rerender(elsewhere());
  expect(screen.queryByTestId("take.strip")).toBeNull();
  view.rerender(page());
  expect(await screen.findByTestId("take.checkOriginal")).toBeEnabled();
  view.rerender(elsewhere());
  read.mockResolvedValue(status === "completed" ? { status, report_id: "late" } : { ...preview, status, may_have_charged: true });
  await act(() => view.queryClient.invalidateQueries({ queryKey: feedbackKey }));
  if (status === "completed") expect(await screen.findByRole("link", { name: "Open feedback" })).toBeVisible();
  else {
    expect(screen.queryByTestId("take.strip")).toBeNull();
    view.rerender(page());
    expect(await screen.findByText(/may have been charged/)).toBeVisible();
  }
  expect(cancel).toHaveBeenCalledOnce();
  expect(detail).not.toHaveBeenCalled();
});

it("checks after a lost Cancel reply without claiming a stop or sending again", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake").mockResolvedValue(job);
  vi.spyOn(apiClient, "cancelAssessment").mockRejectedValue(new TypeError());
  const post = vi.spyOn(apiClient, "analyseTake");
  renderWithProviders(page());
  fireEvent.click(await screen.findByTestId("take.cancelAnalysis"));
  await screen.findByRole("alert");
  expect(read).toHaveBeenCalledTimes(2);
  expect(screen.getByTestId("take.cancelAnalysis")).toBeEnabled();
  expect(screen.queryByTestId("take.cancelled")).toBeNull();
  expect(post).not.toHaveBeenCalled();
});

for (const locale of ["en", "it"] as const) {
  it.each([
    [0.030875250000000003, "3.09"], [9e-7, "<"], [0.00005, "<"], [0.0125, "1.25"], [0.3087525, "30.88"],
    [0, ""], [null, "?"],
  ] as const)("shows reported USD %s in US cents without rounding to zero (" + locale + ")", async (cost, expected) => {
    vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
    vi.spyOn(apiClient, "previewTake").mockResolvedValue({ ...preview, status: "failed", cost_usd: cost, may_have_charged: cost !== 0 });
    renderWithProviders(page(), { locale });
    await screen.findByTestId("take.failed");
    const amount = screen.queryByTestId("take.charge");
    if (!expected) return void expect(amount).toBeNull();
    if (expected === "?") return void expect(amount).toHaveTextContent(/may have been charged|potrebbe essere stato addebitato/);
    const it = locale === "it";
    const text = expected === "<" ? (it ? "meno di 0,01" : "less than 0.01") : it ? expected.replace(".", ",") : expected;
    expect(amount).toHaveTextContent(text + (it ? " centesimi di dollaro USA" : " US cents"));
  });
}

it("does not revive a cancelled wait's late failure when another wait is cancelled", async () => {
  vi.spyOn(apiClient, "takeTranscript").mockResolvedValue(ready);
  const read = vi.spyOn(apiClient, "previewTake");
  vi.spyOn(apiClient, "cancelAssessment").mockImplementation(async assessment_id =>
    ({ ...job, assessment_id, phase: "already_sent", progress: 0 }));
  const view = renderWithProviders(elsewhere());
  for (const id of ["one", "two"]) {
    read.mockResolvedValue({ ...job, assessment_id: "job-" + id });
    view.rerender(<FeedbackProvider><TakeFeedback id={id} setup={question} /></FeedbackProvider>);
    fireEvent.click(await screen.findByTestId("take.cancelAnalysis"));
    await screen.findByTestId("take.checkOriginal");
    view.rerender(elsewhere());
    read.mockResolvedValue({ ...preview, status: "failed" });
    await act(() => view.queryClient.invalidateQueries({ queryKey: ["runtime", "takeFeedback", id] }));
    expect(screen.queryByTestId("take.strip")).toBeNull();
  }
});
