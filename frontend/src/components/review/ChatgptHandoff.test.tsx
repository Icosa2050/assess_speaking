import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { createTranslator } from "@/lib/i18n";
import { ChatgptHandoff } from "./ChatgptHandoff";

const props = { transcript: "I goes home.", task: "Describe your weekend.", language: "English", level: "B1",
  durationSec: 90, recordingStayedLocal: true, onTryAgain: vi.fn(), translate: createTranslator("en"), initiallyOpen: true };

afterEach(() => vi.unstubAllGlobals());

it("keeps the edited preview visible and offers manual controls when clipboard fails", async () => {
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: vi.fn().mockRejectedValue(new Error("denied")) } });
  const openChatgpt = vi.fn();
  vi.stubGlobal("__VOSTAVO_DESKTOP__", { openChatgpt });
  render(<ChatgptHandoff {...props} />);
  const preview = screen.getByTestId("chatgpt-request-preview");
  fireEvent.change(preview, { target: { value: "My edited request" } });
  fireEvent.click(screen.getByTestId("chatgpt-copy-open"));
  expect(await screen.findByRole("alert")).toHaveTextContent("Select all");
  expect(preview).toHaveValue("My edited request");
  expect(openChatgpt).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Select all" }));
  expect(preview).toHaveFocus();
});

it("retries the native opener from the URL control after desktop opening fails", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
  const openChatgpt = vi.fn().mockRejectedValueOnce(new Error("blocked")).mockResolvedValue(undefined);
  vi.stubGlobal("__VOSTAVO_DESKTOP__", { openChatgpt });
  render(<ChatgptHandoff {...props} />);
  fireEvent.click(screen.getByTestId("chatgpt-copy-open"));
  await waitFor(() => expect(writeText).toHaveBeenCalledOnce());
  expect(await screen.findByRole("alert")).toHaveTextContent("Open this link");
  fireEvent.click(screen.getByRole("button", { name: "https://chatgpt.com/" }));
  await waitFor(() => expect(openChatgpt).toHaveBeenCalledTimes(2));
  expect(await screen.findByRole("status")).toHaveTextContent("Request copied");
  expect(screen.getByText("The recording stays on this Mac.", { exact: false })).toBeVisible();
});

it("uses truthful privacy copy when the take used cloud transcription", () => {
  render(<ChatgptHandoff {...props} recordingStayedLocal={false} />);
  expect(screen.getByText("This action sends no recording to ChatGPT.", { exact: false })).toBeVisible();
  expect(screen.queryByText("The recording stays on this Mac.", { exact: false })).not.toBeInTheDocument();
});

it("keeps a clickable URL in the browser when the new tab is blocked", async () => {
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: vi.fn().mockResolvedValue(undefined) } });
  vi.stubGlobal("open", vi.fn(() => null));
  render(<ChatgptHandoff {...props} />);
  fireEvent.click(screen.getByTestId("chatgpt-copy-open"));
  expect(await screen.findByRole("alert")).toHaveTextContent("Open this link");
  expect(screen.getByRole("link", { name: "https://chatgpt.com/" })).toHaveAttribute("href", "https://chatgpt.com/");
});

it("offers Try again when the transcript is empty", () => {
  const onTryAgain = vi.fn();
  render(<ChatgptHandoff {...props} transcript="" onTryAgain={onTryAgain} />);
  expect(screen.getByTestId("chatgpt-copy-open")).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(onTryAgain).toHaveBeenCalledOnce();
});
