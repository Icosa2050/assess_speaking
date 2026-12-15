import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { createTranslator } from "@/lib/i18n";
import { ChatgptHandoff } from "./ChatgptHandoff";

const props = { transcript: "I goes home.", task: "Describe your weekend.", language: "English", level: "B1",
  durationSec: 90, translate: createTranslator("en"), initiallyOpen: true };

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

it("shows a clickable canonical URL when desktop opening fails after copying", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
  vi.stubGlobal("__VOSTAVO_DESKTOP__", { openChatgpt: vi.fn().mockRejectedValue(new Error("blocked")) });
  render(<ChatgptHandoff {...props} />);
  fireEvent.click(screen.getByTestId("chatgpt-copy-open"));
  await waitFor(() => expect(writeText).toHaveBeenCalledOnce());
  expect(await screen.findByRole("alert")).toHaveTextContent("Open this link");
  expect(screen.getByRole("link", { name: "https://chatgpt.com/" })).toHaveAttribute("href", "https://chatgpt.com/");
  expect(screen.getByText("The recording stays on this Mac.", { exact: false })).toBeVisible();
});
