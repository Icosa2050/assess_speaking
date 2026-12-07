import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { createTranslator } from "@/lib/i18n";

import { LocalTutorAppHelp } from "./LocalTutorAppHelp";

const translate = createTranslator("en");

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const stubClipboard = (writeText: (text: string) => Promise<void>) =>
  vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });

describe("LocalTutorAppHelp", () => {
  it("names both tutor apps and links to their downloads", () => {
    render(<LocalTutorAppHelp translate={translate} />);
    expect(screen.getByRole("link", { name: "Get Ollama" })).toHaveAttribute("href", "https://ollama.com/download");
    expect(screen.getByRole("link", { name: "Get LM Studio" })).toHaveAttribute("href", "https://lmstudio.ai/download");
    for (const link of screen.getAllByRole("link")) {
      expect(link).toHaveAttribute("rel", "noopener noreferrer");
    }
  });

  it("copies the recommended model command and confirms it", async () => {
    const writeText = vi.fn(async () => undefined);
    stubClipboard(writeText);
    render(<LocalTutorAppHelp translate={translate} />);
    fireEvent.click(screen.getByRole("button", { name: "Copy command" }));
    expect(await screen.findByText("Command copied.")).toBeInTheDocument();
    expect(writeText).toHaveBeenCalledWith("ollama pull qwen3.5:4b");
  });

  it("tells the learner to copy by hand when the clipboard is unavailable", async () => {
    stubClipboard(async () => {
      throw new Error("denied");
    });
    render(<LocalTutorAppHelp translate={translate} />);
    fireEvent.click(screen.getByRole("button", { name: "Copy command" }));
    expect(await screen.findByText("Could not copy. Select the command and copy it yourself.")).toBeInTheDocument();
  });
});
