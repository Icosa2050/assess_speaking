import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { apiClient } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { LocalTutorAppHelp } from "./LocalTutorAppHelp";

const translate = createTranslator("en");
const status = (state: "running" | "completed" | "failed" | null) => ({
  model: "qwen3.5:4b" as const,
  download: state ? {
    status: state, stage: "downloading", downloaded_bytes: state === "running" ? 40 : 100,
    total_bytes: 100, completed_files: 0, total_files: 0, progress: state === "running" ? 0.4 : 1,
    error: null, started_at: null, updated_at: null,
  } : null,
});
const renderHelp = () => render(<QueryClientProvider client={new QueryClient()}><LocalTutorAppHelp translate={translate} /></QueryClientProvider>);

beforeEach(() => {
  vi.spyOn(apiClient, "getOllamaModelPullStatus").mockResolvedValue(status(null));
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("LocalTutorAppHelp", () => {
  it("links to both apps and gives a no-Terminal model download action", async () => {
    renderHelp();
    expect(screen.getByRole("link", { name: "Get Ollama" })).toHaveAttribute("href", "https://ollama.com/download");
    expect(screen.getByRole("link", { name: "Get LM Studio" })).toHaveAttribute("href", "https://lmstudio.ai/download");
    await waitFor(() => expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeEnabled());
    expect(screen.getByTestId("runtime_setup.tutor_app")).not.toHaveTextContent("Terminal");
  });

  it("starts the local pull and shows its progress", async () => {
    const post = vi.spyOn(apiClient, "postOllamaModelPull").mockResolvedValue(status("running"));
    renderHelp();
    await waitFor(() => expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Download recommended Ollama model" }));
    expect(await screen.findByText("Downloading the Ollama model: 40%" )).toBeVisible();
    expect(screen.getByRole("progressbar", { name: "Ollama model download progress" })).toHaveAttribute("value", "40");
    expect(post).toHaveBeenCalledOnce();
  });

  it("gives a clear fallback when the pull API is unavailable", async () => {
    vi.mocked(apiClient.getOllamaModelPullStatus).mockRejectedValue(new Error("unavailable"));
    renderHelp();
    expect(await screen.findByText("This app cannot download the model here. Use Ollama’s model controls or choose another provider.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeDisabled();
  });
});
