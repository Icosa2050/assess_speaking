import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { apiClient } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { LocalTutorAppHelp } from "./LocalTutorAppHelp";

const translate = createTranslator("en");
const status = (state: "running" | "completed" | "failed" | null, destination = "http://127.0.0.1:11555/api/pull") => ({
  model: "qwen3.5:4b" as const,
  destination,
  download: state ? {
    status: state, stage: "downloading", downloaded_bytes: state === "running" ? 40 : 100,
    total_bytes: 100, completed_files: 0, total_files: 0, progress: state === "running" ? 0.4 : 1,
    error: null, started_at: null, updated_at: null,
  } : null,
});
const renderHelp = (canPull = true) => render(<QueryClientProvider client={new QueryClient()}><LocalTutorAppHelp translate={translate} canPull={canPull} /></QueryClientProvider>);

beforeEach(() => {
  vi.spyOn(apiClient, "getOllamaModelPullStatus").mockResolvedValue(status(null));
});
afterEach(() => {
  cleanup();
  Reflect.deleteProperty(window, "__VOSTAVO_DESKTOP__");
  vi.restoreAllMocks();
});

describe("LocalTutorAppHelp", () => {
  it("requires a saved Ollama connection before downloading", () => {
    const post = vi.spyOn(apiClient, "postOllamaModelPull");
    renderHelp(false);
    fireEvent.click(screen.getByRole("button", { name: "Download recommended Ollama model" }));
    expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeDisabled();
    expect(screen.getByText("Save the Ollama connection below before downloading its model.")).toBeVisible();
    expect(post).not.toHaveBeenCalled();
  });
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
    expect(await screen.findByText("Downloading a model file: 40%" )).toBeVisible();
    expect(screen.getByRole("progressbar", { name: "Current model file download progress" })).toHaveAttribute("value", "40");
    expect(post).toHaveBeenCalledOnce();
  });

  it("shows completion after a long model pull", async () => {
    vi.mocked(apiClient.getOllamaModelPullStatus)
      .mockResolvedValueOnce(status("running"))
      .mockResolvedValue(status("completed"));
    renderHelp();
    expect(await screen.findByText("Downloading a model file: 40%")).toBeVisible();
    expect(await screen.findByText("Ollama model downloaded. Choose it in Setup, then check again.", {}, { timeout: 4_000 })).toBeVisible();
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("does not show the old address's pull after the saved address changes", async () => {
    const first = "http://127.0.0.1:11555/v1";
    const second = "http://127.0.0.1:11556/v1";
    vi.mocked(apiClient.getOllamaModelPullStatus)
      .mockResolvedValueOnce(status("running"))
      .mockResolvedValue(status(null, "http://127.0.0.1:11556/api/pull"));
    const queryClient = new QueryClient();
    const view = render(<QueryClientProvider client={queryClient}><LocalTutorAppHelp translate={translate} canPull pullAddress={first} /></QueryClientProvider>);
    expect(await screen.findByText("Downloading a model file: 40%")).toBeVisible();
    view.rerender(<QueryClientProvider client={queryClient}><LocalTutorAppHelp translate={translate} canPull pullAddress={second} /></QueryClientProvider>);
    await waitFor(() => expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeEnabled());
    expect(screen.queryByText("Downloading a model file: 40%")).not.toBeInTheDocument();
  });

  it("gives a clear fallback when the pull API is unavailable", async () => {
    vi.mocked(apiClient.getOllamaModelPullStatus).mockRejectedValue(new Error("unavailable"));
    renderHelp();
    expect(await screen.findByText("This app cannot download the model here. Use Ollama’s model controls or choose another provider.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Check again" })).toBeEnabled();
  });

  it("recovers after a transient pull-status failure", async () => {
    vi.mocked(apiClient.getOllamaModelPullStatus)
      .mockRejectedValueOnce(new Error("temporary failure"))
      .mockResolvedValue(status(null));
    renderHelp();
    fireEvent.click(await screen.findByRole("button", { name: "Check again" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeEnabled());
    expect(screen.queryByText("temporary failure")).not.toBeInTheDocument();
  });

  it("reports a failed Get link without claiming the model download failed", async () => {
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      openLocalProviderDownload: vi.fn().mockRejectedValue(new Error("private URL")),
    } });
    renderHelp();
    await act(async () => { fireEvent.click(screen.getByRole("link", { name: "Get Ollama" })); });
    expect(await screen.findByText("The download page could not be opened. Visit the provider's website and try again.")).toBeVisible();
    expect(screen.queryByText(/Ollama could not download the model/)).not.toBeInTheDocument();
    expect(screen.queryByText("private URL")).not.toBeInTheDocument();
  });
});
