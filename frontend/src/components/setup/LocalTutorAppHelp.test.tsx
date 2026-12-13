import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { apiClient } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { LocalTutorAppHelp } from "./LocalTutorAppHelp";

const translate = createTranslator("en");
const ollamaDraft = { provider_choice: "ollama_local", label: "Ollama local", model: "qwen3.5:4b", base_url: "http://localhost:11434/v1" };
const discovered = (models: string[]) => ({
  provider: "ollama", base_url: ollamaDraft.base_url, service_base_url: "http://localhost:11434",
  health_endpoint: "http://localhost:11434/api/tags", discovered_models: models,
  tested_at: new Date().toISOString(), content_preview: "",
});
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
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("LocalTutorAppHelp", () => {
  it("shows a running Ollama and hides the pull when its recommended model is installed", async () => {
    vi.spyOn(apiClient, "postRuntimeSettingsTestConnection").mockResolvedValue(discovered(["qwen3.5:4b"]));
    const onReady = vi.fn();
    render(<QueryClientProvider client={new QueryClient()}>
      <LocalTutorAppHelp translate={translate} canPull connectionDraft={ollamaDraft} onOllamaReady={onReady} />
    </QueryClientProvider>);
    expect(screen.queryByRole("link", { name: "Get Ollama" })).not.toBeInTheDocument();
    expect(await screen.findByText("Ollama is running.")).toBeVisible();
    expect(screen.getByText("Recommended Ollama model qwen3.5:4b is installed.")).toBeVisible();
    expect(screen.queryByRole("link", { name: "Get Ollama" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Get LM Studio" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Download recommended Ollama model" })).not.toBeInTheDocument();
    expect(onReady).toHaveBeenCalledExactlyOnceWith(["qwen3.5:4b"], false);
  });

  it("debounces consecutive Base URL drafts before discovering Ollama models", async () => {
    const discover = vi.spyOn(apiClient, "postRuntimeSettingsTestConnection").mockResolvedValue(discovered([]));
    const client = new QueryClient();
    const view = render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} />
    </QueryClientProvider>);
    expect(await screen.findByText("Ollama is running.")).toBeVisible();
    expect(discover).toHaveBeenCalledTimes(1);

    vi.useFakeTimers();
    for (const base_url of ["http://19", "http://192", "http://192.168"]) {
      view.rerender(<QueryClientProvider client={client}>
        <LocalTutorAppHelp translate={translate} connectionDraft={{ ...ollamaDraft, base_url }} />
      </QueryClientProvider>);
      await act(async () => { await vi.advanceTimersByTimeAsync(100); });
      expect(discover).toHaveBeenCalledTimes(1);
    }
    expect(screen.queryByText("Ollama is running.")).not.toBeInTheDocument();
    await act(async () => { await vi.advanceTimersByTimeAsync(650); });
    expect(discover).toHaveBeenCalledTimes(1);
    view.rerender(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={{ ...ollamaDraft, base_url: "http://192.168.1.20:11434/v1" }} />
    </QueryClientProvider>);
    await act(async () => { await vi.advanceTimersByTimeAsync(649); });
    expect(discover).toHaveBeenCalledTimes(1);
    await act(async () => { await vi.advanceTimersByTimeAsync(1); });
    expect(discover).toHaveBeenCalledTimes(2);
    expect(discover.mock.calls[1][0]).toMatchObject({
      discover_only: true, connection: { base_url: "http://192.168.1.20:11434/v1", model: "" },
    });
  });

  it("aborts an earlier discovery when the Ollama URL changes", async () => {
    let finishStale: (value: ReturnType<typeof discovered>) => void = () => undefined;
    const discover = vi.spyOn(apiClient, "postRuntimeSettingsTestConnection")
      .mockImplementationOnce(() => new Promise(resolve => { finishStale = resolve; }))
      .mockResolvedValueOnce(discovered(["qwen3.5:4b"]));
    const client = new QueryClient();
    const view = render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} />
    </QueryClientProvider>);
    await waitFor(() => expect(discover).toHaveBeenCalledTimes(1));
    const oldSignal = discover.mock.calls[0][1]?.signal;

    vi.useFakeTimers();
    view.rerender(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={{ ...ollamaDraft, base_url: "http://127.0.0.1:11434/v1" }} />
    </QueryClientProvider>);
    await act(async () => { await Promise.resolve(); });
    expect(oldSignal?.aborted).toBe(true);
    await act(async () => { await vi.advanceTimersByTimeAsync(650); });
    expect(discover).toHaveBeenCalledTimes(2);
    expect(discover.mock.calls[1][0].connection.base_url).toBe("http://127.0.0.1:11434/v1");
    await act(async () => { await vi.advanceTimersByTimeAsync(1); });
    vi.useRealTimers();
    await act(async () => finishStale(discovered([])));
    await waitFor(() => expect(client.getQueryState(["ollama-setup-probe", "http://127.0.0.1:11434/v1"])?.status).toBe("success"));
    expect(await screen.findByText("Recommended Ollama model qwen3.5:4b is installed.")).toBeVisible();
  });

  it("offers Start on an unsaved connection and waits for Ollama to become reachable", async () => {
    let finish: (value: ReturnType<typeof discovered>) => void = () => undefined;
    vi.spyOn(apiClient, "postRuntimeSettingsTestConnection")
      .mockRejectedValueOnce(new Error("Connection refused"))
      .mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    const launch = vi.fn().mockResolvedValue(undefined);
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      localProviderAppAvailable: vi.fn().mockResolvedValue(true), launchLocalProviderApp: launch,
    } });
    const onReady = vi.fn();
    render(<QueryClientProvider client={new QueryClient()}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} onOllamaReady={onReady} />
    </QueryClientProvider>);
    fireEvent.click(await screen.findByRole("button", { name: "Start Ollama" }));
    expect(await screen.findByText("Starting Ollama…")).toBeVisible();
    expect(launch).toHaveBeenCalledWith("ollama");
    await act(async () => finish(discovered(["qwen3.5:4b"])));
    expect(await screen.findByText("Ollama is running.")).toBeVisible();
    expect(onReady).toHaveBeenCalledWith(["qwen3.5:4b"], true);
  });

  it("completes launch recovery when discovery returns the same models as before the outage", async () => {
    const sameDiscovery = discovered(["qwen3.5:4b"]);
    let finishRestartedProbe: (value: ReturnType<typeof discovered>) => void = () => undefined;
    const discover = vi.spyOn(apiClient, "postRuntimeSettingsTestConnection")
      .mockResolvedValueOnce(sameDiscovery)
      .mockRejectedValueOnce(new Error("Connection refused"))
      .mockImplementationOnce(() => new Promise(resolve => { finishRestartedProbe = resolve; }));
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      localProviderAppAvailable: vi.fn().mockResolvedValue(true),
      launchLocalProviderApp: vi.fn().mockResolvedValue(undefined),
    } });
    const onReady = vi.fn();
    const client = new QueryClient();
    render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} onOllamaReady={onReady} />
    </QueryClientProvider>);
    expect(await screen.findByText("Ollama is running.")).toBeVisible();
    expect(onReady).toHaveBeenCalledWith(["qwen3.5:4b"], false);

    await act(async () => { await client.invalidateQueries({ queryKey: ["ollama-setup-probe", ollamaDraft.base_url] }); });
    fireEvent.click(await screen.findByRole("button", { name: "Start Ollama" }));
    expect(await screen.findByText("Starting Ollama…")).toBeVisible();
    const invalidate = vi.spyOn(client, "invalidateQueries");
    await act(async () => finishRestartedProbe(sameDiscovery));

    expect(await screen.findByText("Ollama is running.")).toBeVisible();
    expect(onReady).toHaveBeenLastCalledWith(["qwen3.5:4b"], true);
    expect(invalidate).toHaveBeenCalledWith({ queryKey: queryKeys.readiness });
    expect(discover).toHaveBeenCalledTimes(3);
  });

  it("holds download links while the installed-app check is pending", async () => {
    vi.spyOn(apiClient, "postRuntimeSettingsTestConnection").mockRejectedValue(new Error("Connection refused"));
    let finishAvailability: (available: boolean) => void = () => undefined;
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      localProviderAppAvailable: vi.fn().mockImplementation(() => new Promise<boolean>(resolve => { finishAvailability = resolve; })),
      launchLocalProviderApp: vi.fn().mockResolvedValue(undefined),
    } });
    const client = new QueryClient();
    render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} />
    </QueryClientProvider>);
    await waitFor(() => expect(client.getQueryState(["ollama-setup-probe", ollamaDraft.base_url])?.status).toBe("error"));
    expect(screen.queryByRole("link", { name: "Get Ollama" })).not.toBeInTheDocument();
    await act(async () => finishAvailability(false));
    expect(await screen.findByRole("link", { name: "Get Ollama" })).toBeVisible();
  });

  it("keeps checking after startup guidance appears", async () => {
    vi.spyOn(apiClient, "postRuntimeSettingsTestConnection").mockRejectedValue(new Error("Connection refused"));
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      localProviderAppAvailable: vi.fn().mockResolvedValue(true),
      launchLocalProviderApp: vi.fn().mockResolvedValue(undefined),
    } });
    const client = new QueryClient();
    const onReady = vi.fn();
    render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} onOllamaReady={onReady} />
    </QueryClientProvider>);
    const start = await screen.findByRole("button", { name: "Start Ollama" });
    vi.useFakeTimers();
    fireEvent.click(start);
    await act(async () => { await Promise.resolve(); });
    expect(screen.getByText("Starting Ollama…")).toBeVisible();
    const probesBeforeFastPoll = vi.mocked(apiClient.postRuntimeSettingsTestConnection).mock.calls.length;
    await act(async () => { await vi.advanceTimersByTimeAsync(1_100); });
    expect(vi.mocked(apiClient.postRuntimeSettingsTestConnection).mock.calls.length).toBeGreaterThan(probesBeforeFastPoll);
    await act(async () => { await vi.advanceTimersByTimeAsync(58_900); });
    expect(screen.queryByText("Starting Ollama…")).not.toBeInTheDocument();
    expect(screen.getByText(/If it opened a window, finish setup there, then press Check again/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Start Ollama" })).toBeEnabled();
    const probesAfterGuidance = vi.mocked(apiClient.postRuntimeSettingsTestConnection).mock.calls.length;
    vi.mocked(apiClient.postRuntimeSettingsTestConnection).mockResolvedValue(discovered(["qwen3.5:4b"]));
    await act(async () => { await vi.advanceTimersByTimeAsync(4_100); });
    expect(vi.mocked(apiClient.postRuntimeSettingsTestConnection).mock.calls.length).toBeGreaterThan(probesAfterGuidance);
    expect(screen.getByText("Ollama is running.")).toBeVisible();
    expect(screen.queryByText(/If it opened a window, finish setup there/)).not.toBeInTheDocument();
    expect(onReady).toHaveBeenLastCalledWith(["qwen3.5:4b"], true);
  });

  it("keeps recovery controls after a timed-out relaunch fails", async () => {
    vi.spyOn(apiClient, "postRuntimeSettingsTestConnection").mockRejectedValue(new Error("Connection refused"));
    const launch = vi.fn().mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error("Launch failed"));
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      localProviderAppAvailable: vi.fn().mockResolvedValue(true), launchLocalProviderApp: launch,
    } });
    render(<QueryClientProvider client={new QueryClient()}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} />
    </QueryClientProvider>);
    const start = await screen.findByRole("button", { name: "Start Ollama" });
    vi.useFakeTimers();
    fireEvent.click(start);
    await act(async () => { await vi.advanceTimersByTimeAsync(60_000); });
    expect(screen.getByText(/If it opened a window, finish setup there/)).toBeVisible();
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Start Ollama" }));
      await Promise.resolve();
    });
    expect(launch).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("alert")).toBeVisible();
    expect(screen.getByText(/If it opened a window, finish setup there/)).toBeVisible();
    expect(screen.queryByText("Starting Ollama…")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start Ollama" })).toBeEnabled();
  });

  it("clears the Ollama launch action when the draft switches provider", async () => {
    vi.spyOn(apiClient, "postRuntimeSettingsTestConnection").mockRejectedValue(new Error("Connection refused"));
    let finishLaunch: () => void = () => undefined;
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      localProviderAppAvailable: vi.fn().mockResolvedValue(true),
      launchLocalProviderApp: vi.fn().mockImplementation(() => new Promise<void>(resolve => { finishLaunch = resolve; })),
    } });
    const client = new QueryClient();
    const view = render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} />
    </QueryClientProvider>);
    fireEvent.click(await screen.findByRole("button", { name: "Start Ollama" }));
    view.rerender(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={{ ...ollamaDraft, provider_choice: "lmstudio_local" }} />
    </QueryClientProvider>);
    await act(async () => finishLaunch());
    await waitFor(() => expect(screen.queryByRole("button", { name: "Start Ollama" })).not.toBeInTheDocument());
    expect(screen.queryByText("Starting Ollama…")).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("does not show a stale Ollama launch error after switching providers", async () => {
    vi.spyOn(apiClient, "postRuntimeSettingsTestConnection").mockRejectedValue(new Error("Connection refused"));
    let failLaunch: (error: Error) => void = () => undefined;
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      localProviderAppAvailable: vi.fn().mockResolvedValue(true),
      launchLocalProviderApp: vi.fn().mockImplementation(() => new Promise<void>((_, reject) => { failLaunch = reject; })),
    } });
    const client = new QueryClient();
    const view = render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} />
    </QueryClientProvider>);
    fireEvent.click(await screen.findByRole("button", { name: "Start Ollama" }));
    view.rerender(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={{ ...ollamaDraft, provider_choice: "lmstudio_local" }} />
    </QueryClientProvider>);
    await act(async () => failLaunch(new Error("Launch failed")));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("clears a visible Ollama launch error when switching providers", async () => {
    vi.spyOn(apiClient, "postRuntimeSettingsTestConnection").mockRejectedValue(new Error("Connection refused"));
    Object.assign(window, { __VOSTAVO_DESKTOP__: {
      localProviderAppAvailable: vi.fn().mockResolvedValue(true),
      launchLocalProviderApp: vi.fn().mockRejectedValue(new Error("Launch failed")),
    } });
    const client = new QueryClient();
    const view = render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={ollamaDraft} />
    </QueryClientProvider>);
    fireEvent.click(await screen.findByRole("button", { name: "Start Ollama" }));
    expect(await screen.findByRole("alert")).toBeVisible();
    view.rerender(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} connectionDraft={{ ...ollamaDraft, provider_choice: "lmstudio_local" }} />
    </QueryClientProvider>);
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
  });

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

  it("refreshes the installed-model state when a pull completes", async () => {
    const discover = vi.spyOn(apiClient, "postRuntimeSettingsTestConnection")
      .mockResolvedValueOnce(discovered([]))
      .mockResolvedValue(discovered(["qwen3.5:4b"]));
    const client = new QueryClient();
    const pullAddress = ollamaDraft.base_url;
    render(<QueryClientProvider client={client}>
      <LocalTutorAppHelp translate={translate} canPull pullAddress={pullAddress} connectionDraft={ollamaDraft} />
    </QueryClientProvider>);
    expect(await screen.findByText("Ollama is running.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Download recommended Ollama model" })).toBeEnabled();
    await act(async () => client.setQueryData(["ollama-model-pull", pullAddress], status("completed")));
    expect(await screen.findByText("Recommended Ollama model qwen3.5:4b is installed.")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Download recommended Ollama model" })).not.toBeInTheDocument();
    expect(discover).toHaveBeenCalledTimes(2);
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
