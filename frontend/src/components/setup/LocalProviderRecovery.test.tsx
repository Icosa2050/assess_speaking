import "@testing-library/jest-dom/vitest";

import { act, fireEvent, render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, expect, it, vi } from "vitest";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";

import type { SetupReadinessRow } from "@/lib/setup/readiness";
import { LocalProviderRecovery } from "./LocalProviderRecovery";

const row: SetupReadinessRow = {
  key: "ai_tutor", status: "setup", reason: "local_service_not_running", localProvider: "ollama",
  titleKey: "", detailKey: "", actionKey: "", disabled: false,
};
const labels: Record<string, string> = {
  "first_run.start_ollama": "Start Ollama",
  "first_run.tutor_app_get_ollama": "Get Ollama",
  "first_run.ollama_not_installed": "Ollama app wasn't found on this Mac.",
  "first_run.choose_model": "Choose a model",
  "first_run.check_again": "Check again",
  "first_run.choose_another_provider": "Choose another provider",
  "first_run.provider_launch_failed": "Could not open",
  "first_run.provider_download_failed": "Could not open download page",
};
const translate = (key: string) => labels[key] || key;
const renderRecovery = (queryClient = new QueryClient(), recoveryRow = row) => render(
  <QueryClientProvider client={queryClient}>
    <MemoryRouter initialEntries={["/"]}>
      <Routes>
        <Route path="/" element={<LocalProviderRecovery row={recoveryRow} translate={translate} />} />
        <Route path="/runtime-setup" element={<p>Provider Setup</p>} />
      </Routes>
    </MemoryRouter>
  </QueryClientProvider>,
);

afterEach(() => {
  Reflect.deleteProperty(window, "__VOSTAVO_DESKTOP__");
  vi.useRealTimers();
  vi.restoreAllMocks();
});

it("keeps Start hidden in a browser and opens provider Setup", () => {
  renderRecovery();
  expect(screen.queryByRole("button", { name: "Start Ollama" })).not.toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Get Ollama" })).toHaveAttribute("href", "https://ollama.com/download");
  expect(screen.getByRole("button", { name: "Check again" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Choose another provider" }));
  expect(screen.getByText("Provider Setup")).toBeVisible();
});

it("keeps the selected connection and return destination during in-page recovery", () => {
  const StateProbe = () => {
    const location = useLocation();
    return <p>{JSON.stringify(location.state)}</p>;
  };
  render(<QueryClientProvider client={new QueryClient()}>
    <MemoryRouter initialEntries={[{ pathname: "/runtime-setup", state: { connectionId: "B", returnTo: "/settings" } }]}>
      <Routes>
        <Route path="/runtime-setup" element={<><LocalProviderRecovery row={row} translate={translate} /><StateProbe /></>} />
      </Routes>
    </MemoryRouter>
  </QueryClientProvider>);
  fireEvent.click(screen.getByRole("button", { name: "Choose another provider" }));
  expect(screen.getByText('{"connectionId":"B","returnTo":"/settings"}')).toBeVisible();
});

it("offers Get Ollama when the desktop app is missing", async () => {
  const openDownload = vi.fn().mockResolvedValue(undefined);
  Object.assign(window, { __VOSTAVO_DESKTOP__: {
    localProviderAppAvailable: vi.fn().mockResolvedValue(false),
    launchLocalProviderApp: vi.fn(), openLocalProviderDownload: openDownload,
  } });
  renderRecovery();
  await act(async () => { await Promise.resolve(); });
  expect(screen.queryByRole("button", { name: "Start Ollama" })).not.toBeInTheDocument();
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Get Ollama" })); });
  expect(openDownload).toHaveBeenCalledWith("ollama");
});

it.each(["model_unavailable", "model_not_selected"] as const)("keeps app-install guidance hidden for %s", async (reason) => {
  const available = vi.fn().mockResolvedValue(false);
  Object.assign(window, { __VOSTAVO_DESKTOP__: {
    localProviderAppAvailable: available, launchLocalProviderApp: vi.fn(), openLocalProviderDownload: vi.fn(),
  } });
  renderRecovery(new QueryClient(), { ...row, reason });
  await act(async () => { await Promise.resolve(); });
  expect(available).not.toHaveBeenCalled();
  expect(screen.queryByText("Ollama app wasn't found on this Mac.")).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Get Ollama" })).not.toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Choose a model" })).toBeVisible();
});

it("offers Start after Ollama is installed and Check again is pressed", async () => {
  const available = vi.fn().mockResolvedValueOnce(false).mockResolvedValue(true);
  Object.assign(window, { __VOSTAVO_DESKTOP__: {
    localProviderAppAvailable: available, launchLocalProviderApp: vi.fn(),
  } });
  renderRecovery();
  await act(async () => { await Promise.resolve(); });
  expect(screen.queryByRole("button", { name: "Start Ollama" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await act(async () => { await Promise.resolve(); });
  expect(screen.getByRole("button", { name: "Start Ollama" })).toBeVisible();
});

it("reports a failed download page separately from launching the app", async () => {
  Object.assign(window, { __VOSTAVO_DESKTOP__: {
    localProviderAppAvailable: vi.fn().mockResolvedValue(false),
    launchLocalProviderApp: vi.fn(), openLocalProviderDownload: vi.fn().mockRejectedValue(new Error("private URL")),
  } });
  renderRecovery();
  await act(async () => { await Promise.resolve(); });
  fireEvent.click(screen.getByRole("button", { name: "Get Ollama" }));
  expect(await screen.findByText("Could not open download page")).toBeVisible();
  expect(screen.queryByText("private URL")).not.toBeInTheDocument();
});

it("launches only an installed desktop provider and bounds visible rechecks", async () => {
  const launch = vi.fn().mockResolvedValue(undefined);
  Object.assign(window, { __VOSTAVO_DESKTOP__: {
    localProviderAppAvailable: vi.fn().mockResolvedValue(true), launchLocalProviderApp: launch,
  } });
  vi.spyOn(document, "hidden", "get").mockReturnValue(false);
  vi.useFakeTimers();
  const queryClient = new QueryClient();
  const refetch = vi.spyOn(queryClient, "refetchQueries").mockResolvedValue(undefined);
  renderRecovery(queryClient);
  await act(async () => { await Promise.resolve(); });
  fireEvent.click(screen.getByRole("button", { name: "Start Ollama" }));
  await act(async () => { await Promise.resolve(); });
  expect(launch).toHaveBeenCalledWith("ollama");
  expect(refetch).toHaveBeenCalledTimes(1);
  act(() => { vi.advanceTimersByTime(120_000); });
  expect(refetch).toHaveBeenCalledTimes(11);
});
