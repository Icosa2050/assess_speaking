import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";

vi.mock("@/lib/setup/tutorCapabilities", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/setup/tutorCapabilities")>(), LOCAL_TUTOR_ENABLED: false,
}));

import { RuntimeConnectionForm } from "./RuntimeConnectionForm";

it("does not offer local Tutor providers in the release setup form", () => {
  render(<RuntimeConnectionForm locale="en" accountRoutesAllowed initialSecretState="absent" initialDraft={{
    provider_choice: "openrouter", label: "Tutor", model: "", base_url: "https://openrouter.ai/api/v1",
  }} onSave={vi.fn()} onTest={vi.fn()} />);
  const provider = screen.getByTestId("runtime_connection.provider");
  expect(within(provider).queryByRole("option", { name: /Ollama local|LM Studio local/i })).not.toBeInTheDocument();
  expect(provider).toHaveValue("openrouter");
});

it("keeps a custom localhost draft visible and explains the cloud alternative", () => {
  const onSave = vi.fn();
  render(<RuntimeConnectionForm locale="en" accountRoutesAllowed initialSecretState="absent" initialDraft={{
    provider_choice: "openai_compatible", label: "Custom", model: "local-model", base_url: "http://[::1]:8000/v1",
  }} onSave={onSave} onTest={vi.fn()} />);
  expect(screen.getByTestId("runtime_connection.provider")).toHaveValue("openai_compatible");
  fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
  expect(screen.getByText(/Choose a cloud provider or a remote endpoint/)).toBeVisible();
  expect(onSave).not.toHaveBeenCalled();
});
