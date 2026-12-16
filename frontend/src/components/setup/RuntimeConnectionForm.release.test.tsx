import "@testing-library/jest-dom/vitest";
import { render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";

vi.mock("@/lib/setup/tutorCapabilities", () => ({
  LOCAL_TUTOR_ENABLED: false,
  isLocalTutorConnection: (connection: { provider_choice: string } | null) =>
    connection?.provider_choice === "ollama_local" || connection?.provider_choice === "lmstudio_local",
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
