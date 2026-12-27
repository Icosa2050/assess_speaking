import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, screen } from "@testing-library/react";
import { useLocation } from "react-router-dom";
import { afterEach, expect, it } from "vitest";
import type { RuntimeSettingsConnection } from "@/lib/api/types";
import { renderWithProviders } from "@/test/renderWithProviders";
import { ConnectionStatusPanel } from "./ConnectionStatusPanel";

const connection = (auth?: string): RuntimeSettingsConnection => ({
  connection_id: "saved", provider_key: "openrouter", provider_choice: "openrouter",
  provider_label: "OpenRouter", label: "Saved", model: "vendor/model",
  base_url: "https://openrouter.ai/api/v1", is_default: true, is_local: false,
  requires_api_key: true, has_api_key: false, secret_state: "missing",
  last_test_status: "", last_tested_at: "", openrouter_http_referer: "",
  openrouter_app_title: "", provider_metadata: auth ? { auth } : {},
});

const diagnostics = [{ key: "runtime_api_key", status: "error", title_key: "", detail_key: "", detail_args: {} }];

afterEach(cleanup);

it.each(["openrouter-pkce", "manual"])("targets the diagnosed %s account from Review", auth => {
  function Destination() {
    const { state } = useLocation();
    return <output>{state.returnTo} {state.connectionId}</output>;
  }
  renderWithProviders(<>
    <ConnectionStatusPanel activeConnection={connection(auth)} diagnostics={diagnostics} />
    <Destination />
  </>, { initialEntries: [{ pathname: "/runtime-setup", state: { returnTo: "/review", connectionId: "other" } }] });
  fireEvent.click(screen.getByRole("link"));
  expect(screen.getByText("/review saved")).toBeVisible();
});

it("links a missing typed key to Connection details", () => {
  renderWithProviders(<ConnectionStatusPanel activeConnection={connection()} diagnostics={diagnostics} />,
    { locale: "en", initialEntries: ["/runtime-setup"] });
  expect(screen.getByText(/This connection needs an OpenRouter key/)).toBeVisible();
  expect(screen.getByRole("link", { name: "Enter a key in Connection details" }))
    .toHaveAttribute("href", "/runtime-setup#runtime-setup-connection");
  expect(screen.queryByText(/needs sign-in/)).not.toBeInTheDocument();
});

it("links a missing signed-in key to account setup", () => {
  renderWithProviders(<ConnectionStatusPanel activeConnection={connection("openrouter-pkce")} diagnostics={diagnostics} />,
    { locale: "en", initialEntries: ["/runtime-setup"] });
  expect(screen.getByText(/This connection needs sign-in/)).toBeVisible();
  expect(screen.getByRole("link", { name: "Set up Tutor feedback" }))
    .toHaveAttribute("href", "/runtime-setup#runtime-setup-cloud");
});
