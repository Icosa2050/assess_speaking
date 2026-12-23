import "@testing-library/jest-dom/vitest";
import { fireEvent, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";

import { AppAgeGate } from "./App";
import { readAgeBand } from "@/lib/setup/ageGate";
import { renderWithProviders } from "@/test/renderWithProviders";

afterEach(() => window.localStorage.removeItem("vostavo.setup.age-band.v1"));

it("asks a neutral question before showing app content, with no answer preselected", () => {
  window.localStorage.removeItem("vostavo.setup.age-band.v1");
  renderWithProviders(<AppAgeGate><p>App content</p></AppAgeGate>);
  expect(screen.getByText("Vostavo is for adults. You must be 18 or older to use this app.")).toBeVisible();
  expect(screen.getByRole("group", { name: "How old are you?" })).toBeVisible();
  expect(screen.getByRole("radio", { name: "Under 18" })).not.toBeChecked();
  expect(screen.getByRole("radio", { name: "18 or older" })).not.toBeChecked();
  expect(screen.getByRole("button", { name: "Continue" })).toBeDisabled();
  expect(screen.queryByText("App content")).not.toBeInTheDocument();
});

it.each(["/", "/runtime-setup", "/session-setup", "/speak", "/rehearsal", "/review", "/history", "/library", "/guide", "/settings"])(
  "blocks the %s deep link for an existing minor", path => {
    window.localStorage.setItem("vostavo.setup.age-band.v1", "16_17");
    renderWithProviders(<AppAgeGate><p>App content</p></AppAgeGate>, { initialEntries: [path] });
    expect(screen.getByRole("status")).toHaveTextContent("Vostavo is for adults");
    expect(screen.queryByText("App content")).not.toBeInTheDocument();
  },
);

it("lets an adult correct a mistaken answer, then enter without losing local data", () => {
  window.localStorage.removeItem("vostavo.setup.age-band.v1");
  renderWithProviders(<AppAgeGate><p>App content</p></AppAgeGate>);
  window.localStorage.setItem("saved-recording", "keep me");
  fireEvent.click(screen.getByRole("radio", { name: "Under 18" }));
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  expect(readAgeBand()).toBe("under_18");
  expect(screen.queryByText("App content")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "I chose the wrong answer" }));
  expect(screen.getByRole("group", { name: "How old are you?" })).toBeVisible();
  fireEvent.click(screen.getByRole("radio", { name: "18 or older" }));
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  expect(screen.getByText("App content")).toBeVisible();
  expect(readAgeBand()).toBe("18_plus");
  expect(window.localStorage.getItem("saved-recording")).toBe("keep me");
});

it("uses the Italian gate copy", () => {
  window.localStorage.removeItem("vostavo.setup.age-band.v1");
  renderWithProviders(<AppAgeGate><p>App content</p></AppAgeGate>, { locale: "it" });
  expect(screen.getByRole("group", { name: "Quanti anni hai?" })).toBeVisible();
});
