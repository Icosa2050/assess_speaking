import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { BrowserRouter, MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { expect, it, vi } from "vitest";
import { AppShell } from "./AppShell";

const BrokenRoute = () => { throw new Error("Route failed"); };

it("recovers when navigating away from a failed route", async () => {
  const errors = vi.spyOn(console, "error").mockImplementation(() => {});
  try {
    render(
      <MemoryRouter initialEntries={["/broken"]}>
        <Routes>
          <Route element={<AppShell appName="Practice" shellBody="Practice speaking"
            navAriaLabel="Navigation" navGroups={[{ id: "main", items: [{ href: "/healthy", label: "Healthy route" }] }]} />}>
            <Route path="/broken" element={<BrokenRoute />} />
            <Route path="/healthy" element={<p>Route is healthy</p>} />
          </Route>
        </Routes>
      </MemoryRouter>,
    );
    const failure = screen.getByRole("alert");
    expect(within(failure).getByRole("heading", { name: "This page could not be shown" })).toBeVisible();
    expect(failure).toHaveTextContent("Your saved practice is not affected.");
    expect(within(failure).getByRole("button", { name: "Reload this page to continue" })).toBeVisible();
    expect(within(failure).getByRole("link", { name: "Practice Home" })).toHaveAttribute("href", "/");
    fireEvent.click(screen.getByRole("link", { name: "Healthy route" }));
    expect(await screen.findByText("Route is healthy")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "This page could not be shown" })).not.toBeInTheDocument();
  } finally {
    errors.mockRestore();
  }
});

it("localizes the route failure message and hides the Home link when Home itself failed", () => {
  const errors = vi.spyOn(console, "error").mockImplementation(() => {});
  try {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <Routes>
          <Route element={<AppShell locale="de" appName="Vostavo" shellBody="Üben" navAriaLabel="Navigation" navGroups={[]} />}>
            <Route index element={<BrokenRoute />} />
          </Route>
        </Routes>
      </MemoryRouter>,
    );
    const failure = screen.getByRole("alert");
    expect(within(failure).getByRole("heading", { name: "Diese Seite konnte nicht angezeigt werden" })).toBeVisible();
    expect(within(failure).getByRole("button", { name: "Seite neu laden und fortfahren" })).toBeVisible();
    expect(within(failure).queryByRole("link")).not.toBeInTheDocument();
  } finally {
    errors.mockRestore();
  }
});

it("exposes grouped navigation, the current page, a disabled step and a skip target", () => {
  render(
    <MemoryRouter initialEntries={["/speak"]}>
      <Routes>
        <Route element={<AppShell appName="Practice" shellBody="Practice speaking"
          navAriaLabel="Main navigation" skipLabel="Skip to content" navGroups={[
            { id: "primary", items: [{ href: "/", label: "Practice" }, { href: "/history", label: "Progress" }] },
            { id: "context", label: "Current step", items: [{ href: "/speak", label: "Speak" }, { href: "/review", label: "Review", disabled: true, disabledReason: "Available after a speaking attempt" }] },
            { id: "preferences", label: "Preferences", items: [{ href: "/guide", label: "How scores work" }] },
          ]} />}>
          <Route path="/speak" element={<p>Speak content</p>} />
          <Route path="/history" element={<p>Progress content</p>} />
        </Route>
      </Routes>
    </MemoryRouter>,
  );
  const nav = screen.getByRole("navigation", { name: "Main navigation" });
  expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute("href", "#main-content");
  expect(screen.getByRole("main")).toHaveAttribute("id", "main-content");
  expect(within(nav).getByRole("link", { name: "Speak" })).toHaveAttribute("aria-current", "page");
  expect(within(nav).getByRole("link", { name: "Review" })).toHaveAttribute("aria-disabled", "true");
  expect(within(nav).getByRole("link", { name: "Review" })).toHaveAttribute("href", "/review");
  expect(within(nav).getByRole("link", { name: "Review" })).toHaveAttribute("tabindex", "0");
  expect(within(nav).getByRole("link", { name: "Review" })).toHaveAccessibleDescription("Available after a speaking attempt");
  fireEvent.click(within(nav).getByRole("link", { name: "Review" }));
  expect(screen.getByText("Speak content")).toBeInTheDocument();
  expect(screen.queryByRole("complementary")).not.toBeInTheDocument();
  fireEvent.click(within(nav).getByRole("link", { name: "Progress" }));
  expect(within(nav).getByRole("link", { name: "Progress" })).toHaveAttribute("aria-current", "page");
  expect(screen.getByText("Progress content")).toBeInTheDocument();
});

it.each(["/settings", "/settings#your-data", "/settings#journal-fresh"])("marks only one Preferences link current at %s", entry => {
  render(<MemoryRouter initialEntries={[entry]}><Routes><Route element={<AppShell appName="Practice" shellBody="Practice speaking" navAriaLabel="Navigation" navGroups={[
    { id: "preferences", label: "Preferences", items: [{ href: "/settings#your-data", label: "Your data" }, { href: "/settings", label: "Settings" }] },
  ]} />}><Route path="/settings" element={<p>Settings content</p>} /></Route></Routes></MemoryRouter>);
  const nav = screen.getByRole("navigation");
  const current = within(nav).getAllByRole("link").filter(link => link.getAttribute("aria-current") === "page");
  expect(current).toHaveLength(1);
  expect(current[0]).toHaveTextContent(entry === "/settings" ? "Settings" : "Your data");
});

it("focuses content without clearing route state or its contextual navigation", async () => {
  const originalUrl = window.location.href;
  const originalState = window.history.state;
  window.history.replaceState({ usr: { from: "/speak" }, key: "skip-link-test", idx: 0 }, "", "/");

  const ShellWithContext = () => {
    const location = useLocation();
    const from = location.state?.from;
    return (
      <Routes>
        <Route element={<AppShell appName="Practice" shellBody="Practice speaking"
          navAriaLabel="Main navigation" navGroups={[
            { id: "primary", items: [{ href: "/", label: "Practice" }] },
            ...(from === "/speak" ? [{ id: "context", label: "Current step", items: [{ href: "/speak", label: "Speak" }] }] : []),
          ]} />}>
          <Route path="/" element={<p data-testid="route-state">{from}</p>} />
        </Route>
      </Routes>
    );
  };

  const { unmount } = render(<BrowserRouter><ShellWithContext /></BrowserRouter>);
  const pushState = vi.spyOn(window.history, "pushState");
  try {
    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    expect(within(nav).getByRole("group", { name: "Current step" })).toBeVisible();
    expect(screen.getByTestId("route-state")).toHaveTextContent("/speak");

    fireEvent.click(screen.getByRole("link", { name: "Skip to content" }));
    await new Promise<void>((resolve) => setTimeout(resolve, 0));

    expect(screen.getByRole("main")).toHaveFocus();
    expect(screen.getByTestId("route-state")).toHaveTextContent("/speak");
    expect(within(nav).getByRole("group", { name: "Current step" })).toBeVisible();
    expect(window.location.hash).toBe("");
    expect(pushState).not.toHaveBeenCalled();
  } finally {
    pushState.mockRestore();
    unmount();
    window.history.replaceState(originalState, "", originalUrl);
  }
});
