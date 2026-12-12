import "@testing-library/jest-dom/vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it } from "vitest";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { LocalDraftConfirmation } from "./LocalDraftConfirmation";

it.each([
  ["en", "Confirm action", "Cancel", "Confirm"],
  ["de", "Aktion bestätigen", "Abbrechen", "Bestätigen"],
  ["es", "Confirmar acción", "Cancelar", "Confirmar"],
  ["fr", "Confirmer l’action", "Annuler", "Confirmer"],
  ["it", "Conferma l'azione", "Annulla", "Conferma"],
] as const)("shows localized buttons for %s and cancels with Escape", async (locale, title, cancel, confirm) => {
  render(<LocalDraftConfirmation locale={locale} />);
  let decision!: Promise<boolean>;
  act(() => { decision = confirmLocalDraft("Replace saved take?"); });
  const dialog = screen.getByRole("dialog", { name: title });
  expect(dialog).toHaveTextContent("Replace saved take?");
  expect(screen.getByRole("button", { name: cancel })).toHaveFocus();
  expect(screen.getByRole("button", { name: confirm })).toBeVisible();
  fireEvent.keyDown(dialog, { key: "Escape" });
  expect(await decision).toBe(false);
  await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
});

it("traps Tab, queues requests and restores focus after the last choice", async () => {
  render(<><button type="button">Open</button><LocalDraftConfirmation locale="en" /></>);
  const trigger = screen.getByRole("button", { name: "Open" });
  trigger.focus();
  let first!: Promise<boolean>;
  let second!: Promise<boolean>;
  act(() => {
    first = confirmLocalDraft("First choice?");
    second = confirmLocalDraft("Second choice?");
  });
  const dialog = screen.getByRole("dialog", { name: "Confirm action" });
  const body = screen.getByRole("region", { name: "Confirm action" });
  expect(body).toHaveAttribute("tabindex", "0");
  expect(dialog).toHaveTextContent("First choice?");
  fireEvent.keyDown(dialog, { key: "Tab", shiftKey: true });
  expect(body).toHaveFocus();
  fireEvent.keyDown(dialog, { key: "Tab", shiftKey: true });
  expect(screen.getByTestId("local-confirm-accept")).toHaveFocus();
  fireEvent.keyDown(dialog, { key: "Tab" });
  expect(body).toHaveFocus();
  fireEvent.keyDown(dialog, { key: "Tab" });
  expect(screen.getByTestId("local-confirm-cancel")).toHaveFocus();
  fireEvent.click(screen.getByTestId("local-confirm-accept"));
  expect(await first).toBe(true);
  expect(screen.getByRole("dialog")).toHaveTextContent("Second choice?");
  fireEvent.click(screen.getByTestId("local-confirm-cancel"));
  expect(await second).toBe(false);
  await waitFor(() => expect(trigger).toHaveFocus());
});

it("cancels a pending confirmation when its host unmounts", async () => {
  const view = render(<LocalDraftConfirmation locale="en" />);
  let decision!: Promise<boolean>;
  act(() => { decision = confirmLocalDraft("Discard?"); });
  view.unmount();
  expect(await decision).toBe(false);
});
