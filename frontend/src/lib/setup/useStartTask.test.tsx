import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { draftAdapterFixture, savedDraftFixture } from "@/test/draftAdapterFixture";
import { renderWithProviders } from "@/test/renderWithProviders";
import { useStartTask } from "./useStartTask";

afterEach(cleanup);

it.each(["Alex", "Pat"])("Record again for %s keeps Alex’s unsent file in recovery", async learner => {
  const adapter = draftAdapterFixture([savedDraftFixture("Alex")]);
  const source = savedDraftFixture(learner, "short").setup;
  function Exercise() {
    const { startAgain } = useStartTask();
    const { recoveredFile } = useDraftRecovery();
    return <button onClick={() => startAgain(source)}>{recoveredFile?.name}</button>;
  }
  renderWithProviders(<Exercise />, { draftAdapter: adapter, locale: "en" });
  fireEvent.click(await screen.findByRole("button", { name: "Resume" }));
  fireEvent.click(await screen.findByText("saved.wav"));
  expect(await screen.findByTestId("draft.recovery")).toHaveTextContent("Alex");
  expect(adapter.saveSetup).not.toHaveBeenCalled();
  expect(adapter.replaceSetup).not.toHaveBeenCalled();
  expect(adapter.discard).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  expect(await screen.findByText("saved.wav")).toBeVisible();
});
