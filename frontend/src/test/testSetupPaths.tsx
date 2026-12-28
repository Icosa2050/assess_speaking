import "@testing-library/jest-dom/vitest";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { useLocation } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";

import { AppFrame } from "@/App";
import { createTranslator } from "@/lib/i18n";
import { renderWithProviders } from "@/test/renderWithProviders";
import { setupCases, setupFixture } from "@/test/setupCases";

function Location() {
  const { pathname } = useLocation();
  return <output data-testid="path">{pathname}</output>;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

export function testSetupPaths(practiceLanguage: "en" | "it") {
  const cases = setupCases.filter(row => row.language === practiceLanguage);
  it.each(cases)("$language $entry, $preference preference, $tutor Tutor", checkSetupPath);
}

async function checkSetupPath(scenario: typeof setupCases[number]) {
  const { entry, preference, tutor, language } = scenario;
  const { choices, accept, unexpectedRequests, options } = setupFixture(scenario);
  const t = createTranslator(language);
  const renderError = vi.fn();
  const consoleError = vi.spyOn(console, "error");
  const savedPayload = structuredClone(options.appState.review?.payload);
  const { store, queryClient } = renderWithProviders(<><Location /><AppFrame /></>, {
    ...options, onCaughtError: renderError, onRecoverableError: renderError,
  });
  const path = screen.getByTestId("path");
  const inReview = entry === "practice review" || entry === "interrupted review";
  const local = preference === "practice";
  // Today an unset preference reads as Tutor. In neither case is local fallback implicit.
  const mode = local ? "chatgpt_handoff" : "openrouter";
  const connect = language === "it" ? "Collega OpenRouter" : "Connect OpenRouter";

  switch (entry) {
    case "home":
      // During startup the first Setup button becomes Start new when Tutor is ready.
      fireEvent.click(await screen.findByTestId(local || tutor === "ready" ? "home.setup_guide_button" : "home.runtime_setup_button"));
      break;
    case "task": {
      fireEvent.change(await screen.findByTestId("setup.duration"), { target: { value: "120" } });
      const repair = screen.getByRole("link", { name: t("first_run.open_local_setup") });
      fireEvent.click(repair);
      fireEvent.click(await screen.findByTestId("local-confirm-cancel"));
      expect(screen.getByTestId("setup.duration")).toHaveValue("120");
      fireEvent.click(repair);
      fireEvent.click(await screen.findByTestId("local-confirm-accept"));
      break;
    }
    case "practice review":
    case "interrupted review":
      if (entry === "interrupted review") {
        await waitFor(() => expect(queryClient.getQueryState(["runtime", "resume-sharing", "take-1"])?.status).toBe("success"));
      }
      fireEvent.click(await screen.findByText(t(entry === "practice review" ? "tutor_access.review_setup" : "tutor_access.check_setup")));
      break;
    case "settings":
      fireEvent.click(tutor === "absent"
        ? await screen.findByText(t("settings.feedback_mode_open_setup"))
        : await screen.findByTestId("settings.connection_row_edit"));
      break;
  }

  await waitFor(() => expect(path).toHaveTextContent("/runtime-setup"));
  if (entry === "key guidance") {
    expect(document.getElementById("runtime-setup-cloud")).toHaveFocus();
    expect(await screen.findByText(connect)).toBeVisible();
  }
  if (entry === "speak") expect(await screen.findByText(t("first_run.speak_return_title"))).toBeVisible();

  if (inReview || entry === "settings") {
    if (inReview || tutor !== "absent") {
      const cloud = document.getElementById("runtime-setup-cloud");
      expect(cloud).toHaveFocus();
      expect(await screen.findByText(connect)).toBeVisible();
      if (tutor === "incomplete") expect(await screen.findByText(t("tutor_access.use_paid"))).toBeEnabled();
      if (local && tutor === "ready") expect(await screen.findByText(t("settings.feedback_mode_use_tutor"))).toBeEnabled();
      if (inReview && !local && tutor === "ready") expect(await screen.findByText(t("tutor_access.ready"))).toBeVisible();
    }
    if (inReview) {
      fireEvent.click(await screen.findByText(t("tutor_access.return_review")));
      expect(path).toHaveTextContent("/review");
      expect(store.getState().review).toMatchObject({ reportId: "take-1", transcript: "Saved transcript" });
      expect(store.getState().review.payload).toEqual(savedPayload);
    } else {
      fireEvent.click(await screen.findByTestId("runtime_setup.back_home"));
      expect(path).toHaveTextContent("/settings");
      expect(await screen.findByText(t("settings.setup_provider"))).toBeVisible();
    }
  } else {
    // A cached Whisper model triggers a recheck. Click once in the same turn as the enabled check.
    await waitFor(() => {
      const next = screen.getByTestId("primary_setup.continue");
      expect(next).toBeEnabled();
      fireEvent.click(next);
    });
    if (!local && tutor !== "ready") {
      expect(await screen.findByText(t("tutor_access.choice_title"))).toBeVisible();
      expect(screen.getByText(t("tutor_access.setup_feedback"))).toBeEnabled();
      expect(path).toHaveTextContent("/runtime-setup");
      expect(store.getState().preferences.feedbackMode).toBe(mode);
      fireEvent.click(screen.getByText(t("tutor_access.practice_only")));
      expect(path).toHaveTextContent("/runtime-setup");
      await waitFor(() => expect(choices).toEqual([{ tutor_intent: "local", expected_revision: 7 }]));
      expect(store.getState().preferences.feedbackMode).toBe(mode);
      accept();
      await waitFor(() => expect(path).toHaveTextContent("/session-setup"));
      expect(store.getState().preferences.feedbackMode).toBe("chatgpt_handoff");
    }
    expect(path).toHaveTextContent("/session-setup");
    expect(await screen.findByTestId("setup.duration")).toBeVisible();
    expect(store.getState().draft).toMatchObject({ learningLanguage: language, promptId: "trip", durationSec: 90 });
  }
  if (inReview || entry === "settings" || local || tutor === "ready") {
    expect(store.getState().preferences.feedbackMode).toBe(mode);
    expect(choices).toEqual([]);
  } else {
    expect(choices).toHaveLength(1);
  }
  expect(renderError).not.toHaveBeenCalled();
  expect(consoleError).not.toHaveBeenCalled();
  expect(screen.queryByTestId("shell.route_error")).not.toBeInTheDocument();
  expect(unexpectedRequests).toEqual([]);
}
