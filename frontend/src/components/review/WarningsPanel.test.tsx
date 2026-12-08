import "@testing-library/jest-dom/vitest";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createTranslator } from "@/lib/i18n";
import { WarningsPanel } from "./WarningsPanel";

describe("transcript uncertainty warnings", () => {
  it("localizes the skipped-rubric warning without repeating the uncertainty message", () => {
    render(<WarningsPanel warnings={["transcript_uncertain", "llm_skipped_transcript_uncertain"]}
      translate={createTranslator("en")} failedGates={[]} requiresHumanReview={false} />);
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByRole("listitem")).toHaveTextContent("Listen to the recording");
    expect(screen.queryByText("llm skipped transcript uncertain")).not.toBeInTheDocument();
  });
});

describe("failed quality checks", () => {
  it("lists failed checks only for callers that have no quality-check list of their own", () => {
    const translate = createTranslator("en");
    const { rerender } = render(<WarningsPanel warnings={[]} translate={translate} failedGates={["duration_pass"]} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-failed-gate-item-0")).toHaveTextContent("Duration");
    rerender(<WarningsPanel warnings={[]} translate={translate} requiresHumanReview={false} />);
    expect(screen.queryByTestId("review-warnings")).not.toBeInTheDocument();
  });
});
