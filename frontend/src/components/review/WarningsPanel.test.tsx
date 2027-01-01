import "@testing-library/jest-dom/vitest";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createTranslator } from "@/lib/i18n";
import { MemoryRouter } from "react-router-dom";
import { WarningsPanel } from "./WarningsPanel";

describe("transcript uncertainty warnings", () => {
  it.each(["en", "it"] as const)("shows an exact paid cutoff charge only when reported in %s", locale => {
    const translate = createTranslator(locale);
    const { rerender } = render(<WarningsPanel warnings={["paid_tutor_output_limit"]}
      report={{ input: { cloud_routes: [{ failure: "paid_tutor_output_limit", cost_usd: 0.063 }] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.paid_tutor_output_limit_charged", {
        amount: new Intl.NumberFormat(locale, { style: "currency", currency: "USD", minimumFractionDigits: 2,
          maximumFractionDigits: 4 }).format(0.063).replaceAll("\u00a0", " "),
      }));
    rerender(<WarningsPanel warnings={["paid_tutor_output_limit"]}
      report={{ input: { cloud_routes: [{ failure: "paid_tutor_output_limit", cost_usd: null }] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.paid_tutor_output_limit"));
  });
  it.each(["en", "it"] as const)("shows the context-limit warning and recording link in %s", locale => {
    render(<MemoryRouter><WarningsPanel warnings={["llm_context_too_long"]}
      translate={createTranslator(locale)} requiresHumanReview={false} /></MemoryRouter>);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(createTranslator(locale)("review.warning_codes.llm_context_too_long"));
    expect(screen.getByTestId("review-record-again")).toHaveAttribute("href", "/session-setup");
    expect(screen.getByTestId("review-record-again")).toHaveTextContent(createTranslator(locale)("review.record_again"));
  });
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
