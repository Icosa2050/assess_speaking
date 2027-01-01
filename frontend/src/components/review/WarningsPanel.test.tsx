import "@testing-library/jest-dom/vitest";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createTranslator } from "@/lib/i18n";
import { MemoryRouter } from "react-router-dom";
import { WarningsPanel } from "./WarningsPanel";

describe("transcript uncertainty warnings", () => {
  it.each(["en", "it"] as const)("shows the retained free Tutor failure in %s without a charge warning", locale => {
    const translate = createTranslator(locale);
    render(<WarningsPanel warnings={["llm_unavailable"]} report={{ input: { cloud_routes: [] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.llm_unavailable"));
    expect(screen.getByTestId("review-warnings")).not.toHaveTextContent(
      translate("review.warning_codes.llm_unavailable_paid"));
  });
  it.each(["en", "it"] as const)("shows possible or exact charge only after a paid Tutor send in %s", locale => {
    const translate = createTranslator(locale);
    const report = (cost_usd: number | null, model = "vendor/paid") => ({ input: { cloud_routes: [{
      provider: "openrouter", model, failure: "llm_unavailable", cost_usd,
    }] } });
    const { rerender } = render(<WarningsPanel warnings={["llm_unavailable"]} report={report(null)}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(translate("review.warning_codes.llm_unavailable_paid"));
    rerender(<WarningsPanel warnings={["llm_unavailable"]} report={report(.063)}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(translate("review.warning_codes.llm_unavailable_paid_charged", {
      amount: new Intl.NumberFormat(locale, { style: "currency", currency: "USD", minimumFractionDigits: 2,
        maximumFractionDigits: 4 }).format(.063).replaceAll("\u00a0", " "),
    }));
    rerender(<WarningsPanel warnings={["llm_unavailable"]} report={{ input: { cloud_routes: [{
      provider: "groq", model: "fixture-model", failure: "llm_unavailable", cost_usd: null,
    }] } }} locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(translate("review.warning_codes.llm_unavailable_paid"));
    rerender(<WarningsPanel warnings={["llm_unavailable"]} report={{ input: { cloud_routes: [{
      failure: "llm_unavailable", cost_usd: null,
    }] } }} locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(translate("review.warning_codes.llm_unavailable_paid"));
    rerender(<WarningsPanel warnings={["llm_unavailable"]} report={report(null, "vendor/free:free")}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(translate("review.warning_codes.llm_unavailable"));
    expect(screen.getByTestId("review-warnings")).not.toHaveTextContent(translate("review.warning_codes.llm_unavailable_paid"));
    rerender(<WarningsPanel warnings={["llm_unavailable"]} report={report(0)}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.llm_unavailable_paid_no_charge"));
  });
  it.each(["en", "it"] as const)("states no charge for a reported zero-cost failed paid request in %s", locale => {
    const translate = createTranslator(locale);
    const noCharge = locale === "it" ? "non ha addebitato" : "reported no charge";
    const { rerender } = render(<WarningsPanel warnings={["llm_unavailable"]}
      report={{ input: { cloud_routes: [{ provider: "openrouter", model: "vendor/paid", failure: "llm_unavailable", cost_usd: 0 }] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(noCharge);
    expect(screen.getByTestId("review-warnings")).not.toHaveTextContent(locale === "it" ? "potrebbe" : "may have been charged");
    rerender(<WarningsPanel warnings={["paid_tutor_invalid_answer"]}
      report={{ input: { cloud_routes: [{ provider: "openrouter", model: "vendor/paid", failure: "paid_tutor_invalid_answer", cost_usd: 0 }] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(noCharge);
  });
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
    rerender(<WarningsPanel warnings={["paid_tutor_output_limit"]}
      report={{ input: { cloud_routes: [{ failure: "paid_tutor_output_limit", cost_usd: 0 }] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.paid_tutor_output_limit_no_charge"));
    expect(screen.getByTestId("review-warnings")).not.toHaveTextContent(
      translate("review.warning_codes.paid_tutor_output_limit"));
  });
  it.each(["en", "it"] as const)("separates invalid paid output from format refusal in %s", locale => {
    const translate = createTranslator(locale);
    const { rerender } = render(<WarningsPanel warnings={["paid_tutor_invalid_answer"]}
      report={{ input: { cloud_routes: [{ failure: "paid_tutor_invalid_answer", cost_usd: 0.01 }] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.paid_tutor_invalid_answer_charged", {
        amount: new Intl.NumberFormat(locale, { style: "currency", currency: "USD", minimumFractionDigits: 2,
          maximumFractionDigits: 4 }).format(0.01).replaceAll("\u00a0", " "),
      }));
    rerender(<WarningsPanel warnings={["paid_tutor_invalid_answer"]}
      report={{ input: { cloud_routes: [{ failure: "paid_tutor_invalid_answer", cost_usd: null }] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.paid_tutor_invalid_answer"));
    rerender(<WarningsPanel warnings={["paid_tutor_invalid_answer"]}
      report={{ input: { cloud_routes: [{ failure: "paid_tutor_invalid_answer", cost_usd: 0 }] } }}
      locale={locale} translate={translate} requiresHumanReview={false} />);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.paid_tutor_invalid_answer_no_charge"));
    rerender(<MemoryRouter><WarningsPanel warnings={["paid_tutor_format_unsupported"]}
      locale={locale} translate={translate} requiresHumanReview={false} /></MemoryRouter>);
    expect(screen.getByTestId("review-warnings")).toHaveTextContent(
      translate("review.warning_codes.paid_tutor_format_unsupported"));
    expect(screen.getByTestId("review-warnings")).not.toHaveTextContent("charged");
    expect(screen.getByTestId("review-choose-another-connection")).toHaveAttribute("href", "/runtime-setup#runtime-setup-cloud");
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
