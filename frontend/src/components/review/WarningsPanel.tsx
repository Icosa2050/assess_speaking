import { Link } from "react-router-dom";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

const cardStyle = {
  display: "grid",
  gap: "0.875rem",
  padding: "1.25rem",
  border: "1px solid var(--color-warning-border)",
  borderRadius: "8px",
  backgroundColor: "var(--color-warning-bg)",
  boxShadow: "0 18px 40px var(--color-shadow-ambient)",
} as const;

const listStyle = {
  display: "grid",
  gap: "0.5rem",
  margin: 0,
  paddingInlineStart: "1.25rem",
  color: "var(--color-warning)",
  lineHeight: 1.55,
} as const;

const paidTutorFailure = (report: unknown, failureName: string): Record<string, unknown> | null => {
  if (!report || typeof report !== "object") return null;
  const input = (report as Record<string, unknown>).input;
  if (!input || typeof input !== "object") return null;
  const routes = (input as Record<string, unknown>).cloud_routes;
  if (!Array.isArray(routes)) return null;
  const failure = [...routes].reverse().find(item => item && typeof item === "object" &&
    (item as Record<string, unknown>).failure === failureName);
  return failure ? failure as Record<string, unknown> : null;
};

const paidTutorCost = (report: unknown, failureName: string): number | null => {
  const value = paidTutorFailure(report, failureName)?.cost_usd;
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
};

export const failedPaidTutorRequest = (report: unknown): boolean => {
  if (!report || typeof report !== "object") return false;
  const input = (report as Record<string, unknown>).input;
  const routes = input && typeof input === "object" && (input as Record<string, unknown>).cloud_routes;
  return Array.isArray(routes) && routes.some(item => item && typeof item === "object" &&
    (item as Record<string, unknown>).failure === "llm_unavailable" &&
    ((item as Record<string, unknown>).provider !== "openrouter" ||
      !(item as Record<string, string>).model?.endsWith(":free")));
};

const warningMessage = (value: string, translate: Translate, report: unknown, locale: string): string => {
  const normalized = String(value || "").trim();
  if (!normalized) {
    return "";
  }
  if (normalized === "llm_skipped_manual_handoff") return "";
  if (["paid_tutor_output_limit", "paid_tutor_invalid_answer"].includes(normalized) &&
      paidTutorFailure(report, normalized)?.cost_usd === 0) {
    return translate(`review.warning_codes.${normalized}_no_charge`);
  }
  const cost = normalized.startsWith("paid_tutor_") ? paidTutorCost(report, normalized) : null;
  if (["paid_tutor_output_limit", "paid_tutor_invalid_answer"].includes(normalized) && cost === 0) {
    return translate(`review.warning_codes.${normalized}_no_charge`);
  }
  if (["paid_tutor_output_limit", "paid_tutor_invalid_answer"].includes(normalized) && cost !== null) return translate(
    `review.warning_codes.${normalized}_charged`, { amount: new Intl.NumberFormat(locale,
      { style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 4 }).format(cost) });
  if (normalized === "llm_unavailable" && failedPaidTutorRequest(report)) {
    if (paidTutorFailure(report, normalized)?.cost_usd === 0) {
      return translate("review.warning_codes.llm_unavailable_paid_no_charge");
    }
    const paidCost = paidTutorCost(report, normalized);
    return paidCost === 0 ? translate("review.warning_codes.llm_unavailable_paid_no_charge")
      : paidCost === null ? translate("review.warning_codes.llm_unavailable_paid")
      : translate("review.warning_codes.llm_unavailable_paid_charged", { amount: new Intl.NumberFormat(locale,
        { style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 4 }).format(paidCost) });
  }

  const mapping: Record<string, string> = {
    transcript_uncertain: "review.transcript_uncertain",
    cloud_asr_preview: "review.warning_codes.cloud_asr_preview",
    llm_skipped_transcript_uncertain: "review.transcript_uncertain",
    coaching_unavailable: "review.warning_codes.coaching_unavailable",
    llm_unavailable: "review.warning_codes.llm_unavailable",
    llm_context_too_long: "review.warning_codes.llm_context_too_long",
    llm_skipped_low_word_count: "review.warning_codes.llm_skipped_low_word_count",
    llm_invalid_schema: "review.warning_codes.llm_invalid_schema",
    paid_tutor_output_limit: "review.warning_codes.paid_tutor_output_limit",
    paid_tutor_invalid_answer: "review.warning_codes.paid_tutor_invalid_answer",
    paid_tutor_format_unsupported: "review.warning_codes.paid_tutor_format_unsupported",
    asr_pause_mismatch: "review.warning_codes.asr_pause_mismatch",
    language_detection_uncertain: "review.warning_codes.language_detection_uncertain",
  };

  const localeKey = mapping[normalized];
  return localeKey ? translate(localeKey) : normalized.replaceAll("_", " ");
};
const gateLabel = (gateKey: string, translate: Translate): string => {
  const mapping: Record<string, string> = {
    language_pass: "review.gate_language",
    topic_pass: "review.gate_theme",
    content_validity_pass: "review.gate_content_validity",
    duration_pass: "review.gate_duration",
    min_words_pass: "review.gate_words",
  };

  const localeKey = mapping[gateKey];
  return localeKey ? translate(localeKey) : gateKey.replaceAll("_", " ");
};

export const WarningsPanel = ({
  failedGates = [],
  locale = "en",
  report,
  requiresHumanReview,
  translate,
  warnings,
}: {
  /** Omit where a quality-check list on the same page already names the failed checks. */
  failedGates?: string[];
  locale?: string;
  report?: unknown;
  requiresHumanReview: boolean;
  translate: Translate;
  warnings: string[];
}) => {
  const warningItems = [...new Set(warnings
    .map((item) => warningMessage(item, translate, report, locale))
    .filter((item) => item.trim().length > 0))];
  const hasContent = requiresHumanReview || warningItems.length > 0 || failedGates.length > 0;

  if (!hasContent) {
    return null;
  }

  return (
    <section
      style={cardStyle}
      data-testid="review-warnings"
      data-semantic-id="review-warnings"
    >
      {requiresHumanReview ? (
        <p
          style={{
            margin: 0,
            color: "var(--color-error)",
            fontWeight: 700,
            lineHeight: 1.55,
          }}
          data-testid="review-requires-human-review"
          data-semantic-id="review-requires-human-review"
        >
          {translate("review.status_review")}
        </p>
      ) : null}

      {warningItems.length > 0 ? (
        <div style={{ display: "grid", gap: "0.625rem" }}>
          <strong style={{ color: "var(--color-warning)" }}>{translate("review.warning_label")}</strong>
          <ul style={listStyle}>
            {warningItems.map((item, index) => (
              <li
                key={`${item}-${index}`}
                data-testid={`review-warning-item-${index}`}
                data-semantic-id={`review-warning-item-${index}`}
              >
                {item}
              </li>
            ))}
          </ul>
          {warnings.includes("llm_context_too_long") && (
            <Link to="/session-setup" data-testid="review-record-again">{translate("review.record_again")}</Link>
          )}
          {warnings.includes("paid_tutor_format_unsupported") && (
            <Link to="/runtime-setup#runtime-setup-cloud" data-testid="review-choose-another-connection">
              {translate("tutor_access.choose_another_connection")}
            </Link>
          )}
        </div>
      ) : null}

      {failedGates.length > 0 ? (
        <div style={{ display: "grid", gap: "0.625rem" }}>
          <strong style={{ color: "var(--color-warning)" }} data-testid="review-failed-gates" data-semantic-id="review-failed-gates">
            {translate("review.failed_gates_label")}
          </strong>
          <ul style={listStyle}>
            {failedGates.map((gateKey, index) => (
              <li
                key={`${gateKey}-${index}`}
                data-testid={`review-failed-gate-item-${index}`}
                data-semantic-id={`review-failed-gate-item-${index}`}
              >
                {gateLabel(gateKey, translate)}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
};
