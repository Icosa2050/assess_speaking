import { Link } from "react-router-dom";

import { Card, Disclosure } from "@/components/ui/Card";
import { formatDisplayedScore } from "@/lib/displayScore";
import type { ReviewDisplaySummary } from "./ReviewSummary";

import styles from "./ReviewResult.module.css";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

export function ReviewResult({ locale, summary, translate }: { locale: string; summary: ReviewDisplaySummary; translate: Translate }) {
  const hasEstimate = summary.scoreOverall !== null;
  const score = hasEstimate ? formatDisplayedScore(summary.scoreOverall!, locale) : "";
  const speechClarity = summary.dimensions.find((item) => item.key === "pronunciation_intelligibility");
  const methodKey = !hasEstimate ? "method_unavailable"
    : summary.mode === "hybrid" ? "method_hybrid"
      : summary.mode === "deterministic_only" ? "method_rules" : "method_unknown";
  const dimensionMethods: Record<string, string> = {
    acoustic_plus_rubric_v1: "dimension_method_fluency",
    asr_proxy_v1: "dimension_method_clarity",
    rubric_plus_complexity_v1: "dimension_method_grammar",
    rubric_plus_support_v1: "dimension_method_lexicon",
    rubric_plus_discourse_v1: "dimension_method_coherence",
    task_checks_plus_topic_v1: "dimension_method_task",
    task_checks_plus_topic_v2: "dimension_method_task",
  };

  return <Card as="section" className={styles.result} data-testid="review-result-estimate" data-semantic-id="review-result-estimate">
    <div className={styles.heading}>
      <h2>{translate("review.result.estimate")}</h2>
      {hasEstimate && <span className={styles.provisional}>{translate("review.result.provisional")}</span>}
    </div>
    {summary.hasAiFeedback && (summary.llmScore !== null || summary.tutorReport || summary.compactReport?.summary) &&
      <p style={{ margin: 0, fontWeight: 600 }}>{translate("age_gate.ai_label")}</p>}
    {hasEstimate ? <div className={styles.estimate}>
      <p className={styles.number} data-testid="review-estimate-text">
        {score}<span>/5</span>
      </p>
      <div className={styles.scaleCopy}>
        <strong>{translate("review.result.scale")}</strong>
        <ol className={styles.scale} aria-hidden="true">
          {[1, 2, 3, 4, 5].map((tick) => <li key={tick} className={tick <= Math.round(summary.scoreOverall!) ? styles.filled : ""}>{tick}</li>)}
        </ol>
        <p>{translate("review.result.score_meaning")}</p>
      </div>
    </div> : <p className={styles.noEstimate}>{translate("review.result.no_estimate")}</p>}
    <Disclosure title={translate("review.result.how_calculated")}>
      <p className={styles.context}>
        {hasEstimate
          ? translate("review.result.estimate_context", { score })
          : translate("review.result.no_estimate_context")}
      </p>
      {summary.cefrLevel && <p className={`${styles.cefr} ${styles[`cefr${summary.cefrLevel}`]}`} data-testid="review-provisional-cefr">
        {translate("review.result.cefr", { level: summary.cefrLevel })}
      </p>}
      <div className={styles.evidence}>
        <div>
          <strong>{translate("review.result.method_title")}</strong>
          <p>{translate(`review.result.${methodKey}`)}</p>
        </div>
        <div>
          <strong>{translate("review.result.uncertainty_title")}</strong>
          <p>{translate("review.result.uncertainty_body")}</p>
        </div>
        <div>
          <strong>{translate("review.result.clarity_title")}</strong>
          <p>{speechClarity && hasEstimate
            ? translate("review.result.clarity_score", { score: formatDisplayedScore(speechClarity.score, locale) })
            : translate("review.result.clarity_unavailable")}</p>
          <p>{translate("review.result.clarity_limit")}</p>
        </div>
      </div>
      <p>{translate("review.result.method_detail")}</p>
      {summary.dimensions.length > 0 && hasEstimate && <>
        <h3>{translate("review.result.dimensions_title")}</h3>
        <ul className={styles.dimensions}>
          {summary.dimensions.map((item) => <li key={item.key}>
            <span>{item.key === "pronunciation_intelligibility"
              ? translate("review.result.clarity_title")
              : translate(`guide.dimension_${item.key}`)}</span>
            <strong>{formatDisplayedScore(item.score, locale)}/5</strong>
            <span>{translate(`review.result.${dimensionMethods[item.method] || "dimension_method_unknown"}`)}</span>
            <span>{translate("review.result.confidence", {
              value: translate(["low", "medium", "high"].includes(item.confidence)
                ? `review.result.confidence_${item.confidence}` : "review.result.confidence_unavailable"),
            })}</span>
          </li>)}
        </ul>
      </>}
      <Link to="/guide">{translate("review.result.guide_link")}</Link>
    </Disclosure>
  </Card>;
}
