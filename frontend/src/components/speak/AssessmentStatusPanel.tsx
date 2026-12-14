import { useEffect, useRef, useState } from "react";
import { AssessmentProgress } from "./AssessmentProgress";
import { Button } from "@/components/ui/Button";
import type { AssessmentStatusResponse } from "@/lib/api/types";
import styles from "./AssessmentStatusPanel.module.css";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

const cardStyle = {
  display: "grid",
  gap: "0.875rem",
  padding: "1.25rem",
  border: "1px solid var(--color-border-decorative)",
  borderRadius: "8px",
  backgroundColor: "var(--color-surface)",
  boxShadow: "0 18px 40px var(--color-shadow-ambient)",
} as const;

const fieldStyle = {
  display: "grid",
  gap: "0.375rem",
  color: "var(--color-text)",
  fontWeight: 600,
} as const;

const controlStyle = {
  minHeight: "44px",
  padding: "0.75rem 0.875rem",
  borderRadius: "8px",
  border: "1px solid var(--color-border-control)",
  backgroundColor: "var(--color-surface)",
  color: "var(--color-text)",
  font: "inherit",
} as const;

export const AssessmentStatusPanel = ({
  canCancel,
  contextDisabled,
  handoffHint,
  lifecycleState,
  notesValue,
  onCancel,
  onRetry,
  onLabelChange,
  onNotesChange,
  onSubmit,
  phaseMessage,
  runtimeDetail,
  statusMessage,
  submitDisabled,
  submitDisabledHelp,
  submitDescribedBy,
  translate,
  warningMessage,
  labelValue,
  assessmentStatus,
  uploadStartedAt,
  uploadUpdatedAt,
  uploading,
  uploaded,
  pollFailed,
  canRetry,
  retryDisabled,
  mediaMessage,
}: {
  canCancel: boolean;
  contextDisabled: boolean;
  /** Extra guidance for in-flight or stopped assessments; empty when the status line says it all. */
  handoffHint: string;
  labelValue: string;
  lifecycleState: string;
  notesValue: string;
  onCancel: () => void;
  onRetry: () => void;
  onLabelChange: (value: string) => void;
  onNotesChange: (value: string) => void;
  onSubmit: () => void;
  phaseMessage: string;
  runtimeDetail: string;
  statusMessage: string;
  submitDisabled: boolean;
  submitDisabledHelp: string | null;
  /** Element describing why Submit is disabled when no dedicated help is shown (the take status line). */
  submitDescribedBy?: string;
  translate: Translate;
  warningMessage: string | null;
  assessmentStatus?: AssessmentStatusResponse;
  uploadStartedAt: number | null;
  uploadUpdatedAt: number | null;
  uploading: boolean;
  uploaded: boolean;
  pollFailed: boolean;
  canRetry: boolean;
  retryDisabled: boolean;
  mediaMessage: string;
}) => {
  const actionRowRef = useRef<HTMLDivElement>(null);
  const [actionBelowViewport, setActionBelowViewport] = useState(false);

  useEffect(() => {
    const row = actionRowRef.current;
    if (!row) return;
    const updatePosition = () => {
      const bounds = row.getBoundingClientRect();
      setActionBelowViewport(window.scrollY < 32 && bounds.top >= 0 && bounds.bottom > window.innerHeight);
    };
    const observer = typeof IntersectionObserver === "undefined" ? null
      : new IntersectionObserver(updatePosition, { threshold: [0, 1] });
    observer?.observe(row);
    window.addEventListener("scroll", updatePosition, { passive: true });
    window.addEventListener("resize", updatePosition);
    updatePosition();
    return () => {
      observer?.disconnect();
      window.removeEventListener("scroll", updatePosition);
      window.removeEventListener("resize", updatePosition);
    };
  }, []);

  const contextFields = (
    <>
      <label htmlFor="speak-label" style={fieldStyle}>
        <span>{translate("speak.label")}</span>
        <input
          id="speak-label"
          type="text"
          value={labelValue}
          maxLength={500}
          disabled={contextDisabled}
          onChange={(event) => onLabelChange(event.currentTarget.value)}
          style={controlStyle}
          data-testid="speak.label"
          data-semantic-id="speak.label"
        />
      </label>
      <label htmlFor="speak-notes" style={fieldStyle}>
        <span>{translate("speak.notes")}</span>
        <textarea
          id="speak-notes"
          value={notesValue}
          maxLength={12000}
          disabled={contextDisabled}
          onChange={(event) => onNotesChange(event.currentTarget.value)}
          style={{
            ...controlStyle,
            minHeight: "132px",
            resize: "vertical",
          }}
          data-testid="speak.notes"
          data-semantic-id="speak.notes"
        />
      </label>
    </>
  );

  return (
    <section
      style={cardStyle}
      data-testid="speak.status_panel"
      data-semantic-id="speak.status_panel"
      data-assessment-state={lifecycleState}
    >
    <h2
      style={{
        margin: 0,
        fontSize: "1.35rem",
        color: "var(--color-text)",
      }}
    >
      {translate("speak.assessment_title")}
    </h2>
    <p
      style={{
        margin: 0,
        color: "var(--color-text-muted)",
      }}
    >
      {translate("speak.assessment_caption")}
    </p>
    {warningMessage ? (
      <p
        style={{
          margin: 0,
          color: "var(--color-warning)",
          lineHeight: 1.55,
        }}
        data-testid="speak.openrouter_key_warning"
        data-semantic-id="speak.openrouter_key_warning"
      >
        {warningMessage}
      </p>
    ) : null}
    <details
      data-testid="speak.optional_context"
      data-semantic-id="speak.optional_context"
      style={{ display: "grid", gap: "0.75rem" }}
    >
      <summary style={{ cursor: "pointer", fontWeight: 700, color: "var(--color-text)" }}>
        {translate("speak.optional_context_summary")}
      </summary>
      <div style={{ display: "grid", gap: "0.875rem", paddingTop: "0.75rem" }}>
        {contextFields}
        <p
          style={{
            margin: 0,
            color: "var(--color-text-muted)",
            fontSize: "0.84rem",
            lineHeight: 1.45,
          }}
          data-testid="speak.runtime_detail"
          data-semantic-id="speak.runtime_detail"
        >
          {runtimeDetail}
        </p>
      </div>
    </details>
    <div
      style={{
        display: "grid",
        gap: "0.5rem",
      }}
    >
      <p
        role={uploading ? undefined : "status"}
        aria-live={uploading ? "off" : "polite"}
        aria-atomic="true"
        data-testid="speak.assessment_status"
        style={{
          margin: 0,
          color:
            lifecycleState === "failed"
              ? "var(--color-error)"
              : lifecycleState === "cancelled"
                ? "var(--color-warning)"
                : lifecycleState === "completed"
                  ? "var(--color-success)"
                  : "var(--color-text-muted)",
          lineHeight: 1.55,
        }}
      >
        {statusMessage}
      </p>
      {handoffHint ? <p
        style={{
          margin: 0,
          color: "var(--color-text-muted)",
          lineHeight: 1.55,
          fontWeight: 600,
        }}
        data-testid="speak.handoff_hint"
        data-semantic-id="speak.handoff_hint"
      >
        {handoffHint}
      </p> : null}
      {phaseMessage ? (
        <p
          style={{
            margin: 0,
            color: "var(--color-text-muted)",
            lineHeight: 1.55,
          }}
        >
          {phaseMessage}
        </p>
      ) : null}
      <AssessmentProgress status={assessmentStatus} uploadStartedAt={uploadStartedAt} uploadUpdatedAt={uploadUpdatedAt}
        uploading={uploading} uploaded={uploaded} pollFailed={pollFailed} translate={translate} />
      {mediaMessage && <p style={{ margin: 0, color: "var(--color-text-muted)" }} data-testid="speak.media_state">{mediaMessage}</p>}
    </div>
    {submitDisabledHelp ? (
      <p
        id="speak-submit-help"
        style={{
          margin: 0,
          color: "var(--color-text-muted)",
          fontSize: "0.92rem",
          lineHeight: 1.5,
        }}
        data-testid="speak.submit_disabled_help"
        data-semantic-id="speak.submit_disabled_help"
      >
        {submitDisabledHelp}
      </p>
    ) : null}
    <div
      ref={actionRowRef}
      className={styles.actionRow}
      style={{
        display: "flex",
        flexWrap: "wrap",
        gap: "0.75rem",
      }}
    >
      {!canRetry && <Button
        type="button"
        onClick={onSubmit}
        disabled={submitDisabled}
        className={submitDisabled ? undefined : `${styles.readyAction} ${actionBelowViewport ? styles.dockedAction : ""}`}
        aria-describedby={submitDisabledHelp ? "speak-submit-help" : submitDisabled ? submitDescribedBy : undefined}
        variant="primary"
        data-testid="speak.submit"
        data-semantic-id="speak.submit"
      >
        {translate("speak.submit")}
      </Button>}
      {canCancel ? (
        <Button
          type="button"
          onClick={onCancel}
          variant="secondary"
          data-testid="speak.cancel_assessment"
          data-semantic-id="speak.cancel_assessment"
        >
          {translate("speak.cancel_assessment")}
        </Button>
      ) : null}
      {canRetry && <Button type="button" variant="primary" disabled={retryDisabled} onClick={onRetry}
        className={retryDisabled ? undefined : `${styles.readyAction} ${actionBelowViewport ? styles.dockedAction : ""}`}
        data-testid="speak.retry_assessment" data-semantic-id="speak.retry_assessment">
        {translate("speak.wait_retry")}
      </Button>}
    </div>
    </section>
  );
};
