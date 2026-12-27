import type {
  SetupReadinessKey,
  SetupReadinessRow as SetupReadinessRowModel,
  SetupReadinessStatus,
} from "@/lib/setup/readiness";
import { resolveSetupReadinessAction } from "@/lib/setup/readiness";
import { readinessRowDetail } from "@/lib/setup/readiness";
import { LocalProviderRecovery } from "./LocalProviderRecovery";
import { Button } from "@/components/ui/Button";

import styles from "./SetupReadinessPanel.module.css";

type ReadinessRowProps = {
  row: SetupReadinessRowModel;
  translate: (key: string, vars?: Record<string, string | number>) => string;
  onAction: (key: SetupReadinessKey) => void;
};

const statusLabelKey = (status: SetupReadinessStatus): string =>
  `runtime_setup.setup_guide_status_${status}`;

const statusClass = (status: SetupReadinessStatus): string => {
  switch (status) {
    case "ready":
      return styles.statusReady;
    case "unavailable":
      return styles.statusUnavailable;
    case "loading":
      return styles.statusLoading;
    case "setup":
      return styles.statusSetup;
  }
};

/**
 * A row only offers an action that fixes it. Ready checks and checks whose only
 * remedy is a re-check get none: the single "Check again" at the top covers them.
 * The practice-run row is the next step, so it appears once it is possible.
 */
export const readinessRowHasAction = (row: SetupReadinessRowModel): boolean => {
  if (row.key === "sample_check") return row.status === "ready" && !row.disabled;
  if (row.status === "ready") return false;
  if (row.localProvider) return false;
  return resolveSetupReadinessAction(row.key).kind !== "refresh";
};

export const ReadinessRow = ({
  row,
  translate,
  onAction,
}: ReadinessRowProps) => (
  <li
    className={styles.row}
    data-testid={`runtime_setup.setup_guide.${row.key}`}
    data-semantic-id={`runtime_setup.setup_guide.${row.key}`}
    data-status={row.status}
  >
    <div className={`${styles.statusDot} ${statusClass(row.status)}`} />
    <div className={styles.rowText}>
      <div className={styles.rowHeader}>
        <h3 className={styles.rowTitle}>{translate(row.titleKey)}</h3>
        <span className={styles.statusLabel}>
          {row.blocking === false && row.status !== "ready" ? `${translate("first_run.readiness_optional")} · ` : ""}
          {translate(statusLabelKey(row.status))}
        </span>
      </div>
      <p className={styles.rowDetail}>{readinessRowDetail(row, translate)}</p>
      {row.rescueKey ? (
        <p className={styles.rowRescue}>
          {translate(row.rescueKey)}{row.reason === "test_failed" ? ` → ${translate("runtime_setup.save_connection")}` : ""}
        </p>
      ) : null}
      {row.localProvider ? <LocalProviderRecovery row={row} translate={translate} /> : null}
    </div>
    {readinessRowHasAction(row) ? (
      <Button
        type="button"
        className={styles.rowAction}
        disabled={row.disabled}
        onClick={() => onAction(row.key)}
        data-testid={`runtime_setup.setup_guide.${row.key}.action`}
        data-semantic-id={`runtime_setup.setup_guide.${row.key}.action`}
      >
        {translate(row.actionKey)}
      </Button>
    ) : null}
  </li>
);
