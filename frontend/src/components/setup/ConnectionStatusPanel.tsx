import { Link, useLocation, useNavigate } from "react-router-dom";

import type {
  DiagnosticItem,
  RuntimeResponse,
  RuntimeSettingsConnection,
} from "@/lib/api/types";
import { createTranslator } from "@/lib/i18n";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { useAppStore } from "@/lib/state/appStore";

type ConnectionStatusPanelProps = {
  busy?: boolean;
  discardFrom?: string;
  activeConnection?: RuntimeSettingsConnection | null;
  diagnostics: DiagnosticItem[];
  runtime?: RuntimeResponse;
  tutorReady?: boolean;
};

const sectionStyle = {
  display: "grid",
  gap: "0.875rem",
  padding: "1rem",
  border: "1px solid var(--color-border-decorative)",
  borderRadius: "8px",
  backgroundColor: "var(--color-surface)",
} as const;

const detailStyle = {
  margin: 0,
  lineHeight: 1.55,
  color: "var(--color-text-muted)",
} as const;

const statusColor = (status: string): string => {
  if (status === "ok") {
    return "var(--color-success)";
  }
  if (status === "warning" || status === "info") {
    return "var(--color-warning)";
  }
  return "var(--color-error)";
};

const findDiagnostic = (items: DiagnosticItem[], key: string): DiagnosticItem | undefined =>
  items.find((item) => item.key === key);

const renderDiagnosticText = (
  item: DiagnosticItem | undefined,
  translate: ReturnType<typeof createTranslator>,
): string | null => {
  if (!item) {
    return null;
  }

  return translate(item.detail_key, item.detail_args as Record<string, string | number>);
};

export const ConnectionStatusPanel = ({
  busy,
  discardFrom,
  activeConnection,
  diagnostics,
  runtime,
  tutorReady = false,
}: ConnectionStatusPanelProps) => {
  const { state } = useLocation();
  const navigate = useNavigate();
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const translate = createTranslator(locale);

  const runtimeItem = findDiagnostic(diagnostics, "runtime");
  const credentialsItem = findDiagnostic(diagnostics, "runtime_api_key");
  const signedIn = activeConnection?.provider_metadata.auth === "openrouter-pkce";
  const repairTarget = signedIn ? "#runtime-setup-cloud" : "#runtime-setup-connection";
  const repairState = { ...state, connectionId: activeConnection?.connection_id };
  const localHealthItem = findDiagnostic(diagnostics, "runtime_local_health");

  const providerLabel = translate("runtime_setup.provider_label");
  const modelLabel = translate("runtime_setup.model");
  const baseUrlLabel = translate("runtime_setup.base_url");

  const readinessText = tutorReady
    ? translate("runtime_setup.current_connection_ready")
    : runtime?.configured ? translate("tutor_access.choice_body")
      : renderDiagnosticText(runtimeItem, translate) ?? translate("home.runtime_setup_body");

  return (
    <section style={sectionStyle}>
      <p
        style={{
          margin: 0,
          fontWeight: 600,
          color: tutorReady ? "var(--color-success)" : "var(--color-warning)",
        }}
      >
        {readinessText}
      </p>

      {runtime?.configured ? (
        <dl
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
            gap: "0.875rem",
            margin: 0,
          }}
        >
          <div style={sectionStyle}>
            <dt style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>{providerLabel}</dt>
            <dd style={detailStyle}>
              {activeConnection?.provider_label || runtime?.provider || "-"}
            </dd>
          </div>
          <div style={sectionStyle}>
            <dt style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>{modelLabel}</dt>
            <dd style={detailStyle}>{activeConnection?.model || runtime?.model || "-"}</dd>
          </div>
          <div style={sectionStyle}>
            <dt style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>{baseUrlLabel}</dt>
            <dd style={detailStyle}>{activeConnection?.base_url || runtime?.base_url || "-"}</dd>
          </div>
        </dl>
      ) : null}

      {activeConnection?.secret_state === "present" ? (
        <p style={{ margin: 0, color: "var(--color-text-muted)", lineHeight: 1.55 }}>
          {translate("runtime_setup.secret_saved_state")}
        </p>
      ) : null}

      {activeConnection?.secret_state === "missing" ? (
        <p style={{ margin: 0, color: "var(--color-warning)", lineHeight: 1.55 }}>
          {translate("runtime_setup.secret_missing_state")}
        </p>
      ) : null}

      {activeConnection?.last_tested_at ? (
        <p style={{ margin: 0, color: "var(--color-text-muted)", lineHeight: 1.55 }}>
          {translate("settings.last_tested", { value: activeConnection.last_tested_at })}
        </p>
      ) : null}

      {credentialsItem ? (
        <p
          style={{
            margin: 0,
            color: statusColor(credentialsItem.status),
            lineHeight: 1.55,
          }}
        >
          {credentialsItem.status === "error" && activeConnection?.provider_key === "openrouter"
            ? <>{translate(signedIn ? "tutor_access.missing_key" : "tutor_access.missing_manual_key")}{" "}
                <Link to={repairTarget} state={repairState} aria-disabled={busy} onClick={async event => {
                  if (busy) { event.preventDefault(); return; }
                  if (!discardFrom) return;
                  event.preventDefault();
                  const link = event.currentTarget;
                  const accepted = await confirmLocalDraft(translate("tutor_access.switch_account", {
                    current: discardFrom, target: activeConnection.label,
                  }), link, {
                    cancel: translate("tutor_access.keep_editing"), accept: translate("tutor_access.discard_and_switch"),
                    restoreFocusOnAccept: false,
                  });
                  if (accepted && link.isConnected) navigate(repairTarget, { state: repairState });
                }}>{translate(signedIn ? "tutor_access.setup_feedback" : "tutor_access.manual_key_action")}</Link></>
            : renderDiagnosticText(credentialsItem, translate)}
        </p>
      ) : null}

      {localHealthItem ? (
        <p
          style={{
            margin: 0,
            color: statusColor(localHealthItem.status),
            lineHeight: 1.55,
          }}
        >
          {renderDiagnosticText(localHealthItem, translate)}
        </p>
      ) : null}
    </section>
  );
};
