import { useEffect, useMemo, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { Button } from "@/components/ui/Button";
import { apiClient } from "@/lib/api/client";
import type { RuntimeSettingsConnection } from "@/lib/api/types";
import { createTranslator } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { PRIMARY_TUTOR_ROUTE } from "@/lib/setup/primaryTutorRoute";
import { cloudRequest } from "@/components/setup/CloudSettingsPanel";
import type { UiLocale } from "@/lib/state/sessionDraft";

type Attempt = { attempt_id: string; authorization_url: string };

/** Browser login creates a key locally; complete its new connection with the
 * configured Tutor model before offering practice. No learner text is sent here. */
export function PrimaryTutorConnection({ locale, connections, onConnected }: {
  locale: UiLocale;
  connections: RuntimeSettingsConnection[];
  onConnected: (connectionId: string) => void;
}) {
  const translate = useMemo(() => createTranslator(locale), [locale]);
  const queryClient = useQueryClient();
  const [attempt, setAttempt] = useState<Attempt | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const previousIds = useRef<Set<string>>(new Set());
  const connectedCallback = useRef(onConnected);
  connectedCallback.current = onConnected;

  useEffect(() => {
    if (!attempt) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      let pending = false;
      try {
        const result = await cloudRequest<{ status: string; detail?: string }>(`/openrouter/attempts/${attempt.attempt_id}`);
        if (stopped) return;
        if (result.status === "waiting" || result.status === "processing") {
          pending = true;
          timer = setTimeout(() => void poll(), 1500);
          return;
        }
        if (result.status !== "connected") {
          setMessage(result.detail || translate("primary_setup.login_failed"));
          setAttempt(null);
          return;
        }
        setBusy(true);
        const settings = await apiClient.getRuntimeSettings();
        const created = settings.connections.find((item) =>
          item.provider_choice === PRIMARY_TUTOR_ROUTE.providerChoice &&
          !previousIds.current.has(item.connection_id) && !item.model);
        if (!created) throw new Error(translate("primary_setup.login_missing"));
        await apiClient.putRuntimeSettings({
          ui_locale: locale,
          whisper_model: settings.whisper_model,
          connection: {
            connection_id: created.connection_id,
            provider_choice: PRIMARY_TUTOR_ROUTE.providerChoice,
            label: created.label,
            model: PRIMARY_TUTOR_ROUTE.model,
            base_url: PRIMARY_TUTOR_ROUTE.baseUrl,
            api_key: "",
            openrouter_http_referer: created.openrouter_http_referer,
            openrouter_app_title: created.openrouter_app_title,
          },
        });
        await Promise.all([
          queryClient.invalidateQueries({ queryKey: ["runtime", "settings"] }),
          queryClient.invalidateQueries({ queryKey: queryKeys.runtime }),
          queryClient.invalidateQueries({ queryKey: queryKeys.readiness }),
          queryClient.invalidateQueries({ queryKey: queryKeys.diagnostics }),
        ]);
        connectedCallback.current(created.connection_id);
        setMessage(translate("primary_setup.connected"));
      } catch (error) {
        if (!stopped) setMessage(error instanceof Error ? error.message : translate("primary_setup.login_failed"));
      } finally {
        if (!stopped && !pending) { setBusy(false); setAttempt(null); }
      }
    };
    void poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [attempt, locale, queryClient, translate]);

  const start = async () => {
    previousIds.current = new Set(connections.map((item) => item.connection_id));
    setBusy(true);
    setMessage("");
    try {
      const result = await cloudRequest<Attempt>("/openrouter/sign-in", "POST");
      setAttempt(result);
      try {
        await cloudRequest(`/openrouter/attempts/${result.attempt_id}/open-browser`, "POST");
      } catch {
        // The link stays available if macOS could not open the browser.
        setMessage(translate("primary_setup.open_browser"));
      }
    } catch (error) {
      setMessage(error instanceof Error ? error.message : translate("primary_setup.login_failed"));
    } finally { setBusy(false); }
  };

  return <div style={{ display: "grid", gap: "0.75rem", justifyItems: "start" }}>
    <Button size="large" variant="primary" disabled={busy || Boolean(attempt)} onClick={() => void start()}
      data-testid="primary_setup.connect">{translate("primary_setup.connect")}</Button>
    {attempt ? <>
      <p role="status">{translate("primary_setup.waiting")}</p>
      <a href={attempt.authorization_url} target="_blank" rel="noopener noreferrer">{translate("primary_setup.open_browser")}</a>
      <Button variant="quiet" onClick={() => void cloudRequest("/openrouter/cancel", "POST").finally(() => setAttempt(null))}>
        {translate("primary_setup.cancel")}
      </Button>
    </> : null}
    {message ? <p role={attempt ? "status" : "alert"}>{message}</p> : null}
  </div>;
}
