import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { Button } from "@/components/ui/Button";
import { apiClient } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { PRIMARY_TUTOR_ROUTE } from "@/lib/setup/primaryTutorRoute";
import { cloudRequest, type CloudSettings } from "@/components/setup/CloudSettingsPanel";
import type { UiLocale } from "@/lib/state/sessionDraft";

type Attempt = { attempt_id: string; authorization_url: string };
type RetryConnection = { id: string; step: "limit" | "configuration" };

/** Browser login creates a key locally; complete its new connection with the
 * configured Tutor model before offering practice. No learner text is sent here. */
export function PrimaryTutorConnection({ locale, onConnected }: {
  locale: UiLocale;
  onConnected: (connectionId: string) => void;
}) {
  const translate = useMemo(() => createTranslator(locale), [locale]);
  const queryClient = useQueryClient();
  const [attempt, setAttempt] = useState<Attempt | null>(null);
  const [retryConnection, setRetryConnection] = useState<RetryConnection | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const operation = useRef(0);
  const mounted = useRef(false);
  const connectedCallback = useRef(onConnected);
  connectedCallback.current = onConnected;
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; operation.current += 1; };
  }, []);

  const configureConnection = useCallback(async (connectionId: string, current: () => boolean) => {
    let limit: { status: "ready" | "limit_required" | "limit_exhausted" | "reconnect" };
    try {
      limit = await cloudRequest(`/openrouter/connections/${connectionId}/paid-readiness`);
    } catch (error) {
      if (current()) setRetryConnection({ id: connectionId, step: "limit" });
      throw error;
    }
    if (!current()) return;
    if (limit.status !== "ready") {
      setRetryConnection(limit.status === "reconnect" ? null : { id: connectionId, step: "limit" });
      setMessage(translate(`primary_setup.${limit.status}`));
      return;
    }
    setRetryConnection({ id: connectionId, step: "configuration" });
    const settings = await apiClient.getRuntimeSettings();
    if (!current()) return;
    const created = settings.connections.find((item) => item.connection_id === connectionId &&
      item.provider_choice === PRIMARY_TUTOR_ROUTE.providerChoice);
    if (!created || (created.model && created.model !== PRIMARY_TUTOR_ROUTE.model) ||
        (created.model && settings.active_connection_id !== connectionId)) {
      setRetryConnection(null);
      throw new Error(translate("primary_setup.login_missing"));
    }
    const cloud = await cloudRequest<{ settings: CloudSettings }>();
    if (!current()) return;
    await cloudRequest("", "PUT", { ...cloud.settings,
      openrouter_modes: { ...cloud.settings.openrouter_modes, [created.connection_id]: PRIMARY_TUTOR_ROUTE.accessMode },
    });
    if (!current()) return;
    if (!created.model) {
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
    }
    if (!current()) return;
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ["runtime", "settings"] }),
      queryClient.invalidateQueries({ queryKey: ["runtime", "cloud"] }),
      queryClient.invalidateQueries({ queryKey: queryKeys.runtime }),
      queryClient.invalidateQueries({ queryKey: queryKeys.readiness }),
      queryClient.invalidateQueries({ queryKey: queryKeys.diagnostics }),
    ]);
    if (!current()) return;
    connectedCallback.current(created.connection_id);
    setRetryConnection(null);
    setMessage(translate("primary_setup.connected"));
  }, [locale, queryClient, translate]);

  useEffect(() => {
    if (!attempt) return;
    const generation = operation.current;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const current = () => mounted.current && !stopped && operation.current === generation;
    const poll = async () => {
      let pending = false;
      try {
        const result = await cloudRequest<{ status: string; detail?: string; connection_id?: string }>(`/openrouter/attempts/${attempt.attempt_id}`);
        if (!current()) return;
        if (result.status === "waiting" || result.status === "processing") {
          pending = true;
          timer = setTimeout(() => void poll(), 1500);
          return;
        }
        if (result.status !== "connected") {
          setMessage(result.detail || translate("primary_setup.login_failed"));
          return;
        }
        setBusy(true);
        if (!result.connection_id) throw new Error(translate("primary_setup.login_missing"));
        await configureConnection(result.connection_id, current);
      } catch (error) {
        if (current()) setMessage(error instanceof Error ? error.message : translate("primary_setup.login_failed"));
      } finally {
        if (current() && !pending) { setBusy(false); setAttempt(null); }
      }
    };
    void poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [attempt, configureConnection, translate]);

  const start = async () => {
    const generation = ++operation.current;
    setBusy(true);
    setMessage("");
    try {
      const result = await cloudRequest<Attempt>("/openrouter/sign-in", "POST");
      if (!mounted.current || operation.current !== generation) return;
      setAttempt(result);
      try {
        await cloudRequest(`/openrouter/attempts/${result.attempt_id}/open-browser`, "POST");
      } catch {
        // The link stays available if macOS could not open the browser.
        if (mounted.current && operation.current === generation) setMessage(translate("primary_setup.open_browser"));
      }
    } catch (error) {
      if (mounted.current && operation.current === generation) setMessage(error instanceof Error ? error.message : translate("primary_setup.login_failed"));
    } finally { if (mounted.current && operation.current === generation) setBusy(false); }
  };

  const cancel = async () => {
    const generation = ++operation.current;
    setAttempt(null);
    setRetryConnection(null);
    setBusy(true);
    setMessage("");
    try {
      await cloudRequest("/openrouter/cancel", "POST");
    } catch (error) {
      if (mounted.current && operation.current === generation) setMessage(error instanceof Error ? error.message : translate("primary_setup.login_failed"));
    } finally { if (mounted.current && operation.current === generation) setBusy(false); }
  };

  const retrySetup = async () => {
    if (!retryConnection) return;
    const generation = ++operation.current;
    setBusy(true);
    setMessage("");
    try {
      await configureConnection(retryConnection.id, () => mounted.current && operation.current === generation);
    } catch (error) {
      if (mounted.current && operation.current === generation) setMessage(error instanceof Error ? error.message : translate(retryConnection.step === "limit"
        ? "primary_setup.limit_check_failed" : "primary_setup.retry_configuration_failed"));
    } finally { if (mounted.current && operation.current === generation) setBusy(false); }
  };

  return <div style={{ display: "grid", gap: "0.75rem", justifyItems: "start" }}>
    {retryConnection ? <>
      {retryConnection.step === "limit" ? <a href="https://openrouter.ai/settings/keys" target="_blank" rel="noopener noreferrer">
        {translate("primary_setup.open_key_settings")}
      </a> : null}
      <Button size="large" variant="primary" disabled={busy} onClick={() => void retrySetup()}
        data-testid="primary_setup.check_limit">{translate(retryConnection.step === "limit"
          ? "primary_setup.check_limit" : "primary_setup.retry_configuration")}</Button>
    </> : <Button size="large" variant="primary" disabled={busy || Boolean(attempt)} onClick={() => void start()}
      data-testid="primary_setup.connect">{translate("primary_setup.connect")}</Button>}
    {attempt ? <>
      <p role="status">{translate("primary_setup.waiting")}</p>
      <a href={attempt.authorization_url} target="_blank" rel="noopener noreferrer">{translate("primary_setup.open_browser")}</a>
      <Button variant="quiet" onClick={() => void cancel()}>
        {translate("primary_setup.cancel")}
      </Button>
    </> : null}
    {message ? <p role={attempt ? "status" : "alert"}>{message}</p> : null}
  </div>;
}
