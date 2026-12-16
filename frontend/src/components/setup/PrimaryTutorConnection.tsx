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
type RetryConnection = { id: string };

/** Browser login creates a key locally; complete its new connection with the
 * configured Tutor model before offering practice. No learner text is sent here. */
export function PrimaryTutorConnection({ locale, onConnected, onWorkingChange, startSignal = 0 }: {
  locale: UiLocale;
  onConnected: (connectionId: string) => void;
  onWorkingChange?: (working: boolean) => void;
  startSignal?: number;
}) {
  const translate = useMemo(() => createTranslator(locale), [locale]);
  const queryClient = useQueryClient();
  const [attempt, setAttempt] = useState<Attempt | null>(null);
  const [retryConnection, setRetryConnection] = useState<RetryConnection | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const operation = useRef(0);
  const mounted = useRef(false);
  const attemptId = useRef<string | null>(null);
  const connectedCallback = useRef(onConnected);
  const lastStartSignal = useRef(startSignal);
  connectedCallback.current = onConnected;
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      operation.current += 1;
      if (attemptId.current) void cloudRequest(`/openrouter/attempts/${attemptId.current}/cancel`, "POST").catch(() => undefined);
      onWorkingChange?.(false);
    };
  }, []);
  useEffect(() => { onWorkingChange?.(busy || Boolean(attempt)); }, [busy, attempt, onWorkingChange]);

  const configureConnection = useCallback(async (connectionId: string, current: () => boolean) => {
    let route: { model: string; mode: "free" };
    try {
      route = await cloudRequest('/openrouter/free-tutor-route');
    } catch (error) {
      if (current()) setRetryConnection({ id: connectionId });
      throw error;
    }
    if (!current()) return;
    if (route.model !== PRIMARY_TUTOR_ROUTE.model || route.mode !== 'free') {
      throw new Error(translate('primary_setup.free_unavailable'));
    }
    setRetryConnection({ id: connectionId });
    const settings = await apiClient.getRuntimeSettings();
    if (!current()) return;
    const created = settings.connections.find((item) => item.connection_id === connectionId &&
      item.provider_choice === PRIMARY_TUTOR_ROUTE.providerChoice);
    if (!created || (created.model && created.model !== route.model) ||
        (created.model && settings.active_connection_id !== connectionId)) {
      setRetryConnection(null);
      throw new Error(translate("primary_setup.login_missing"));
    }
    if (!created.model) {
      await apiClient.putRuntimeSettings({
        ui_locale: locale,
        whisper_model: settings.whisper_model,
        connection: {
          connection_id: created.connection_id,
          provider_choice: PRIMARY_TUTOR_ROUTE.providerChoice,
          label: created.label,
          model: route.model,
          base_url: PRIMARY_TUTOR_ROUTE.baseUrl,
          api_key: "",
          openrouter_http_referer: created.openrouter_http_referer,
          openrouter_app_title: created.openrouter_app_title,
        },
      });
    }
    if (!current()) return;
    const cloud = await cloudRequest<{ settings: CloudSettings }>();
    if (!current()) return;
    await cloudRequest("", "PUT", { ...cloud.settings,
      openrouter_modes: { ...cloud.settings.openrouter_modes, [created.connection_id]: 'free' },
      paid_fallback_enabled: false,
      fallback_connection_id: '',
    });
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
        if (current() && !pending) { attemptId.current = null; setBusy(false); setAttempt(null); }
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
      // Check the Tutor gate and current free pricing before opening account sign-in.
      await cloudRequest('/openrouter/free-tutor-route');
      const result = await cloudRequest<Attempt>("/openrouter/sign-in", "POST");
      if (!mounted.current || operation.current !== generation) {
        void cloudRequest(`/openrouter/attempts/${result.attempt_id}/cancel`, "POST").catch(() => undefined);
        return;
      }
      attemptId.current = result.attempt_id;
      setAttempt(result);
      try {
        await cloudRequest(`/openrouter/attempts/${result.attempt_id}/open-browser`, "POST");
      } catch {
        // The link stays available if macOS could not open the browser.
        if (mounted.current && operation.current === generation) setMessage(translate("primary_setup.open_browser"));
      }
    } catch (error) {
      if (mounted.current && operation.current === generation) {
        setMessage(error instanceof Error ? error.message : translate("primary_setup.login_failed"));
      }
    } finally { if (mounted.current && operation.current === generation) setBusy(false); }
  };

  useEffect(() => {
    if (startSignal <= lastStartSignal.current) return;
    lastStartSignal.current = startSignal;
    void start();
  }, [startSignal]);

  const cancel = async () => {
    const generation = ++operation.current;
    const cancellingId = attemptId.current;
    attemptId.current = null;
    setAttempt(null);
    setRetryConnection(null);
    setBusy(true);
    setMessage("");
    try {
      if (cancellingId) await cloudRequest(`/openrouter/attempts/${cancellingId}/cancel`, "POST");
    } catch (error) {
      if (mounted.current && operation.current === generation) setMessage(error instanceof Error ? error.message : translate("primary_setup.login_failed"));
    } finally { if (mounted.current && operation.current === generation) setBusy(false); }
  };

  const retrySetup = async () => {
    if (!retryConnection || attempt) return;
    const generation = ++operation.current;
    setBusy(true);
    setMessage("");
    try {
      await configureConnection(retryConnection.id, () => mounted.current && operation.current === generation);
    } catch (error) {
      if (mounted.current && operation.current === generation) setMessage(error instanceof Error ? error.message : translate("primary_setup.retry_configuration_failed"));
    } finally { if (mounted.current && operation.current === generation) setBusy(false); }
  };

  return <div style={{ display: "grid", gap: "0.75rem", justifyItems: "start" }}>
    {retryConnection ? <Button size="large" variant="secondary" disabled={busy || Boolean(attempt)} onClick={() => void retrySetup()}
      data-testid="primary_setup.retry_configuration">{translate("primary_setup.retry_configuration")}</Button> : null}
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
