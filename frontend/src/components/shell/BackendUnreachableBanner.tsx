import { useCallback, useContext, useEffect, useRef, useState } from "react";
import { QueryClientContext } from "@tanstack/react-query";

import { Button } from "@/components/ui/Button";
import { StatusBanner } from "@/components/ui/StatusBanner";
import { apiClient } from "@/lib/api/client";
import { createTranslator } from "@/lib/i18n";
import type { UiLocale } from "@/lib/state/sessionDraft";

import styles from "./AppShell.module.css";

export const HELPER_PROBE_TIMEOUT_MS = 5_000;
export const HELPER_RECHECK_MS = 5_000;
const REACHABLE_PROBE_COOLDOWN_MS = 3_000;

// Only transport failures count: an HTTP error response means the helper answered.
// Fetch rejects with a TypeError whose wording differs per engine (WebKit, Chromium, Firefox, undici).
const FETCH_FAILURE_MESSAGE = /^(load failed|failed to fetch|fetch failed|networkerror)/i;

export const isHelperUnreachableError = (error: unknown): boolean => {
  if (typeof error !== "object" || error === null) return false;
  const { name, message } = error as { name?: unknown; message?: unknown };
  if (name === "AbortError" || name === "NetworkError" || name === "TimeoutError") return true;
  return error instanceof TypeError && typeof message === "string" && FETCH_FAILURE_MESSAGE.test(message);
};

const probeHelper = async (): Promise<boolean> => {
  try {
    await apiClient.getHealth({ timeoutMs: HELPER_PROBE_TIMEOUT_MS });
    return true;
  } catch (error) {
    return !isHelperUnreachableError(error);
  }
};

export function BackendUnreachableBanner({ locale }: { locale: UiLocale }) {
  const queryClient = useContext(QueryClientContext);
  const [unreachable, setUnreachable] = useState(false);
  const [checking, setChecking] = useState(false);
  const [retryFailed, setRetryFailed] = useState(false);
  const unreachableRef = useRef(false);
  const inFlightRef = useRef<Promise<boolean> | null>(null);
  const lastReachableAtRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  const probe = useCallback((): Promise<boolean> => {
    if (inFlightRef.current) return inFlightRef.current;
    const run = probeHelper().then((reachable) => {
      inFlightRef.current = null;
      if (!mountedRef.current) return reachable;
      const wasUnreachable = unreachableRef.current;
      unreachableRef.current = !reachable;
      setUnreachable(!reachable);
      if (reachable) {
        lastReachableAtRef.current = Date.now();
        setRetryFailed(false);
        // Pages that failed while the helper was down load their data again.
        if (wasUnreachable) void queryClient?.invalidateQueries();
      }
      return reachable;
    });
    inFlightRef.current = run;
    return run;
  }, [queryClient]);

  useEffect(() => {
    if (!queryClient) return;
    return queryClient.getQueryCache().subscribe((event) => {
      if (event.type !== "updated") return;
      const { action } = event;
      if (action.type !== "failed" && action.type !== "error") return;
      if (!isHelperUnreachableError(action.error)) return;
      if (!unreachableRef.current && Date.now() - lastReachableAtRef.current < REACHABLE_PROBE_COOLDOWN_MS) return;
      void probe();
    });
  }, [probe, queryClient]);

  useEffect(() => {
    if (!unreachable) return;
    const recheck = () => { void probe(); };
    const timer = window.setInterval(recheck, HELPER_RECHECK_MS);
    window.addEventListener("focus", recheck);
    window.addEventListener("online", recheck);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", recheck);
      window.removeEventListener("online", recheck);
    };
  }, [probe, unreachable]);

  if (!unreachable) return null;

  const translate = createTranslator(locale);
  const handleRetry = async () => {
    setChecking(true);
    const reachable = await probe();
    if (!mountedRef.current) return;
    setChecking(false);
    setRetryFailed(!reachable);
  };

  return (
    <div className={styles.helperBanner} data-testid="shell.helper_unreachable">
      <StatusBanner
        tone="error"
        urgent
        title={translate("shell.helper_unreachable_title")}
        action={(
          <Button onClick={handleRetry} loading={checking} loadingLabel={translate("shell.helper_checking")}>
            {translate("shell.helper_retry")}
          </Button>
        )}
      >
        <p>{translate("shell.helper_unreachable_body")}</p>
        {retryFailed ? <p>{translate("shell.helper_still_unreachable")}</p> : null}
      </StatusBanner>
    </div>
  );
}
