import { useCallback, useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useLocation, useNavigate } from "react-router-dom";

import { Button } from "@/components/ui/Button";
import controls from "@/components/ui/controls.module.css";
import type { SetupReadinessRow } from "@/lib/setup/readiness";
import { queryKeys } from "@/lib/query/queryClient";
import { readDesktopRuntimeBridge } from "@/lib/runtime/desktopBridge";
import { LM_STUDIO_DOWNLOAD_URL, OLLAMA_DOWNLOAD_URL } from "@/lib/setup/localTutor";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

export const LocalProviderRecovery = ({ row, translate, onNavigateToSetup, navigationDisabled = false }: {
  row: SetupReadinessRow;
  translate: Translate;
  onNavigateToSetup?: (target: string) => void;
  navigationDisabled?: boolean;
}) => {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const location = useLocation();
  const navigateToSetup = (target: string) => onNavigateToSetup ? onNavigateToSetup(target) : navigate(target, { state: location.state });
  const element = useRef<HTMLDivElement>(null);
  const rechecks = useRef(0);
  const [visible, setVisible] = useState(true);
  const [installed, setInstalled] = useState<boolean | null>(null);
  const [launchFailed, setLaunchFailed] = useState(false);
  const [downloadFailed, setDownloadFailed] = useState(false);
  const provider = row.localProvider;
  const unavailable = row.reason?.startsWith("local_service_") && row.status !== "ready";
  const refresh = useCallback(() => {
    const bridge = readDesktopRuntimeBridge();
    if (provider && bridge.localProviderAppAvailable && bridge.launchLocalProviderApp) {
      void bridge.localProviderAppAvailable(provider).then((value) => setInstalled(value === true)).catch(() => setInstalled(false));
    }
    void queryClient.refetchQueries({ queryKey: queryKeys.readiness, type: "active" });
  }, [provider, queryClient]);

  useEffect(() => {
    if (!provider || !unavailable) return;
    const bridge = readDesktopRuntimeBridge();
    let active = true;
    if (!bridge.localProviderAppAvailable || !bridge.launchLocalProviderApp) {
      setInstalled(false);
      return;
    }
    void bridge.localProviderAppAvailable(provider).then((value) => {
      if (active) setInstalled(value === true);
    }).catch(() => { if (active) setInstalled(false); });
    return () => { active = false; };
  }, [provider, unavailable]);

  useEffect(() => {
    if (!unavailable || !element.current || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    observer.observe(element.current);
    return () => observer.disconnect();
  }, [unavailable]);

  useEffect(() => {
    if (!unavailable || !visible || rechecks.current >= 10) return;
    const timer = window.setInterval(() => {
      if (rechecks.current >= 10) { window.clearInterval(timer); return; }
      if (document.hidden || queryClient.isFetching({ queryKey: queryKeys.readiness })) return;
      if (++rechecks.current >= 10) window.clearInterval(timer);
      refresh();
    }, 6_000);
    return () => window.clearInterval(timer);
  }, [queryClient, refresh, unavailable, visible]);

  if (!provider || row.status === "ready") return null;
  const launch = async () => {
    const bridge = readDesktopRuntimeBridge();
    try {
      if (!bridge.launchLocalProviderApp) return;
      await bridge.launchLocalProviderApp(provider);
      setLaunchFailed(false);
      refresh();
    } catch {
      setLaunchFailed(true);
    }
  };
  const getApp = () => {
    const bridge = readDesktopRuntimeBridge();
    if (bridge.openLocalProviderDownload) {
      void bridge.openLocalProviderDownload(provider).then(() => setDownloadFailed(false)).catch(() => setDownloadFailed(true));
    }
  };
  const getLabel = translate(provider === "ollama" ? "first_run.tutor_app_get_ollama" : "first_run.tutor_app_get_lmstudio");
  const linkClass = [controls.button, controls.primary, controls.small].join(" ");
  return (
    <div ref={element} style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem", alignItems: "center" }} data-testid="local-provider-recovery">
      {unavailable && installed === false && readDesktopRuntimeBridge().localProviderAppAvailable ? (
        <p role="status" style={{ flexBasis: "100%", margin: 0 }}>{translate(provider === "ollama" ? "first_run.ollama_not_installed" : "first_run.lmstudio_not_installed")}</p>
      ) : null}
      {unavailable && installed && ["local_service_not_running", "local_service_unreachable"].includes(row.reason || "") ? (
        <Button size="small" variant="primary" onClick={() => void launch()}>{translate(provider === "ollama" ? "first_run.start_ollama" : "first_run.start_lmstudio")}</Button>
      ) : null}
      {unavailable && installed === false ? (
        readDesktopRuntimeBridge().openLocalProviderDownload
          ? <Button size="small" variant="primary" onClick={getApp}>{getLabel}</Button>
          : <a className={linkClass} href={provider === "ollama" ? OLLAMA_DOWNLOAD_URL : LM_STUDIO_DOWNLOAD_URL} target="_blank" rel="noopener noreferrer">{getLabel}</a>
      ) : null}
      <Button size="small" onClick={refresh}>{translate("first_run.check_again")}</Button>
      {["model_not_selected", "model_unavailable"].includes(row.reason || "") ? (
        <Button size="small" disabled={navigationDisabled} onClick={() => navigateToSetup("/runtime-setup#runtime-setup-model")}>{translate("first_run.choose_model")}</Button>
      ) : null}
      <Button size="small" variant="quiet" disabled={navigationDisabled} onClick={() => navigateToSetup("/runtime-setup#runtime-setup-connection")}>{translate("first_run.choose_another_provider")}</Button>
      {launchFailed ? <span role="status">{translate("first_run.provider_launch_failed")}</span> : null}
      {downloadFailed ? <span role="status">{translate("first_run.provider_download_failed")}</span> : null}
    </div>
  );
};
