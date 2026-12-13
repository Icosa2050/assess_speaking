import { useEffect, useRef, useState, type MouseEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { Button } from "@/components/ui/Button";
import controls from "@/components/ui/controls.module.css";
import { apiClient } from "@/lib/api/client";
import type { RuntimeConnectionDraft, RuntimeConnectionTestResponse } from "@/lib/api/types";
import { queryKeys } from "@/lib/query/queryClient";
import { readDesktopRuntimeBridge } from "@/lib/runtime/desktopBridge";
import { LM_STUDIO_DOWNLOAD_URL, OLLAMA_DOWNLOAD_URL, RECOMMENDED_LOCAL_TUTOR_MODEL } from "@/lib/setup/localTutor";

import styles from "./LocalTutorAppHelp.module.css";

type LocalTutorAppHelpProps = {
  translate: (key: string, vars?: Record<string, string | number>) => string;
  canPull?: boolean;
  pullAddress?: string;
  connectionDraft?: RuntimeConnectionDraft | null;
  onOllamaReady?: (models: string[], afterLaunch: boolean) => void;
};

const PROBE_DEBOUNCE_MS = 650;

const isProbeableOllamaUrl = (value: string): boolean => {
  try {
    const url = new URL(value);
    const rawAuthority = value.match(/^https?:\/\/([^/?#]+)/i)?.[1] ?? "";
    const explicitPort = /:(\d+)$/.exec(rawAuthority)?.[1];
    return (url.protocol === "http:" || url.protocol === "https:") && Boolean(url.hostname && explicitPort && Number(explicitPort) > 0)
      && !url.username && !url.password;
  } catch {
    return false;
  }
};

export const LocalTutorAppHelp = ({ translate, canPull = false, pullAddress = "", connectionDraft, onOllamaReady }: LocalTutorAppHelpProps) => {
  const queryClient = useQueryClient();
  const [pullStarting, setPullStarting] = useState(false);
  const [pullFailed, setPullFailed] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [launchFailed, setLaunchFailed] = useState(false);
  const [installed, setInstalled] = useState<boolean | null>(null);
  const [startDeadline, setStartDeadline] = useState<number | null>(null);
  const [startTimedOut, setStartTimedOut] = useState(false);
  const [downloadPageFailed, setDownloadPageFailed] = useState(false);
  const launchGeneration = useRef(0);
  const reportedProbe = useRef<{ url: string; data: RuntimeConnectionTestResponse } | null>(null);
  const ollamaDraft = connectionDraft?.provider_choice === "ollama_local" ? connectionDraft : null;
  const draftUrl = ollamaDraft?.base_url.trim() ?? "";
  const [probeUrl, setProbeUrl] = useState(draftUrl);
  useEffect(() => {
    if (draftUrl === probeUrl) return;
    void queryClient.cancelQueries({ queryKey: ["ollama-setup-probe", probeUrl], exact: true });
    const timer = window.setTimeout(() => setProbeUrl(draftUrl), PROBE_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [draftUrl, probeUrl, queryClient]);
  const probeSettled = Boolean(ollamaDraft && isProbeableOllamaUrl(draftUrl) && draftUrl === probeUrl);
  const probe = useQuery({
    queryKey: ["ollama-setup-probe", probeUrl],
    queryFn: ({ signal }) => apiClient.postRuntimeSettingsTestConnection({
      discover_only: true, connection: { ...ollamaDraft!, model: "" },
    }, { signal, timeoutMs: 5_000 }),
    enabled: probeSettled,
    retry: false,
    refetchInterval: startDeadline !== null
      ? Date.now() < startDeadline - 30_000 ? 1_000 : 4_000 : false,
  });
  const ollamaRunning = probeSettled && probe.isSuccess;
  const recommendedInstalled = ollamaRunning && probe.data?.discovered_models.includes(RECOMMENDED_LOCAL_TUTOR_MODEL);

  useEffect(() => {
    setInstalled(null);
    if (!ollamaDraft) {
      launchGeneration.current += 1;
      reportedProbe.current = null;
      setStartDeadline(null);
      setStartTimedOut(false);
      setLaunchFailed(false);
      setLaunching(false);
      return;
    }
    const bridge = readDesktopRuntimeBridge();
    if (!bridge.localProviderAppAvailable || !bridge.launchLocalProviderApp) {
      setInstalled(false);
      return;
    }
    let active = true;
    void bridge.localProviderAppAvailable("ollama")
      .then((available) => { if (active) setInstalled(available === true); })
      .catch(() => { if (active) setInstalled(false); });
    return () => { active = false; };
  }, [ollamaDraft?.provider_choice]);

  useEffect(() => {
    if (!ollamaRunning || !probe.data) return;
    if (reportedProbe.current?.url === probeUrl && reportedProbe.current.data === probe.data) return;
    reportedProbe.current = { url: probeUrl, data: probe.data };
    const afterLaunch = startDeadline !== null;
    setStartTimedOut(false);
    onOllamaReady?.(probe.data.discovered_models, afterLaunch);
    if (afterLaunch) {
      setStartDeadline(null);
      void queryClient.invalidateQueries({ queryKey: queryKeys.readiness });
    }
  }, [startDeadline, ollamaRunning, probe.data, probeUrl, onOllamaReady, queryClient]);

  useEffect(() => {
    if (startDeadline === null || ollamaRunning) return;
    const timer = window.setTimeout(() => {
      setStartTimedOut(true);
    }, Math.max(0, startDeadline - Date.now()));
    return () => window.clearTimeout(timer);
  }, [startDeadline, ollamaRunning]);

  const launch = async () => {
    const bridge = readDesktopRuntimeBridge();
    if (!bridge.launchLocalProviderApp) return;
    const generation = ++launchGeneration.current;
    const retryAfterTimeout = startTimedOut;
    setLaunching(true);
    setLaunchFailed(false);
    setStartTimedOut(false);
    try {
      await bridge.launchLocalProviderApp("ollama");
      if (generation !== launchGeneration.current) return;
      reportedProbe.current = null;
      setStartDeadline(Date.now() + 60_000);
      void probe.refetch();
    } catch {
      if (generation === launchGeneration.current) {
        setLaunchFailed(true);
        if (retryAfterTimeout) setStartTimedOut(true);
      }
    } finally {
      if (generation === launchGeneration.current) setLaunching(false);
    }
  };
  const pullQueryKey = ["ollama-model-pull", pullAddress];
  const pull = useQuery({
    queryKey: pullQueryKey,
    queryFn: () => apiClient.getOllamaModelPullStatus(),
    enabled: canPull,
    retry: false,
    refetchInterval: (query) => ["queued", "running"].includes(query.state.data?.download?.status || "") ? 2_000 : false,
  });
  const download = canPull ? pull.data?.download : null;
  const active = download?.status === "queued" || download?.status === "running";
  const progress = download?.progress == null ? null : Math.round(download.progress * 100);

  useEffect(() => {
    if (download?.status === "completed") {
      void queryClient.invalidateQueries({ queryKey: queryKeys.readiness });
      if (probeSettled) void queryClient.invalidateQueries({ queryKey: ["ollama-setup-probe", probeUrl], exact: true });
    }
  }, [download?.status, probeSettled, probeUrl, queryClient]);

  const start = async () => {
    if (!canPull || recommendedInstalled || (ollamaDraft && !ollamaRunning)) return;
    setPullStarting(true);
    setPullFailed(false);
    try {
      const response = await apiClient.postOllamaModelPull();
      await queryClient.cancelQueries({ queryKey: pullQueryKey });
      queryClient.setQueryData(pullQueryKey, response);
    } catch {
      setPullFailed(true);
    } finally {
      setPullStarting(false);
    }
  };

  const openDownload = (provider: "ollama" | "lmstudio", event: MouseEvent<HTMLAnchorElement>) => {
    const bridge = readDesktopRuntimeBridge();
    if (bridge.openLocalProviderDownload) {
      event.preventDefault();
      void bridge.openLocalProviderDownload(provider).then(() => setDownloadPageFailed(false)).catch(() => setDownloadPageFailed(true));
    }
  };
  const linkClass = [controls.button, controls.secondary, styles.link].join(" ");

  return (
    <div className={styles.help} data-testid="runtime_setup.tutor_app">
      {ollamaRunning ? <p role="status">{translate("first_run.ollama_running")}</p> : null}
      {startDeadline !== null && !startTimedOut && !ollamaRunning ? <p role="status">{translate("first_run.ollama_starting")}</p> : null}
      {startTimedOut ? <p role="status">{translate("first_run.ollama_start_timeout")}</p> : null}
      {launchFailed ? <p role="alert">{translate("first_run.provider_launch_failed")}</p> : null}
      {ollamaDraft && installed && !ollamaRunning && (startDeadline === null || startTimedOut) && probeSettled && !probe.isPending ? (
        <Button size="small" onClick={() => void launch()} disabled={launching}>{translate("first_run.start_ollama")}</Button>
      ) : null}
      {!ollamaRunning && startDeadline === null && (!ollamaDraft || (installed === false && probeSettled && !probe.isPending)) ? <div className={styles.links}>
        <a className={linkClass} href={OLLAMA_DOWNLOAD_URL} target="_blank" rel="noopener noreferrer" onClick={(event) => openDownload("ollama", event)}>
          {translate("first_run.tutor_app_get_ollama")}
        </a>
        <a className={linkClass} href={LM_STUDIO_DOWNLOAD_URL} target="_blank" rel="noopener noreferrer" onClick={(event) => openDownload("lmstudio", event)}>
          {translate("first_run.tutor_app_get_lmstudio")}
        </a>
      </div> : null}
      {recommendedInstalled ? <p role="status">{translate("first_run.tutor_app_model_installed", { model: RECOMMENDED_LOCAL_TUTOR_MODEL })}</p> : <p>{translate("first_run.tutor_app_pull_help", { model: RECOMMENDED_LOCAL_TUTOR_MODEL })}</p>}
      {!recommendedInstalled ? <Button size="small" onClick={() => void start()} disabled={!canPull || Boolean(ollamaDraft && !ollamaRunning) || pullStarting || active || pull.isPending || pull.isError}>
        {translate(download?.status === "failed" || pullFailed ? "first_run.tutor_app_pull_retry" : "first_run.tutor_app_pull_start")}
      </Button> : null}
      {!canPull && !recommendedInstalled ? <p role="status">{translate("first_run.tutor_app_save_first")}</p> : null}
      {!recommendedInstalled && active ? (
        <p role="status">{progress == null
          ? translate("first_run.tutor_app_pull_in_progress")
          : translate("first_run.tutor_app_pull_percent", { percent: progress })}</p>
      ) : null}
      {!recommendedInstalled && active && progress != null ? <progress value={progress} max={100} aria-label={translate("first_run.tutor_app_pull_progress_label")} /> : null}
      {!recommendedInstalled && download?.status === "completed" ? <p role="status">{translate("first_run.tutor_app_pull_ready")}</p> : null}
      {!recommendedInstalled && (download?.status === "failed" || pullFailed) ? <p role="alert">{translate("first_run.tutor_app_pull_failed")}</p> : null}
      {downloadPageFailed ? <p role="alert">{translate("first_run.provider_download_failed")}</p> : null}
      {canPull && !recommendedInstalled && pull.isError ? <p role="status">{translate("first_run.tutor_app_pull_unavailable")}</p> : null}
      {canPull && !recommendedInstalled && pull.isError ? <Button size="small" onClick={() => void pull.refetch()}>{translate("first_run.check_again")}</Button> : null}
    </div>
  );
};
