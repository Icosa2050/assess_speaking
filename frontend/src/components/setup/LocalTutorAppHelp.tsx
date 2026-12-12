import { useEffect, useState, type MouseEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { Button } from "@/components/ui/Button";
import controls from "@/components/ui/controls.module.css";
import { apiClient } from "@/lib/api/client";
import { queryKeys } from "@/lib/query/queryClient";
import { readDesktopRuntimeBridge } from "@/lib/runtime/desktopBridge";
import { LM_STUDIO_DOWNLOAD_URL, OLLAMA_DOWNLOAD_URL, RECOMMENDED_LOCAL_TUTOR_MODEL } from "@/lib/setup/localTutor";

import styles from "./LocalTutorAppHelp.module.css";

type LocalTutorAppHelpProps = {
  translate: (key: string, vars?: Record<string, string | number>) => string;
  canPull?: boolean;
  pullAddress?: string;
};

export const LocalTutorAppHelp = ({ translate, canPull = false, pullAddress = "" }: LocalTutorAppHelpProps) => {
  const queryClient = useQueryClient();
  const [starting, setStarting] = useState(false);
  const [startFailed, setStartFailed] = useState(false);
  const [downloadPageFailed, setDownloadPageFailed] = useState(false);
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
    }
  }, [download?.status, queryClient]);

  const start = async () => {
    if (!canPull) return;
    setStarting(true);
    setStartFailed(false);
    try {
      const response = await apiClient.postOllamaModelPull();
      await queryClient.cancelQueries({ queryKey: pullQueryKey });
      queryClient.setQueryData(pullQueryKey, response);
    } catch {
      setStartFailed(true);
    } finally {
      setStarting(false);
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
      <div className={styles.links}>
        <a className={linkClass} href={OLLAMA_DOWNLOAD_URL} target="_blank" rel="noopener noreferrer" onClick={(event) => openDownload("ollama", event)}>
          {translate("first_run.tutor_app_get_ollama")}
        </a>
        <a className={linkClass} href={LM_STUDIO_DOWNLOAD_URL} target="_blank" rel="noopener noreferrer" onClick={(event) => openDownload("lmstudio", event)}>
          {translate("first_run.tutor_app_get_lmstudio")}
        </a>
      </div>
      <p>{translate("first_run.tutor_app_pull_help", { model: RECOMMENDED_LOCAL_TUTOR_MODEL })}</p>
      <Button size="small" onClick={() => void start()} disabled={!canPull || starting || active || pull.isPending || pull.isError}>
        {translate(download?.status === "failed" || startFailed ? "first_run.tutor_app_pull_retry" : "first_run.tutor_app_pull_start")}
      </Button>
      {!canPull ? <p role="status">{translate("first_run.tutor_app_save_first")}</p> : null}
      {active ? (
        <p role="status">{progress == null
          ? translate("first_run.tutor_app_pull_in_progress")
          : translate("first_run.tutor_app_pull_percent", { percent: progress })}</p>
      ) : null}
      {active && progress != null ? <progress value={progress} max={100} aria-label={translate("first_run.tutor_app_pull_progress_label")} /> : null}
      {download?.status === "completed" ? <p role="status">{translate("first_run.tutor_app_pull_ready")}</p> : null}
      {download?.status === "failed" || startFailed ? <p role="alert">{translate("first_run.tutor_app_pull_failed")}</p> : null}
      {downloadPageFailed ? <p role="alert">{translate("first_run.provider_download_failed")}</p> : null}
      {canPull && pull.isError ? <p role="status">{translate("first_run.tutor_app_pull_unavailable")}</p> : null}
      {canPull && pull.isError ? <Button size="small" onClick={() => void pull.refetch()}>{translate("first_run.check_again")}</Button> : null}
    </div>
  );
};
