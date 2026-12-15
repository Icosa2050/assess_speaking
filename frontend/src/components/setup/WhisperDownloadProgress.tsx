import { useEffect, useState } from "react";
import { formatDownloadBytes, type WhisperDownloadView } from "@/lib/setup/useWhisperModelDownload";
import type { WhisperModelStatusResponse } from "@/lib/api/types";

type Props = {
  view: WhisperDownloadView;
  translate: (key: string, vars?: Record<string, string | number>) => string;
  locale?: string;
};

export function WhisperDiskSpace({ status, translate, locale }: { status?: WhisperModelStatusResponse; translate: Props["translate"]; locale?: string }) {
  if (status?.cached || status?.disk_available_bytes == null || !status.disk_required_bytes || !status.disk_download_bytes) {
    return null;
  }
  return <p style={{ margin: 0, lineHeight: 1.55 }} role="status">{translate("runtime_setup.whisper_disk_preflight", {
    available: formatDownloadBytes(status.disk_available_bytes, locale),
    download: formatDownloadBytes(status.disk_download_bytes, locale),
    required: formatDownloadBytes(status.disk_required_bytes, locale),
  })}</p>;
}

/** Progress for a running background Whisper download; renders nothing in other phases. */
export function WhisperDownloadProgress({ view, translate, locale }: Props) {
  const [now, setNow] = useState(Date.now);
  const measured = view.phase === "downloading" && view.percent !== null && view.percent > 0 && view.totalBytes > 0;
  const elapsedActive = view.phase === "starting" || view.phase === "downloading" && !measured;
  useEffect(() => {
    if (!elapsedActive) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1_000);
    return () => window.clearInterval(timer);
  }, [elapsedActive]);
  if (view.phase !== "starting" && view.phase !== "downloading") {
    return null;
  }
  const started = view.startedAt ? Date.parse(view.startedAt) : now;
  const elapsed = Math.max(0, Math.floor((now - (Number.isFinite(started) ? started : now)) / 1_000));
  const label = view.phase === "starting"
    ? translate("runtime_setup.whisper_download_connecting", { seconds: elapsed })
    : measured
      ? translate("runtime_setup.whisper_download_progress", {
          percent: view.percent ?? 0,
          downloaded: formatDownloadBytes(view.downloadedBytes, locale),
          total: formatDownloadBytes(view.totalBytes, locale),
        })
      : view.downloadedBytes > 0
        ? translate("runtime_setup.whisper_download_indeterminate_bytes", {
            downloaded: formatDownloadBytes(view.downloadedBytes, locale), seconds: elapsed,
          })
        : translate("runtime_setup.whisper_download_indeterminate_elapsed", { seconds: elapsed });
  return (
    <div role="status" aria-live="polite" style={{ display: "grid", gap: "0.35rem" }}>
      <progress
        max={100}
        value={measured ? view.percent ?? undefined : undefined}
        aria-label={translate("runtime_setup.whisper_download_progress_label")}
        style={{ width: "100%", maxWidth: "28rem" }}
      />
      <p style={{ margin: 0, lineHeight: 1.55 }}>{label}</p>
    </div>
  );
}
