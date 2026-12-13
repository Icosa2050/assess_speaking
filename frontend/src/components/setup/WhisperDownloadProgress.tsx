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
  if (view.phase !== "starting" && view.phase !== "downloading") {
    return null;
  }
  const label =
    view.percent !== null && view.totalBytes > 0
      ? translate("runtime_setup.whisper_download_progress", {
          percent: view.percent,
          downloaded: formatDownloadBytes(view.downloadedBytes, locale),
          total: formatDownloadBytes(view.totalBytes, locale),
        })
      : translate("runtime_setup.whisper_download_preparing");
  return (
    <div role="status" aria-live="polite" style={{ display: "grid", gap: "0.35rem" }}>
      <progress
        max={100}
        value={view.percent ?? undefined}
        aria-label={translate("runtime_setup.whisper_download_progress_label")}
        style={{ width: "100%", maxWidth: "28rem" }}
      />
      <p style={{ margin: 0, lineHeight: 1.55 }}>{label}</p>
    </div>
  );
}
