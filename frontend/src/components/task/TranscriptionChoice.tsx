import { useEffect, useState } from "react";
import { useMutation, useMutationState, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/Button";
import { apiClient } from "@/lib/api/client";
import type { WhisperModelStatusResponse } from "@/lib/api/types";
import { createTranslator } from "@/lib/i18n";
import { choice, remember } from "@/lib/setup/transcriptionChoice";
import { LOCAL_WHISPER_MODEL as model, trackWhisperDownload, whisperStatusQueryOptions } from "@/lib/setup/useWhisperModelDownload";
import { useAppStore, useAppStoreApi } from "@/lib/state/appStore";

export const mutationKey = ["transcription", model];
const status = whisperStatusQueryOptions(model);
export function shortage(data?: WhisperModelStatusResponse) {
  return data?.disk_available_bytes == null ? 0 : Math.max(0, (data.disk_required_bytes ?? 0) - data.disk_available_bytes);
}

export function useTransfer() {
  const client = useQueryClient();
  const command = useMutation({
    mutationKey,
    mutationFn: (action: "download" | "cancel") => apiClient.controlWhisperDownload(model, action),
    async onSuccess(result) {
      await client.cancelQueries(status);
      client.setQueryData(status.queryKey, result);
      if (result.cached) void client.invalidateQueries({ queryKey: ["readiness"] });
      else if (result.download) trackWhisperDownload(model);
    },
    onError: () => client.invalidateQueries(status),
  });
  return (action: "download" | "cancel") => {
    if (client.isMutating({ mutationKey })) return;
    remember(action === "cancel" ? "defer" : "local");
    command.mutate(action);
  };
}

// Start opts in after the draft handoff. Opening the page or retrying a status read does not.
export function useBeginLocalTranscription() {
  const client = useQueryClient();
  const store = useAppStoreApi();
  const run = useTransfer();
  return function beginLocalTranscription() {
    const data = client.getQueryData(status.queryKey);
    if (store.getState().preferences.feedbackMode === "chatgpt_handoff" || choice() !== "local" ||
        data?.cached || data?.download || shortage(data) || client.getQueryState(status.queryKey)?.status === "error") return;
    run("download");
  };
}

export function TranscriptionChoice({ compact, saved, onCancel }: { compact?: boolean; saved?: boolean; onCancel?: () => void }) {
  const locale = useAppStore(s => s.preferences.uiLocale);
  const t = createTranslator(locale);
  const practice = useAppStore(s => s.preferences.feedbackMode === "chatgpt_handoff");
  const [selected, select] = useState(choice);
  const run = useTransfer();
  const last = useMutationState({ filters: { mutationKey }, select: m => m.state.status }).at(-1);
  const pending = last === "pending";
  const { data, isError, refetch } = useQuery({ ...status, refetchInterval: false });
  const job = data?.download;
  const active = job?.status === "running" || job?.status === "queued";
  useEffect(() => { if (active) trackWhisperDownload(model); }, [active]);
  const button = (id: string, label: string, click: () => void, disabled = false) =>
    <Button variant="quiet" data-testid={"transcription." + id} disabled={pending || disabled} onClick={click}>{t(label)}</Button>;

  if (active && !data?.cached) {
    const stage = job.stage;
    const stopping = stage === "stopping" || stage === "stopping_slow";
    const text = ["retrying", "stalled", "stopping", "stopping_slow", "verifying"].includes(stage) ? stage : "downloading";
    const percent = job.total_bytes > 0 && job.progress != null ? Math.min(99, Math.floor(job.progress * 100)) : undefined;
    return <aside className="reading" data-testid="transcription">
      <span role="status">{t("task." + text)}</span>
      <progress style={{ width: "100%" }} aria-label={t("task.downloading")} max={100} value={percent} />
      {percent !== undefined && <small>{percent}% · {t("task.amount", {
        done: ((job.downloaded_bytes ?? 0) / 1e9).toLocaleString(locale, { maximumFractionDigits: 2 }),
        total: (job.total_bytes / 1e9).toLocaleString(locale, { maximumFractionDigits: 1 }),
      })}</small>}
      {button("cancel", "task.cancel_download", () => { onCancel?.(); select("defer"); run("cancel"); }, stopping)}
      {(last === "error" || isError) && <span role="alert">{t("task.transfer_error")}</span>}
    </aside>;
  }
  const failed = job?.status === "failed";
  const cancelled = job?.status === "cancelled";
  const deferred = selected === "defer" || cancelled;
  if (compact && !failed && !deferred && last !== "error") return null;
  const missing = shortage(data);
  const code = job?.error?.code;
  const local = selected !== "online";
  function message() {
    if (practice) return "practice_audio";
    if (!local) return "no_online";
    if (data?.cached) return "installed";
    if (isError || last === "error") return "transfer_error";
    if (missing) return "missing_space";
    if (failed) {
      if (code === "download_busy" || code === "model_integrity") return code;
      if (code === "storage_error") return data?.disk_available_bytes != null && data.disk_required_bytes ? null : "disk";
      return "offline";
    }
    if (!saved && deferred) return cancelled ? "cancelled" : "deferred";
    return saved ? null : "parallel";
  }
  const text = message();
  return <aside data-testid="transcription" className={compact ? "reading" : undefined}>
    {text && <p role="status">{t("task." + text, { amount: (Math.ceil(missing / 1e8) / 10).toLocaleString(locale) })}</p>}
    {!practice && !compact && !saved && <div>
      {local && !data?.cached && (isError || missing
        ? button("check", "task.recheck", () => void refetch())
        : button("download", failed ? "runtime_setup.whisper_download_retry" : cancelled ? "task.again" : "task.download", () => run("download")))}
      {!local && button("local", "task.mac", () => { remember("local"); select("local"); })}
    </div>}
  </aside>;
}
