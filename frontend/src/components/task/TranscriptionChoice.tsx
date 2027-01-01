import { useEffect, useState } from "react";
import { useMutation, useMutationState, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/Button";
import { apiClient } from "@/lib/api/client";
import type { WhisperModelStatusResponse } from "@/lib/api/types";
import { createTranslator } from "@/lib/i18n";
import { useSharingRoute } from "@/lib/setup/sharing";
import { LOCAL_WHISPER_MODEL as model, trackWhisperDownload, whisperStatusQueryOptions } from "@/lib/setup/useWhisperModelDownload";
import { useAppStore, useAppStoreApi } from "@/lib/state/appStore";

const preference = "vostavo.transcription.v1";
const mutationKey = ["transcription", model];
const status = whisperStatusQueryOptions(model);
type Choice = "local" | "online" | "defer";
let session: Choice | undefined;
function choice(): Choice {
  try {
    const saved = session ?? localStorage.getItem(preference);
    return saved === "online" || saved === "defer" ? saved : "local";
  } catch { return session ?? "local"; }
}
function remember(value: Choice) {
  try { localStorage.setItem(preference, value); session = undefined; }
  catch { session = value; }
}
function shortage(data?: WhisperModelStatusResponse) {
  return data?.disk_available_bytes == null ? 0 : Math.max(0, (data.disk_required_bytes ?? 0) - data.disk_available_bytes);
}

function useTransfer() {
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

export function TranscriptionChoice({ compact, saved }: { compact?: boolean; saved?: boolean }) {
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
  const settings = useQuery({ queryKey: ["runtime", "settings"], queryFn: () => apiClient.getRuntimeSettings(), enabled: false });
  const route = useSharingRoute(undefined, !compact && !practice && settings.data?.asr_provider === "groq");
  const audio = route.data?.audio;
  const online = route.isSuccess && route.data.available && audio?.provider === "groq" &&
    settings.data?.asr_provider === "groq" && settings.data.connections.some(c => c.connection_id === audio.connection_id &&
      c.provider_key === "groq" && c.has_api_key && c.last_test_status !== "failed");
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
      {button("cancel", "task.cancel_download", () => { select("defer"); run("cancel"); }, stopping)}
      {(last === "error" || isError) && <span role="alert">{t("task.transfer_error")}</span>}
    </aside>;
  }
  const failed = job?.status === "failed";
  const deferred = selected === "defer" || job?.status === "cancelled";
  if (compact && !failed && !deferred && last !== "error") return null;
  const missing = shortage(data);
  const code = job?.error?.code;
  const local = selected !== "online";
  function message() {
    if (practice) return "practice_audio";
    if (!local) return online ? "groq" : "no_online";
    if (data?.cached) return "installed";
    if (isError || last === "error") return "transfer_error";
    if (missing) return "missing_space";
    if (failed) {
      if (code === "download_busy" || code === "model_integrity") return code;
      return code === "storage_error" ? "disk" : "offline";
    }
    if (deferred) return "cancelled";
    return saved ? null : "parallel";
  }
  const text = message();
  return <aside data-testid="transcription" className={compact ? "reading" : undefined}>
    {text && <p role="status">{t("task." + text, { amount: (Math.ceil(missing / 1e8) / 10).toLocaleString(locale) })}</p>}
    {!practice && !compact && <div>
      {local && !data?.cached && (isError || missing
        ? button("check", "task.recheck", () => void refetch())
        : button("download", failed ? "runtime_setup.whisper_download_retry" : deferred ? "task.again" : "task.download", () => run("download")))}
      {!local ? button("local", "task.mac", () => { remember("local"); select("local"); })
        : online && button("online", "task.online", () => { remember("online"); select("online"); })}
    </div>}
  </aside>;
}
