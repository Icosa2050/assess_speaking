import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/Button";
import { CHATGPT_URL, buildChatgptRequest, copyAndOpenChatgpt } from "@/lib/chatgptHandoff";
import { readDesktopRuntimeBridge, isDesktopRuntime } from "@/lib/runtime/desktopBridge";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

async function openChatgpt(): Promise<void> {
  if (isDesktopRuntime()) {
    const opener = readDesktopRuntimeBridge().openChatgpt;
    if (!opener) throw new Error("Desktop browser opener unavailable");
    await opener();
    return;
  }
  const opened = window.open(CHATGPT_URL, "_blank");
  if (!opened) throw new Error("Browser blocked the new tab");
  opened.opener = null;
}

export function ChatgptHandoff({ transcript, task, language, level, durationSec, recordingStayedLocal, onTryAgain, translate, initiallyOpen = false }: {
  transcript: string; task: string; language: string; level: string; durationSec: number;
  recordingStayedLocal: boolean; onTryAgain: () => void; translate: Translate; initiallyOpen?: boolean;
}) {
  const [open, setOpen] = useState(initiallyOpen);
  const [request, setRequest] = useState(() => buildChatgptRequest({ transcript, task, language, level, durationSec, translate }));
  const [status, setStatus] = useState<"idle" | "opened" | "clipboard_failed" | "browser_failed">("idle");
  const [busy, setBusy] = useState(false);
  const preview = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    setRequest(buildChatgptRequest({ transcript, task, language, level, durationSec, translate }));
    setStatus("idle");
  }, [transcript, task, language, level, durationSec]);

  const selectAll = () => { preview.current?.focus(); preview.current?.select(); };
  const copy = async () => {
    try { await navigator.clipboard.writeText(request); setStatus("idle"); }
    catch { setStatus("clipboard_failed"); selectAll(); }
  };
  const copyAndOpen = async () => {
    setBusy(true); setStatus("idle");
    try { setStatus(await copyAndOpenChatgpt(request, navigator.clipboard, openChatgpt)); }
    finally { setBusy(false); }
  };
  const retryOpen = async () => {
    setBusy(true);
    try { await openChatgpt(); setStatus("opened"); }
    catch { setStatus("browser_failed"); }
    finally { setBusy(false); }
  };

  return <section data-testid="chatgpt-handoff" style={{ display: "grid", gap: "0.75rem", padding: "1.25rem", border: "1px solid var(--color-border-decorative)", borderRadius: "8px", background: "var(--color-surface)" }}>
    <Button variant="secondary" aria-expanded={open} onClick={() => setOpen(!open)} data-testid="chatgpt-handoff-toggle">
      {translate("chatgpt.get_feedback")}
    </Button>
    {open && <>
      <p>{translate("chatgpt.preview_intro")}</p>
      <label style={{ display: "grid", gap: "0.4rem" }}>{translate("chatgpt.preview_label")}
        <textarea ref={preview} value={request} onChange={(event) => { setRequest(event.target.value); setStatus("idle"); }} rows={11}
          style={{ width: "100%", font: "inherit", color: "var(--color-text)", background: "var(--color-surface)", border: "1px solid var(--color-border-control)", borderRadius: "8px", padding: "0.75rem" }} data-testid="chatgpt-request-preview" />
      </label>
      <p>{translate(recordingStayedLocal ? "chatgpt.consent" : "chatgpt.consent_cloud_asr")}</p>
      <Button variant="secondary" disabled={busy || !transcript.trim() || !request.trim()} onClick={() => void copyAndOpen()} data-testid="chatgpt-copy-open">
        {translate("chatgpt.copy_open")}
      </Button>
      {!transcript.trim() && <div role="alert"><p>{translate("chatgpt.no_transcript")}</p>
        <Button onClick={onTryAgain}>{translate("review.try_again")}</Button></div>}
      {status === "clipboard_failed" && <div role="alert">
        <p>{translate("chatgpt.clipboard_failed")}</p>
        <Button onClick={selectAll}>{translate("chatgpt.select_all")}</Button>
        <Button onClick={() => void copy()}>{translate("chatgpt.copy")}</Button>
      </div>}
      {status === "browser_failed" && <div role="alert">
        <p>{translate("chatgpt.browser_failed")}</p>
        {isDesktopRuntime()
          ? <Button disabled={busy} onClick={() => void retryOpen()}>{CHATGPT_URL}</Button>
          : <a href={CHATGPT_URL} target="_blank" rel="noopener noreferrer">{CHATGPT_URL}</a>}
      </div>}
      {status === "opened" && <p role="status">{translate("chatgpt.copied")}</p>}
      <div><h3>{translate("chatgpt.next_title")}</h3><ol>
        <li>{translate("chatgpt.next_signin")}</li><li>{translate("chatgpt.next_paste")}</li><li>{translate("chatgpt.next_send")}</li>
      </ol></div>
      <p>{translate("chatgpt.privacy_tip")}</p>
    </>}
  </section>;
}
