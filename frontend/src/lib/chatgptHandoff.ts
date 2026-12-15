export const CHATGPT_URL = "https://chatgpt.com/";

type Translate = (key: string, vars?: Record<string, string | number>) => string;

/** Only text chosen for the practice task and the local ASR transcript enter this request. */
export function buildChatgptRequest(input: {
  transcript: string;
  task: string;
  language: string;
  level: string;
  durationSec: number;
  translate: Translate;
}): string {
  const { transcript, task, language, level, durationSec, translate } = input;
  return [
    translate("chatgpt.request_intro", { language, level }),
    translate("chatgpt.request_task", { task: task.trim(), duration: durationSec }),
    translate("chatgpt.request_rubric"),
    translate("chatgpt.request_asr"),
    translate("chatgpt.request_output"),
    "",
    translate("chatgpt.request_transcript"),
    transcript.trim(),
  ].join("\n");
}

export async function copyAndOpenChatgpt(
  request: string,
  clipboard: Pick<Clipboard, "writeText">,
  opener: () => Promise<void>,
): Promise<"opened" | "clipboard_failed" | "browser_failed"> {
  try { await clipboard.writeText(request); }
  catch { return "clipboard_failed"; }
  try { await opener(); }
  catch { return "browser_failed"; }
  return "opened";
}
