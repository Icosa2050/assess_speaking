import { describe, expect, it, vi } from "vitest";
import { buildChatgptRequest, copyAndOpenChatgpt } from "./chatgptHandoff";
import { createTranslator } from "./i18n";

describe("manual ChatGPT handoff", () => {
  it("builds a short rubric request from transcript and task text only", () => {
    const request = buildChatgptRequest({ transcript: "I goes home.", task: "Describe your weekend.",
      language: "English", level: "B1", durationSec: 90, translate: createTranslator("en") });
    expect(request).toContain("I goes home.");
    expect(request).toContain("Describe your weekend.");
    expect(request).toContain("B1");
    expect(request).toContain("quote the exact words");
    expect(request).toContain("automatic transcription, not audio");
    expect(request).not.toMatch(/audio_id|audio_path|recording\.webm|speaker_id/);
  });

  it("copies the edited request before opening and stops on clipboard failure", async () => {
    const order: string[] = [];
    const clipboard = { writeText: vi.fn(async (value: string) => { order.push(`copy:${value}`); }) };
    const opener = vi.fn(async () => { order.push("open"); });
    expect(await copyAndOpenChatgpt("edited request", clipboard, opener)).toBe("opened");
    expect(order).toEqual(["copy:edited request", "open"]);
    clipboard.writeText.mockRejectedValueOnce(new Error("denied"));
    expect(await copyAndOpenChatgpt("retry", clipboard, opener)).toBe("clipboard_failed");
    expect(opener).toHaveBeenCalledTimes(1);
    opener.mockRejectedValueOnce(new Error("blocked"));
    expect(await copyAndOpenChatgpt("retry", clipboard, opener)).toBe("browser_failed");
  });
});
