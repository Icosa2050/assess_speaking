import { afterEach, expect, it, vi } from "vitest";
import { capturedAudioSeconds } from "./audioCapture";
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });
it("returns the decoded duration rather than a wall-clock estimate without starting playback", async () => {
  const decode = vi.fn().mockResolvedValue({ duration: 29.4 });
  vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = decode; });
  vi.stubGlobal("AudioContext", vi.fn(() => { throw new Error("Playback context must not be used"); }));
  const file = { size: 128, arrayBuffer: async () => new ArrayBuffer(128) } as Blob;
  expect(await capturedAudioSeconds(file)).toBe(29.4);
  expect(AudioContext).not.toHaveBeenCalled();
});
it("leaves unsupported or oversized captures to the bounded backend decoder", async () => {
  vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = vi.fn().mockRejectedValue(new Error("Unsupported codec")); });
  expect(await capturedAudioSeconds({ size: 128, arrayBuffer: async () => new ArrayBuffer(128) } as Blob)).toBeUndefined();
  const read = vi.fn();
  expect(await capturedAudioSeconds({ size: 32 * 1024 * 1024, arrayBuffer: read } as unknown as Blob)).toBeUndefined();
  expect(read).not.toHaveBeenCalled();
});
it("uses file metadata when WebKit cannot decode an M4A in OfflineAudioContext", async () => {
  vi.stubGlobal("OfflineAudioContext", class { decodeAudioData = vi.fn().mockRejectedValue(new Error("Unsupported codec")); });
  const createUrl = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:synthetic-m4a");
  const revokeUrl = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  const createElement = document.createElement.bind(document);
  vi.spyOn(document, "createElement").mockImplementation(((tagName: string) => {
    const element = createElement(tagName);
    if (tagName === "audio") queueMicrotask(() => {
      Object.defineProperty(element, "duration", { value: 32 });
      element.dispatchEvent(new Event("loadedmetadata"));
    });
    return element;
  }) as typeof document.createElement);
  expect(await capturedAudioSeconds(new File(["audio"], "tone.m4a", { type: "audio/x-m4a" }), true)).toBe(32);
  expect(createUrl).toHaveBeenCalledOnce();
  expect(revokeUrl).toHaveBeenCalledWith("blob:synthetic-m4a");
});
it("uses metadata for a large upload without reading its contents", async () => {
  vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:large-upload");
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  const createElement = document.createElement.bind(document);
  vi.spyOn(document, "createElement").mockImplementation(((tagName: string) => {
    const element = createElement(tagName);
    if (tagName === "audio") queueMicrotask(() => {
      Object.defineProperty(element, "duration", { value: 42 });
      element.dispatchEvent(new Event("loadedmetadata"));
    });
    return element;
  }) as typeof document.createElement);
  const file = new File(["audio"], "large.m4a", { type: "audio/mp4" });
  Object.defineProperty(file, "size", { value: 32 * 1024 * 1024 });
  const read = vi.spyOn(file, "arrayBuffer");
  expect(await capturedAudioSeconds(file, true)).toBe(42);
  expect(read).not.toHaveBeenCalled();
});
