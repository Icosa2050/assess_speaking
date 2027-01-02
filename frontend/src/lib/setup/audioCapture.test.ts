import { afterEach, expect, it, vi } from "vitest";
import { capturedAudioSeconds, createMicrophonePcmCapture, selectMicrophoneTestSample, trimRecordedTake } from "./audioCapture";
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
it("cuts the warm-up at the cue and writes only the rendered answer as PCM WAV", async () => {
  const start = vi.fn();
  const output = new Float32Array(2 * 16_000);
  output[0] = 0.5;
  vi.stubGlobal("OfflineAudioContext", class {
    destination = {};
    constructor(_channels: number, public length: number) {}
    decodeAudioData = vi.fn().mockResolvedValue({ duration: 6 });
    createBufferSource = () => ({ connect: vi.fn(), start });
    startRendering = async () => ({ duration: 2, getChannelData: () => output });
  });
  const take = new File(["encoded warm-up and answer"], "take.m4a", { type: "audio/mp4" });
  const trimmed = await trimRecordedTake(take, 2);
  expect(start).toHaveBeenCalledWith(0, 4);
  expect(trimmed).toMatchObject({ duration: 2, hasSignal: true });
  expect(trimmed.file.name).toBe("take.wav");
  expect(trimmed.file.type).toBe("audio/wav");
  const view = new DataView(await trimmed.file.arrayBuffer());
  expect(view.getUint32(40, true)).toBe(output.length * 2);
  expect(view.getInt16(44, true)).toBe(16384);
});
it("keeps the entire decoded file when sleep inflated the post-cue clock", async () => {
  const start = vi.fn();
  vi.stubGlobal("OfflineAudioContext", class {
    destination = {};
    constructor(_channels: number, public length: number) {}
    decodeAudioData = vi.fn().mockResolvedValue({ duration: 8.5 });
    createBufferSource = () => ({ connect: vi.fn(), start });
    startRendering = async () => ({ duration: this.length / 16_000, getChannelData: () => new Float32Array(this.length).fill(0.5) });
  });
  const result = await trimRecordedTake(new File(["audio"], "take.webm"), 67.1, 0.05, 0.15, 298.5);
  expect(start).toHaveBeenCalledWith(0, 0);
  expect(result.duration).toBe(8.5);
});

it("keeps only the first permitted answer seconds after a delayed stop", async () => {
  const start = vi.fn();
  vi.stubGlobal("OfflineAudioContext", class {
    destination = {};
    constructor(_channels: number, public length: number) {}
    decodeAudioData = vi.fn().mockResolvedValue({ duration: 8 });
    createBufferSource = () => ({ connect: vi.fn(), start });
    startRendering = async () => ({ duration: this.length / 16_000, getChannelData: () => new Float32Array(this.length).fill(0.5) });
  });
  const take = new File(["encoded audio"], "take.webm", { type: "audio/webm" });
  const trimmed = await trimRecordedTake(take, 6, 0.05, 0.15, 3);
  expect(start).toHaveBeenCalledWith(0, 2.05);
  expect(trimmed.duration).toBe(3);
  expect((await trimmed.file.arrayBuffer()).byteLength).toBe(44 + 3 * 16_000 * 2);
});
it("reports a take that has no nonzero samples after the cue", async () => {
  vi.stubGlobal("OfflineAudioContext", class {
    destination = {};
    decodeAudioData = vi.fn().mockResolvedValue({ duration: 3 });
    createBufferSource = () => ({ connect: vi.fn(), start: vi.fn() });
    startRendering = async () => ({ duration: 1, getChannelData: () => new Float32Array(16_000) });
  });
  const trimmed = await trimRecordedTake(new File(["audio"], "take.webm", { type: "audio/webm" }), 1);
  expect(trimmed.hasSignal).toBe(false);
  expect(trimmed.duration).toBe(1);
});
it.each([
  ["noise floor", 0.0002, 16_000, false],
  ["brief signal", 0.001, 1_599, false],
  ["enough speech", 0.001, 1_600, true],
])("matches the backend speech threshold for %s", async (_name, amplitude, audibleFrames, expectedSpeech) => {
  const samples = new Float32Array(16_000);
  samples.fill(amplitude as number, 0, audibleFrames as number);
  vi.stubGlobal("OfflineAudioContext", class {
    destination = {};
    decodeAudioData = vi.fn().mockResolvedValue({ duration: 1 });
    createBufferSource = () => ({ connect: vi.fn(), start: vi.fn() });
    startRendering = async () => ({ duration: 1, getChannelData: () => samples });
  });
  const trimmed = await trimRecordedTake(new File(["encoded"], "take.webm"), 1);
  expect(trimmed.hasSignal).toBe(true);
  expect(trimmed.hasSpeech).toBe(expectedSpeech);
});

it("counts live PCM frames and uses them only when the full test interval was captured", async () => {
  const processor = { onaudioprocess: null as ((event: AudioProcessingEvent) => void) | null,
    connect: vi.fn(), disconnect: vi.fn() };
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  const context = { sampleRate: 1000, destination: {}, createMediaStreamSource: node,
    createScriptProcessor: () => processor, createGain: () => ({ ...node(), gain: { value: 1 } }) } as unknown as AudioContext;
  const capture = createMicrophonePcmCapture(context, {} as MediaStream)!;
  capture.begin();
  for (let second = 0; second < 5; second++) processor.onaudioprocess?.({ inputBuffer: {
    length: 1000, numberOfChannels: 2, getChannelData: (channel: number) => new Float32Array(1000).fill(channel ? 0.25 : 0.5),
  } } as AudioProcessingEvent);
  const pcm = capture.finish();
  expect(pcm.seconds).toBe(5);
  const wav = new DataView(await pcm.file.arrayBuffer());
  expect(wav.getUint32(24, true)).toBe(1000);
  expect(wav.getUint32(40, true)).toBe(10_000);
  expect(wav.getInt16(44, true)).toBe(12288);
  const encoded = { file: new File(["short"], "sample.webm"), duration: 2 };
  expect(selectMicrophoneTestSample(encoded, pcm, 5)).toEqual({ file: pcm.file, source: "pcm" });
  expect(selectMicrophoneTestSample(encoded, { ...pcm, seconds: 4.4 }, 5)).toBeUndefined();
  expect(selectMicrophoneTestSample({ ...encoded, duration: 5 }, { ...pcm, seconds: 4.4 }, 5))
    .toEqual({ file: encoded.file, source: "encoded" });
  expect(selectMicrophoneTestSample(encoded, pcm, 4.4)).toBeUndefined();
  capture.disconnect();
  expect(processor.onaudioprocess).toBeNull();
});

it("guards and fades the first encoded frames after the cue", async () => {
  const start = vi.fn();
  const samples = new Float32Array(16_000).fill(0.5);
  vi.stubGlobal("OfflineAudioContext", class {
    destination = {};
    decodeAudioData = vi.fn().mockResolvedValue({ duration: 6 });
    createBufferSource = () => ({ connect: vi.fn(), start });
    startRendering = async () => ({ duration: 1, getChannelData: () => samples });
  });
  const trimmed = await trimRecordedTake(new File(["encoded"], "take.webm"), 1.05, 0.05, 0.15);
  expect(start).toHaveBeenCalledWith(0, 5);
  expect(trimmed.decodedSeconds).toBe(6);
  const wav = new DataView(await trimmed.file.arrayBuffer());
  expect(wav.getInt16(44, true)).toBe(0);
  expect(wav.getInt16(44 + 2 * 1200, true)).toBeGreaterThan(0);
  expect(wav.getInt16(44 + 2 * 1200, true)).toBeLessThan(16384);
  expect(wav.getInt16(44 + 2 * 2400, true)).toBe(16384);
});
