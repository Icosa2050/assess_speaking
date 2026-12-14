/** Keep setup playback and practice recording on the same native encoder path. */
const MIME_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];
export const preferredRecordingMimeType = (): string =>
  typeof MediaRecorder !== "undefined" && typeof MediaRecorder.isTypeSupported === "function"
    ? MIME_TYPES.find(type => MediaRecorder.isTypeSupported(type)) ?? "" : "";

const mediaMetadataSeconds = async (file: File): Promise<number | undefined> => {
  if (typeof document === "undefined" || typeof URL.createObjectURL !== "function") return undefined;
  const url = URL.createObjectURL(file);
  const media = document.createElement("audio");
  return new Promise(resolve => {
    let timer: ReturnType<typeof setTimeout>;
    let settled = false;
    const finish = (duration?: number) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      media.onloadedmetadata = null;
      media.onerror = null;
      media.removeAttribute("src");
      URL.revokeObjectURL(url);
      resolve(duration && Number.isFinite(duration) && duration > 0 ? duration : undefined);
    };
    media.onloadedmetadata = () => finish(media.duration);
    media.onerror = () => finish();
    timer = setTimeout(() => finish(), 5000);
    media.preload = "metadata";
    media.src = url;
  });
};

/** Inspect locally captured audio without playing it or opening another mic. */
export async function capturedAudioSeconds(file: Blob, metadataFallback = false): Promise<number | undefined> {
  if (file.size > 16 * 1024 * 1024) {
    return metadataFallback && typeof File !== "undefined" && file instanceof File
      ? mediaMetadataSeconds(file) : undefined;
  }
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    if (typeof OfflineAudioContext === "undefined") throw new Error("Audio decoder unavailable");
    const context = new OfflineAudioContext(1, 1, 16000);
    const decoded = await Promise.race([
      file.arrayBuffer().then(bytes => context.decodeAudioData(bytes)),
      new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error("Audio duration check timed out")), 10000); }),
    ]);
    return Number.isFinite(decoded.duration) && decoded.duration > 0 ? decoded.duration : undefined;
  } catch { return metadataFallback && typeof File !== "undefined" && file instanceof File ? mediaMetadataSeconds(file) : undefined; }
  finally { if (timer) clearTimeout(timer); }
}

/** Remove encoder warm-up from a recorded take before it can be attached or submitted. */
export async function trimRecordedTake(file: File, postCueSeconds: number): Promise<{ file: File; duration: number; hasSignal: boolean }> {
  if (typeof OfflineAudioContext === "undefined" || !Number.isFinite(postCueSeconds) || postCueSeconds <= 0) {
    throw new Error("Recorded audio cannot be trimmed");
  }
  const bounded = async <T>(work: Promise<T>): Promise<T> => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([
        work,
        new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error("Recorded audio preparation timed out")), 30_000); }),
      ]);
    } finally { if (timer) clearTimeout(timer); }
  };
  const decoder = new OfflineAudioContext(1, 1, 16_000);
  const decoded = await bounded(file.arrayBuffer().then(bytes => decoder.decodeAudioData(bytes)));
  // Align from the end: VPIO may start producing encoded frames after the
  // encoder clock starts, so wall-clock warm-up is not always media time.
  const trimAt = Math.max(0, decoded.duration - postCueSeconds);
  const duration = decoded.duration - trimAt;
  if (!Number.isFinite(duration) || duration <= 0) throw new Error("No audio after recording cue");
  const sampleRate = 16_000;
  const renderer = new OfflineAudioContext(1, Math.ceil(duration * sampleRate), sampleRate);
  const source = renderer.createBufferSource();
  source.buffer = decoded;
  source.connect(renderer.destination);
  source.start(0, trimAt);
  const rendered = await bounded(renderer.startRendering());
  const samples = rendered.getChannelData(0);
  const bytes = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(bytes);
  const label = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  label(0, "RIFF"); view.setUint32(4, bytes.byteLength - 8, true);
  label(8, "WAVEfmt "); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  label(36, "data"); view.setUint32(40, samples.length * 2, true);
  let hasSignal = false;
  for (let i = 0; i < samples.length; i++) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    const value = Math.round(sample * (sample < 0 ? 32768 : 32767));
    if (value !== 0) hasSignal = true;
    view.setInt16(44 + i * 2, value, true);
  }
  return {
    file: new File([bytes], file.name.replace(/\.[^.]+$/, "") + ".wav", { type: "audio/wav", lastModified: file.lastModified }),
    duration: rendered.duration,
    hasSignal,
  };
}
