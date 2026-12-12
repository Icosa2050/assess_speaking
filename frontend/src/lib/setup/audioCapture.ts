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
