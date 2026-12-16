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

/** A second, sample-counted path for a five-second microphone check. Some
 * WebKit MediaRecorder/device combinations produce a short or undecodable
 * container even while the live Web Audio input keeps delivering samples. */
export function createMicrophonePcmCapture(context: AudioContext, stream: MediaStream) {
  if (!context.createScriptProcessor) return null;
  const source = context.createMediaStreamSource(stream);
  const processor = context.createScriptProcessor(2048, 1, 1);
  const sink = context.createGain();
  sink.gain.value = 0;
  source.connect(processor); processor.connect(sink); sink.connect(context.destination);
  const chunks: Float32Array[] = [];
  let frames = 0;
  let listening = false;
  processor.onaudioprocess = event => {
    if (!listening || frames >= context.sampleRate * 6) return;
    const input = event.inputBuffer;
    const data = new Float32Array(input.length);
    for (let channel = 0; channel < input.numberOfChannels; channel += 1) {
      const samples = input.getChannelData(channel);
      for (let i = 0; i < samples.length; i += 1) data[i] += samples[i] / input.numberOfChannels;
    }
    chunks.push(data);
    frames += data.length;
  };
  return {
    begin: () => { chunks.length = 0; frames = 0; listening = true; },
    finish: () => {
      listening = false;
      const samples = new Float32Array(frames);
      let offset = 0;
      for (const chunk of chunks) { samples.set(chunk, offset); offset += chunk.length; }
      return { file: pcmWaveFile(samples, context.sampleRate, "microphone-test.wav"), seconds: frames / context.sampleRate };
    },
    disconnect: () => {
      listening = false;
      processor.onaudioprocess = null;
      source.disconnect(); processor.disconnect(); sink.disconnect();
    },
  };
}

/** Wall time alone is never proof of a complete sample. Prefer the decoded
 * recording, or independently counted PCM frames when its container fails. */
export function selectMicrophoneTestSample(
  encoded: { file: File; duration: number } | undefined,
  pcm: { file: File; seconds: number } | undefined,
  wallSeconds: number,
): { file: File; source: "encoded" | "pcm" } | undefined {
  if (!Number.isFinite(wallSeconds) || wallSeconds < 4.5) return undefined;
  // The decoded/rendered file proves its own length. The live Web Audio tap can
  // miss callbacks on a raw Studio Display input even when MediaRecorder has
  // the complete sample, so it must not veto an independently full recording.
  if (encoded && Number.isFinite(encoded.duration) && encoded.duration >= 4.5) return { file: encoded.file, source: "encoded" };
  if (pcm && (!Number.isFinite(pcm.seconds) || pcm.seconds < 4.5)) return undefined;
  if (pcm && pcm.seconds >= 4.5) return { file: pcm.file, source: "pcm" };
  return undefined;
}

function pcmWaveFile(samples: Float32Array, sampleRate: number, name: string, lastModified = Date.now()): File {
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
  for (let i = 0; i < samples.length; i++) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return new File([bytes], name, { type: "audio/wav", lastModified });
}

/** Remove encoder warm-up and optionally cap the retained answer before attach. */
export async function trimRecordedTake(file: File, postCueSeconds: number, cueGuardSeconds = 0, fadeInSeconds = 0,
                                      maxDurationSeconds?: number): Promise<{ file: File; duration: number; hasSignal: boolean; hasSpeech: boolean; decodedSeconds?: number }> {
  if (typeof OfflineAudioContext === "undefined" || !Number.isFinite(postCueSeconds) || postCueSeconds <= 0 ||
      !Number.isFinite(cueGuardSeconds) || cueGuardSeconds < 0 || !Number.isFinite(fadeInSeconds) || fadeInSeconds < 0 ||
      (maxDurationSeconds !== undefined && (!Number.isFinite(maxDurationSeconds) || maxDurationSeconds <= 0))) {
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
  const trimAt = Math.max(0, decoded.duration - postCueSeconds + cueGuardSeconds);
  const duration = Math.min(decoded.duration - trimAt, maxDurationSeconds ?? Infinity);
  if (!Number.isFinite(duration) || duration <= 0) throw new Error("No audio after recording cue");
  const sampleRate = 16_000;
  // Round capped output down so a WAV cannot exceed the allowed duration by one sample.
  const frames = maxDurationSeconds === undefined ? Math.ceil(duration * sampleRate) : Math.floor(duration * sampleRate);
  if (frames <= 0) throw new Error("No audio after recording cue");
  const renderer = new OfflineAudioContext(1, frames, sampleRate);
  const source = renderer.createBufferSource();
  source.buffer = decoded;
  source.connect(renderer.destination);
  source.start(0, trimAt);
  const rendered = await bounded(renderer.startRendering());
  const samples = rendered.getChannelData(0);
  // An encoder frame can straddle the cue. Ease in the first few samples so a
  // warm-up word ending at that boundary cannot make a sharp transient.
  const fadeFrames = Math.min(samples.length, Math.ceil(fadeInSeconds * sampleRate));
  for (let i = 0; i < fadeFrames; i++) samples[i] *= (i / fadeFrames) ** 2;
  let hasSignal = false;
  let audibleSamples = 0;
  for (let i = 0; i < samples.length; i++) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    const pcm = Math.round(sample * (sample < 0 ? 32768 : 32767));
    if (pcm !== 0) hasSignal = true;
    if (Math.abs(pcm) > 16) audibleSamples++;
  }
  return {
    file: pcmWaveFile(samples, sampleRate, file.name.replace(/\.[^.]+$/, "") + ".wav", file.lastModified),
    duration: rendered.duration,
    hasSignal,
    // Match validate_duration(require_speech=True) on the emitted s16 WAV.
    hasSpeech: audibleSamples >= sampleRate / 10,
    decodedSeconds: decoded.duration,
  };
}
