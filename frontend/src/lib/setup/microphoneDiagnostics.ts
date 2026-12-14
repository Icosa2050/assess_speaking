/** Fixed-shape, non-identifying capture facts retained only for this app run. */
export interface MicrophoneCaptureDiagnostic {
  decodedSeconds: number | null;
  pcmSeconds: number | null;
  wallSeconds: number;
  blobBytes: number;
  mimeType: string;
  chunkCount: number;
  sampleRate?: number;
  channelCount?: number;
  outcome: "encoded" | "pcm" | "short" | "error";
}

const recent: MicrophoneCaptureDiagnostic[] = [];

export const rememberMicrophoneCapture = (diagnostic: MicrophoneCaptureDiagnostic): void => {
  recent.push(diagnostic);
  if (recent.length > 5) recent.shift();
};

export const readMicrophoneCaptures = (): MicrophoneCaptureDiagnostic[] => recent.map(item => ({ ...item }));

export const clearMicrophoneCaptures = (): void => { recent.length = 0; };
