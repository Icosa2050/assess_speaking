import { useState } from "react";
import { buildAudioUrl } from "@/lib/runtime/environment";

export function RecordingReplay({ sessionId, label, unavailable, durationSeconds }: { sessionId: string; label: string; unavailable: string; durationSeconds?: number | null }) {
  const [failed, setFailed] = useState(false);
  return <div style={{ display: "grid", gap: ".5rem", minWidth: 0 }}>
    <strong>{label}</strong>
    {typeof durationSeconds === "number" && durationSeconds > 0 ? <span>{Math.round(durationSeconds)} s</span> : null}
    {failed ? <p role="status">{unavailable}</p> : <audio
      controls preload="metadata" aria-label={label}
      src={buildAudioUrl(`/v1/history/${encodeURIComponent(sessionId)}/audio`)}
      onLoadedMetadata={event => {
        const audio = event.currentTarget;
        // MediaRecorder WebM files can omit the container duration. Seeking to
        // the end lets the browser discover it before the learner presses Play.
        if (audio.duration === 0 || !Number.isFinite(audio.duration)) audio.currentTime = 1e10;
      }}
      onSeeked={event => { if (event.currentTarget.currentTime > 0 && event.currentTarget.paused) event.currentTarget.currentTime = 0; }}
      onError={() => setFailed(true)} style={{ width: "100%", minWidth: 0 }}
    />}
  </div>;
}
