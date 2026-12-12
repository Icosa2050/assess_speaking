"""Audio pause features from the application's decoded PCM WAV files."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import wave

import numpy as np


def _wav_format_tag(path: Path) -> int | None:
    """Read the RIFF format tag so float samples are never treated as integers."""
    with path.open("rb") as stream:
        if stream.read(4) != b"RIFF":
            return None
        stream.read(4)
        if stream.read(4) != b"WAVE":
            return None
        while header := stream.read(8):
            if len(header) != 8:
                raise wave.Error("Truncated WAV chunk")
            chunk, size = struct.unpack("<4sI", header)
            if chunk == b"fmt ":
                fields = stream.read(min(size, 40))
                if len(fields) < 16:
                    raise wave.Error("Truncated WAV format")
                tag = struct.unpack_from("<H", fields)[0]
                if tag == 0xFFFE and len(fields) >= 40:
                    return struct.unpack_from("<H", fields, 24)[0]
                return tag
            stream.seek(size + (size & 1), 1)
    raise wave.Error("WAV format chunk missing")


def _pcm_samples(audio: wave.Wave_read) -> np.ndarray:
    """Return channels of integer PCM on a unit-amplitude scale."""
    width = audio.getsampwidth()
    channels = audio.getnchannels()
    raw = audio.readframes(audio.getnframes())
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        signed = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        samples = ((signed ^ 0x800000) - 0x800000).astype(np.float32) / 8388608
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648
    else:
        raise wave.Error(f"Unsupported PCM WAV sample width: {width}")
    return samples.reshape(-1, channels)


def _intensity_db(samples: np.ndarray, rate: int, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Approximate Praat's 100 Hz minimum-pitch Gaussian intensity contour.

    Praat places frames 8 ms apart with a 32 ms half-window. Its Gaussian
    weighting is closely matched by exp(-(t / 10 ms)^2), and silent frames
    have a -300 dB floor. The mean is taken over dB values, not linear energy.
    """
    step = 0.008
    half_window = 0.032
    count = int(np.floor((duration - 2 * half_window) / step)) + 1
    if count <= 0:
        return np.empty(0), np.empty(0)
    centers = (duration - (count - 1) * step) / 2 + np.arange(count) * step
    radius = round(half_window * rate)
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-np.square(offsets / (rate * 0.01)))
    weights /= weights.sum()
    padded = np.pad(samples, ((radius, radius), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(weights), axis=0)
    starts = np.rint(centers * rate).astype(np.int64)
    energy = np.empty(count)
    for first in range(0, count, 512):
        last = min(first + 512, count)
        frames = windows[starts[first:last]]
        mean = np.einsum("icj,j->ic", frames, weights)
        mean_square = np.einsum("icj,j->ic", np.square(frames), weights)
        # Praat's default subtract_mean removes the weighted local mean per
        # channel before forming frame energy, so DC bias cannot mask a pause.
        energy[first:last] = np.mean(np.maximum(0, mean_square - np.square(mean)), axis=1)
    with np.errstate(divide="ignore"):
        values = np.maximum(-300.0, 10 * np.log10(energy / 4e-10))
    return centers, values


def load_audio_features(wav_path: Path, threshold_offset_db: float = -10.0) -> dict:
    try:
        if _wav_format_tag(wav_path) != 1:
            raise wave.Error("WAV is not integer PCM")
        with wave.open(str(wav_path), "rb") as audio:
            rate = audio.getframerate()
            total_duration = audio.getnframes() / rate
            samples = _pcm_samples(audio)
    except (wave.Error, EOFError):
        # A .wav upload can be IEEE-float or WAVE_FORMAT_EXTENSIBLE. The app's
        # packaged PyAV decoder already normalizes these to mono 16-bit PCM.
        from assessment_runtime.media import write_wav
        with tempfile.TemporaryDirectory(prefix="vostavo-intensity-") as directory:
            decoded = Path(directory) / "decoded.wav"
            write_wav(wav_path, decoded)
            return load_audio_features(decoded, threshold_offset_db=threshold_offset_db)
    centers, values = _intensity_db(samples, rate, total_duration)
    if not len(values):
        return {"duration_sec": total_duration, "pauses": []}
    threshold = float(np.mean(values)) + threshold_offset_db
    times = []
    t = 0.0
    while t < total_duration:
        times.append(t)
        t += 0.01
    intensity = np.interp(times, centers, values, left=np.nan, right=np.nan)
    pauses = []
    in_pause = False
    pause_start = 0.0
    for t, value in zip(times, intensity):
        if np.isnan(value) or value < threshold:
            if not in_pause:
                in_pause = True
                pause_start = t
        elif in_pause:
            duration = t - pause_start
            if duration >= 0.3:
                pauses.append((pause_start, t, duration))
            in_pause = False
    if in_pause:
        duration = total_duration - pause_start
        if duration >= 0.3:
            pauses.append((pause_start, total_duration, duration))
    return {"duration_sec": total_duration, "pauses": pauses}
