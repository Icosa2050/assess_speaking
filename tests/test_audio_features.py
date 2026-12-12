"""Deterministic pause extraction checks, independent of Praat."""

from pathlib import Path
import struct
import wave

import numpy as np
import pytest

from assessment_runtime.audio_features import load_audio_features


def _write_wav(path: Path, samples: np.ndarray, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


@pytest.mark.parametrize("gap, expected", [(0.2, None), (0.3, None), (0.5, (0.74, 1.17)),
                                            (1.0, (0.74, 1.67))])
@pytest.mark.parametrize("kind", ["tone", "noise"])
def test_synthetic_gap_boundaries(tmp_path: Path, gap: float, expected: tuple[float, float] | None,
                                  kind: str) -> None:
    rate = 16000
    t = np.arange(int(0.7 * rate)) / rate
    voiced = (0.35 * np.sin(2 * np.pi * 220 * t) if kind == "tone"
              else 0.12 * np.random.default_rng(20261212).standard_normal(len(t)))
    path = tmp_path / "gap.wav"
    _write_wav(path, np.concatenate((voiced, np.zeros(round(gap * rate)), voiced)))
    result = load_audio_features(path)
    assert result["duration_sec"] == pytest.approx(1.4 + gap)
    if expected is None:
        assert result["pauses"] == []
    else:
        assert len(result["pauses"]) == 1
        start, end, duration = result["pauses"][0]
        assert start == pytest.approx(expected[0], abs=0.01)
        assert end == pytest.approx(expected[1], abs=0.01)
        assert duration == pytest.approx(end - start)


def test_silence_and_short_audio(tmp_path: Path) -> None:
    for length in (0.05, 2.0):
        path = tmp_path / "silence.wav"
        _write_wav(path, np.zeros(round(length * 16000)))
        assert load_audio_features(path) == {"duration_sec": length, "pauses": []}


def test_synthetic_tts_fixture_pause_boundaries() -> None:
    root = Path(__file__).resolve().parents[1]
    result = load_audio_features(root / "samples/cefr/en/B2/remote_work.wav")
    assert len(result["pauses"]) == 2
    for pause, expected in zip(result["pauses"], ((7.19, 7.61), (15.48, 15.81))):
        assert pause[:2] == pytest.approx(expected, abs=0.02)


def test_float_wav_is_decoded_by_packaged_media_path(tmp_path: Path) -> None:
    rate = 16000
    t = np.arange(int(0.7 * rate)) / rate
    voiced = 0.35 * np.sin(2 * np.pi * 220 * t)
    samples = np.concatenate((voiced, np.zeros(rate // 2), voiced))
    payload = samples.astype('<f4').tobytes()
    fmt = struct.pack('<HHIIHH', 3, 1, rate, rate * 4, 4, 32)
    path = tmp_path / 'float.wav'
    path.write_bytes(b'RIFF' + struct.pack('<I', 4 + 8 + len(fmt) + 8 + len(payload)) + b'WAVE'
                     + b'fmt ' + struct.pack('<I', len(fmt)) + fmt
                     + b'data' + struct.pack('<I', len(payload)) + payload)
    with pytest.raises(wave.Error):
        with wave.open(str(path), 'rb'):
            pass
    result = load_audio_features(path)
    assert result['duration_sec'] == pytest.approx(1.9, abs=0.001)
    assert len(result['pauses']) == 1
    assert result['pauses'][0][:2] == pytest.approx((0.74, 1.17), abs=0.02)
