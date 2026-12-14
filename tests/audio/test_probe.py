from __future__ import annotations

import numpy as np
import soundfile as sf

from src.audio.probe import (
    is_silent_stem,
    probe_audio_duration,
    probe_audio_rms,
)


def test_probe_audio_duration(tmp_path) -> None:
    path = str(tmp_path / "tone.wav")
    sample_rate = 22050
    frames = sample_rate * 2
    data = np.zeros((frames, 2), dtype=np.float32)
    sf.write(path, data, sample_rate)
    assert probe_audio_duration(path) == 2.0


def test_probe_audio_duration_missing_file() -> None:
    assert probe_audio_duration("does-not-exist.wav") == 0.0


def test_probe_audio_rms_silence(tmp_path) -> None:
    path = str(tmp_path / "silent.wav")
    sf.write(path, np.zeros((22050, 2), dtype=np.float32), 22050)
    assert probe_audio_rms(path) == 0.0
    assert is_silent_stem(path) is True


def test_probe_audio_rms_audible(tmp_path) -> None:
    path = str(tmp_path / "tone.wav")
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(22050) / 22050)
    sf.write(path, np.stack([tone, tone], axis=1).astype(np.float32), 22050)
    assert probe_audio_rms(path) > 0.1
    assert is_silent_stem(path) is False


def test_silent_stem_keeps_missing_and_unreadable(tmp_path) -> None:
    assert probe_audio_rms(str(tmp_path / "missing.wav")) == 0.0
    assert is_silent_stem(str(tmp_path / "missing.wav")) is False
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not-audio")
    assert is_silent_stem(str(corrupt)) is False
