from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import pytest

from src.audio import gemma_preprocessing
from src.training.gemma_dataset import sha256_file

from src.audio.gemma_preprocessing import load_gemma_audio


def test_load_gemma_audio_resamples_and_converts_to_mono(tmp_path: Path) -> None:
    source = tmp_path / "stereo.wav"
    sf.write(source, np.ones((8000, 2), dtype=np.float32) * 0.25, 8000)

    audio = load_gemma_audio(source)

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert 15990 <= len(audio) <= 16010


class TestGemmaTrainingAudio:
    """Verify snapshot identity, finite samples and bounded training windows."""

    @pytest.mark.parametrize("rate", [True, 8000, 16000.0])
    def test_non_native_rate_rejected(self, rate: int) -> None:
        with pytest.raises(ValueError, match="sample_rate"):
            gemma_preprocessing.load_gemma_training_audio(
                "missing.wav", None, sample_rate=rate
            )

    def test_decode_uses_verified_snapshot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path, replacement = tmp_path / "audio.wav", tmp_path / "replacement.wav"
        sf.write(path, np.zeros(8000), 8000)
        sf.write(replacement, np.ones(8000) * 0.5, 8000)
        digest = sha256_file(path)
        changed = replacement.read_bytes()
        original = sf.SoundFile

        def replace_after_snapshot(*args, **kwargs):
            path.write_bytes(changed)
            return original(*args, **kwargs)

        monkeypatch.setattr(sf, "SoundFile", replace_after_snapshot)
        audio, evidence = gemma_preprocessing.load_gemma_training_audio(path, digest)
        assert not audio.any()
        assert evidence["source_sha256"] == digest
        assert sha256_file(path) != digest
        assert evidence["prepared_frames"] == 16000

    @pytest.mark.parametrize(
        "value", [0, -1, True, None, float("nan"), float("inf"), 31]
    )
    def test_invalid_duration_rejected_before_open(self, value: float) -> None:
        with pytest.raises(ValueError, match="max_seconds"):
            gemma_preprocessing.load_gemma_training_audio(
                "missing.wav", None, max_seconds=value
            )

    @pytest.mark.parametrize("kind", ["empty", "nonfinite", "bytes", "decoded"])
    def test_resource_and_content_bounds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        path = tmp_path / "audio.wav"
        audio = np.zeros(16000)
        if kind == "empty":
            audio = np.zeros(0)
        if kind == "nonfinite":
            audio[10] = float("nan")
        sf.write(path, audio, 16000, subtype="FLOAT")
        if kind == "bytes":
            monkeypatch.setattr(gemma_preprocessing, "MAX_TRAINING_AUDIO_BYTES", 32)
        if kind == "decoded":
            monkeypatch.setattr(gemma_preprocessing, "MAX_DECODED_TRAINING_SAMPLES", 32)
        with pytest.raises(ValueError):
            gemma_preprocessing.load_gemma_training_audio(path, sha256_file(path))

    def test_unchecked_diagnostic_is_identified(self, tmp_path: Path) -> None:
        path = tmp_path / "audio.wav"
        sf.write(path, np.zeros(16000), 16000)
        _, evidence = gemma_preprocessing.load_gemma_training_audio(path, None)
        assert evidence["checksum_verified"] is False
        assert evidence["quality_qualified"] is False
