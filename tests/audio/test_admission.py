from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from src.audio import admission
from src.audio.admission import (
    AudioAdmissionError,
    AudioLimits,
    bounded_blocks,
    read_audio_bounded,
)
from src.audio.probe import is_silent_stem, probe_audio_rms


class TestAudioAdmission:
    """Exercise real compressed headers and bounded decoder calls before models."""

    @pytest.mark.parametrize(
        "limits,shape",
        [
            (AudioLimits(max_frames=10), (11, 44100, 2)),
            (AudioLimits(max_sample_rate=48000), (10, 192000, 2)),
            (AudioLimits(), (10, 44100, 3)),
            (AudioLimits(max_duration_seconds=1), (44101, 44100, 2)),
            (AudioLimits(max_decoded_bytes=8), (2, 44100, 2)),
        ],
    )
    def test_dimensions_have_independent_limits(self, limits, shape):
        with pytest.raises(AudioAdmissionError):
            limits.validate(*shape)

    def test_compressed_expansion_rejected_before_allocation_or_decode(
        self, tmp_path, monkeypatch
    ):
        path = tmp_path / "compressed.flac"
        sf.write(path, np.zeros((65536, 2), dtype=np.float32), 44100)
        assert path.stat().st_size < 4096
        allocate = MagicMock(side_effect=AssertionError("allocation before admission"))
        decode = MagicMock(side_effect=AssertionError("decode before admission"))
        monkeypatch.setattr(
            admission, "np", SimpleNamespace(empty=allocate, float32=np.float32)
        )
        monkeypatch.setattr(sf.SoundFile, "read", decode)
        with pytest.raises(AudioAdmissionError, match="decoded-byte"):
            read_audio_bounded(path, AudioLimits(max_decoded_bytes=4096))
        allocate.assert_not_called()
        decode.assert_not_called()

    def test_real_bounded_read_preserves_float_samples(self, tmp_path):
        path = tmp_path / "signal.wav"
        source = np.linspace(-0.5, 0.5, 40000, dtype=np.float32).reshape(-1, 2)
        sf.write(path, source, 44100, subtype="FLOAT")
        actual, rate = read_audio_bounded(path)
        assert rate == 44100
        np.testing.assert_array_equal(actual, source)

    def test_rms_uses_small_reads_and_preserves_result(self, tmp_path, monkeypatch):
        path = tmp_path / "signal.wav"
        source = np.full((50000, 2), 0.25, dtype=np.float32)
        sf.write(path, source, 44100, subtype="FLOAT")
        original = sf.SoundFile.read
        sizes = []

        def read(handle, frames, **kwargs):
            sizes.append(frames)
            return original(handle, frames, **kwargs)

        monkeypatch.setattr(sf.SoundFile, "read", read)
        assert probe_audio_rms(str(path)) == pytest.approx(0.25)
        assert len(sizes) > 2 and max(sizes) <= admission.BLOCK_FRAMES

    def test_nonfinite_stem_is_not_dropped_as_silence(self, tmp_path):
        path = tmp_path / "nonfinite.wav"
        sf.write(
            path, np.array([np.nan, np.inf], dtype=np.float32), 44100, subtype="FLOAT"
        )
        assert is_silent_stem(str(path)) is False
        with pytest.raises(AudioAdmissionError):
            read_audio_bounded(path)

    @pytest.mark.parametrize(
        "blocks",
        [
            [np.zeros((1, 2)), np.zeros((0, 2))],
            [np.zeros((3, 2))],
            [np.zeros((2, 3))],
        ],
    )
    def test_decoder_count_and_shape_must_match_metadata(self, blocks):
        handle = SimpleNamespace(
            frames=2, samplerate=44100, channels=2, read=MagicMock(side_effect=blocks)
        )
        with pytest.raises(AudioAdmissionError):
            list(bounded_blocks(handle))

    def test_demucs_rejects_real_multichannel_header_before_model(
        self, tmp_path, monkeypatch
    ):
        from src.ml import demucs_runner

        path = tmp_path / "multichannel.wav"
        sf.write(path, np.zeros((10, 3), dtype=np.float32), 44100)
        load = MagicMock(side_effect=AssertionError("model loaded before admission"))
        monkeypatch.setattr(demucs_runner, "_model", None)
        monkeypatch.setattr(demucs_runner, "get_model", load)
        with pytest.raises(AudioAdmissionError, match="channel"):
            demucs_runner.separate_stems(str(path))
        load.assert_not_called()
