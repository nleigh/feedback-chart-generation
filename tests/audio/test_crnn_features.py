"""Real waveform preprocessing parity and source provenance checks."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from src.audio.crnn_features import compute_crnn_cqt
from src.ml.crnn_transcriber import _compute_cqt


class TestCRNNFeatures:
    """Training and serving use identical finite float32 features."""

    def test_real_waveform_serving_parity(self, tmp_path):
        path = tmp_path / "tone.wav"
        t = np.arange(22050) / 22050
        sf.write(path, 0.1 * np.sin(2 * np.pi * 220 * t), 22050)
        training = compute_crnn_cqt(str(path)).T
        serving = _compute_cqt(str(path)).T
        np.testing.assert_array_equal(training, serving)
        assert training.dtype == np.float32
        assert training.shape[1] == 168
        assert np.isfinite(training).all()

    @pytest.mark.parametrize("audio", [np.array([]), np.array([float("nan")])])
    def test_invalid_audio_rejected(self, monkeypatch, audio):
        monkeypatch.setattr(
            "src.audio.crnn_features.librosa.load", lambda *a, **kw: (audio, 22050)
        )
        with pytest.raises(ValueError, match="nonempty and finite"):
            compute_crnn_cqt("unused.wav")
