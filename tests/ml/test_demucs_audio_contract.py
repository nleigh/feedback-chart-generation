from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
import torch

from src.ml import demucs_runner


@pytest.fixture
def model() -> Iterator[MagicMock]:
    """Provide a CPU model double without loading weights or using a GPU."""
    instance = MagicMock(
        samplerate=44100,
        audio_channels=2,
        sources=["piano", "guitar", "vocals", "other", "bass", "drums"],
    )
    with (
        patch.object(demucs_runner, "_model", instance),
        patch.object(demucs_runner, "_device", torch.device("cpu")),
    ):
        yield instance


def _tone(rate: int, channels: int = 2) -> np.ndarray:
    time = np.arange(rate // 10, dtype=np.float32) / rate
    mono = 0.2 + 0.3 * np.sin(2 * np.pi * 440 * time)
    return mono if channels == 1 else np.column_stack([mono, mono])


class TestDemucsAudioContract:
    """Exercise actual resampling and WAV IO with controlled model outputs."""

    @pytest.mark.parametrize("rate", [22050, 44100, 48000])
    @pytest.mark.parametrize("channels", [1, 2])
    def test_rate_duration_pitch_and_scale_round_trip(
        self, tmp_path: Path, model: MagicMock, rate: int, channels: int
    ) -> None:
        source = tmp_path / "tone.wav"
        original = _tone(rate, channels)
        sf.write(source, original, rate, subtype="FLOAT")

        def infer(
            network: object, batch: torch.Tensor, **kwargs: object
        ) -> torch.Tensor:
            assert batch.shape == (1, 2, 4410)
            assert batch.dtype == torch.float32
            assert abs(float(batch.mean())) < 1e-6
            assert float(batch[0].mean(0).std()) == pytest.approx(1.0, abs=1e-6)
            return batch[:, None].repeat(1, 6, 1, 1)

        with patch.object(demucs_runner, "apply_model", side_effect=infer):
            result = demucs_runner.separate_stems(str(source))

        audio, output_rate = sf.read(result["guitar"], dtype="float32")
        assert output_rate == 44100
        assert audio.shape == (4410, 2)
        assert len(audio) / output_rate == pytest.approx(len(original) / rate)
        expected = _tone(44100)
        np.testing.assert_allclose(audio[32:-32], expected[32:-32], atol=2e-4)
        peak_bin = np.argmax(np.abs(np.fft.rfft(audio[:, 0] - audio[:, 0].mean())))
        assert peak_bin * output_rate / len(audio) == pytest.approx(440.0)
        assert sf.info(result["guitar"]).subtype == "FLOAT"

    def test_uses_model_source_order_and_preserves_float_headroom(
        self, tmp_path: Path, model: MagicMock
    ) -> None:
        source = tmp_path / "source.wav"
        data = _tone(44100)
        sf.write(source, data, 44100, subtype="FLOAT")
        reference = torch.from_numpy(data).t().mean(0)
        levels = torch.tensor([0.1, 1.5, 0.2, -0.3, 0.4, 0.5])
        normalized = (levels - reference.mean()) / reference.std()
        outputs = normalized.view(1, 6, 1, 1).expand(1, 6, 2, len(data))
        with patch.object(demucs_runner, "apply_model", return_value=outputs):
            result = demucs_runner.separate_stems(str(source))

        for name, level in zip(model.sources, levels):
            audio, _ = sf.read(result[name])
            np.testing.assert_allclose(audio, float(level), atol=1e-6)
        backing, _ = sf.read(result["backing"])
        np.testing.assert_allclose(backing, 10 ** (-1 / 20), atol=1e-6)
        assert max(sf.read(result["guitar"])[0][:, 0]) > 1

    @pytest.mark.parametrize("case", ["silence", "dc", "antiphase"])
    def test_degenerate_reference_remains_finite(
        self, tmp_path: Path, model: MagicMock, case: str
    ) -> None:
        data = np.zeros((4410, 2), dtype=np.float32)
        if case == "dc":
            data[:] = 0.25
        elif case == "antiphase":
            data = _tone(44100)
            data[:, 1] = -data[:, 0]
        source = tmp_path / "degenerate.wav"
        sf.write(source, data, 44100, subtype="FLOAT")

        def infer(
            network: object, batch: torch.Tensor, **kwargs: object
        ) -> torch.Tensor:
            assert torch.isfinite(batch).all()
            return batch[:, None].repeat(1, 6, 1, 1)

        with patch.object(demucs_runner, "apply_model", side_effect=infer):
            result = demucs_runner.separate_stems(str(source))
        audio, _ = sf.read(result["guitar"])
        np.testing.assert_allclose(audio, data, atol=1e-6)

    @pytest.mark.parametrize(
        "data",
        [
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
            np.zeros((100, 3), dtype=np.float32),
            np.full((100, 2), np.nan, dtype=np.float32),
            np.full((100, 2), np.inf, dtype=np.float32),
        ],
    )
    def test_rejects_invalid_input_before_loading_model(
        self, tmp_path: Path, data: np.ndarray
    ) -> None:
        with (
            patch.object(demucs_runner, "_model", None),
            patch(
                "src.ml.demucs_runner.read_audio_bounded", return_value=(data, 44100)
            ),
            patch.object(demucs_runner, "get_model") as load,
            patch.object(demucs_runner, "apply_model") as infer,
        ):
            with pytest.raises(ValueError, match="finite mono/stereo"):
                demucs_runner.separate_stems(str(tmp_path / "bad.wav"))
        load.assert_not_called()
        infer.assert_not_called()
        assert not (tmp_path / "bad_stems").exists()

    @pytest.mark.parametrize("fault", ["sources", "rate", "channels", "duplicates"])
    def test_rejects_unsupported_model_metadata(
        self, tmp_path: Path, model: MagicMock, fault: str
    ) -> None:
        if fault == "sources":
            model.sources[0] = "../escape"
        elif fault == "duplicates":
            model.sources[0] = "guitar"
        elif fault == "channels":
            model.audio_channels = 3
        else:
            model.samplerate = 0
        with (
            patch(
                "src.ml.demucs_runner.read_audio_bounded",
                return_value=(_tone(44100), 44100),
            ),
            patch.object(demucs_runner, "apply_model") as infer,
        ):
            with pytest.raises(ValueError, match="metadata"):
                demucs_runner.separate_stems(str(tmp_path / "bad.wav"))
        infer.assert_not_called()

    @pytest.mark.parametrize("fault", ["shape", "nan", "inf"])
    def test_rejects_invalid_model_output_before_writing(
        self, tmp_path: Path, model: MagicMock, fault: str
    ) -> None:
        outputs = torch.zeros(1, 6, 2, 4410)
        if fault == "shape":
            outputs = outputs[..., :-1]
        else:
            outputs[0, 0, 0, 0] = float(fault)
        with (
            patch(
                "src.ml.demucs_runner.read_audio_bounded",
                return_value=(_tone(44100), 44100),
            ),
            patch.object(demucs_runner, "apply_model", return_value=outputs),
            patch("soundfile.write") as write,
        ):
            with pytest.raises(RuntimeError, match="Demucs"):
                demucs_runner.separate_stems(str(tmp_path / "bad.wav"))
        write.assert_not_called()

    def test_repeated_runs_reuse_model(self, tmp_path: Path, model: MagicMock) -> None:
        with (
            patch.object(demucs_runner, "_model", None),
            patch.object(demucs_runner, "get_model", return_value=model) as load,
            patch("torch.cuda.is_available", return_value=False),
            patch(
                "src.ml.demucs_runner.read_audio_bounded",
                return_value=(_tone(44100), 44100),
            ),
            patch.object(
                demucs_runner, "apply_model", return_value=torch.zeros(1, 6, 2, 4410)
            ),
        ):
            for name in ("first.wav", "second.wav"):
                result = demucs_runner.separate_stems(str(tmp_path / name))
                assert len(result) == 7
        load.assert_called_once_with("htdemucs_6s")
