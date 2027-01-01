from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from src.ml.whisperx_runner import transcribe_lyrics


@pytest.fixture
def sample_stem_path(tmp_path: Path) -> str:
    """Return a fake vocal-stem path for tests."""
    stem = tmp_path / "vocals.wav"
    stem.touch()
    return str(stem)


@pytest.fixture(autouse=True)
def mock_whisperx_module() -> Iterator[MagicMock]:
    """Supply WhisperX results without loading weights or changing global imports."""
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False

    mock_whisperx = MagicMock()
    mock_model = MagicMock()
    mock_model.transcribe.return_value = {
        "language": "en",
        "segments": [{"text": "hello world", "start": 0.0, "end": 1.0}],
    }
    mock_whisperx.load_model.return_value = mock_model
    mock_whisperx.load_audio.return_value = "fake_audio"
    mock_whisperx.load_align_model.return_value = (
        "fake_align_model",
        "fake_metadata",
    )
    mock_whisperx.align.return_value = {
        "segments": mock_model.transcribe.return_value["segments"],
        "word_segments": [
            {"word": "hello", "start": 0.0, "end": 0.45},
            {"word": "world", "start": 0.5, "end": 1.0},
        ],
    }

    with (
        patch("src.ml.whisperx_runner.whisperx", mock_whisperx),
        patch("src.ml.whisperx_runner.torch", mock_torch),
        patch("src.ml.whisperx_runner.pyphen.Pyphen.inserted") as mock_pyphen,
    ):

        def mock_inserted(word: str, hyphen: str = "-") -> str:
            if word == "hello":
                return f"hel{hyphen}lo"
            elif word == "testword":
                return "testword"
            elif word == "beautiful":
                return f"beau{hyphen}ti{hyphen}ful"
            return word

        mock_pyphen.side_effect = mock_inserted
        yield mock_whisperx


class TestTranscribeLyrics:
    """Tests for transcribe_lyrics function."""

    def test_returns_list(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert isinstance(result, list)

    def test_returns_syllables(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert len(result) == 3

    def test_first_syllable(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert result[0]["w"] == "hel"

    def test_second_syllable(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert result[1]["w"] == "lo"

    def test_third_syllable(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert result[2]["w"] == "world"

    def test_syllable_has_keys(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        for syl in result:
            assert set(syl.keys()) == {"t", "d", "w"}

    def test_first_syllable_time(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert result[0]["t"] == 0.0

    def test_first_syllable_duration(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert abs(result[0]["d"] - 0.225) < 1e-4

    def test_second_syllable_time(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert abs(result[1]["t"] - 0.225) < 1e-4

    def test_second_syllable_duration(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert abs(result[1]["d"] - 0.225) < 1e-4

    def test_third_syllable_time(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert result[2]["t"] == 0.5

    def test_third_syllable_duration(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        assert abs(result[2]["d"] - 0.5) < 1e-4

    def test_sorted_by_time(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        times = [s["t"] for s in result]
        assert times == sorted(times)

    def test_loads_medium_model(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        transcribe_lyrics(sample_stem_path)
        mock_whisperx_module.load_model.assert_called_once_with(
            "medium", device="cpu", compute_type="int8"
        )

    def test_transcribes_audio(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        transcribe_lyrics(sample_stem_path)
        mock_whisperx_module.load_audio.assert_called_once_with(sample_stem_path)
        mock_whisperx_module.load_model.return_value.transcribe.assert_called_once_with(
            "fake_audio", language="en"
        )

    def test_calls_align(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        transcribe_lyrics(sample_stem_path)
        model = mock_whisperx_module.load_model.return_value
        mock_whisperx_module.align.assert_called_once_with(
            model.transcribe.return_value["segments"],
            "fake_align_model",
            "fake_metadata",
            "fake_audio",
            device="cpu",
            return_char_alignments=False,
        )

    def test_uses_language_parameter(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        model = mock_whisperx_module.load_model.return_value
        model.transcribe.return_value["language"] = "fr"
        transcribe_lyrics(sample_stem_path, language="fr")
        model.transcribe.assert_called_once_with("fake_audio", language="fr")
        mock_whisperx_module.load_align_model.assert_called_once_with(
            language_code="fr", device="cpu"
        )

    def test_missing_backend(self, sample_stem_path: str) -> None:
        with (
            patch("src.ml.whisperx_runner.whisperx", None),
            pytest.raises(RuntimeError, match="whisperx module is not available"),
        ):
            transcribe_lyrics(sample_stem_path)


class TestFallbackAlignment:
    """Distinguish failed alignment from a successful result with no words."""

    def test_fallback_on_unknown_language(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        model = mock_whisperx_module.load_model.return_value
        response = model.transcribe.return_value
        model.transcribe.side_effect = [dict(response, language="unknown"), response]
        assert transcribe_lyrics(sample_stem_path)
        assert model.transcribe.call_args_list == [
            call("fake_audio", language="en"),
            call("fake_audio", language=None),
        ]
        mock_whisperx_module.load_align_model.assert_called_once_with(
            language_code="en", device="cpu"
        )

    def test_fallback_on_align_exception(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        mock_whisperx_module.align.side_effect = RuntimeError("Alignment failed")
        assert transcribe_lyrics(sample_stem_path) == [
            {"w": "hel", "t": 0.0, "d": 0.25},
            {"w": "lo", "t": 0.25, "d": 0.25},
            {"w": "world", "t": 0.5, "d": 0.5},
        ]

    def test_empty_transcript_skips_alignment(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        model = mock_whisperx_module.load_model.return_value
        model.transcribe.return_value["segments"] = []
        assert transcribe_lyrics(sample_stem_path) == []
        mock_whisperx_module.load_align_model.assert_not_called()

    def test_empty_word_segments_returns_empty(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        mock_whisperx_module.align.return_value["word_segments"] = []
        assert transcribe_lyrics(sample_stem_path) == []
        mock_whisperx_module.align.assert_called_once()

    def test_skips_empty_words(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        mock_whisperx_module.align.return_value["word_segments"] = [
            {"word": "", "start": 0.0, "end": 0.5},
            {"word": "  ", "start": 0.5, "end": 1.0},
        ]
        assert transcribe_lyrics(sample_stem_path) == []

    def test_handles_zero_duration(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        mock_whisperx_module.align.return_value["word_segments"] = [
            {"word": "test", "start": 0.5, "end": 0.5},
        ]
        assert transcribe_lyrics(sample_stem_path) == [
            {"t": 0.5, "d": 0.0, "w": "test"}
        ]


class TestSyllableSplitting:
    """Check word splitting against aligned word timings."""

    @pytest.fixture
    def syllables(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> list[dict[str, object]]:
        mock_whisperx_module.align.return_value["word_segments"] = [
            {"word": "beautiful", "start": 0.0, "end": 0.6},
        ]
        return transcribe_lyrics(sample_stem_path)

    def test_multisyllable_word(self, syllables: list[dict[str, object]]) -> None:
        assert [item["w"] for item in syllables] == ["beau", "ti", "ful"]

    def test_duration_divided_evenly(self, syllables: list[dict[str, object]]) -> None:
        assert [item["d"] for item in syllables] == [0.2, 0.2, 0.2]

    def test_times_are_sequential(self, syllables: list[dict[str, object]]) -> None:
        assert [item["t"] for item in syllables] == [0.0, 0.2, 0.4]

    def test_unhyphenatable_word_stays_whole(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        mock_whisperx_module.align.return_value["word_segments"] = [
            {"word": "testword", "start": 0.0, "end": 0.5},
        ]
        assert transcribe_lyrics(sample_stem_path) == [
            {"w": "testword", "t": 0.0, "d": 0.5}
        ]


class TestRounding:
    """Tests for time/duration rounding precision."""

    def test_time_rounded_to_4_decimals(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        for syl in result:
            t_str = str(syl["t"])
            if "." in t_str:
                decimal_places = len(t_str.split(".")[1])
                assert decimal_places <= 4

    def test_duration_rounded_to_4_decimals(self, sample_stem_path: str) -> None:
        result = transcribe_lyrics(sample_stem_path)
        for syl in result:
            d_str = str(syl["d"])
            if "." in d_str:
                decimal_places = len(d_str.split(".")[1])
                assert decimal_places <= 4


class TestBeatSnapping:
    """Tests for beat grid syllable lyric snapping."""

    def test_snaps_onset_within_threshold(self) -> None:
        from src.ml.whisperx_runner import snap_syllables_to_beats

        syllables = [{"t": 1.05, "d": 0.4, "w": "Hello"}]
        beats = [0.0, 1.0, 2.0]
        snapped = snap_syllables_to_beats(syllables, beats, threshold=0.08)

        assert snapped[0]["t"] == 1.0

    def test_does_not_snap_outside_threshold(self) -> None:
        from src.ml.whisperx_runner import snap_syllables_to_beats

        syllables = [{"t": 1.12, "d": 0.4, "w": "Hello"}]
        beats = [0.0, 1.0, 2.0]
        snapped = snap_syllables_to_beats(syllables, beats, threshold=0.08)

        assert snapped[0]["t"] == 1.12


class TestCpuFallback:
    """Test CPU fallback when CUDA execution fails."""

    def test_cuda_load_failure_falls_back_to_cpu(
        self, sample_stem_path: str, mock_whisperx_module: MagicMock
    ) -> None:
        load = mock_whisperx_module.load_model
        load.side_effect = [RuntimeError("CUDA out of memory"), load.return_value]
        with patch("src.ml.whisperx_runner._can_use_cuda", return_value=True):
            assert transcribe_lyrics(sample_stem_path)
        assert load.call_args_list == [
            call("medium", device="cuda", compute_type="float16"),
            call("medium", device="cpu", compute_type="int8"),
        ]
