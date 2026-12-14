from __future__ import annotations

# ruff: noqa: E402

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("whisperx")

from src.ml.whisperx_runner import transcribe_lyrics


@pytest.fixture
def sample_stem_path(tmp_path):
    """Return a fake vocal-stem path for tests."""
    stem = tmp_path / "vocals.wav"
    stem.touch()
    return str(stem)


@pytest.fixture(autouse=True)
def mock_whisperx_module():
    mock_torch = MagicMock()
    mock_torch.load = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.serialization.add_safe_globals = MagicMock()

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
    mock_whisperx.align.return_value = (
        {
            "word_segments": [
                {"word": "hello", "start": 0.0, "end": 0.45},
                {"word": "world", "start": 0.5, "end": 1.0},
            ]
        },
        None,
    )
    mock_whisperx.DiarizationPipeline = MagicMock()

    with (
        patch("src.ml.whisperx_runner.whisperx", mock_whisperx),
        patch("src.ml.whisperx_runner.torch", mock_torch),
        patch("src.ml.whisperx_runner.pyphen.Pyphen.inserted") as mock_pyphen,
        patch.dict(
            "sys.modules",
            {"whisperx": mock_whisperx, "torch": mock_torch, "inspect": MagicMock()},
        ),
    ):

        def mock_inserted(word, hyphen="-"):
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

    def test_returns_list(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert isinstance(result, list)

    def test_returns_syllables(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert len(result) == 3

    def test_first_syllable(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert result[0]["w"] == "hel"

    def test_second_syllable(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert result[1]["w"] == "lo"

    def test_third_syllable(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert result[2]["w"] == "world"

    def test_syllable_has_keys(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        for syl in result:
            assert set(syl.keys()) == {"t", "d", "w"}

    def test_first_syllable_time(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert result[0]["t"] == 0.0

    def test_first_syllable_duration(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert abs(result[0]["d"] - 0.225) < 1e-4

    def test_second_syllable_time(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert abs(result[1]["t"] - 0.225) < 1e-4

    def test_second_syllable_duration(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert abs(result[1]["d"] - 0.225) < 1e-4

    def test_third_syllable_time(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert result[2]["t"] == 0.5

    def test_third_syllable_duration(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        assert abs(result[2]["d"] - 0.5) < 1e-4

    def test_sorted_by_time(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        times = [s["t"] for s in result]
        assert times == sorted(times)

    def test_loads_medium_model(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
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
            mock_whisperx.align.return_value = ({}, None)
            mock_whisperx.DiarizationPipeline = MagicMock()

            transcribe_lyrics(sample_stem_path)

            mock_whisperx.load_model.assert_called_once()
            call_args = mock_whisperx.load_model.call_args
            assert call_args.args[0] == "medium"
            assert call_args.kwargs.get("device") in ("cuda", "cpu")

    def test_transcribes_audio(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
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
            mock_whisperx.align.return_value = ({}, None)
            mock_whisperx.DiarizationPipeline = MagicMock()

            transcribe_lyrics(sample_stem_path)

            mock_whisperx.load_audio.assert_called_once_with(sample_stem_path)

    def test_calls_align(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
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
            mock_whisperx.align.return_value = ({}, None)
            mock_whisperx.DiarizationPipeline = MagicMock()

            transcribe_lyrics(sample_stem_path)

            assert mock_whisperx.align.called

    def test_uses_language_parameter(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "fr",
                "segments": [{"text": "hello world", "start": 0.0, "end": 1.0}],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.load_align_model.return_value = (
                "fake_align_model",
                "fake_metadata",
            )
            mock_whisperx.align.return_value = ({}, None)
            mock_whisperx.DiarizationPipeline = MagicMock()

            transcribe_lyrics(sample_stem_path, language="fr")

            mock_model.transcribe.assert_called()
            call_kwargs = mock_model.transcribe.call_args.kwargs
            assert call_kwargs.get("language") == "fr"


class TestFallbackAlignment:
    """Tests for the try/except fallback when alignment fails."""

    def test_fallback_on_unknown_language(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.side_effect = [
                {
                    "language": "unknown",
                    "segments": [{"text": "hello", "start": 0.0, "end": 0.5}],
                },
                {
                    "language": "en",
                    "segments": [{"text": "hello", "start": 0.0, "end": 0.5}],
                },
            ]
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.align.return_value = ({}, None)
            mock_whisperx.DiarizationPipeline = MagicMock()

            transcribe_lyrics(sample_stem_path)

            assert mock_model.transcribe.call_count == 2

    def test_fallback_on_align_exception(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "en",
                "segments": [{"text": "hello world", "start": 0.0, "end": 1.0}],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.align.side_effect = RuntimeError(
                "Audio bleed caused alignment failure"
            )
            mock_whisperx.DiarizationPipeline = MagicMock()

            result = transcribe_lyrics(sample_stem_path)

            assert len(result) == 3
            assert result[0]["w"] == "hel"
            assert result[1]["w"] == "lo"
            assert result[2]["w"] == "world"

    def test_empty_word_segments_returns_empty(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "en",
                "segments": [],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.align.return_value = ({"word_segments": []}, None)
            mock_whisperx.DiarizationPipeline = MagicMock()

            result = transcribe_lyrics(sample_stem_path)

            assert result == []

    def test_skips_empty_words(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "en",
                "segments": [{"text": "text", "start": 0.0, "end": 0.5}],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.load_align_model.return_value = (
                "fake_align_model",
                "fake_metadata",
            )
            mock_whisperx.align.return_value = (
                {
                    "word_segments": [
                        {"word": "", "start": 0.0, "end": 0.5},
                        {"word": "  ", "start": 0.5, "end": 1.0},
                    ]
                },
                None,
            )
            mock_whisperx.DiarizationPipeline = MagicMock()

            result = transcribe_lyrics(sample_stem_path)

            assert result == []

    def test_handles_zero_duration(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "en",
                "segments": [{"text": "test", "start": 0.5, "end": 0.5}],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.load_align_model.return_value = (
                "fake_align_model",
                "fake_metadata",
            )
            mock_whisperx.align.return_value = (
                {
                    "word_segments": [
                        {"word": "test", "start": 0.5, "end": 0.5},
                    ]
                },
                None,
            )
            mock_whisperx.DiarizationPipeline = MagicMock()

            result = transcribe_lyrics(sample_stem_path)

            assert len(result) == 1
            assert result[0]["d"] == 0.0


class TestSyllableSplitting:
    """Tests for pyphen-based syllable splitting."""

    def test_multisyllable_word(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "en",
                "segments": [{"text": "beautiful", "start": 0.0, "end": 0.6}],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.load_align_model.return_value = (
                "fake_align_model",
                "fake_metadata",
            )
            mock_whisperx.align.return_value = (
                {
                    "word_segments": [
                        {"word": "beautiful", "start": 0.0, "end": 0.6},
                    ]
                },
                None,
            )
            mock_whisperx.DiarizationPipeline = MagicMock()

            result = transcribe_lyrics(sample_stem_path)

            assert len(result) == 3
            assert result[0]["w"] == "beau"
            assert result[1]["w"] == "ti"
            assert result[2]["w"] == "ful"

    def test_duration_divided_evenly(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "en",
                "segments": [{"text": "beautiful", "start": 0.0, "end": 0.6}],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.load_align_model.return_value = (
                "fake_align_model",
                "fake_metadata",
            )
            mock_whisperx.align.return_value = (
                {
                    "word_segments": [
                        {"word": "beautiful", "start": 0.0, "end": 0.6},
                    ]
                },
                None,
            )
            mock_whisperx.DiarizationPipeline = MagicMock()

            result = transcribe_lyrics(sample_stem_path)

            expected_dur = 0.2
            for syl in result:
                assert abs(syl["d"] - expected_dur) < 1e-4

    def test_times_are_sequential(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "en",
                "segments": [{"text": "beautiful", "start": 0.0, "end": 0.6}],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.load_align_model.return_value = (
                "fake_align_model",
                "fake_metadata",
            )
            mock_whisperx.align.return_value = (
                {
                    "word_segments": [
                        {"word": "beautiful", "start": 0.0, "end": 0.6},
                    ]
                },
                None,
            )
            mock_whisperx.DiarizationPipeline = MagicMock()

            result = transcribe_lyrics(sample_stem_path)

            assert result[0]["t"] == 0.0
            assert result[1]["t"] == 0.2
            assert result[2]["t"] == 0.4

    def test_unhyphenatable_word_stays_whole(self, sample_stem_path):
        with patch("src.ml.whisperx_runner.whisperx") as mock_whisperx:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "language": "en",
                "segments": [{"text": "testword", "start": 0.0, "end": 0.5}],
            }
            mock_whisperx.load_model.return_value = mock_model
            mock_whisperx.load_audio.return_value = "fake_audio"
            mock_whisperx.load_align_model.return_value = (
                "fake_align_model",
                "fake_metadata",
            )
            mock_whisperx.align.return_value = (
                {
                    "word_segments": [
                        {"word": "testword", "start": 0.0, "end": 0.5},
                    ]
                },
                None,
            )
            mock_whisperx.DiarizationPipeline = MagicMock()

            result = transcribe_lyrics(sample_stem_path)

            assert len(result) == 1
            assert result[0]["w"] == "testword"
            assert abs(result[0]["d"] - 0.5) < 1e-4


class TestRounding:
    """Tests for time/duration rounding precision."""

    def test_time_rounded_to_4_decimals(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        for syl in result:
            t_str = str(syl["t"])
            if "." in t_str:
                decimal_places = len(t_str.split(".")[1])
                assert decimal_places <= 4

    def test_duration_rounded_to_4_decimals(self, sample_stem_path):
        result = transcribe_lyrics(sample_stem_path)
        for syl in result:
            d_str = str(syl["d"])
            if "." in d_str:
                decimal_places = len(d_str.split(".")[1])
                assert decimal_places <= 4


class TestBeatSnapping:
    """Tests for beat grid syllable lyric snapping."""

    def test_snaps_onset_within_threshold(self):
        from src.ml.whisperx_runner import snap_syllables_to_beats

        syllables = [{"t": 1.05, "d": 0.4, "w": "Hello"}]
        beats = [0.0, 1.0, 2.0]
        snapped = snap_syllables_to_beats(syllables, beats, threshold=0.08)

        assert snapped[0]["t"] == 1.0

    def test_does_not_snap_outside_threshold(self):
        from src.ml.whisperx_runner import snap_syllables_to_beats

        syllables = [{"t": 1.12, "d": 0.4, "w": "Hello"}]
        beats = [0.0, 1.0, 2.0]
        snapped = snap_syllables_to_beats(syllables, beats, threshold=0.08)

        assert snapped[0]["t"] == 1.12


class TestCpuFallback:
    """Test CPU fallback when CUDA execution fails."""

    def test_cuda_load_failure_falls_back_to_cpu(
        self, sample_stem_path, mock_whisperx_module
    ):
        call_count = 0
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "language": "en",
            "segments": [{"text": "hello", "start": 0.0, "end": 1.0}],
        }

        def mock_load_model(name, device=None, compute_type=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1 and device != "cpu":
                raise RuntimeError("CUDA out of memory")
            return mock_model

        mock_whisperx_module.load_model.side_effect = mock_load_model

        with patch("src.ml.whisperx_runner.torch.cuda.is_available", return_value=True):
            result = transcribe_lyrics(sample_stem_path)

        assert isinstance(result, list)
        assert call_count >= 2
        # Verify fallback call used cpu and int8
        last_call_kwargs = mock_whisperx_module.load_model.call_args[1]
        assert last_call_kwargs.get("device") == "cpu"
        assert last_call_kwargs.get("compute_type") == "int8"
