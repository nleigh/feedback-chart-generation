from __future__ import annotations

# ruff: noqa: E402

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("basic_pitch")

from src.ml.basic_pitch_runner import extract_pitch, save_pitch_json


@pytest.fixture
def sample_stem_path(tmp_path):
    """Return a fake stem path for tests."""
    stem = tmp_path / "vocals.wav"
    stem.touch()
    return str(stem)


@pytest.fixture(autouse=True)
def mock_basic_pitch_predict():
    """Mock basic_pitch predict and model loading to return deterministic note events."""
    with (
        patch("src.ml.basic_pitch_runner.predict") as mock_predict,
        patch(
            "src.ml.basic_pitch_runner._get_basic_pitch_model", return_value=MagicMock()
        ),
    ):
        # Note event format: (start_time, end_time, pitch, amplitude)
        sample_event = (0.1, 0.7, 69, 0.8)
        mock_predict.return_value = (MagicMock(), MagicMock(), [sample_event])
        yield mock_predict


class TestExtractPitch:
    """Tests for extract_pitch function."""

    def test_returns_version_1(self, sample_stem_path):
        result = extract_pitch(sample_stem_path)
        assert result["version"] == 1

    def test_returns_notes_list(self, sample_stem_path):
        result = extract_pitch(sample_stem_path)
        assert isinstance(result["notes"], list)

    def test_note_count(self, sample_stem_path):
        result = extract_pitch(sample_stem_path)
        assert len(result["notes"]) == 1

    def test_first_note_time(self, sample_stem_path):
        result = extract_pitch(sample_stem_path)
        assert result["notes"][0]["t"] > 0.0

    def test_first_note_duration(self, sample_stem_path):
        result = extract_pitch(sample_stem_path)
        assert result["notes"][0]["d"] > 0.5

    def test_first_note_midi(self, sample_stem_path):
        result = extract_pitch(sample_stem_path)
        assert result["notes"][0]["midi"] == 69

    def test_note_dict_keys(self, sample_stem_path):
        result = extract_pitch(sample_stem_path)
        for note in result["notes"]:
            assert set(note.keys()) == {"t", "d", "midi"}

    def test_result_dict_keys(self, sample_stem_path):
        result = extract_pitch(sample_stem_path)
        assert set(result.keys()) == {"version", "notes"}

    def test_does_not_create_stray_sibling_dir(self, sample_stem_path):
        stem_dir = Path(sample_stem_path).parent / "vocals_basic_pitch"
        extract_pitch(sample_stem_path)
        assert not stem_dir.exists()


class TestEmptyNoteEvents:
    """Tests for edge cases with empty or unusual note events."""

    def test_empty_note_events(self, sample_stem_path):
        with patch("src.ml.basic_pitch_runner.predict") as mock_predict:
            mock_predict.return_value = (MagicMock(), MagicMock(), [])
            result = extract_pitch(sample_stem_path)

        assert result["version"] == 1
        assert result["notes"] == []


class TestSavePitchJson:
    """Tests for save_pitch_json function."""

    def test_saves_default_path(self, sample_stem_path):
        output = save_pitch_json(sample_stem_path)
        expected = str(Path(sample_stem_path).parent / "vocals_pitch.json")
        assert output == os.path.abspath(expected)
        assert Path(output).exists()

    def test_saves_custom_path(self, sample_stem_path, tmp_path):
        custom = str(tmp_path / "custom_pitch.json")
        output = save_pitch_json(sample_stem_path, custom)
        assert output == os.path.abspath(custom)
        assert Path(output).exists()

    def test_json_content_valid(self, sample_stem_path):
        output = save_pitch_json(sample_stem_path)
        with open(output, "r") as f:
            data = json.load(f)

        assert data["version"] == 1
        assert len(data["notes"]) == 1

    def test_json_has_notes(self, sample_stem_path):
        output = save_pitch_json(sample_stem_path)
        with open(output, "r") as f:
            data = json.load(f)

        for note in data["notes"]:
            assert "t" in note
            assert "d" in note
            assert "midi" in note

    def test_returns_absolute_path(self, sample_stem_path):
        output = save_pitch_json(sample_stem_path)
        assert os.path.isabs(output)


def test_inference_on_synthetic_concert_a(tmp_path: Path) -> None:
    """Run the real model and decoder on a generated two-second tone."""
    import numpy as np
    import soundfile as sf

    audio = tmp_path / "tone.wav"
    rate = 22050
    seconds = np.arange(2 * rate) / rate
    sf.write(audio, 0.35 * np.sin(2 * np.pi * 440 * seconds), rate)
    notes = extract_pitch(str(audio))["notes"]
    assert any(note["midi"] == 69 for note in notes)
