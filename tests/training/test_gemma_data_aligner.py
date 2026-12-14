from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from src.models.chart import CanonicalNote
from src.training.gemma_data_aligner import (
    ALIGNMENT_CONTRACT_VERSION,
    align_audio_and_xml,
    save_aligned_pairs,
)


class TestGemmaDataAligner:
    """Tests for Gemma 4 Data Aligner."""

    @pytest.mark.parametrize("time_key", ["t", "time", "time_seconds"])
    @pytest.mark.parametrize("duration_key", ["d", "sus", "sustain", "duration"])
    def test_local_coordinates_clip_carry_and_preserve_source(
        self, time_key: str, duration_key: str
    ) -> None:
        notes = [{time_key: 7.5, duration_key: 12, "s": 5, "f": 24}]
        original = deepcopy(notes)
        windows = align_audio_and_xml(notes, 19)
        assert notes == original
        assert [window["start_time"] for window in windows] == [0, 8, 16]
        assert [window["end_time"] for window in windows] == [10, 18, 19]
        for window, onset, duration, carry in zip(
            windows, [7.5, 0, 0], [2.5, 10, 3], [False, True, True]
        ):
            assert window["alignment_contract_version"] == ALIGNMENT_CONTRACT_VERSION
            note = window["notes"][0]
            canonical = CanonicalNote.model_validate(note)
            assert (canonical.t, canonical.d, canonical.string, canonical.fret) == (
                onset,
                duration,
                5,
                24,
            )
            assert note["source_time"] == 7.5
            assert note["source_duration"] == 12
            assert note["carry_in"] is carry
            assert note["time_local"] == onset

    def test_half_open_boundaries_keep_true_onsets_and_duplicates(self) -> None:
        notes = [
            {"t": 0, "d": 8, "string": 0, "fret": 0},
            {"t": 8, "string": 1, "fret": 1},
            {"t": 8, "string": 1, "fret": 1},
            {"t": 16, "string": 2, "fret": 2},
        ]
        windows = align_audio_and_xml(notes, 16, window_duration=8, overlap=0)
        assert [window["notes_count"] for window in windows] == [1, 2]
        assert all(not note["carry_in"] for note in windows[1]["notes"])
        assert all(note["time"] == 0 for note in windows[1]["notes"])

    @pytest.mark.parametrize("field", ["total_duration", "window_duration", "overlap"])
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), True, None])
    def test_reject_invalid_window_parameters(self, field: str, value: float) -> None:
        kwargs = {"total_duration": 20, "window_duration": 10, "overlap": 2}
        kwargs[field] = value
        with pytest.raises(ValueError, match="finite seconds"):
            align_audio_and_xml([], **kwargs)

    def test_reject_excessive_windows_and_negative_recording(self) -> None:
        with pytest.raises(ValueError, match="MAX_ALIGNMENT_WINDOWS"):
            align_audio_and_xml([], 20, window_duration=1e-300, overlap=0)
        with pytest.raises(ValueError, match="total_duration must be non-negative"):
            align_audio_and_xml([], -1)
        assert align_audio_and_xml([], 0) == []

    @pytest.mark.parametrize(
        "note",
        [
            {"t": 1, "time": 2, "string": 0, "fret": 0},
            {"t": 1, "string": 0, "fret": 0.5},
            {"t": 1, "string": True, "fret": 0},
            {"string": 0, "fret": 0},
            {"t": float("nan"), "string": 0, "fret": 0},
        ],
    )
    def test_reject_invalid_notes_even_in_empty_recording(self, note: dict) -> None:
        with pytest.raises(ValueError):
            align_audio_and_xml([note], 0)

    def test_submillisecond_onset_is_not_rounded(self) -> None:
        note = {"time": 8.000012345, "string": 0, "fret": 0}
        local = align_audio_and_xml([note], 10)[1]["notes"][0]
        assert local["time"] == note["time"] - 8

    def test_positive_recording_survives_ratio_underflow(self) -> None:
        windows = align_audio_and_xml([], 1e-300, window_duration=1e300, overlap=0)
        assert len(windows) == 1
        assert windows[0]["end_time"] == 1e-300

    def test_align_audio_and_xml_windows(self):
        sample_notes = [
            {"time": 1.0, "string": 0, "fret": 5, "sustain": 0.5},
            {"time": 5.5, "string": 1, "fret": 7, "sustain": 0.0},
            {"time": 12.0, "string": 2, "fret": 3, "sustain": 1.0},
        ]
        total_duration = 20.0

        windows = align_audio_and_xml(
            sample_notes, total_duration, window_duration=10.0, overlap=2.0
        )

        assert len(windows) > 0
        assert windows[0]["start_time"] == 0.0
        assert windows[0]["end_time"] == 10.0
        assert windows[0]["notes_count"] == 2

        # Check local timestamp calculation
        first_note = windows[0]["notes"][0]
        assert first_note["time_local"] == 1.0

    def test_save_aligned_pairs(self, tmp_path: Path):
        output_file = tmp_path / "aligned_pairs.json"
        pairs = [{"window_index": 0, "notes": []}]

        save_aligned_pairs(pairs, str(output_file))

        assert output_file.exists()
        loaded = json.loads(output_file.read_text())
        assert len(loaded) == 1

    def test_invalid_overlap_raises_value_error(self):
        import pytest

        with pytest.raises(
            ValueError, match="overlap must be strictly less than window_duration"
        ):
            align_audio_and_xml([], 20.0, window_duration=10.0, overlap=10.0)

        with pytest.raises(ValueError, match="overlap must be non-negative"):
            align_audio_and_xml([], 20.0, window_duration=10.0, overlap=-1.0)
