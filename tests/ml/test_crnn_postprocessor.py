from __future__ import annotations

from unittest.mock import patch

import numpy as np

from src.ml import crnn_postprocessor


def _approx(actual, expected, tol=1e-3):
    return abs(actual - expected) < tol


class TestExtractNotesFromLogits:
    """Test peak-picking post-processor."""

    def _make_logits(self, shape: tuple) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)

    def test_empty_when_below_threshold(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[:, 0, 5] = 0.3
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert notes == []

    def test_single_isolated_peak(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[50, 0, 5] = 0.9
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 1
        note = notes[0]
        assert note["string"] == 0
        assert note["fret"] == 5
        assert note["confidence"] == 0.9
        assert _approx(note["time"], 50 * crnn_postprocessor.FRAME_DURATION)
        assert _approx(note["sus"], 1 * crnn_postprocessor.FRAME_DURATION)

    def test_plateau_one_peak_with_sustain(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[20:29, 2, 10] = 0.7
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 1
        assert notes[0]["string"] == 2
        assert notes[0]["fret"] == 10
        assert _approx(notes[0]["time"], 20 * crnn_postprocessor.FRAME_DURATION)
        assert _approx(notes[0]["sus"], 9 * crnn_postprocessor.FRAME_DURATION)

    def test_multiple_strings_detected(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.8
        logits[20:24, 1, 7] = 0.9
        logits[30:34, 5, 12] = 0.7
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 3

    def test_same_string_multiple_frets(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.8
        logits[20:24, 0, 10] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 2
        frets = [n["fret"] for n in notes]
        assert frets == [5, 10]

    def test_results_sorted_by_time(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[40:44, 1, 7] = 0.8
        logits[10:14, 0, 5] = 0.8
        logits[70:74, 5, 15] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        times = [n["time"] for n in notes]
        assert times == sorted(times)

    def test_threshold_filters_low_peaks(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10, 0, 5] = 0.4
        logits[20, 0, 5] = 0.6
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 1
        assert _approx(notes[0]["time"], 20 * crnn_postprocessor.FRAME_DURATION)

    def test_confidence_is_peak_value(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[32, 0, 5] = 0.95
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 1
        assert notes[0]["confidence"] == 0.95

    def test_custom_threshold(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.75
        notes_low = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        notes_high = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.8)
        assert len(notes_low) == 1
        assert len(notes_high) == 0

    def test_default_threshold_recovers_mid_confidence_peaks(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.35
        notes = crnn_postprocessor.extract_notes_from_logits(logits)
        assert len(notes) == 1
        assert notes[0]["string"] == 0
        assert notes[0]["fret"] == 5

    def test_dict_keys_present(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        expected_keys = {"time", "string", "fret", "sus", "confidence"}
        for note in notes:
            assert set(note.keys()) == expected_keys

    def test_all_strings_iterated(self) -> None:
        logits = self._make_logits((50, 6, 20))
        for s in range(6):
            logits[10:14, s, 0] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        strings_seen = {n["string"] for n in notes}
        assert strings_seen == {0, 1, 2, 3, 4, 5}

    def test_all_frets_iterated(self) -> None:
        logits = self._make_logits((100, 6, 20))
        for f in range(20):
            logits[1 + 4 * f : 4 + 4 * f, 0, f] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        frets_seen = {n["fret"] for n in notes}
        assert frets_seen == set(range(20))

    def test_simultaneous_frets_choose_strongest_candidate(self) -> None:
        logits = self._make_logits((30, 6, 20))
        logits[10:14, 0, 0] = 0.35
        logits[10:14, 0, 7] = 0.6
        notes = crnn_postprocessor.extract_notes_from_logits(logits)
        assert len(notes) == 1
        assert notes[0]["fret"] == 7

    def test_frame_duration_value(self) -> None:
        assert crnn_postprocessor.FRAME_DURATION == 512 / 22050

    def test_rising_peak_detected(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[30, 0, 5] = 0.6
        logits[31, 0, 5] = 0.7
        logits[32, 0, 5] = 0.95
        logits[33, 0, 5] = 0.5
        logits[34, 0, 5] = 0.3
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 1
        assert notes[0]["confidence"] == 0.95
        assert _approx(notes[0]["time"], 32 * crnn_postprocessor.FRAME_DURATION)
        assert _approx(notes[0]["sus"], 2 * crnn_postprocessor.FRAME_DURATION)

    def test_sus_stops_at_threshold_drop(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[20, 0, 5] = 0.8
        logits[21, 0, 5] = 0.7
        logits[22, 0, 5] = 0.6
        logits[23, 0, 5] = 0.4
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 1
        assert _approx(notes[0]["sus"], 3 * crnn_postprocessor.FRAME_DURATION)

    def test_find_peaks_used(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[50:54, 0, 5] = 0.8
        with patch(
            "src.ml.crnn_postprocessor.find_peaks", return_value=([], {})
        ) as mock_peaks:
            crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
            mock_peaks.assert_called()
            assert mock_peaks.call_args[1]["height"] == 0.5
            assert mock_peaks.call_args[1]["plateau_size"] == (1, None)

    def test_adaptive_threshold_recovers_notes(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[30:35, 1, 3] = 0.38  # Below standard 0.5, but above 0.35 step
        notes_non_adaptive = crnn_postprocessor.extract_notes_from_logits(
            logits, threshold=0.5, adaptive=False
        )
        assert len(notes_non_adaptive) == 0

        notes_adaptive = crnn_postprocessor.extract_notes_from_logits(
            logits, threshold=0.5, adaptive=True, min_threshold=0.3
        )
        assert len(notes_adaptive) == 1
        assert notes_adaptive[0]["string"] == 1
        assert notes_adaptive[0]["fret"] == 3

    def test_adaptive_threshold_respects_min_threshold(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[30:35, 1, 3] = 0.22  # Below min_threshold 0.25
        notes = crnn_postprocessor.extract_notes_from_logits(
            logits, threshold=0.5, adaptive=True, min_threshold=0.25
        )
        assert len(notes) == 0


class TestMergeGapFrames:
    """Tests for sub-threshold gap bridging between same-pitch notes."""

    def _make_logits(self, shape: tuple) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)

    def test_merge_does_not_cross_an_intervening_fret(self) -> None:
        logits = self._make_logits((40, 6, 20))
        logits[10:14, 0, 5] = 0.8
        logits[14:15, 0, 7] = 0.9
        logits[15:19, 0, 5] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(logits, merge_gap_frames=2)
        assert [n["fret"] for n in notes] == [5, 7, 5]

    def test_adjacent_notes_merged(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.8
        logits[15:19, 0, 5] = 0.9
        notes = crnn_postprocessor.extract_notes_from_logits(
            logits, threshold=0.5, merge_gap_frames=2
        )
        assert len(notes) == 1
        assert _approx(notes[0]["time"], 10 * crnn_postprocessor.FRAME_DURATION)
        assert _approx(notes[0]["sus"], 9 * crnn_postprocessor.FRAME_DURATION)
        assert notes[0]["confidence"] == 0.9

    def test_distant_notes_kept_separate(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.8
        logits[20:24, 0, 5] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(
            logits, threshold=0.5, merge_gap_frames=2
        )
        assert len(notes) == 2

    def test_different_pitch_not_merged(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.8
        logits[15:19, 0, 7] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(
            logits, threshold=0.5, merge_gap_frames=2
        )
        assert len(notes) == 2

    def test_merge_disabled_by_default(self) -> None:
        logits = self._make_logits((100, 6, 20))
        logits[10:14, 0, 5] = 0.8
        logits[15:19, 0, 5] = 0.8
        notes = crnn_postprocessor.extract_notes_from_logits(logits, threshold=0.5)
        assert len(notes) == 2
