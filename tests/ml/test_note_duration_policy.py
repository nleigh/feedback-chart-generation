"""Analysis-window behavior at repeated attacks and invalid timing."""

from __future__ import annotations

import pytest

from src.ml.note_duration_policy import normalize_analysis_durations


class TestNormalizeAnalysisDurations:
    """Protect repetitions without treating analysis windows as chart sustains."""

    def test_extends_ticks_and_caps_both_unison_copies(self) -> None:
        notes = [{"t": 0.0, "d": 0.03, "midi": 60}] * 2 + [
            {"t": 0.05, "d": 0.1, "midi": 60},
            {"t": 0.02, "d": 0.03, "midi": 64},
        ]
        result = normalize_analysis_durations(notes)
        assert [n["d"] for n in result] == [0.05, 0.05, 0.1, 0.06]
        assert result[0]["original_duration_sec"] == 0.03
        assert notes[0]["d"] == 0.03

    def test_disabled_policy_preserves_overlap(self) -> None:
        notes = [{"t": t, "d": 1.0, "midi": 60} for t in (0, 0.1)]
        assert [n["d"] for n in normalize_analysis_durations(notes, 0)] == [1, 1]

    @pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf")])
    def test_rejects_invalid_duration(self, duration: float) -> None:
        with pytest.raises(ValueError):
            normalize_analysis_durations([{"t": 0, "d": duration, "midi": 60}])
