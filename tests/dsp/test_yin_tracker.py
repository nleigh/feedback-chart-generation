"""Tests for src/dsp/yin_tracker.py alias."""

from __future__ import annotations

from src.dsp.yin_tracker import PitchFrame, YinPitchDetector


class TestYinTrackerAlias:
    """Test suite verifying yin_tracker module alias behavior."""

    def test_imports(self) -> None:
        """Verify symbols exported by yin_tracker alias."""
        detector = YinPitchDetector()
        assert detector.min_freq == 80.0
        frame = PitchFrame(
            f0_hz=440.0,
            midi_note=69,
            cents_offset=0.0,
            confidence=1.0,
            is_voiced=True,
            note_name="A4",
        )
        assert frame.midi_note == 69
