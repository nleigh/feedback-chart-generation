"""Later fret evidence cannot move attacks or sample beyond their duration."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.fret_lookahead import FRAME_DURATION, refine_attack_frets


class TestFretLookahead:
    """The experimental transform preserves event identity except for pitch."""

    def test_changes_fret_with_fixed_coordinates_and_fresh_confidence(self):
        notes = [{"time": 0.0, "sus": 0.2, "string": 1, "fret": 3, "confidence": 0.6}]
        frets = np.zeros((10, 6, 20))
        frets[2, 1, 4] = 0.9
        result = refine_attack_frets(notes, frets, offset=2)
        assert result == [{**notes[0], "fret": 4, "confidence": 0.9}]
        assert notes[0]["fret"] == 3

    @pytest.mark.parametrize("duration", [FRAME_DURATION, 2 * FRAME_DURATION])
    def test_cannot_sample_at_or_after_note_end(self, duration):
        note = {"time": 0.0, "sus": duration, "string": 0, "fret": 3}
        frets = np.zeros((10, 6, 20))
        frets[2, 0, 4] = 0.9
        assert refine_attack_frets([note], frets, offset=2) == [note]

    def test_low_confidence_does_not_replace_fret(self):
        note = {"time": 0.0, "sus": 0.2, "string": 0, "fret": 3}
        frets = np.zeros((10, 6, 20))
        frets[1, 0, 4] = 0.49
        assert refine_attack_frets([note], frets, offset=1) == [note]

    def test_recording_tail_retains_fret(self):
        note = {"time": 0.0, "sus": 0.2, "string": 0, "fret": 3}
        assert refine_attack_frets([note], np.zeros((1, 6, 20)), offset=2) == [note]

    @pytest.mark.parametrize("offset", [True, 0, 3, 1.0])
    def test_invalid_offset(self, offset):
        with pytest.raises(ValueError):
            refine_attack_frets([], np.zeros((10, 6, 20)), offset=offset)
