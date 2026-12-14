"""Attack rescue binds new segments to a unique fret at the proposed start."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from src.ml.attack_rescue import select_attack_rescued_notes
from src.ml.crnn_postprocessor import FRAME_DURATION


def _note(frame: int, string: int = 0, fret: int = 3) -> dict:
    return {
        "time": frame * FRAME_DURATION,
        "sus": FRAME_DURATION,
        "string": string,
        "fret": fret,
        "confidence": 0.01,
    }


class TestAttackRescue:
    """Identity, exact-frame support, competing frets and malformed inputs."""

    def test_original_metadata_survives_without_attack_support(self):
        original = [{**_note(0), "techniques": ["hammer_on"]}]
        added = _note(4)
        expanded = original + [added]
        saved = deepcopy(expanded)
        attacks = np.zeros((8, 6, 20))
        attacks[4, 0, 3] = 0.5
        result = select_attack_rescued_notes(original, expanded, attacks, threshold=0.5)
        assert result == saved and expanded == saved
        assert result[0] is not original[0]

    @pytest.mark.parametrize("competitor", [0.5, 0.9])
    def test_tie_or_stronger_other_fret_rejects_addition(self, competitor):
        attacks = np.zeros((8, 6, 20))
        attacks[2, 0, 3] = 0.5
        attacks[2, 0, 4] = competitor
        assert select_attack_rescued_notes([], [_note(2)], attacks, threshold=0.5) == []

    def test_future_or_previous_support_cannot_rescue_current_start(self):
        attacks = np.zeros((8, 6, 20))
        attacks[[1, 3], 0, 3] = 1
        assert select_attack_rescued_notes([], [_note(2)], attacks, threshold=0.5) == []

    def test_inherited_confidence_and_other_strings_do_not_supply_support(self):
        attacks = np.zeros((8, 6, 20))
        attacks[2, 1, 3] = 1
        note = {**_note(2), "confidence": 1.0}
        assert select_attack_rescued_notes([], [note], attacks, threshold=0.5) == []

    def test_simultaneous_strings_are_independent(self):
        notes = [_note(2, 0, 3), _note(2, 1, 7)]
        attacks = np.zeros((8, 6, 20))
        attacks[2, 0, 3] = 0.5
        attacks[2, 1, 7] = 0.9
        assert select_attack_rescued_notes([], notes, attacks, threshold=0.5) == notes

    def test_final_frame_and_half_frame_rounding(self):
        attacks = np.zeros((8, 6, 20))
        attacks[7, 0, 3] = 0.5
        note = {**_note(7), "time": 6.5 * FRAME_DURATION}
        assert select_attack_rescued_notes([], [note], attacks, threshold=0.5) == [note]

    @pytest.mark.parametrize("change", ["omit", "confidence", "time", "fret"])
    def test_missing_or_changed_original_is_rejected(self, change):
        original = [_note(1)]
        expanded = deepcopy(original)
        if change == "omit":
            expanded.clear()
        else:
            expanded[0][change] += 0.1 if change != "fret" else 1
        with pytest.raises(ValueError, match="changed or omitted"):
            select_attack_rescued_notes(
                original, expanded, np.zeros((20, 6, 20)), threshold=0.5
            )

    @pytest.mark.parametrize("threshold", [True, 0, 1.1, float("nan")])
    def test_invalid_threshold(self, threshold):
        with pytest.raises(ValueError, match="probabilities or threshold"):
            select_attack_rescued_notes(
                [], [], np.zeros((8, 6, 20)), threshold=threshold
            )

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
    def test_invalid_probabilities(self, value):
        attacks = np.zeros((8, 6, 20))
        attacks[0, 0, 0] = value
        with pytest.raises(ValueError, match="probabilities"):
            select_attack_rescued_notes([], [], attacks, threshold=0.5)

    def test_overlap_and_out_of_capture_notes_are_rejected(self):
        attacks = np.zeros((8, 6, 20))
        with pytest.raises(ValueError):
            select_attack_rescued_notes(
                [], [_note(1), _note(1, fret=4)], attacks, threshold=0.5
            )
        for note in (
            _note(8),
            _note(2, fret=20),
            {**_note(7), "sus": 2 * FRAME_DURATION},
        ):
            with pytest.raises(ValueError, match="outside captured"):
                select_attack_rescued_notes([], [note], attacks, threshold=0.5)
