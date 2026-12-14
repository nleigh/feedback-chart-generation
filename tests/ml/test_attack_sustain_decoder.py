from __future__ import annotations

import numpy as np
import pytest
from src.ml.attack_sustain_decoder import decode_attack_sustain
from src.ml.exclusive_decoder import decode_exclusive
from src.ml.crnn_postprocessor import FRAME_DURATION


class TestAttackSustainDecoder:
    def test_equal_threshold_parity(self):
        probabilities = np.random.default_rng(42).random((30, 6, 20))
        assert decode_attack_sustain(probabilities, 0.5) == decode_exclusive(
            probabilities, 0.5, 0
        )

    def test_delays_attack_but_preserves_weak_tail(self):
        probabilities = np.zeros((5, 6, 20))
        probabilities[:, 0, 3] = [0.6, 0.8, 0.6, 0.55, 0.1]
        notes = decode_attack_sustain(probabilities, 0.7)
        assert len(notes) == 1
        assert notes[0]["time"] == round(FRAME_DURATION, 4)
        assert notes[0]["sus"] == round(
            round(4 * FRAME_DURATION, 4) - round(FRAME_DURATION, 4), 4
        )
        assert notes[0]["confidence"] == 0.8

    def test_winner_change_requires_new_attack(self):
        probabilities = np.zeros((4, 6, 20))
        probabilities[:2, 0, 3] = 0.8
        probabilities[2:, 0, 4] = 0.6
        notes = decode_attack_sustain(probabilities, 0.7)
        assert len(notes) == 1 and notes[0]["fret"] == 3
        assert notes[0]["sus"] == round(2 * FRAME_DURATION, 4)

    def test_silence_separates_segments(self):
        probabilities = np.zeros((3, 6, 20))
        probabilities[:, 0, 3] = [0.8, 0.1, 0.6]
        assert len(decode_attack_sustain(probabilities, 0.7)) == 1

    @pytest.mark.parametrize(
        "attack,sustain",
        [(0.4, 0.5), (True, 0.5), (float("nan"), 0.5), (0.7, 0), (0.7, float("inf"))],
    )
    def test_invalid_thresholds(self, attack, sustain):
        with pytest.raises(ValueError):
            decode_attack_sustain(np.zeros((2, 6, 20)), attack, sustain)


class TestOnsetSupportedAttack:
    def test_restores_weak_start_with_same_string_onset(self):
        from src.ml.attack_sustain_decoder import decode_onset_supported_attack

        probabilities = np.zeros((4, 6, 20))
        probabilities[:, 0, 3] = [0.55, 0.55, 0.8, 0.55]
        onsets = np.zeros((4, 6))
        onsets[1, 0] = 0.9
        assert decode_onset_supported_attack(probabilities, onsets) == decode_exclusive(
            probabilities, 0.5, 0
        )

    def test_other_string_support_does_not_rescue(self):
        from src.ml.attack_sustain_decoder import decode_onset_supported_attack

        probabilities = np.zeros((3, 6, 20))
        probabilities[:, 0, 3] = 0.55
        onsets = np.ones((3, 6))
        onsets[:, 0] = 0
        assert decode_onset_supported_attack(probabilities, onsets) == []

    def test_unsupported_start_retains_delayed_attack(self):
        from src.ml.attack_sustain_decoder import decode_onset_supported_attack

        probabilities = np.zeros((4, 6, 20))
        probabilities[:, 0, 3] = [0.55, 0.55, 0.8, 0.55]
        assert decode_onset_supported_attack(
            probabilities, np.zeros((4, 6))
        ) == decode_attack_sustain(probabilities, 0.6)

    @pytest.mark.parametrize(
        "onsets",
        [np.zeros((2, 5)), np.full((2, 6), float("nan")), np.full((2, 6), 1.1)],
    )
    def test_rejects_invalid_onsets(self, onsets):
        from src.ml.attack_sustain_decoder import decode_onset_supported_attack

        with pytest.raises(ValueError):
            decode_onset_supported_attack(np.zeros((2, 6, 20)), onsets)
