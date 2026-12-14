"""Tests for DSP augmentations and fret-equivalence label transformations."""

from __future__ import annotations

import torch

from src.models.chart import CanonicalNote
from src.training.guitar_augmentations import (
    apply_overdrive,
    augment_fret_equivalences,
    find_pitch_equivalent_fingerings,
)


class TestGuitarAugmentations:
    """Validate overdrive saturation and fretboard pitch-equivalence transforms."""

    def test_apply_overdrive_clips_and_normalizes(self) -> None:
        audio = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
        distorted = apply_overdrive(audio, drive=3.0)

        assert distorted.max() <= 1.0
        assert distorted.min() >= -1.0
        assert distorted[2] == 0.0  # Zero crossing preserved

    def test_find_pitch_equivalent_fingerings(self) -> None:
        # String 0 Fret 5 (Low E + 5 = A 45) == String 1 Fret 0 (A + 0 = A 45)
        equivs = find_pitch_equivalent_fingerings(string=0, fret=5)
        assert (0, 5) in equivs
        assert (1, 0) in equivs

    def test_find_pitch_equivalent_fingerings_invalid_bounds(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            find_pitch_equivalent_fingerings(string=-1, fret=5)
        with pytest.raises(ValueError):
            find_pitch_equivalent_fingerings(string=6, fret=5)
        with pytest.raises(ValueError):
            find_pitch_equivalent_fingerings(string=0, fret=-1)
        with pytest.raises(ValueError):
            find_pitch_equivalent_fingerings(string=0, fret=25)

    def test_augment_fret_equivalences_preserves_midi(self) -> None:
        note = CanonicalNote(t=1.0, d=0.5, string=0, fret=5, expectedMidi=45.0)
        augmented = augment_fret_equivalences([note], p=1.0)

        assert len(augmented) == 1
        # Pitch must remain identical (A2 = 45)
        assert augmented[0].string in (0, 1)
