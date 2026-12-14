"""Acoustic octave decisions must not depend on reference fingering."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from src.ml.detector_input_policy import filter_pre_audiofret_octaves
from src.ml.lead_tab_refiner import repeated_attack_events


class TestFilterPreAudioFretOctaves:
    """Distinguish an unsupported partial from an independently supported octave."""

    def test_octave_doublestop_is_preserved(self) -> None:
        notes = [
            dict(t=0, d=0.1, midi=p, h1_db=h1, h2_db=h2, h3_db=h3)
            for p, h1, h2, h3 in ((48, -15, -20, -30), (60, -25, -30, -35))
        ]
        with patch(
            "src.ml.detector_input_policy.annotate_note_acoustics", return_value=notes
        ):
            kept, removed = filter_pre_audiofret_octaves(notes, np.zeros(1), 22050)
        assert kept == notes
        assert not removed

    def test_unsupported_upper_partial_is_removed(self) -> None:
        notes = [
            dict(t=0, d=0.1, midi=p, h1_db=h1, h2_db=h2, h3_db=h3)
            for p, h1, h2, h3 in ((48, -15, -20, -30), (60, -25, -65, -70))
        ]
        with patch(
            "src.ml.detector_input_policy.annotate_note_acoustics", return_value=notes
        ):
            kept, removed = filter_pre_audiofret_octaves(notes, np.zeros(1), 22050)
        assert [n["midi"] for n in kept] == [48]
        assert removed[0]["reason"] == "unsupported_simultaneous_upper_octave"


class TestRepeatedAttackEvents:
    """A decaying echo train must not gain repeated-picking protection."""

    def test_level_rebound_required(self) -> None:
        def events(levels: list[float]) -> list[dict]:
            return [
                dict(t=i * 0.2, midi=p, h1_db=level)
                for i, level in enumerate(levels)
                for p in (60, 64)
            ]

        assert not repeated_attack_events(events([-20, -25, -30]))
        assert len(repeated_attack_events(events([-20, -25, -19]))) == 6
