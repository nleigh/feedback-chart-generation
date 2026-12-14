"""Sustain veto, frame overlap, metadata and geometry behavior."""

from __future__ import annotations

import copy
import numpy as np
import pytest

from src.ml.crnn_postprocessor import FRAME_DURATION as HOP
from src.ml.sustain_release import refine_releases


def run(notes, frets, releases, **overrides):
    policy = dict(release_threshold=0.9, sustain_threshold=0.7, maximum_shift_frames=4)
    policy.update(overrides)
    return refine_releases(notes, frets, releases, **policy)


class TestSustainRelease:
    @pytest.mark.parametrize(
        "strength,changed", [(0.2, True), (0.7, False), (0.99, False)]
    )
    def test_shortening_requires_weak_sustain(self, strength, changed):
        notes = [{"time": 0.0, "sus": 5 * HOP, "string": 0, "fret": 3, "tag": "keep"}]
        before = copy.deepcopy(notes)
        frets = np.full((12, 6, 20), strength)
        releases = np.zeros((12, 6))
        releases[3, 0] = 0.95
        result = run(notes, frets, releases)
        assert result[0]["sus"] == (round(3 * HOP, 4) if changed else notes[0]["sus"])
        assert result[0]["tag"] == "keep"
        assert notes == before
        assert result[0] is not notes[0]

    @pytest.mark.parametrize(
        "strength,changed", [(0.2, False), (0.7, True), (0.99, True)]
    )
    def test_extension_and_subframe_weighting(self, strength, changed):
        notes = [{"t": 0.0, "d": 2.5 * HOP, "string": 0, "fret": 3}]
        frets = np.full((12, 6, 20), strength)
        releases = np.zeros((12, 6))
        releases[3, 0] = 0.95
        result = run(notes, frets, releases)
        assert result[0]["sus"] == (round(3 * HOP, 4) if changed else notes[0]["d"])
        assert "t" not in result[0] and result[0]["time"] == 0.0

    def test_next_attack_and_minimum_duration(self):
        notes = [
            dict(time=0.0, sus=2 * HOP, string=0, fret=3),
            dict(time=3 * HOP, sus=7 * HOP, string=0, fret=5),
        ]
        frets = np.ones((12, 6, 20))
        releases = np.zeros((12, 6))
        releases[4, 0] = 0.95
        assert run(notes, frets, releases) == notes
        releases[:] = 0
        releases[0, 0] = 0.95
        assert run(notes, frets, releases) == notes

    def test_one_peak_is_not_reused_and_strings_are_independent(self):
        notes = [
            dict(time=0.0, sus=2 * HOP, string=0, fret=3),
            dict(time=5 * HOP, sus=3 * HOP, string=0, fret=5),
            dict(time=0.0, sus=2 * HOP, string=1, fret=3),
        ]
        frets = np.ones((12, 6, 20))
        releases = np.zeros((12, 6))
        releases[3, :2] = 0.95
        result = run(notes, frets, releases)
        assert result[0]["sus"] == round(3 * HOP, 4)
        assert result[1] == notes[1]
        assert result[2]["sus"] == round(3 * HOP, 4)

    def test_zero_duration_and_outside_recording_are_preserved(self):
        notes = [
            dict(time=0.0, sus=0.0, string=0, fret=3),
            dict(time=10 * HOP, sus=3 * HOP, string=1, fret=3),
        ]
        frets = np.zeros((12, 6, 20))
        releases = np.zeros((12, 6))
        releases[1, 0] = 0.95
        releases[11, 1] = 0.95
        assert run(notes, frets, releases) == notes

    @pytest.mark.parametrize(
        "policy",
        [
            {"sustain_threshold": True},
            {"sustain_threshold": float("nan")},
            {"maximum_shift_frames": True},
            {"maximum_shift_frames": 0},
            {"release_threshold": 0},
        ],
    )
    def test_invalid_policy(self, policy):
        with pytest.raises(ValueError):
            run([], np.zeros((12, 6, 20)), np.zeros((12, 6)), **policy)

    def test_invalid_arrays_and_overlaps(self):
        frets = np.zeros((12, 6, 20))
        releases = np.zeros((12, 6))
        for invalid in [
            np.zeros((0, 6, 20)),
            np.zeros((12, 6, 22)),
            np.full((12, 6, 20), np.nan),
        ]:
            with pytest.raises(ValueError):
                run([], invalid, releases)
        with pytest.raises(ValueError):
            run([], frets, np.zeros((11, 6)))
        with pytest.raises(ValueError):
            run([dict(time=0.0, sus=1.0, string=0, fret=20)], frets, releases)
        with pytest.raises(ValueError):
            run(
                [
                    dict(time=0.0, sus=1.0, string=0, fret=3),
                    dict(time=0.1, sus=0.1, string=0, fret=3),
                ],
                frets,
                releases,
            )
