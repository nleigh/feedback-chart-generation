"""Repeated-note release protection and strict coordinate preservation."""

from __future__ import annotations

import copy
import numpy as np
import pytest

from src.ml.crnn_postprocessor import FRAME_DURATION as HOP
from src.ml.release_attack_guard import guard_release_edits


def note(duration: float, string: int = 0) -> dict:
    return dict(time=0.0, sus=duration, string=string, fret=5)


class TestReleaseAttackGuard:
    def test_repeated_note_counterexample(self):
        original = [note(10 * HOP)]
        proposed = [note(5 * HOP)]
        onsets = np.zeros((20, 6))
        onsets[6, 0] = 0.82
        assert (
            guard_release_edits(
                original, proposed, onsets, threshold=0.7, radius_frames=1
            )
            == original
        )
        assert (
            guard_release_edits(
                original, proposed, onsets, threshold=0.9, radius_frames=1
            )
            == proposed
        )
        assert (
            guard_release_edits(
                original, proposed, onsets, threshold=0.7, radius_frames=0
            )
            == proposed
        )

    def test_inclusive_threshold_and_string_independence(self):
        original = [note(10 * HOP), note(10 * HOP, 1)]
        proposed = [note(5 * HOP), note(5 * HOP, 1)]
        onsets = np.zeros((20, 6))
        onsets[5, 0] = 0.7
        result = guard_release_edits(
            original, proposed, onsets, threshold=0.7, radius_frames=0
        )
        assert result == [original[0], proposed[1]]

    def test_extension_metadata_aliases_and_no_mutation(self):
        original = [dict(t=0.0, d=2 * HOP, string=0, fret=5, tag="keep")]
        proposed = [dict(time=0.0, sus=4 * HOP, string=0, fret=5, tag="discard")]
        before = copy.deepcopy((original, proposed))
        result = guard_release_edits(
            original, proposed, np.ones((20, 6)), threshold=0.7, radius_frames=2
        )
        assert result == [dict(time=0.0, sus=4 * HOP, string=0, fret=5, tag="keep")]
        assert (original, proposed) == before

    def test_half_frame_rounding_and_clipped_window(self):
        original = [note(8 * HOP)]
        proposed = [note(2.5 * HOP)]
        onsets = np.zeros((20, 6))
        onsets[3, 0] = 1.0
        assert (
            guard_release_edits(
                original, proposed, onsets, threshold=0.7, radius_frames=0
            )
            == original
        )
        onsets[:] = 0.0
        onsets[-1, 0] = 1.0
        proposed = [note(0.0)]
        assert (
            guard_release_edits(
                original, proposed, onsets, threshold=0.7, radius_frames=2
            )
            == proposed
        )

    def test_unobserved_shortening_restores_original(self):
        original = [note(30 * HOP)]
        proposed = [note(25 * HOP)]
        assert (
            guard_release_edits(
                original, proposed, np.zeros((20, 6)), threshold=0.7, radius_frames=1
            )
            == original
        )

    @pytest.mark.parametrize(
        "policy",
        [
            dict(threshold=True),
            dict(threshold=float("nan")),
            dict(threshold=0),
            dict(radius_frames=True),
            dict(radius_frames=-1),
        ],
    )
    def test_invalid_policy(self, policy):
        settings = dict(threshold=0.7, radius_frames=1)
        settings.update(policy)
        with pytest.raises(ValueError):
            guard_release_edits([], [], np.zeros((20, 6)), **settings)

    def test_invalid_arrays_coordinates_and_geometry(self):
        for onsets in [
            np.zeros((0, 6)),
            np.zeros((20, 5)),
            np.full((20, 6), np.nan),
            np.full((20, 6), 1.1),
        ]:
            with pytest.raises(ValueError):
                guard_release_edits([], [], onsets, threshold=0.7, radius_frames=1)
        for proposed in [
            [],
            [dict(time=0.1, sus=0.1, string=0, fret=5)],
            [note(0.1, 1)],
        ]:
            with pytest.raises(ValueError):
                guard_release_edits(
                    [note(0.2)],
                    proposed,
                    np.zeros((20, 6)),
                    threshold=0.7,
                    radius_frames=1,
                )
        with pytest.raises(ValueError):
            guard_release_edits(
                [note(0.2), dict(time=0.1, sus=0.1, string=0, fret=5)],
                [note(0.2), dict(time=0.1, sus=0.1, string=0, fret=5)],
                np.zeros((20, 6)),
                threshold=0.7,
                radius_frames=1,
            )
