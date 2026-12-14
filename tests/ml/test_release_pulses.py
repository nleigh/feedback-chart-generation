"""Pulse plateaus, threshold components and recording boundaries."""

from __future__ import annotations

import numpy as np
import pytest
from src.ml.release_pulses import select_release_pulses


class TestReleasePulses:
    def test_distinct_peaks_in_one_component(self):
        values = np.zeros((11, 6))
        values[:, 0] = [0, 0.6, 0.9, 0.9, 0.8, 0.8, 0.9, 0.9, 0.6, 0, 0]
        assert np.flatnonzero(
            select_release_pulses(values, threshold=0.5, mode="run_max")[:, 0]
        ).tolist() == [2]
        assert np.flatnonzero(
            select_release_pulses(values, threshold=0.5, mode="local_max")[:, 0]
        ).tolist() == [2, 6]
        assert np.flatnonzero(
            select_release_pulses(values, threshold=0.9, mode="run_max")[:, 0]
        ).tolist() == [2, 6]

    def test_earlier_middle_and_string_independence(self):
        values = np.zeros((7, 6))
        values[1:5, 0] = 0.9
        values[2:5, 1] = 0.9
        expected = [[2, 0], [3, 1]]
        for mode in ["run_max", "local_max"]:
            assert (
                np.argwhere(
                    select_release_pulses(values, threshold=0.9, mode=mode)
                ).tolist()
                == expected
            )

    def test_boundary_policy_and_flat_recording(self):
        values = np.zeros((5, 6))
        values[:2, 0] = 0.9
        values[-1, 1] = 0.9
        values[:, 2] = 0.9
        assert not select_release_pulses(values, threshold=0.5, mode="local_max").any()
        assert np.argwhere(
            select_release_pulses(values, threshold=0.5, mode="run_max")
        ).tolist() == [[0, 0], [2, 2], [4, 1]]

    def test_raw_is_fresh_and_input_is_unchanged(self):
        values = np.zeros((3, 6))
        values[1, 0] = 0.5
        before = values.copy()
        selected = select_release_pulses(values, threshold=0.5, mode="raw")
        assert np.argwhere(selected).tolist() == [[1, 0]]
        selected[:] = True
        np.testing.assert_array_equal(values, before)
        assert not select_release_pulses(values, threshold=0.7, mode="run_max").any()

    @pytest.mark.parametrize(
        "threshold,mode",
        [
            (0, "raw"),
            (True, "raw"),
            (float("nan"), "raw"),
            (1.1, "run_max"),
            (0.5, "unknown"),
        ],
    )
    def test_invalid_policy(self, threshold, mode):
        with pytest.raises(ValueError):
            select_release_pulses(np.zeros((5, 6)), threshold=threshold, mode=mode)

    @pytest.mark.parametrize(
        "values",
        [
            np.zeros((0, 6)),
            np.zeros((5, 5)),
            np.full((5, 6), np.nan),
            np.full((5, 6), 1.1),
        ],
    )
    def test_invalid_probabilities(self, values):
        with pytest.raises(ValueError):
            select_release_pulses(values, threshold=0.5, mode="run_max")
