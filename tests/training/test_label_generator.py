from __future__ import annotations

import numpy as np
import pytest

from src.training.label_generator import create_binary_targets


def test_create_binary_targets_basic():
    notes = [
        {"time": 0.0, "sustain": 0.04, "string": 0, "fret": 5},
        {"time": 0.1, "sustain": 0.0, "string": 5, "fret": 19},
    ]

    # With hop_length=0.02, 0.0s -> frame 0, 0.04s -> frame 2. Frame span: 0 to 2
    # 0.1s -> frame 5, 0.0s sustain -> frame 5 to 6 (ensures min length 1)
    num_frames = 10
    targets = create_binary_targets(
        notes, num_frames=num_frames, hop_length_seconds=0.02
    )

    assert targets.shape == (num_frames, 6, 20)
    assert targets.dtype == np.int8

    # Check first note (frames 0, 1 on string 0, fret 5)
    assert targets[0, 0, 5] == 1
    assert targets[1, 0, 5] == 1
    assert targets[2, 0, 5] == 0

    # Check second note (frame 5 on string 5, fret 19)
    assert targets[5, 5, 19] == 1
    assert targets[6, 5, 19] == 0

    # Check that rest is zeros
    assert targets.sum() == 3


def test_create_binary_targets_out_of_bounds():
    notes = [
        {
            "time": -0.5,
            "sustain": 0.1,
            "string": 0,
            "fret": 0,
        },  # Negative time, clipped to 0
        {"time": 0.0, "sustain": 0.0, "string": -1, "fret": 0},  # Invalid string
        {"time": 0.0, "sustain": 0.0, "string": 6, "fret": 0},  # Invalid string
        {"time": 0.0, "sustain": 0.0, "string": 0, "fret": -1},  # Invalid fret
        {
            "time": 0.0,
            "sustain": 0.0,
            "string": 0,
            "fret": 22,
        },  # Invalid fret (ignored)
        {
            "time": 1.0,
            "sustain": 0.5,
            "string": 1,
            "fret": 1,
        },  # Time exceeds num_frames
    ]

    targets = create_binary_targets(notes, num_frames=5, hop_length_seconds=0.1)

    assert targets.sum() == 0


def test_create_binary_targets_validates_inputs():
    notes = [{"time": 0.0, "sustain": 0.0, "string": 0, "fret": 0}]

    with pytest.raises(ValueError, match="num_frames must be greater than 0"):
        create_binary_targets(notes, num_frames=0, hop_length_seconds=0.02)

    with pytest.raises(ValueError, match="hop_length_seconds must be greater than 0"):
        create_binary_targets(notes, num_frames=10, hop_length_seconds=0.0)


def test_create_binary_targets_uses_half_away_from_zero_rounding():
    notes = [{"time": 0.05, "sustain": 0.0, "string": 0, "fret": 1}]
    targets = create_binary_targets(notes, num_frames=10, hop_length_seconds=0.1)

    assert targets[1, 0, 1] == 1
    assert targets[0, 0, 1] == 0
