from __future__ import annotations

from src.ml.whisperx_runner import snap_syllables_to_beats


def test_snaps_onset_within_threshold():
    syllables = [{"t": 1.05, "d": 0.4, "w": "Hello"}]
    beats = [0.0, 1.0, 2.0]
    snapped = snap_syllables_to_beats(syllables, beats, threshold=0.08)
    assert snapped[0]["t"] == 1.0


def test_does_not_snap_outside_threshold():
    syllables = [{"t": 1.12, "d": 0.4, "w": "Hello"}]
    beats = [0.0, 1.0, 2.0]
    snapped = snap_syllables_to_beats(syllables, beats, threshold=0.08)
    assert snapped[0]["t"] == 1.12
