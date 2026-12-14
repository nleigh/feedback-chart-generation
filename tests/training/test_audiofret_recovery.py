from __future__ import annotations

import pytest

from src.training.audiofret_recovery import recover_unvoiced_tabs, whole_song_tab_ranges

OPENED = (64, 59, 55, 50, 45, 40)


def test_whole_song_chunks_cover_every_slot_without_splitting_attacks() -> None:
    """Move the cut ahead of the chord when the chord would overfill a chunk."""
    notes = [dict(start=t) for t in (0.0, 0.1, 0.2, 0.201, 0.202, 0.3)]
    assert whole_song_tab_ranges(notes, note_limit=4) == [(0, 2), (2, 6)]
    assert whole_song_tab_ranges([]) == []
    with pytest.raises(ValueError, match="onset group exceeds"):
        whole_song_tab_ranges(notes, note_limit=2)


def test_recovery_rejects_conflicts_with_future_baseline_notes() -> None:
    """Restoring a chord cannot displace a later fixed note or shorten it."""
    notes = [
        dict(start=0.0, duration=0.8, pitch=64),
        dict(start=0.0, duration=0.2, pitch=60),
        dict(start=0.4, duration=0.3, pitch=65),
        dict(start=0.9, duration=0.2, pitch=62),
    ]
    baseline = [None, None, (0, 1), (1, 3)]
    proposals = [(0, 0), (1, 1), (1, 6), (2, 7)]
    recovered, rejected = recover_unvoiced_tabs(notes, baseline, proposals, OPENED)
    assert recovered == [None, (1, 1), (0, 1), (1, 3)]
    assert rejected == {0: "string_conflict"}
    assert baseline == [None, None, (0, 1), (1, 3)]


def test_recovery_uses_onset_group_and_ringing_fret_span() -> None:
    """Fret span and string constraints apply to sustained and staggered onsets."""
    notes = [
        dict(start=0.0, duration=0.001, pitch=45),
        dict(start=0.01, duration=0.1, pitch=46),
        dict(start=0.4, duration=0.6, pitch=60),
        dict(start=0.8, duration=0.1, pitch=42),
    ]
    baseline = [(4, 0), None, (3, 10), None]
    recovered, rejected = recover_unvoiced_tabs(
        notes, baseline, [None, (4, 1), None, (5, 2)], OPENED
    )
    assert recovered == baseline
    assert rejected == {1: "string_conflict", 3: "fret_span_conflict"}


def test_recovery_rejects_wrong_pitch() -> None:
    """An arbitrary proposal cannot fill an abstained position."""
    with pytest.raises(ValueError, match="Invalid exact-pitch TAB"):
        recover_unvoiced_tabs(
            [dict(start=0.0, duration=0.1, pitch=64)], [None], [(0, 1)], OPENED
        )
