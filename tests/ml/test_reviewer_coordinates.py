from __future__ import annotations

import pytest

from src.ml.reviewer_coordinates import review_events, verify_reviewer_coordinates


def test_readback_preserves_carried_notes_and_uses_effective_tuning() -> None:
    """Only exact IDs and coordinates pass, including notes held across the cut."""
    source = [
        dict(t=1.0, d=1.0, string=1, fret=2),
        dict(t=1.9, d=0.2, string=0, fret=0),
        dict(t=2.0, d=0.1, string=4, fret=5, midi=66),
        dict(t=3.0, d=0.1, string=5, fret=4),
    ]
    events = review_events(source, (40, 47, 52, 57, 61, 66), 2.0, 3.0)
    assert [(e.event_id, e.t, e.pitch_name, e.carry_in) for e in events] == [
        ("N02", 1.9, "E2", True),
        ("N03", 2.0, "F#4", False),
    ]
    rows = [dict(id="N02", string=0, fret=0), dict(id="N03", string=4, fret=5)]
    assert verify_reviewer_coordinates({"notes": list(reversed(rows))}, events)
    assert not verify_reviewer_coordinates({"notes": rows[1:]}, events)
    assert not verify_reviewer_coordinates({"notes": [rows[1], rows[1]]}, events)
    assert not verify_reviewer_coordinates(
        {"notes": [rows[0], rows[1] | {"fret": 6}]}, events
    )
    assert not verify_reviewer_coordinates(
        {"notes": [rows[0] | {"fret": False}, rows[1]]}, events
    )
    source[2]["midi"] = 65
    with pytest.raises(ValueError, match="inconsistent sounding pitch"):
        review_events(source, (40, 47, 52, 57, 61, 66), 2.0, 3.0)
