from __future__ import annotations

import pytest

from src.models.chart import CanonicalNote


class TestBendEndpointRoundoff:
    """Accept binary roundoff without repairing genuinely out-of-interval bends."""

    def test_decimal_endpoint_is_preserved(self) -> None:
        note = CanonicalNote(
            t=81.984, d=0.511, string=0, fret=3, bend_points=[{"t": 82.495, "v": 2}]
        )
        assert note.bend_points[0].t == 82.495

    def test_one_millisecond_overrun_remains_invalid(self) -> None:
        with pytest.raises(ValueError, match="within the note interval"):
            CanonicalNote(
                t=211.505,
                d=0.058,
                string=0,
                fret=3,
                bend_points=[{"t": 211.564, "v": 2}],
            )
