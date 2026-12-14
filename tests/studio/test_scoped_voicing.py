from __future__ import annotations

import pytest

from src.studio.chart_studio import StudioEditRequest, apply_studio_edit


@pytest.mark.parametrize("scope", ["ids", "region", "reverse", "stale"])
@pytest.mark.parametrize("simplify", [True, False])
def test_only_selected_chord_can_move(scope: str, simplify: bool) -> None:
    notes = [
        {"id": f"{t}-{s}", "string": s, "fret": f, "d": 0.4, "t": t}
        for t in (1, 2)
        for s, f in [(2, 12), (3, 11), (4, 0)]
    ]
    notes.append({"id": "high", "string": 5, "fret": 24, "t": 4, "d": 0.2})
    request = StudioEditRequest(
        action="naturalize_chords", notes=notes, allow_cluster_simplification=simplify
    )
    if scope == "ids":
        request.note_ids = ["1-2", "1-3", "1-4"]
    elif scope == "stale":
        request.note_ids = ["missing"]
    else:
        request.region_start, request.region_end = (
            (1, 2) if scope == "region" else (2, 1)
        )
    result = apply_studio_edit(request)
    actual = result["notes"]
    assert [(n["string"], n["fret"]) for n in actual[3:]] == [
        (2, 12),
        (3, 11),
        (4, 0),
        (5, 24),
    ]
    assert not any("_studio_locked" in n for n in actual)
    if scope == "stale":
        assert result["summary"]["blocked_reason"]
        assert result["summary"]["modified_count"] == 0
        assert actual[0]["fret"] == 12
    else:
        assert result["summary"]["selected_count"] == 3
        assert result["summary"]["modified_count"] > 0
        assert {n["id"]: n["midi"] for n in actual[:3]} == {
            "1-2": 62,
            "1-3": 66,
            "1-4": 59,
        }
        frets = [n["fret"] for n in actual[:3]]
        assert max(frets) - min(frets) <= 3
