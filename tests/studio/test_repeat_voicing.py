"""Exercise selective repeat correction against a revision-bound Studio chart."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

from src.studio.chart_studio import (
    StudioEditRequest,
    apply_studio_edit,
    discover_studio_charts,
    load_studio_chart,
)
from tests.studio.test_chart_studio import _create_sample_feedpak


def repeat_fixture(path: Path) -> Path:
    """Create six occurrences plus a rhythmic decoy on the same tuning."""
    _create_sample_feedpak(path)
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        score = json.loads(archive.read("arrangements/lead.json"))
    notes = []
    for start in (2, 6, 9, 12, 15, 18, 21):
        for j, fret in enumerate((3, 7, 4, 5)):
            time = start + j * (0.3 if start == 21 else 0.4)
            string = 2 if start == 2 else 1
            target = fret + (0 if start == 2 else 5) + (2 if start == 9 else 0)
            if start == 6 and j == 3:
                target += 1
            notes.append(dict(time=time, string=string, fret=target, sus=0.2))
            if j == 1:
                notes.append(
                    dict(
                        time=time,
                        string=0 if start == 15 else 3,
                        fret=6 if start == 15 else 3 + (2 if start == 9 else 0),
                        sus=0.2,
                    )
                )
    notes.append(dict(time=11.8, string=0, fret=7, sus=0.1))
    score.update(
        notes=notes,
        sections=[
            dict(name="verse", time=0),
            dict(name="bridge", time=8),
            dict(name="verse", time=11),
        ],
    )
    files["arrangements/lead.json"] = json.dumps(score).encode()
    with ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


def test_selective_repeat_correction(tmp_path: Path) -> None:
    repeat_fixture(tmp_path / "riff.feedpak")
    cid = discover_studio_charts([tmp_path])[0]["chart_id"]
    chart = load_studio_chart(cid, [tmp_path])
    req = StudioEditRequest(
        action="repeat_voicing",
        notes=chart["notes"],
        source_sha256=chart["source_sha256"],
        open_midi=chart["open_midi"],
        region_start=2,
        region_end=4,
    )

    def edit(**updates: Any) -> dict[str, Any]:
        return apply_studio_edit(
            req.model_copy(update=updates), chart_id=cid, search_roots=[tmp_path]
        )

    preview = edit()
    assert preview["notes"] == chart["notes"]
    summary = preview["summary"]
    rows = {m["start"]: m for m in summary["candidates"]}
    assert list(rows) == [6, 12, 15, 18, 9]
    assert [e["time"] for e in rows[6]["preserved"]] == [7.2]
    assert rows[15]["preserved"] == [
        dict(time=15.4, pitches=["A#2", "A3"], reason="Pitch variation")
    ]
    assert rows[9]["shift"] == 2
    req.repeat_preview = summary["preview"]
    req.repeat_ids = [rows[t]["id"] for t in (6, 9, 15)]
    with pytest.raises(ValueError, match="available"):
        edit(repeat_ids=[*req.repeat_ids, "unknown"])
    with pytest.raises(ValueError, match="changed"):
        edit(source_sha256="1" * 64)
    with pytest.raises(ValueError, match="changed"):
        edit(notes=[*req.notes[:-1], dict(req.notes[-1], d=0.22)])
    result = edit()
    assert result["summary"]["modified_count"] == 10
    before = {n["id"]: n for n in chart["notes"]}
    for note in result["notes"]:
        old = before[note["id"]]
        assert old["midi"] == note["midi"]
        if old != note:
            assert note["string"] == 2
            assert note["t"] in (6, 6.4, 6.8, 9, 9.4, 9.8, 10.2, 15, 15.8, 16.2)
    req.repeat_ids = []
    req.repeat_preview = None
    req.notes = [
        dict(n, techniques=["vibrato"]) if n["t"] == 12.4 else n for n in req.notes
    ]
    pickup = next(m for m in edit()["summary"]["candidates"] if m["start"] == 12)
    assert pickup["preserved"][0]["reason"] == "Playing technique"
    kept = edit(repeat_ids=[pickup["id"]], repeat_preview=edit()["summary"]["preview"])
    assert {
        n["t"]
        for n in kept["notes"]
        if n != before[n["id"]] and n["string"] == 2 and n["t"] >= 12
    } == {12, 12.8, 13.2}
