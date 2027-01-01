"""Exercise saved identities through actual Studio and FeedPak boundaries."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

from src.models.chord_events import flatten_chord_notes
from src.studio.musical_identity import RecordingClock, revision
from src.studio.chart_studio import (
    StudioExportRequest,
    discover_studio_charts,
    export_studio_feedpak,
    load_studio_chart,
    _normalize_studio_notes,
    _chart_id_for_path,
)
from tests.studio.test_chart_studio import _create_sample_feedpak


def _save(root: Path, chart: dict[str, Any], **changes: Any) -> dict[str, Any]:
    request = StudioExportRequest(
        **{
            **{
                key: chart[key]
                for key in ("open_midi", "capo", "source_sha256", "notes")
            },
            **changes,
        }
    )
    result = export_studio_feedpak(chart["chart_id"], request, [root], export_dir=root)
    saved = load_studio_chart(result["chart_id"], [root])
    assert saved["musical_identity"]["revision_id"] == result["revision_ids"]["lead"]
    return saved


def _legacy(root: Path) -> dict[str, Any]:
    _create_sample_feedpak(root / "draft.feedpak", capo=2)
    return load_studio_chart(discover_studio_charts([root])[0]["chart_id"], [root])


def test_legacy_import_and_reopen(tmp_path: Path) -> None:
    chart = _legacy(tmp_path)
    original = (tmp_path / "draft.feedpak").read_bytes()
    initial = chart["musical_identity"]
    assert initial["clock"]["sample_rate"] == 22050
    assert initial["capo"] == 2
    edited = deepcopy(chart["notes"])
    removed = edited.pop(0)["id"]
    edited[0]["t"] += 0.02
    change = _save(tmp_path, chart, notes=edited)
    saved = change["musical_identity"]
    assert saved["parent_artifact_id"] == chart["source_sha256"]
    assert saved["parent_revision_id"] == initial["revision_id"]
    assert saved["phrases"] == initial["phrases"]
    assert saved["deleted_event_ids"] == [initial["events"][removed]["event_id"]]
    moved = edited[0]["id"]
    assert saved["events"][moved]["event_id"] == initial["events"][moved]["event_id"]
    for note in edited[1:]:
        assert saved["events"][note["id"]] == initial["events"][note["id"]]
    assert (tmp_path / "draft.feedpak").read_bytes() == original


def test_anonymous_notes_never_inherit_a_deleted_position(tmp_path: Path) -> None:
    chart = _legacy(tmp_path)
    original = chart["musical_identity"]["events"]
    rows = deepcopy(chart["notes"][1:])
    del rows[0]["id"]
    saved = _save(tmp_path, chart, notes=rows)
    revision = saved["musical_identity"]
    old_ids = {e["event_id"] for e in original.values()}
    assert len(revision["deleted_event_ids"]) == 2
    first = revision["events"][saved["notes"][0]["id"]]
    assert first["event_id"] not in old_ids
    assert first["parent_ids"] == []
    assert revision["events"][rows[1]["id"]] == original[rows[1]["id"]]


def test_split_join_and_bad_parent(tmp_path: Path) -> None:
    chart = _legacy(tmp_path)
    parent = chart["notes"][0]
    rows = [
        dict(parent, id="a", d=0.05),
        dict(parent, id="b", d=0.05, t=parent["t"] + 0.12),
        *chart["notes"][1:],
    ]
    with pytest.raises(ValueError, match="parents"):
        _save(tmp_path, chart, notes=rows, event_parents={"b": ["unknown"]})
    assert len(list(tmp_path.glob("*.feedpak"))) == 1
    split = _save(
        tmp_path,
        chart,
        notes=rows,
        event_parents={"a": [parent["id"]], "b": [parent["id"]]},
    )
    children = split["musical_identity"]["events"]
    assert (
        children["a"]["parent_ids"]
        == children["b"]["parent_ids"]
        == [chart["musical_identity"]["events"][parent["id"]]["event_id"]]
    )
    joined = _save(
        tmp_path, split, notes=chart["notes"], event_parents={parent["id"]: ["b", "a"]}
    )
    assert joined["musical_identity"]["events"][parent["id"]]["parent_ids"] == sorted(
        children[k]["event_id"] for k in ("a", "b")
    )
    layered = deepcopy(chart["notes"])
    layered[0]["layer"] = "loop_accompaniment"
    main = _save(tmp_path, chart, notes=layered, include_loop_arrangement=True)
    loop = load_studio_chart(main["chart_id"], [tmp_path], arrangement_id="rhythm")
    original_id = chart["musical_identity"]["events"][parent["id"]]["event_id"]
    assert main["musical_identity"]["deleted_event_ids"] == [original_id]
    derived = loop["musical_identity"]
    assert derived["deleted_event_ids"] == []
    assert derived["events"][parent["id"]]["parent_ids"] == [original_id]


def test_chord_unisons_repeat_and_excerpt_clock() -> None:
    opened = [40, 45, 50, 55, 59, 64]
    wire = flatten_chord_notes(
        dict(
            templates=[dict(frets=[5, 0, -1, -1, -1, -1])],
            chords=[
                dict(
                    id=0,
                    t=1,
                    notes=[
                        dict(s=1, f=0),
                        dict(s=0, f=5, uncertainty=0.2, source="detector"),
                    ],
                )
            ],
        )
    )

    def make(origin: int, offset: int) -> dict[str, Any]:
        raw = [dict(n, t=n["t"] + offset, time=n["time"] + offset) for n in wire]
        return revision(
            RecordingClock("a" * 64, 48000, origin),
            "lead",
            "lead",
            opened,
            0,
            [dict(name="verse", time=t + offset) for t in (0, 2)],
            _normalize_studio_notes(raw, opened),
            raw,
        )

    complete = make(48000, 0)
    other = make(0, 1)
    assert complete["phrases"] == other["phrases"]
    assert len({p["phrase_id"] for p in complete["phrases"]}) == 2
    a, b = complete["events"].values()
    assert a["pitch"] == b["pitch"] == 45
    assert a["uncertainty"] == 0.2 and a["source"] == "detector"
    assert a["event_id"] != b["event_id"]
    assert a["start"] == b["start"] == 96000
    assert a["event_id"] == other["events"]["n-0000"]["event_id"]
    without_evidence = [
        {k: v for k, v in row.items() if k not in ("source", "uncertainty")}
        for row in wire
    ]
    changed = revision(
        RecordingClock("a" * 64, 48000, 48000),
        "lead",
        "lead",
        opened,
        0,
        [],
        _normalize_studio_notes(without_evidence, opened),
        without_evidence,
        prior=complete,
        parent_artifact="1" * 64,
    )
    assert changed["losses"] == [
        dict(event_id=a["event_id"], fields=["source", "uncertainty"])
    ]


def test_corrupt_revision_never_overwrites_source(tmp_path: Path) -> None:
    saved = _save(tmp_path, _legacy(tmp_path))
    target = tmp_path / saved["filename"]
    with ZipFile(target) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    part = json.loads(files["arrangements/lead.json"])
    part["studioLineage"]["events"]["n-0000"]["pitch"] += 1
    files["arrangements/lead.json"] = json.dumps(part).encode()
    with ZipFile(target, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    before = target.read_bytes()
    with pytest.raises(ValueError, match="Musical identity"):
        load_studio_chart(_chart_id_for_path(target), [tmp_path])
    assert target.read_bytes() == before
