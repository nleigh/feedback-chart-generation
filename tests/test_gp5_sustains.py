from __future__ import annotations

from pathlib import Path

import pytest

from src.formatting.gp5_exporter import export_gp5

gp = pytest.importorskip("guitarpro")


def test_ties_preserve_independent_releases_and_meter(tmp_path: Path) -> None:
    path = tmp_path / "ties.gp5"
    notes = [
        {"t": 0, "d": 2.125, "string": 0, "fret": 5},
        {"t": 0, "d": 0.25, "string": 1, "fret": 7},
        {"t": 1, "d": 0.125, "string": 2, "fret": 2},
    ]
    info = export_gp5(
        path,
        [{"notes": notes}],
        beats=[{"time": 0, "measure": 1}, {"time": 1.5, "measure": 2}],
        time_signatures=[
            {"time": 0, "numerator": 6, "denominator": 8},
            {"time": 1.5, "ts": [3, 4]},
        ],
    )
    assert (info["notes"], info["dropped_notes"]) == (3, 0)
    song = gp.parse(str(path))
    assert [
        (h.timeSignature.numerator, h.timeSignature.denominator.value)
        for h in song.measureHeaders
    ] == [(6, 8), (3, 4)]
    measures = song.tracks[0].measures
    assert measures[1].voices[0].beats[0].notes[0].type == gp.models.NoteType.tie
    lengths: dict[int, int] = {}
    for measure in measures:
        assert sum(b.duration.time for b in measure.voices[0].beats) == 2880
        for beat in measure.voices[0].beats:
            for note in beat.notes:
                lengths[note.string] = lengths.get(note.string, 0) + beat.duration.time
                if note.string == 6:
                    assert note.value == 5
    assert lengths == {6: 4080, 5: 480, 4: 240}


def test_reattack_replaces_tie_without_resuming_old_fret(tmp_path: Path) -> None:
    path = tmp_path / "repeat.gp5"
    notes = [
        {"t": 0, "d": 2, "string": 0, "fret": 2},
        {"t": 0.5, "d": 0.25, "string": 0, "fret": 7},
    ]
    info = export_gp5(path, [{"notes": notes}])
    assert info["notes"] == 2
    beats = gp.parse(str(path)).tracks[0].measures[0].voices[0].beats
    assert [(n.value, b.duration.time) for b in beats for n in b.notes] == [
        (2, 960),
        (7, 480),
    ]


def test_dense_attacks_keep_order_and_report_overflow(tmp_path: Path) -> None:
    path = tmp_path / "dense.gp5"
    notes = [{"t": 1, "d": 0.1, "string": 0, "fret": i} for i in range(5)]
    info = export_gp5(path, [{"notes": notes}])
    assert (info["notes"], info["dropped_notes"]) == (3, 2)
    beats = gp.parse(str(path)).tracks[0].measures[0].voices[0].beats
    assert [
        n.value for b in beats for n in b.notes if n.type == gp.models.NoteType.normal
    ] == [0, 1, 2]
