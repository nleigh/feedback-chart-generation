from __future__ import annotations

from pathlib import Path

import pytest

from src.formatting.gp5_exporter import export_gp5

gp = pytest.importorskip("guitarpro")


def test_broken_tie_keeps_previous_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "existing.gp5"
    path.write_bytes(b"previous")
    parse = gp.parse

    def damaged(name: str):
        song = parse(name)
        beats = song.tracks[0].measures[1].voices[0].beats
        assert beats[0].notes[0].type == gp.models.NoteType.tie
        beats[0].notes.clear()
        return song

    monkeypatch.setattr(gp, "parse", damaged)
    with pytest.raises(ValueError, match="GP5"):
        export_gp5(path, [{"notes": [dict(t=0, d=2.5, string=0, fret=5)]}])
    assert path.read_bytes() == b"previous"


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
    part = info["interchange"]["parts"][0]
    assert part["changes"] == []
    assert part["tie_segments"] > 0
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
    (change,) = info["interchange"]["parts"][0]["changes"]
    assert change["truncated"] and change["release_shift_ms"] == -1500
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
    changes = info["interchange"]["parts"][0]["changes"]
    assert [r["event"] for r in changes if r.get("dropped") == "attack_overflow"] == [
        4,
        5,
    ]
    beats = gp.parse(str(path)).tracks[0].measures[0].voices[0].beats
    assert [
        n.value for b in beats for n in b.notes if n.type == gp.models.NoteType.normal
    ] == [0, 1, 2]


def test_gp5_part_shifts_and_technique_losses(tmp_path: Path) -> None:
    """Compare played shifts at the reopened tempo, including imported techniques."""
    path = tmp_path / "parts.gp5"
    lead = dict(t=0.022, d=0.204, string=0, fret=26, bn=1, sl=4, pm=True, vb=True)
    bass = dict(t=0.5, d=0.5, string=4, fret=3, hm=True)
    info = export_gp5(path, [dict(notes=[lead]), dict(role="bass", notes=[bass])])
    first, second = info["interchange"]["parts"]
    assert (first["track"], second["track"]) == (1, 2)
    (row,) = first["changes"]
    assert (row["attack_shift_ms"], row["release_shift_ms"]) == (-22, 24)
    assert row["gp5_fret"] == 24 and row["omitted"] == ["bend", "slide"]
    assert second["changes"][0]["dropped"] == "string_out_of_range"
    assert second["changes"][0]["omitted"] == ["harmonic"]
    assert lead["fret"] == 26 and lead["t"] == 0.022


def test_compact_bend_and_slide_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "techniques.gp5"
    notes = [
        dict(t=0, d=0.5, string=0, fret=3, sl=6),
        dict(
            t=0.5,
            d=0.5,
            string=0,
            fret=6,
            bn=1.5,
            bnv=[dict(t=0, v=0), dict(t=0.25, v=1.5), dict(t=0.5, v=0)],
        ),
    ]
    result = export_gp5(path, [dict(notes=notes)])
    assert result["interchange"]["parts"][0]["changes"] == []
    beats = gp.parse(str(path)).tracks[0].measures[0].voices[0].beats
    assert beats[0].notes[0].effect.slides == [gp.models.SlideType.shiftSlideTo]
    assert [(p.position, p.value) for p in beats[1].notes[0].effect.bend.points] == [
        (0, 0),
        (6, 3),
        (12, 0),
    ]
    notes[0]["sl"] = 7
    notes[1]["bnv"][1]["t"] = 0.22
    result = export_gp5(path, [dict(notes=notes)])
    assert [row["omitted"] for row in result["interchange"]["parts"][0]["changes"]] == [
        ["slide"],
        ["bend"],
    ]


def test_pickup_and_tempo_drift_follow_parsed_playback(tmp_path: Path) -> None:
    """A stretched source measure still plays at the GP5 file's integer tempo."""
    notes = [
        dict(t=0, d=0.5, string=0, fret=0),
        dict(t=2.6, d=0.5, string=0, fret=2),
    ]
    info = export_gp5(
        tmp_path / "pickup.gp5",
        [dict(notes=notes)],
        beats=[dict(time=0.5, measure=1), dict(time=2.6, measure=2)],
        time_signatures=[dict(time=0.5, ts=[4, 4])],
        bpm=120.4,
    )
    report = info["interchange"]
    assert report["origin_s"] == 0 and report["gp5_bpm"] == 120
    (change,) = report["parts"][0]["changes"]
    assert change["event"] == 2
    assert change["attack_shift_ms"] == change["release_shift_ms"] == -100
