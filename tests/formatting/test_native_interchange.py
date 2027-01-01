"""Check the native event clock independently from score quantization."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

from src.models.note_events import note_dur, note_time
from src.packaging.feedpak_writer import (
    serialize_feedback_arrangement_notes,
    write_validated_feedpak,
)
from src.packaging.validation import read_feedpak_notes
from tests.package_fixtures import package_members


def test_native_clock_and_techniques_survive_chord_packaging(tmp_path: Path) -> None:
    """Check Drop D pitch, independent releases, reattack and absolute bend times."""
    notes = [
        dict(t=0.01234, d=0.34567, string=0, fret=2),
        dict(t=0.01234, d=0.15555, string=1, fret=3),
        dict(t=0.01234, d=0.23456, string=2, fret=2),
        dict(
            t=0.35801, d=0.25, string=0, fret=4, techniques=["slide"], slide_to_fret=7
        ),
        dict(
            t=0.60801,
            d=0.25,
            string=0,
            fret=7,
            techniques=["bend"],
            bend_points=[
                dict(t=0.60801, v=0),
                dict(t=0.73301, v=1.5),
                dict(t=0.85801, v=0),
            ],
        ),
    ]
    members = package_members()
    manifest = yaml.safe_load(members["manifest.yaml"])
    tuning = [-2, 0, 0, 0, 0, 0]
    manifest["arrangements"][0]["tuning"] = tuning
    opened = [38, 45, 50, 55, 59, 64]
    chart = dict(
        notes=serialize_feedback_arrangement_notes(notes, opened), tuning=tuning
    )
    path = tmp_path / "native.feedpak"
    write_validated_feedpak(
        path,
        manifest,
        {"arrangements/lead.json": chart},
        stem_blobs={"stems/guitar.wav": members["stems/guitar.wav"]},
        chord_display=True,
    )
    with ZipFile(path) as archive:
        assert json.loads(archive.read("arrangements/lead.json"))["chords"]
        events = read_feedpak_notes(archive)
    for source, event in zip(notes, events, strict=True):
        assert (event["string"], event["fret"]) == (source["string"], source["fret"])
        assert event["expectedMidi"] == opened[source["string"]] + source["fret"]
        assert note_time(event) == pytest.approx(source["t"], abs=0.00005)
        release = source["t"] + source["d"]
        if source["string"] == 0 and source["fret"] in (2, 4):
            release -= 0.001
        assert note_time(event) + note_dur(event) == pytest.approx(release, abs=0.0001)
    for prior, following in ((0, 3), (3, 4)):
        assert note_time(events[following]) - note_time(events[prior]) - note_dur(
            events[prior]
        ) == pytest.approx(0.001)
    assert events[3]["sl"] == 7
    assert [p["v"] for p in events[4]["bnv"]] == [0, 1.5, 0]
    assert [note_time(events[4]) + p["t"] for p in events[4]["bnv"]] == pytest.approx(
        [0.60801, 0.73301, 0.85801], abs=0.0001
    )


@pytest.mark.parametrize("start", [0.50004, 0.50006])
def test_bend_rounding_is_distinct_from_reattack_clipping(start: float) -> None:
    """Move the curve with the native clock, but interpolate a true cutoff."""
    span = 0.25004
    note = dict(
        t=start,
        d=span,
        string=0,
        fret=2,
        techniques=["bend"],
        bend_points=[dict(t=start, v=0), dict(t=start + span, v=2)],
    )
    (intact,) = serialize_feedback_arrangement_notes([note])
    assert intact["bnv"][0] == {"t": 0, "v": 0}
    assert intact["bnv"][-1]["v"] == 2
    assert intact["bnv"][-1]["t"] == pytest.approx(intact["sus"])
    clipped, _ = serialize_feedback_arrangement_notes(
        [note, dict(t=round(start, 4) + 0.126, d=0.1, string=0, fret=5)]
    )
    assert clipped["bnv"][-1]["t"] == pytest.approx(0.125)
    assert clipped["bnv"][-1]["v"] == pytest.approx(1)
