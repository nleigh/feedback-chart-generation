"""Measure standard MusicXML events without relying on private time annotations."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from src.ml.chart_arrangement_enhancer import (
    export_musicxml,
    import_and_align_external_tab,
)
from src.formatting.musicxml_report import publish_musicxml
from src.pipeline.stages.exporters import MusicXmlExporter
from src.pipeline.contracts import RefinedArrangementBundle, PipelineConfig
from src.utils.hashing import file_sha256


def test_bass_staff_and_open_slide_preserve_tuning(tmp_path: Path) -> None:
    """Reopen a four-string score with a lower tuning and a slide to fret zero."""
    notes = [
        dict(t=0, d=0.5, string=0, fret=3, sl=0),
        dict(t=0.5, d=0.5, string=0, fret=0),
    ]
    opened = [26, 33, 38, 43]
    path = tmp_path / "bass.musicxml"
    score = export_musicxml(notes, open_midi=opened)
    part = publish_musicxml(path, score, notes, opened)["interchange"]["parts"][0]
    assert part["changes"] == []
    root = ET.fromstring(score)
    assert root.findtext(".//staff-lines") == "4"
    assert root.findtext(".//technical/string") == "4"
    assert [el.get("type") for el in root.findall(".//slide")] == ["start", "stop"]
    restored = import_and_align_external_tab(path)
    assert restored["open_midi"] == opened
    assert [(n["string"], n["midi"]) for n in restored["notes"]] == [(0, 29), (0, 26)]


def test_musicxml_report_expands_chords_and_tracks_losses(tmp_path: Path) -> None:
    """Account for each chord child and compare standard technique notation."""
    arrangement = dict(
        open_midi=[38, 45, 50, 55, 59, 64],
        templates=[dict(frets=[2, 3, -1, -1, -1, -1])],
        chords=[
            dict(
                t=0.02,
                id=0,
                notes=[
                    dict(
                        string=0, fret=2, d=2.5, techniques=["bend", "slide", "vibrato"]
                    ),
                    dict(string=1, fret=3, d=0.31, pm=True),
                ],
            )
        ],
    )
    artifact = MusicXmlExporter().export(
        RefinedArrangementBundle("demo", "test", 3, [], [arrangement]),
        tmp_path,
        PipelineConfig(),
    )
    report = artifact.diagnostics["interchange"]
    assert report["musicxml_sha256"] == file_sha256(artifact.path)
    (part,) = report["parts"]
    assert part["source_events"] == 2
    low, high = part["changes"]
    assert low["omitted"] == ["slide", "vibrato"]
    assert low["attack_shift_ms"] == low["release_shift_ms"] == -20
    assert low["ties"] == part["tie_segments"] == 2
    assert high["release_shift_ms"] == 45
    assert high["omitted"] == ["palm_mute"]
    assert arrangement["chords"][0]["t"] == 0.02


@pytest.mark.parametrize("first,end", [(0.02, 2.0), (0.0, 2.0000000001)])
def test_bar_edge_noise_does_not_create_orphan_ties(
    tmp_path: Path, first: float, end: float
) -> None:
    notes = [dict(t=0, d=end, string=0, fret=2)]
    beats = [dict(time=first, measure=1), dict(time=2, measure=2)]
    tuning = [40, 45, 50, 55, 59, 64]
    document = export_musicxml(notes, beats, open_midi=tuning)
    info = publish_musicxml(tmp_path / "edge.musicxml", document, notes, tuning)
    assert info["interchange"]["parts"][0]["tie_segments"] == 0


def test_slide_readback_requires_destination_and_reports_curve_loss(
    tmp_path: Path,
) -> None:
    tuning = [40, 45, 50, 55, 59, 64]
    notes = [
        dict(t=0, d=0.5, string=0, fret=3, sl=7),
        dict(
            t=0.5,
            d=0.5,
            string=0,
            fret=7,
            bn=1.5,
            bnv=[dict(t=0, v=0), dict(t=0.5, v=1.5)],
        ),
    ]
    path = tmp_path / "slide.musicxml"
    xml = export_musicxml(notes)
    report = publish_musicxml(path, xml, notes, tuning)
    (change,) = report["interchange"]["parts"][0]["changes"]
    assert change["event"] == 2 and change["omitted"] == ["bend_curve"]
    root = ET.fromstring(xml)
    assert root.findtext(".//bend-alter") == "1.5"
    stop = root.find(".//slide[@type='stop']")
    assert stop is not None
    stop.set("number", "1")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="slide"):
        publish_musicxml(path, ET.tostring(root, encoding="unicode"), notes, tuning)
    assert path.read_bytes() == before


def test_readback_ignores_private_fields_and_preserves_previous(tmp_path: Path) -> None:
    """Refuse to publish a damaged cross-bar tie or changed pitch."""
    path = tmp_path / "test.musicxml"
    tuning = [38, 45, 50, 55, 59, 64]
    notes = [dict(t=0, d=2.5, string=0, fret=2)]
    root = ET.fromstring(export_musicxml(notes, open_midi=tuning))
    for tech in root.findall(".//technical"):
        for private in tech.findall("other-technical"):
            tech.remove(private)
    report = publish_musicxml(
        path, ET.tostring(root, encoding="unicode"), notes, tuning
    )
    assert not report["interchange"]["parts"][0]["changes"]
    original = path.read_bytes()
    continuation = root.findall("./part/measure")[1].find("note")
    assert continuation is not None
    stop = continuation.find("tie")
    assert stop is not None
    continuation.remove(stop)
    with pytest.raises(ValueError, match="tie"):
        publish_musicxml(path, ET.tostring(root, encoding="unicode"), notes, tuning)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="pitch"):
        publish_musicxml(path, original.decode(), notes, [40, *tuning[1:]])
    assert path.read_bytes() == original


def _events(score: ET.Element) -> list[tuple[int, int, int, int, int]]:
    active: dict[int, tuple[int, int, int, int]] = {}
    events = []
    cursor = 0
    onset = 0
    for note in score.findall("./part/measure/note"):
        length = int(note.findtext("duration", "0"))
        if note.find("chord") is None:
            onset = cursor
            cursor += length
        if note.find("rest") is not None:
            continue
        technical = note.find("notations/technical")
        assert technical is not None
        string = int(technical.findtext("string", "0"))
        fret = int(technical.findtext("fret", "-1"))
        step = note.findtext("pitch/step", "")
        pitch = (
            12 * (1 + int(note.findtext("pitch/octave", "0")))
            + "C D EF G A B".index(step)
            + int(note.findtext("pitch/alter", "0"))
        )
        ties = {item.attrib["type"] for item in note.findall("tie")}
        start = onset
        if "stop" in ties:
            if string not in active:
                raise ValueError("Missing tie start")
            start, end, prior_pitch, prior_fret = active.pop(string)
            if (end, prior_pitch, prior_fret) != (onset, pitch, fret):
                raise ValueError("Discontinuous tie")
        elif string in active:
            raise ValueError("Missing tie stop")
        if "start" in ties:
            active[string] = (start, onset + length, pitch, fret)
        else:
            events.append((string, fret, pitch, start, onset + length))
    if active:
        raise ValueError("Unclosed tie")
    return sorted(events)


def test_standard_ties_and_chord_releases_in_drop_d() -> None:
    notes = [
        dict(t=0, d=2.5, string=0, fret=2),
        dict(t=0, d=0.5, string=1, fret=3),
        dict(t=0.5, d=0.5, string=1, fret=4),
    ]
    score = ET.fromstring(export_musicxml(notes, open_midi=[38, 45, 50, 55, 59, 64]))
    assert len(score.findall("./part/measure")) == 2
    for technical in score.findall(".//technical"):
        for private in technical.findall("other-technical"):
            technical.remove(private)
    assert _events(score) == [(5, 3, 48, 0, 4), (5, 4, 49, 4, 8), (6, 2, 40, 0, 20)]
    continuation = score.findall("./part/measure")[1].find("note")
    assert continuation is not None
    stop = continuation.find("tie[@type='stop']")
    assert stop is not None
    continuation.remove(stop)
    with pytest.raises(ValueError, match="tie stop"):
        _events(score)
