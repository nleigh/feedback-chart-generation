"""Reopen generated tablature in an optional external reader."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest

from src.formatting.gp5_exporter import export_gp5
from src.formatting.musicxml_report import publish_musicxml
from src.ml.chart_arrangement_enhancer import export_musicxml


@pytest.mark.skipif(
    not os.getenv("FEEDBACK_ALPHATAB_MODULE"), reason="Requires Node and alphaTab"
)
@pytest.mark.parametrize("suffix", ["gp5", "musicxml"])
@pytest.mark.parametrize("timing", ["regular", "changing", "pickup"])
def test_independent_drop_d(tmp_path: Path, suffix: str, timing: str) -> None:
    """Check attacks, fingering, independent chord releases and a cross-bar tie."""
    path = tmp_path / f"fixture.{suffix}"
    tuning = [38, 45, 50, 55, 59, 64]
    notes = [
        dict(t=0, d=2.5, string=0, fret=2),
        dict(t=0, d=0.5, string=1, fret=3),
        dict(t=0.5, d=0.5, string=1, fret=4),
    ]
    beats = None
    meter = None
    signatures = None
    expected_meters = [[4, 4], [4, 4]]
    if timing == "pickup":
        notes[0]["d"] = 3.0
        beats = [dict(time=i * 0.5, measure={1: 1, 5: 2}.get(i, 0)) for i in range(9)]
        expected_meters = [[1, 4], [4, 4], [4, 4]]
    if timing == "changing":
        expected_meters = [[6, 8], [3, 4]]
        beats = [
            dict(time=t, measure=1 if i == 0 else 2 if i == 6 else 0)
            for i, t in enumerate([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5])
        ]
        signatures = [
            dict(time=0, numerator=6, denominator=8),
            dict(time=1.5, numerator=3, denominator=4),
        ]
        meter = dict(base_meter=3, time_signature_events=signatures)
    if suffix == "gp5":
        export_gp5(
            path,
            [dict(notes=notes, open_midi=tuning)],
            beats=beats,
            time_signatures=signatures,
        )
    else:
        score = ET.fromstring(
            export_musicxml(notes, beats, open_midi=tuning, meter_map=meter)
        )
        for technical in score.findall(".//technical"):
            for private in technical.findall("other-technical"):
                technical.remove(private)
        report = publish_musicxml(
            path, ET.tostring(score, encoding="unicode"), notes, tuning
        )
        assert report["interchange"]["parts"][0]["changes"] == []
    result = _playback(path)
    assert sorted(result["events"]) == [
        [1, 2, 40, 0, 5760 if timing == "pickup" else 4800],
        [2, 3, 48, 0, 960],
        [2, 4, 49, 960, 1920],
    ]
    assert result["tempo"] == 120
    assert result["meters"] == expected_meters


@pytest.mark.skipif(
    not os.getenv("FEEDBACK_ALPHATAB_MODULE"), reason="Requires Node and alphaTab"
)
def test_independent_compound_meter(tmp_path: Path) -> None:
    path = tmp_path / "compound.musicxml"
    beats = [
        dict(time=i * 0.25, measure=i // 12 + 1 if i % 12 == 0 else -1)
        for i in range(24)
    ]
    notes = [
        dict(t=2.75, d=0.75, string=0, fret=2),
        dict(t=5.5, d=0.25, string=1, fret=3),
    ]
    meter = dict(base_meter=12, time_signature_events=[dict(time=0, ts=[12, 8])])
    path.write_text(export_musicxml(notes, beats, meter_map=meter), encoding="utf-8")
    result = _playback(path)
    assert result["meters"] == [[12, 8], [12, 8]]
    assert result["events"] == [[1, 2, 42, 5280, 6720], [2, 3, 48, 10560, 11040]]


def _playback(path: Path) -> dict:
    output = subprocess.check_output(
        [
            "node",
            str(Path(__file__).with_name("read_interchange.cjs")),
            os.environ["FEEDBACK_ALPHATAB_MODULE"],
            str(path),
        ],
        timeout=20,
    )
    return json.loads(output)


@pytest.mark.skipif(
    not os.getenv("FEEDBACK_ALPHATAB_MODULE"), reason="Requires Node and alphaTab"
)
@pytest.mark.parametrize("suffix", ["gp5", "musicxml"])
def test_independent_techniques(tmp_path: Path, suffix: str) -> None:
    """Check both imported markings and the player's pitch wheel output."""
    path = tmp_path / f"techniques.{suffix}"
    notes = [
        dict(
            t=0,
            d=0.5,
            string=0,
            fret=5,
            techniques=["bend"],
            bend_value=2,
            bend_points=[dict(t=0, v=0), dict(t=0.25, v=2), dict(t=0.5, v=2)],
        ),
        dict(t=0.5, d=0.499, string=0, fret=4, techniques=["slide"], slide_to_fret=7),
        dict(t=1, d=0.5, string=0, fret=7),
    ]
    if suffix == "gp5":
        export_gp5(path, [dict(notes=notes)])
    else:
        score = ET.fromstring(export_musicxml(notes))
        for tech in score.findall(".//technical"):
            for private in tech.findall("other-technical"):
                tech.remove(private)
        path.write_bytes(ET.tostring(score, encoding="utf-8", xml_declaration=True))
    result = _playback(path)
    assert result["techniques"][0]["bend"][-1] == [60, 4]
    assert result["techniques"][1]["slide"] == 7
    offsets = {(tick, key): value for tick, key, value in result["bends"]}
    assert offsets[0, 45] == 0
    assert offsets[480, 45] == 1
    assert offsets[960, 45] == 2
    assert offsets[960, 44] == 0
    assert offsets[1920, 44] == 3
    assert offsets[1920, 47] == 0
