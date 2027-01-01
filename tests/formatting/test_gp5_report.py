from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.formatting.gp5_exporter import export_gp5
from src.models.gp5_report import validate_gp5_report
from src.utils.hashing import file_sha256

gp = pytest.importorskip("guitarpro")


@pytest.mark.parametrize(
    "fault", ["digest", "tempo", "name", "count", "ties", "duplicate", "shape"]
)
def test_disputed_conversion_report(tmp_path: Path, fault: str) -> None:
    tab = tmp_path / "fixture.gp5"
    notes = [
        dict(t=0.02, d=3.0, string=0, fret=5),
        dict(t=0.4, d=0.2, string=9, fret=1),
    ]
    data = export_gp5(tab, [dict(notes=notes)])["interchange"]
    path = tmp_path / "report.json"
    song = gp.parse(str(tab))
    digest = file_sha256(tab)
    path.write_text(json.dumps(data))
    validate_gp5_report(path, digest, song)
    part = data["parts"][0]
    assert part["tie_segments"] and part["changes"][1]["dropped"]
    if fault == "digest":
        data["gp5_sha256"] = "0" * 64
    elif fault == "tempo":
        data["gp5_bpm"] += 1
    elif fault == "name":
        part["name"] += " edited"
    elif fault == "count":
        part["source_events"] += 1
    elif fault == "ties":
        part["tie_segments"] = 0
    elif fault == "duplicate":
        part["changes"].append(part["changes"][0])
    else:
        part["changes"][0]["attack_s"] = "unknown"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate_gp5_report(path, digest, song)
