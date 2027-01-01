"""Exercise reversible pulse edits and meter-aware Studio exports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
import zipfile

import pytest
import yaml

from src.studio.chart_studio import (
    StudioExportRequest,
    discover_studio_charts,
    export_studio_feedpak,
    load_studio_chart,
)
from src.studio.pulse import PulseChoice, export_pulse, pulse_preview
from tests.studio.test_chart_studio import _create_sample_feedpak


def test_pulse_lock_and_restore_survive_reopen(tmp_path: Path) -> None:
    source = _create_sample_feedpak(tmp_path / "source.feedpak", capo=3)
    digest = source.read_bytes()
    cid = discover_studio_charts([tmp_path])[0]["chart_id"]
    chart = load_studio_chart(cid, [tmp_path])

    def save(data: dict[str, Any], choice: PulseChoice | None) -> dict[str, Any]:
        beats = data["pulse"]["choices"][choice] if choice else data["beats"]
        result = export_studio_feedpak(
            data["chart_id"],
            StudioExportRequest(
                notes=data["notes"],
                beats=beats,
                pulse_choice=choice,
                source_sha256=data["source_sha256"],
                open_midi=data["open_midi"],
                capo=data["capo"],
            ),
            [tmp_path],
            export_dir=tmp_path,
        )
        loaded = load_studio_chart(result["chart_id"], [tmp_path])
        assert loaded["notes"] == chart["notes"]
        assert loaded["beats"] == beats
        return loaded

    locked = save(chart, "half")
    assert len(locked["beats"]) == 24
    assert locked["beats"][4] == {"measure": 2, "time": 4}
    assert locked["pulse"]["locked"] == "half"
    with pytest.raises(ValueError, match="locked pulse"):
        export_studio_feedpak(
            locked["chart_id"],
            StudioExportRequest(
                notes=locked["notes"],
                beats=chart["beats"],
                open_midi=locked["open_midi"],
                capo=3,
            ),
            [tmp_path],
            export_dir=tmp_path,
        )
    unchanged = save(locked, None)
    assert unchanged["pulse"]["locked"] == "half"
    restored = save(unchanged, "restore")
    assert restored["beats"] == chart["beats"]
    assert restored["pulse"] == chart["pulse"]
    assert save(restored, "double")["beats"][4]["time"] == 1.0
    shifted = save(restored, "bar_3")
    assert shifted["beats"][0]["measure"] == -1
    assert shifted["beats"][2] == {"measure": 1, "time": 1}
    assert save(shifted, "restore")["pulse"] == chart["pulse"]
    odd = save(restored, "half_odd")
    assert odd["beats"][1] == {"measure": 1, "time": 0.5}
    assert save(odd, "restore")["beats"] == chart["beats"]
    assert source.read_bytes() == digest


def _compound_feedpak(tmp_path: Path) -> Path:
    source = _create_sample_feedpak(tmp_path / "original.feedpak", capo=3)
    with zipfile.ZipFile(source) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = yaml.safe_load(entries["manifest.yaml"])
    manifest["arrangements"][0]["notation"] = "notation_lead.json"
    entries["manifest.yaml"] = yaml.safe_dump(manifest).encode()
    lead = json.loads(entries["arrangements/lead.json"])
    lead["beats"] = [
        dict(time=i * 0.25, measure=i // 12 + 1 if i % 12 == 0 else -1)
        for i in range(96)
    ]
    entries["arrangements/lead.json"] = json.dumps(lead).encode()
    entries["notation_lead.json"] = json.dumps(
        dict(version=1, staves=[], measures=[dict(t=0, idx=1, ts=[12, 8])])
    ).encode()
    with zipfile.ZipFile(source, "w") as archive:
        for key, blob in entries.items():
            archive.writestr(key, blob)
    return source


def test_compound_studio_round_trip(tmp_path: Path) -> None:
    source = _compound_feedpak(tmp_path)
    with zipfile.ZipFile(source) as archive:
        lead = json.loads(archive.read("arrangements/lead.json"))
    cid = discover_studio_charts([tmp_path])[0]["chart_id"]
    chart = load_studio_chart(cid, [tmp_path])
    for choice in ("bar_12", None, "restore"):
        beats = chart["pulse"]["choices"][choice] if choice else chart["beats"]
        result = export_studio_feedpak(
            chart["chart_id"],
            StudioExportRequest(
                notes=chart["notes"],
                beats=beats,
                pulse_choice=choice,
                source_sha256=chart["source_sha256"],
                open_midi=chart["open_midi"],
                capo=3,
            ),
            [tmp_path],
            export_dir=tmp_path,
        )
        with zipfile.ZipFile(result["output_path"]) as archive:
            saved = json.loads(archive.read("arrangements/lead.json"))
            staff = json.loads(archive.read("notation_lead.json"))
        assert staff["measures"][0]["ts"] == [12, 8]
        if choice != "restore":
            pickup = staff["measures"][0]
            assert pickup["idx"] == 0
            assert [
                b["t"]
                for b in pickup["staves"]["rh"]["voices"][0]["beats"]
                if b.get("notes")
            ] == [2.0, 2.4]
            assert saved["studioPulse"]["time_signature_events"][0]["code"] == "TS:12/8"
        else:
            assert "studioPulse" not in saved and saved["beats"] == lead["beats"]
        xml = ElementTree.fromstring(result["musicxml"])
        assert [
            (t.findtext("beats"), t.findtext("beat-type"))
            for t in xml.findall(".//time")
        ][-1] == ("12", "8")
        report = result["musicxml_report"]["interchange"]
        assert (
            report["musicxml_sha256"]
            == hashlib.sha256(result["musicxml"].encode()).hexdigest()
        )
        assert report["parts"][0]["source_events"] == len(chart["notes"])
        assert any(
            "bend_curve" in event["omitted"] for event in report["parts"][0]["changes"]
        )
        reopened = load_studio_chart(result["chart_id"], [tmp_path])
        assert reopened["notes"] == chart["notes"]
        assert reopened["meter_map"]["time_signature_events"][0]["code"] == "TS:12/8"
        chart = reopened


def test_pulse_choices_preserve_pickups_and_protect_locked_bars() -> None:
    grid = [{"time": 0.25, "measure": -1}] + [
        {"time": 1 + 0.3 * i, "measure": i // 3 + 1 if i % 3 == 0 else -1}
        for i in range(10)
    ]
    options = pulse_preview(grid, {}, {})["choices"]
    assert options["half"][:2] == options["double"][:2] == grid[:2]
    assert options["double"][4]["measure"] == 2
    with pytest.raises(ValueError, match="source preview"):
        export_pulse("half", grid, {"beats": grid}, {}, {})
    manifest = {"editor_track_session": {"tracks": [{"regions": [{"startBeat": 1.5}]}]}}
    assert pulse_preview(grid, {}, manifest)["choices"] == {"original": grid}
    grid[7]["locked"] = True
    assert pulse_preview(grid, {}, {})["choices"] == {"original": grid}


@pytest.mark.parametrize("bpm", [48, 200])
def test_explicit_pulse_preserves_independent_timestamps(bpm: int) -> None:
    beats = [
        {"time": 0.031 + 60 * i / bpm, "measure": i // 4 + 1 if i % 4 == 0 else -1}
        for i in range(17)
    ]
    target: dict[str, Any] = {}
    export_pulse("original", beats, {"beats": beats}, {}, target)
    assert target["beats"] == beats
    assert pulse_preview(beats, target, {})["choices"] == {"restore": beats}


@pytest.mark.parametrize("meter", [2, 3, 4, 6, 12])
def test_phase_choices_keep_source_positions_and_protect_locks(meter: int) -> None:
    grid = [{"time": 0.1, "measure": -1}] + [
        {"time": 1 + i * 0.45, "measure": i // meter + 1 if i % meter == 0 else -1}
        for i in range(4 * meter)
    ]
    source = {"beats": grid}
    options = pulse_preview(grid, source, {})["choices"]
    for phase in range(1, meter):
        choice = f"bar_{phase + 1}"
        selected = options[choice]
        assert [b["time"] for b in selected] == [b["time"] for b in grid]
        assert selected[0] == grid[0]
        assert [b["measure"] for b in selected[: phase + 1]] == [-1] * (phase + 1)
        assert selected[phase + 1]["measure"] == 1
        target: dict[str, Any] = {}
        export_pulse(choice, selected, source, {}, target)
        assert pulse_preview(selected, target, {})["choices"]["restore"] == grid
        with pytest.raises(ValueError, match="does not match"):
            pulse_preview(grid, target, {})
    track = {"regions": [{"startBeat": 0}]}
    manifest = {"editor_track_session": {"tracks": [track]}}
    assert pulse_preview(grid, source, manifest)["choices"] == {"original": grid}
    with pytest.raises(ValueError, match="locked beats"):
        export_pulse(None, options["bar_2"], source, manifest, {})
    grid[1]["locked"] = True
    with pytest.raises(ValueError, match="locked beats"):
        export_pulse(None, options["bar_2"], source, {}, {})
