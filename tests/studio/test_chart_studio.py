"""Unit tests for the Interactive Collaborative Chart Studio backend engine."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import soundfile as sf
import yaml

from src.formatting.chart_serializer import midi_to_note_name
from src.packaging.validation import validate_package
from src.studio.chart_studio import (
    StudioEditRequest,
    StudioExportRequest,
    apply_studio_edit,
    discover_studio_charts,
    export_studio_feedpak,
    load_studio_chart,
    read_studio_stem_bytes,
)


def _create_sample_feedpak(
    dest: Path, *, capo: int = 0, with_cover: bool = False, with_tones: bool = False
) -> Path:
    manifest = {
        "title": "Sample Track",
        "artist": "Test Artist",
        "duration": 24.0,
        "feedpak_version": "1.2.0",
        "stems": [
            {"id": "guitar", "file": "stems/guitar.wav", "default": True},
            {"id": "full", "file": "stems/full.wav"},
        ],
        "arrangements": [
            {
                "id": "lead",
                "name": "Lead Guitar",
                "type": "lead",
                "file": "arrangements/lead.json",
                "tuning": [0, 0, 0, 0, 0, 0],
                "capo": capo,
            }
        ],
    }
    if with_cover:
        manifest["cover"] = "cover.jpg"
    # Repeated 4-note arpeggio at 2.0s and 10.0s (pitches 55, 59, 60, 64)
    notes = []
    for base_t in (2.0, 10.0):
        for idx, (s, f, m, nm) in enumerate(
            (
                (3, 0, 55, "G3"),
                (4, 0, 59, "B3"),
                (4, 1, 60, "C4"),
                (5, 0, 64, "E4"),
            )
        ):
            t = round(base_t + idx * 0.4, 3)
            notes.append(
                {
                    "string": s,
                    "fret": f,
                    "time": t,
                    "sus": 0.3,
                    "expectedMidi": m,
                    "noteName": nm,
                    "t": t,
                    "s": s,
                    "f": f,
                }
            )
    # High lead melody note at 10.2s over the repeated loop
    notes.append(
        {
            "string": 5,
            "fret": 12,
            "time": 10.2,
            "sus": 0.4,
            "expectedMidi": 76,
            "noteName": "E5",
            "t": 10.2,
            "s": 5,
            "f": 12,
        }
    )
    lead = {
        "name": "Lead Guitar",
        "tuning": [0, 0, 0, 0, 0, 0],
        "capo": capo,
        "notes": notes,
        "beats": [
            {"time": round(i * 0.5, 2), "measure": (i // 4) + 1 if i % 4 == 0 else -1}
            for i in range(48)
        ],
        "anchors": [{"time": 2.0, "fret": 1, "width": 4}],
        "sections": [{"name": "intro", "number": 1, "time": 0.0}],
        "chord_templates": [],
        "shapes": [],
    }
    if with_tones:
        lead["tones"] = {
            "base": "Clean",
            "changes": [{"t": 8.0, "name": "Distortion"}],
        }
        manifest["arrangements"][0]["tones"] = {
            "base": "Crunch",
            "changes": [{"t": 9.0, "name": "Lead"}],
        }
    if capo:
        for note in notes:
            note["expectedMidi"] += capo
            note["noteName"] = midi_to_note_name(note["expectedMidi"])
        notes[2]["techniques"] = ["bend"]
        notes[2]["bn"] = 1.0
        notes[2]["bnv"] = [{"t": 0.0, "v": 0.0}, {"t": 0.2, "v": 1.0}]
    dest.parent.mkdir(parents=True, exist_ok=True)
    stub_wav = dest.parent / "_stub.wav"
    sf.write(
        str(stub_wav),
        np.zeros((22050 * 24, 1), dtype=np.float32),
        22050,
        subtype="PCM_16",
    )
    wav_bytes = stub_wav.read_bytes()
    stub_wav.unlink()

    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.yaml", yaml.safe_dump(manifest, sort_keys=False))
        zf.writestr("arrangements/lead.json", json.dumps(lead, indent=2))
        zf.writestr("stems/guitar.wav", wav_bytes)
        zf.writestr("stems/full.wav", wav_bytes)
        if with_cover:
            import io
            from PIL import Image

            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (40, 80, 120)).save(buf, format="JPEG")
            zf.writestr("cover.jpg", buf.getvalue())
    return dest


class TestChartStudio:
    """Validate chart discovery, high-leverage musician edits, and validated export."""

    def test_discover_load_and_stream_stem(self, tmp_path: Path) -> None:
        pak = _create_sample_feedpak(tmp_path / "output" / "sample.feedpak")
        roots = [tmp_path / "output"]
        charts = discover_studio_charts(roots)
        assert len(charts) == 1
        cid = charts[0]["chart_id"]
        assert charts[0]["title"] == "Sample Track"
        assert charts[0]["note_count"] == 9

        loaded = load_studio_chart(cid, roots)
        assert loaded["filename"] == pak.name
        assert len(loaded["notes"]) == 9
        assert all(n["noteName"] for n in loaded["notes"])
        assert all(len(n["valid_positions"]) >= 1 for n in loaded["notes"])

        blob, mime = read_studio_stem_bytes(cid, "guitar", roots)
        assert blob.startswith(b"RIFF")
        assert mime == "audio/wav"

    def test_edit_remove_octave_pitch_locked_voicing_and_layer(
        self, tmp_path: Path
    ) -> None:
        _create_sample_feedpak(tmp_path / "output" / "sample.feedpak")
        roots = [tmp_path / "output"]
        cid = discover_studio_charts(roots)[0]["chart_id"]
        loaded = load_studio_chart(cid, roots)
        notes = loaded["notes"]

        first = notes[0]
        cycled = apply_studio_edit(
            StudioEditRequest(
                action="change_string_fret",
                notes=notes,
                note_ids=[first["id"]],
            )
        )
        c0 = next(n for n in cycled["notes"] if n["id"] == first["id"])
        assert c0["midi"] == first["midi"]
        assert (c0["string"], c0["fret"]) != (first["string"], first["fret"])

        shifted = apply_studio_edit(
            StudioEditRequest(
                action="shift_octave",
                notes=notes,
                note_ids=[first["id"]],
                delta_semitones=12,
            )
        )
        s0 = next(n for n in shifted["notes"] if n["id"] == first["id"])
        assert s0["midi"] == first["midi"] + 12

        removed = apply_studio_edit(
            StudioEditRequest(
                action="remove_notes",
                notes=notes,
                note_ids=[first["id"]],
            )
        )
        assert len(removed["notes"]) == len(notes) - 1
        assert removed["summary"]["modified_count"] == 1

        awkward_chord = [
            {"id": "c-1", "t": 1.0, "d": 0.4, "string": 2, "fret": 12, "midi": 62},
            {"id": "c-2", "t": 1.0, "d": 0.4, "string": 3, "fret": 11, "midi": 66},
            {"id": "c-3", "t": 1.0, "d": 0.4, "string": 4, "fret": 0, "midi": 59},
        ]
        naturalized = apply_studio_edit(
            StudioEditRequest(action="naturalize_chords", notes=awkward_chord)
        )
        assert naturalized["summary"]["idiomatic_revoiced"] == 1
        assert [(n["string"], n["fret"]) for n in naturalized["notes"]] == [
            (3, 4),
            (4, 3),
            (5, 2),
        ]

    def test_propagate_fret_anchor_and_loop_template_across_song(
        self, tmp_path: Path
    ) -> None:
        _create_sample_feedpak(tmp_path / "output" / "sample.feedpak")
        roots = [tmp_path / "output"]
        cid = discover_studio_charts(roots)[0]["chart_id"]
        loaded = load_studio_chart(cid, roots)
        notes = loaded["notes"]

        anchored = apply_studio_edit(
            StudioEditRequest(
                action="propagate_fret_anchor",
                notes=notes,
                region_start=1.9,
                region_end=3.4,
                target_fret_center=10.5,
                similarity_threshold=0.75,
            )
        )
        assert len(anchored["summary"]["propagated_windows"]) >= 2
        re_fretted_first_bar = [n for n in anchored["notes"] if 1.9 <= n["t"] <= 3.4]
        re_fretted_second_bar = [
            n for n in anchored["notes"] if 9.9 <= n["t"] <= 11.4 and n["midi"] < 70
        ]
        assert all(n["fret"] >= 8 for n in re_fretted_first_bar)
        assert all(n["fret"] >= 8 for n in re_fretted_second_bar)

        looped = apply_studio_edit(
            StudioEditRequest(
                action="propagate_loop_template",
                notes=notes,
                region_start=1.9,
                region_end=3.4,
                similarity_threshold=0.75,
            )
        )
        assert looped["summary"]["loop_note_count"] >= 8
        high_e5 = next(n for n in looped["notes"] if n["midi"] == 76)
        assert high_e5["layer"] == "lead_foreground"

    def test_export_studio_feedpak_validates_and_syncs_feedback_library(
        self, tmp_path: Path
    ) -> None:
        _create_sample_feedpak(
            tmp_path / "output" / "sample.feedpak",
            capo=3,
            with_cover=True,
            with_tones=True,
        )
        roots = [tmp_path / "output"]
        cid = discover_studio_charts(roots)[0]["chart_id"]
        loaded = load_studio_chart(cid, roots)
        edited_notes = [note for note in loaded["notes"] if note["t"] != 2.0]
        fb_lib = tmp_path / "feedback_lib"
        fb_lib.mkdir()

        exported = export_studio_feedpak(
            cid,
            StudioExportRequest(
                notes=edited_notes,
                beats=loaded["beats"],
                title="Sample Track",
                artist="Test Artist",
                capo=loaded["capo"],
                open_midi=loaded["open_midi"],
                sync_feedback=True,
                output_stem="Test Artist - Sample Track (Studio)",
            ),
            roots,
            export_dir=tmp_path / "exports",
            feedback_library_dir=fb_lib,
        )
        assert exported["validated"] is True
        out_path = Path(exported["output_path"])
        assert out_path.is_file()
        assert Path(exported["synced_feedback_path"]).is_file()
        with zipfile.ZipFile(out_path) as zf:
            validate_package(zf)
            assert "cover.jpg" in zf.namelist()
            lead = json.loads(zf.read("arrangements/lead.json"))
            assert lead["tones"] == {
                "base": "Clean",
                "changes": [{"t": 8.0, "name": "Distortion"}],
            }
            manifest = yaml.safe_load(zf.read("manifest.yaml"))
            assert manifest["arrangements"][0]["tones"] == {
                "base": "Crunch",
                "changes": [{"t": 9.0, "name": "Lead"}],
            }
            assert len(lead["beats"]) == 48
            assert all(note["t"] != 2.0 for note in lead["notes"])
            assert all(n["noteName"] for n in lead["notes"])
            assert lead["tuning"] == [0] * 6 and lead["capo"] == 3
            bent = next(n for n in lead["notes"] if n["t"] == 2.8)
            assert bent["expectedMidi"] == 63 and bent["fret"] == 1
            assert [p["t"] for p in bent["bnv"]] == pytest.approx([0.0, 0.2])
            assert [p["v"] for p in bent["bnv"]] == [0.0, 1.0]
        assert "<score-partwise" in exported["musicxml"]

    def test_qa_mode_resolution_frontier_packet_and_studio_qa_plan(
        self, tmp_path: Path
    ) -> None:
        from scripts.chart_song import build_frontier_qa_packet, resolve_qa_mode
        from src.studio.chart_studio import StudioQARequest, build_studio_qa_plan

        assert resolve_qa_mode("none") == ("none", False, False, False, False)
        assert resolve_qa_mode("local") == ("local", False, True, True, False)
        assert resolve_qa_mode("frontier") == ("frontier", False, False, False, True)
        assert resolve_qa_mode("both") == ("both", False, True, True, True)
        assert resolve_qa_mode(None, deep_local_polish=True)[0] == "local"

        sample_notes = [
            {
                "id": "n-0",
                "t": 10.0,
                "d": 0.25,
                "string": 0,
                "fret": 12,
                "midi": 52,
                "techniques": ["vibrato"],
            },
            {
                "id": "n-1",
                "t": 10.2,
                "d": 0.25,
                "string": 3,
                "fret": 5,
                "midi": 60,
                "techniques": [],
            },
        ]
        pkt = build_frontier_qa_packet(
            sample_notes,
            open_midi=[40, 45, 50, 55, 59, 64],
            sheet_paths=[tmp_path / "sheet_00.png"],
            duration=30.0,
            title="Test",
            artist="Artist",
            qa_mode="both",
        )
        assert pkt["muddy_wound_count"] == 1
        assert pkt["large_jump_count"] == 1

        plan = build_studio_qa_plan(
            StudioQARequest(
                qa_mode="both",
                notes=sample_notes,
                title="Test",
                artist="Artist",
            )
        )
        assert plan["muddy_wound_count"] == 1
        assert plan["large_jump_count"] == 1
        assert plan["technique_tag_count"] == 1
        assert plan["stages"]["local_task_b_voicing"] is True
        assert plan["stages"]["frontier_global_box_audit"] is True
        assert "--qa-mode both" in plan["cli_command"]

    def test_qa_plan_flags_a_wide_grip_already_ringing_at_region_start(self) -> None:
        from src.studio.chart_studio import StudioQARequest, build_studio_qa_plan

        notes = [
            dict(t=0.5, d=1.5, string=0, fret=1),
            dict(t=1.0, d=0.7, string=5, fret=11),
        ]
        plan = build_studio_qa_plan(
            StudioQARequest(notes=notes, region_start=1.2, region_end=1.3)
        )
        assert plan["scoped_note_count"] == 0
        assert plan["grip_flag_count"] == 1
        (flag,) = plan["grip_flags"]
        assert flag["time"] == 1.2
        assert flag["carried_count"] == 2
        assert flag["pitches"] == [41, 75]
        assert flag["compact_assignments"] == 0
        assert notes[0]["d"] == 1.5
