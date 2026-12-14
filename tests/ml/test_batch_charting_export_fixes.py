"""Regression tests for batch charting export, bend clipping, DD identity, and capo limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import ValidationError
import pytest
import soundfile as sf

from src.formatting.chart_serializer import build_beat_grid
from src.ml.chart_arrangement_enhancer import (
    generate_dynamic_difficulty_levels,
)
from src.ml.lead_tab_refiner import sanitize_same_string_intervals
from src.ml.tab_note_utils import (
    STANDARD_OPEN_MIDI,
    enforce_capo_physical_fret_limit,
    finalize_arrangement_notes,
    serialize_feedback_arrangement_notes,
    write_validated_feedpak,
)
from src.ml.vocal_melody import arrange_vocal_phrases
from src.models.chart import CanonicalNote


class TestDynamicDifficultyIdentity:
    """Verify DD tiers preserve bend, slide, chord, and layer ownership after sorting."""

    def test_unsorted_chord_bend_slide_and_repeats_preserve_ownership(self) -> None:
        notes = [
            {
                "t": 2.0,
                "d": 0.45,
                "string": 3,
                "fret": 7,
                "layer": "lead_foreground",
                "techniques": ["bend"],
                "bend_value": 1.0,
                "bend_points": [
                    {"t": 2.0, "v": 0.0},
                    {"t": 2.25, "v": 1.0},
                    {"t": 2.45, "v": 0.5},
                ],
            },
            {
                "t": 0.5,
                "d": 0.4,
                "string": 4,
                "fret": 1,
                "chord_id": 1,
                "layer": "loop_build",
            },
            {
                "t": 0.5,
                "d": 0.4,
                "string": 2,
                "fret": 12,
                "chord_id": 1,
                "layer": "lead_foreground",
                "techniques": ["slide"],
                "slide_to_fret": 14,
            },
            {
                "t": 1.2,
                "d": 0.3,
                "string": 3,
                "fret": 7,
                "layer": "lead_foreground",
            },
            {
                "t": 3.0,
                "d": 0.5,
                "string": 3,
                "fret": 7,
                "layer": "lead_foreground",
            },
        ]
        beats = build_beat_grid([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], bpm=120.0, duration=4.0)
        levels = generate_dynamic_difficulty_levels(
            notes, beats=beats, open_midi=STANDARD_OPEN_MIDI, duration=4.0
        )

        assert len(levels) == 5
        for lvl in levels:
            for item in lvl["notes"]:
                key = (item["t"], item["string"], item["fret"])
                if key == (0.5, 4, 1):
                    assert item["chord_id"] == 1
                    assert item["layer"] == "loop_build"
                    assert "slide_to_fret" not in item
                    assert "bend_points" not in item
                if key == (0.5, 2, 12):
                    assert item["chord_id"] == 1
                    assert item["layer"] == "lead_foreground"
                    if lvl["level"] >= 3:
                        assert item["slide_to_fret"] == 14
                        assert item["sl"] == 14
                if key == (2.0, 3, 7) and lvl["level"] >= 3:
                    assert item["layer"] == "lead_foreground"
                    assert item["bend_value"] == pytest.approx(1.0)
                    assert len(item["bend_points"]) == 3
                    CanonicalNote.model_validate(item)
                if key in {(1.2, 3, 7), (3.0, 3, 7)}:
                    assert "bend_points" not in item
                    assert "bnv" not in item


class TestShortenedBendClipping:
    """Verify bend curves clip cleanly on vocal handoffs and same-string reattacks."""

    def test_vocal_handoff_clips_both_intervals_and_exports(
        self, tmp_path: Path
    ) -> None:
        instrument = [
            {
                "t": 168.1484,
                "d": 0.5272,
                "string": 3,
                "fret": 7,
                "techniques": ["bend"],
                "bend_points": [
                    {"t": 168.1484, "v": 0.0},
                    {"t": 168.6756, "v": 0.61},
                ],
            },
            {
                "t": 186.6068,
                "d": 0.60,
                "string": 4,
                "fret": 8,
                "techniques": ["bend"],
                "bend_points": [
                    {"t": 186.6068, "v": 0.0},
                    {"t": 187.2068, "v": 0.90},
                ],
            },
        ]
        vocals = [
            {"t": 168.46, "d": 0.25, "midi": 67, "voiced_probability": 0.99},
            {"t": 168.71, "d": 0.35, "midi": 69, "voiced_probability": 0.99},
            {"t": 187.00, "d": 0.25, "midi": 67, "voiced_probability": 0.99},
            {"t": 187.25, "d": 0.35, "midi": 69, "voiced_probability": 0.99},
        ]
        arranged, report = arrange_vocal_phrases(
            instrument,
            vocals,
            instrumental_audio=np.zeros(190000, dtype=np.float32),
            sample_rate=1000,
            loop_report={},
            open_midi=list(STANDARD_OPEN_MIDI),
            mode="vocal",
        )
        assert report["inserted"] == 4
        finalized = finalize_arrangement_notes(arranged, duration=190.0)
        by_t = {n["t"]: n for n in finalized}
        first = by_t[168.1484]
        second = by_t[186.6068]
        assert first["bend_points"][-1]["t"] == round(first["t"] + first["d"], 4)
        assert 0.0 < first["bend_value"] < 0.61
        assert second["bend_points"][-1]["t"] == round(second["t"] + second["d"], 4)
        assert 0.0 < second["bend_value"] < 0.90

        serialized = serialize_feedback_arrangement_notes(
            finalized, STANDARD_OPEN_MIDI, duration=190.0, include_layer=True
        )
        beats = build_beat_grid([], bpm=120.0, duration=190.0)
        wav_path = tmp_path / "full.wav"
        sf.write(
            wav_path,
            np.zeros(190 * 8000, dtype=np.float32),
            8000,
            format="WAV",
            subtype="PCM_16",
        )
        manifest = {
            "feedpak_version": "1.2.0",
            "title": "Bend Handoff",
            "artist": "Test",
            "duration": 190.0,
            "stems": [{"id": "full", "file": "stems/full.wav"}],
            "arrangements": [
                {
                    "id": "lead",
                    "name": "Lead",
                    "type": "lead",
                    "file": "arrangements/lead.json",
                    "tuning": [0, 0, 0, 0, 0, 0],
                    "capo": 0,
                }
            ],
        }
        pkg_path = write_validated_feedpak(
            tmp_path / "handoff.feedpak",
            manifest,
            {
                "arrangements/lead.json": {
                    "name": "Lead",
                    "tuning": [0, 0, 0, 0, 0, 0],
                    "capo": 0,
                    "notes": serialized,
                    "beats": beats,
                }
            },
            stem_files={"stems/full.wav": wav_path},
        )
        assert pkg_path.is_file()

    def test_same_string_reattack_clips_valid_bend_and_rejects_invalid_bend(
        self,
    ) -> None:
        valid = [
            {
                "t": 1.0,
                "d": 0.8,
                "string": 3,
                "fret": 7,
                "techniques": ["bend"],
                "bend_points": [{"t": 1.0, "v": 0.0}, {"t": 1.8, "v": 1.0}],
            },
            {"t": 1.4, "d": 0.3, "string": 3, "fret": 9},
        ]
        cleaned = sanitize_same_string_intervals(valid)
        finalized = finalize_arrangement_notes(cleaned)
        assert finalized[0]["bend_points"][-1]["t"] == round(
            finalized[0]["t"] + finalized[0]["d"], 4
        )
        assert 0.4 < finalized[0]["bend_value"] < 0.6

        invalid = [
            {
                "t": 1.0,
                "d": 0.5,
                "string": 3,
                "fret": 7,
                "techniques": ["bend"],
                "bend_points": [{"t": 1.0, "v": 0.0}, {"t": 1.9, "v": 1.0}],
            },
            {"t": 1.3, "d": 0.3, "string": 3, "fret": 9},
        ]
        with pytest.raises(ValidationError, match="Bend points must lie within"):
            sanitize_same_string_intervals(invalid)

    def test_vocal_handoff_rejects_preexisting_invalid_bend(self) -> None:
        invalid_instrument = [
            {
                "t": 10.0,
                "d": 0.5,
                "string": 3,
                "fret": 7,
                "techniques": ["bend"],
                "bend_points": [{"t": 10.0, "v": 0.0}, {"t": 10.9, "v": 1.0}],
            }
        ]
        vocals = [
            {"t": 10.25, "d": 0.25, "midi": 67, "voiced_probability": 0.99},
            {"t": 10.50, "d": 0.35, "midi": 69, "voiced_probability": 0.99},
        ]
        with pytest.raises(ValidationError, match="Bend points must lie within"):
            arrange_vocal_phrases(
                invalid_instrument,
                vocals,
                instrumental_audio=np.zeros(12000, dtype=np.float32),
                sample_rate=1000,
                loop_report={},
                open_midi=list(STANDARD_OPEN_MIDI),
                mode="vocal",
            )


class TestCapoPhysicalFretLimit:
    """Verify capo physical fret-24 revoicing and consistency across all exports."""

    def test_revoices_high_notes_and_slides_preserving_pitch_across_exports(
        self, tmp_path: Path
    ) -> None:
        capo = 4
        eff_open = [p + capo for p in STANDARD_OPEN_MIDI]
        notes = [
            {
                "t": 108.5,
                "d": 0.8,
                "string": 4,
                "fret": 15,
            },
            {
                "t": 109.0156,
                "d": 0.4,
                "string": 3,
                "fret": 21,
                "techniques": ["slide"],
                "slide_to_fret": 22,
            },
        ]
        orig_pitch = eff_open[3] + 21
        orig_slide_pitch = eff_open[3] + 22

        revoiced = enforce_capo_physical_fret_limit(notes, eff_open, capo)
        finalized = finalize_arrangement_notes(revoiced, duration=112.0)

        moved = [n for n in finalized if n["t"] == 109.0156][0]
        assert moved["string"] == 5
        assert moved["fret"] + capo <= 24
        assert moved["slide_to_fret"] + capo <= 24
        assert eff_open[moved["string"]] + moved["fret"] == orig_pitch
        assert eff_open[moved["string"]] + moved["slide_to_fret"] == orig_slide_pitch

        beats = build_beat_grid([], bpm=120.0, duration=112.0)
        dd_levels = generate_dynamic_difficulty_levels(
            finalized, beats=beats, open_midi=eff_open, duration=112.0
        )
        lvl5 = [n for n in dd_levels[-1]["notes"] if n["t"] == 109.0156][0]
        assert lvl5["string"] == moved["string"]
        assert lvl5["fret"] == moved["fret"]
        assert lvl5["slide_to_fret"] == moved["slide_to_fret"]
        assert lvl5["expectedMidi"] == orig_pitch

        serialized = serialize_feedback_arrangement_notes(
            finalized, eff_open, duration=112.0, include_layer=True
        )
        wav_path = tmp_path / "full.wav"
        sf.write(
            wav_path,
            np.zeros(112 * 8000, dtype=np.float32),
            8000,
            format="WAV",
            subtype="PCM_16",
        )
        manifest = {
            "feedpak_version": "1.2.0",
            "title": "Antidote",
            "artist": "Justice Der",
            "duration": 112.0,
            "stems": [{"id": "full", "file": "stems/full.wav"}],
            "arrangements": [
                {
                    "id": "lead",
                    "name": "Lead",
                    "type": "lead",
                    "file": "arrangements/lead.json",
                    "tuning": [0, 0, 0, 0, 0, 0],
                    "capo": capo,
                }
            ],
        }
        pkg_path = write_validated_feedpak(
            tmp_path / "antidote.feedpak",
            manifest,
            {
                "arrangements/lead.json": {
                    "name": "Lead",
                    "tuning": [0, 0, 0, 0, 0, 0],
                    "capo": capo,
                    "notes": serialized,
                    "beats": beats,
                }
            },
            stem_files={"stems/full.wav": wav_path},
        )
        assert pkg_path.is_file()

    def test_reports_exact_timestamp_when_no_valid_position_exists(self) -> None:
        capo = 4
        eff_open = [p + capo for p in STANDARD_OPEN_MIDI]
        impossible = [{"t": 42.125, "d": 0.25, "string": 5, "fret": 22}]
        with pytest.raises(ValueError, match=r"42\.1250s"):
            enforce_capo_physical_fret_limit(impossible, eff_open, capo)
