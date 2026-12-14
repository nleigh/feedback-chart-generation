"""Specialist companions stage helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import soundfile as sf

from src.ml.chart_arrangement_enhancer import (
    BASS_STANDARD_OPEN_MIDI,
    build_rhythm_arrangement_notes,
    detect_section_guitar_tones,
    generate_dynamic_difficulty_levels,
    segment_song_sections,
)
from src.ml.lead_tab_refiner import (
    detect_chord_shapes,
    generate_fret_hand_anchors,
)
from src.ml.tab_note_utils import (
    enforce_capo_physical_fret_limit,
    finalize_arrangement_notes,
)
from src.pipeline.stages.arrangement_helpers import _serialize_notes_for_arr
from src.pipeline.stages.state import SongState


def _keyboard_chord_preview(
    lead: dict, stems: dict[str, str] | None, opened: tuple[int, ...], duration: float
) -> tuple[dict | None, dict]:
    from src.ml.loop_arrangement_refinement import build_keyboard_loop_preview

    if not any(note.get("layer") == "loop_build_rhythm" for note in lead["notes"]):
        return None, {"status": "no_loop_rhythm"}
    if not stems or any(
        role not in stems or not Path(stems[role]).is_file()
        for role in ("piano", "guitar")
    ):
        return None, {"status": "missing_keys_or_guitar_stem"}
    try:
        with sf.SoundFile(stems["piano"]) as keys, sf.SoundFile(
            stems["guitar"]
        ) as guitar:
            arrangement, decisions = build_keyboard_loop_preview(
                lead, keys, guitar, opened, duration
            )
    except (OSError, ValueError, sf.LibsndfileError) as exc:
        print(f"[Keyboard chords] Preview unavailable: {exc}")
        return None, {"status": "preview_unavailable"}
    return arrangement, {
        "status": "pending_review"
        if arrangement is not None
        else "no_supported_changes",
        "chords": decisions,
    }


def build_companion_arrangements(state: SongState) -> None:
    """Build enabled companion tracks and FeedPak sidecars."""
    beats = state.beats
    bpm = state.bpm
    capo_val = state.capo_val
    compact_grips = state.request.compact_grips
    data_44k = state.data_44k
    duration = state.duration
    eff_open_midi = state.eff_open_midi
    export_duration = state.export_duration
    grip_review = state.grip_review
    lead_json = state.lead_json
    lead_rhythm_report = state.lead_rhythm_report
    melody_report = state.melody_report
    meter_map = state.meter_map
    natural_chords = state.request.natural_chords
    raw_notes = state.raw_notes
    refined_notes = state.refined_notes
    resolved_qa_mode = state.request.resolved_qa_mode
    rhythm_sep_audio = state.rhythm_sep_audio
    sections = state.sections
    sep_stems_map = state.sep_stems_map
    simplify_impossible_clusters = state.request.simplify_impossible_clusters
    sr = state.sr
    tuning_offsets = state.tuning_offsets

    from src.formatting.feedpak_enrichments import (
        build_feedback_tone_block,
    )

    arrangements_manifest: list[dict] = [
        {
            "id": "lead",
            "name": "Lead / Solo Guitar (TART)",
            "type": "lead",
            "file": "arrangements/lead.json",
            "tuning": tuning_offsets,
            "capo": capo_val,
        }
    ]
    extra_arrangements: dict[str, dict] = {}

    if (
        rhythm_sep_audio is not None
        and rhythm_sep_audio.size > 0
        and lead_rhythm_report.get("mode_used") != "bypass_centered_or_unison"
    ):
        rhythm_notes = build_rhythm_arrangement_notes(
            raw_notes, rhythm_sep_audio, sr, open_midi=eff_open_midi
        )
        if len(rhythm_notes) >= 20 and refined_notes:
            lead_tp = {
                (
                    round(float(n["t"]) * 20),
                    int(eff_open_midi[int(n["string"])]) + int(n["fret"]),
                )
                for n in refined_notes
            }
            ov = sum(
                1
                for rn in rhythm_notes
                if any(
                    (
                        round(float(rn["t"]) * 20) + delta,
                        int(eff_open_midi[int(rn["string"])]) + int(rn["fret"]),
                    )
                    in lead_tp
                    for delta in (-1, 0, 1)
                )
            )
            if ov / float(len(rhythm_notes)) >= 0.88:
                rhythm_notes = []
        if rhythm_notes:
            if natural_chords:
                from src.ml.chord_playability import natural_guitar_notes

                rhythm_notes, grip_review["rhythm"] = natural_guitar_notes(
                    rhythm_notes,
                    tuple(eff_open_midi),
                    capo=capo_val,
                    allow_cluster_simplification=simplify_impossible_clusters,
                )
            elif compact_grips:
                from src.ml.chord_playability import compact_guitar_notes

                rhythm_notes, grip_review["rhythm"] = compact_guitar_notes(
                    rhythm_notes, tuple(eff_open_midi)
                )
            rhythm_notes = enforce_capo_physical_fret_limit(
                rhythm_notes, eff_open_midi, capo_val
            )
            rhythm_notes = finalize_arrangement_notes(
                rhythm_notes, duration=export_duration
            )
            r_templates, r_shapes = detect_chord_shapes(
                rhythm_notes, open_midi=eff_open_midi
            )
            r_sections = segment_song_sections(
                rhythm_notes, beats=beats, duration=duration, open_midi=eff_open_midi
            )
            r_tones = detect_section_guitar_tones(
                rhythm_notes,
                r_sections,
                rhythm_sep_audio,
                sr,
                open_midi=eff_open_midi,
            )
            r_tone_block = build_feedback_tone_block(r_tones)
            rhythm_payload: dict[str, Any] = {
                "name": "Rhythm Guitar (TART)",
                "tuning": tuning_offsets,
                "capo": capo_val,
                "notes": _serialize_notes_for_arr(
                    rhythm_notes, eff_open_midi, export_duration
                ),
                "beats": beats,
                "anchors": generate_fret_hand_anchors(rhythm_notes),
                "sections": r_sections,
                "levels": generate_dynamic_difficulty_levels(
                    rhythm_notes,
                    beats=beats,
                    open_midi=eff_open_midi,
                    duration=export_duration,
                ),
                "chord_templates": r_templates,
                "shapes": r_shapes,
            }
            if r_tone_block is not None:
                rhythm_payload["tones"] = r_tone_block
            state.playable_arrangements.append(
                {
                    "role": "rhythm",
                    "name": rhythm_payload["name"],
                    "notes": rhythm_notes,
                    "open_midi": eff_open_midi,
                }
            )
            extra_arrangements["arrangements/rhythm.json"] = rhythm_payload
            arrangements_manifest.append(
                {
                    "id": "rhythm",
                    "name": "Rhythm Guitar (TART)",
                    "type": "rhythm",
                    "file": "arrangements/rhythm.json",
                    "tuning": tuning_offsets,
                    "capo": capo_val,
                }
            )

    bass_meta: dict[str, Any] | None = None
    bass_notes: list[dict[str, Any]] = []
    bass_tuning_offsets: list[int] = [0, 0, 0, 0, 0, 0]
    bass_open_midi: tuple[int, ...] = tuple(BASS_STANDARD_OPEN_MIDI)
    if isinstance(sep_stems_map, dict) and "bass" in sep_stems_map:
        bass_stem_path = Path(sep_stems_map["bass"])
        if bass_stem_path.is_file():
            from src.ml.bass_transcriber import transcribe_bass_stem

            bass_audio, bass_sr = sf.read(str(bass_stem_path), dtype="float32")
            raw_est_bpm = meter_map.get("estimated_bpm")
            eff_bpm = (
                float(raw_est_bpm) if isinstance(raw_est_bpm, (int, float)) else bpm
            )
            bass_notes, bass_tuning_offsets, bass_meta = transcribe_bass_stem(
                bass_audio,
                int(bass_sr),
                duration=duration,
                mix_audio=data_44k if int(bass_sr) == sr else None,
                bpm=eff_bpm,
                beats=beats,
                monophonic=melody_report.get("profile") == "marc_vocal_loop",
            )
            bass_open_midi = tuple(
                int(p) for p in (bass_meta.get("open_midi") or BASS_STANDARD_OPEN_MIDI)
            )
            if bass_notes:
                bass_notes = finalize_arrangement_notes(
                    bass_notes, duration=export_duration
                )
                state.playable_arrangements.append(
                    {
                        "role": "bass",
                        "name": "Bass Guitar (TART)",
                        "notes": bass_notes,
                        "open_midi": bass_open_midi,
                    }
                )
                extra_arrangements["arrangements/bass.json"] = {
                    "name": "Bass Guitar (TART)",
                    "tuning": bass_tuning_offsets,
                    "capo": 0,
                    "notes": _serialize_notes_for_arr(
                        bass_notes, bass_open_midi, export_duration
                    ),
                    "beats": beats,
                    "anchors": generate_fret_hand_anchors(bass_notes),
                    "sections": sections,
                    "levels": generate_dynamic_difficulty_levels(
                        bass_notes,
                        beats=beats,
                        open_midi=bass_open_midi,
                        duration=export_duration,
                    ),
                    "chord_templates": [],
                    "shapes": [],
                }
                arrangements_manifest.append(
                    {
                        "id": "bass",
                        "name": "Bass Guitar (TART)",
                        "type": "rhythm",
                        "file": "arrangements/bass.json",
                        "tuning": bass_tuning_offsets,
                        "capo": 0,
                    }
                )

    keyboard_review: dict[str, object] = {"status": "not_requested"}
    if resolved_qa_mode != "none":
        keyboard_preview, keyboard_review = _keyboard_chord_preview(
            lead_json, sep_stems_map, tuple(eff_open_midi), export_duration
        )
        if keyboard_preview is not None:
            name = "arrangements/lead_keyboard_chords.json"
            extra_arrangements[name] = keyboard_preview
            arrangements_manifest.append(
                {
                    "id": "lead_keyboard_chords",
                    "name": keyboard_preview["name"],
                    "type": "lead",
                    "file": name,
                    "tuning": tuning_offsets,
                    "capo": capo_val,
                }
            )
    state.arrangements_manifest = arrangements_manifest
    state.bass_meta = bass_meta
    state.extra_arrangements = extra_arrangements
    state.keyboard_review = keyboard_review
