"""Specialist arrangements stage helpers."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import soundfile as sf

from src.formatting.chart_serializer import build_beat_grid
from src.ml.chart_arrangement_enhancer import (
    detect_section_guitar_tones,
    generate_dynamic_difficulty_levels,
)
from src.ml.lead_tab_refiner import (
    detect_chord_shapes,
    generate_fret_hand_anchors,
)
from src.pipeline.contracts import RefinedArrangementBundle
from src.pipeline.stages.arrangement_helpers import _serialize_notes_for_arr
from src.pipeline.stages.state import SongState

_DEFAULT_BUILD_BEAT_GRID = build_beat_grid


def arrange_melody(state: SongState) -> None:
    """Apply the melody policy and track the song meter."""
    backing_wav = state.backing_wav
    beat_times = state.beat_times
    bpm = state.bpm
    data_44k = state.data_44k
    duration = state.duration
    eff_open_midi = state.eff_open_midi
    loop_report = state.loop_report
    melody_mode = state.request.melody_mode
    mix_wav = state.mix_wav
    refined_notes = state.refined_notes
    rhythm_wav = state.rhythm_wav
    sep_stems_map = state.sep_stems_map
    sr = state.sr
    target_audio = state.target_audio
    target_wav = state.target_wav
    work_dir = state.request.work_dir

    if melody_mode == "spotlight":
        from src.ml.spotlight_arranger import apply_spotlight_arrangement

        prelim_beats = build_beat_grid(
            beat_times, bpm=bpm, duration=duration, beats_per_measure=4
        )
        refined_notes, target_audio, melody_report = apply_spotlight_arrangement(
            refined_notes,
            target_audio,
            sr,
            stems=sep_stems_map,
            beats=prelim_beats,
            open_midi=eff_open_midi,
            work_dir=work_dir / "spotlight_melody",
        )
        print(
            f"[Spotlight Arranger] inserted={melody_report['inserted']} "
            f"demudded={melody_report['demudded_wound_notes']} | "
            f"roles={melody_report['role_note_counts']}"
        )
    else:
        from src.ml.vocal_arrangement import apply_vocal_arrangement

        refined_notes, target_audio, melody_report = apply_vocal_arrangement(
            refined_notes,
            target_audio,
            sr,
            stems=sep_stems_map,
            loop_report=loop_report,
            open_midi=eff_open_midi,
            mode=melody_mode,
            work_dir=work_dir / "vocal_melody",
        )
    (work_dir / "melody_arrangement.json").write_text(
        json.dumps(melody_report, indent=2), encoding="utf-8"
    )
    paired_guide_audio = bool(melody_report.get("paired_guide_audio"))
    playback_mix_wav = mix_wav
    if paired_guide_audio:
        mix_gain = 0.95 / max(0.95, float(np.max(np.abs(data_44k))))
        playback_mix = data_44k * mix_gain if mix_gain < 1.0 else data_44k
        guide = np.broadcast_to(target_audio, data_44k.shape) * mix_gain
        peak_limit = 0.90
        target_audio = np.clip(
            guide,
            np.maximum(-peak_limit, playback_mix - peak_limit),
            np.minimum(peak_limit, playback_mix + peak_limit),
        )
        target_wav = work_dir / "arranged_lead_guide.wav"
        backing_wav = work_dir / "arranged_lead_backing.wav"
        if mix_gain < 1.0:
            playback_mix_wav = work_dir / "arranged_full_mix.wav"
            sf.write(playback_mix_wav, playback_mix, sr, subtype="FLOAT")
        sf.write(target_wav, target_audio, sr, subtype="FLOAT")
        sf.write(backing_wav, playback_mix - target_audio, sr, subtype="FLOAT")
    elif melody_report.get("inserted"):
        target_wav = work_dir / "arranged_lead_with_vocals.wav"
        sf.write(target_wav, target_audio, sr, subtype="FLOAT")

    from src.audio.beat_meter_tracker import (
        infer_time_signature_events,
        track_beats_and_meter,
    )

    if build_beat_grid is not _DEFAULT_BUILD_BEAT_GRID:
        beats = build_beat_grid(
            beat_times, bpm=bpm, duration=duration, beats_per_measure=4
        )
        odd_bars, ts_events = infer_time_signature_events(beats)
        meter_map = {
            "base_meter": 4,
            "estimated_bpm": bpm,
            "downbeat_confidence": 0.0,
            "ll_4_4": 0.0,
            "ll_3_4": 0.0,
            "odd_bars": odd_bars,
            "time_signature_events": ts_events,
            "phase_locked_by_harmony": False,
            "harmonic_phase_shift": 0,
            "downbeat_backend": "override",
        }
    else:
        if rhythm_wav is not None and rhythm_wav.is_file():
            beat_audio, beat_sr_raw = sf.read(str(rhythm_wav), dtype="float32")
            beat_sr = int(beat_sr_raw)
        else:
            beat_audio = data_44k
            beat_sr = sr
        beats, meter_map = track_beats_and_meter(
            beat_audio,
            beat_sr,
            fallback_beat_times=beat_times if beat_times else None,
            notes=refined_notes,
            duration=duration,
        )

    state.backing_wav = backing_wav
    state.beats = beats
    state.melody_report = melody_report
    state.meter_map = meter_map
    state.paired_guide_audio = paired_guide_audio
    state.playback_mix_wav = playback_mix_wav
    state.refined_notes = refined_notes
    state.target_audio = target_audio
    state.target_wav = target_wav


def build_lead_arrangement(state: SongState) -> None:
    """Build the lead chart and notation from shared finalized notes."""
    artist = state.request.artist
    beats = state.beats
    capo_val = state.capo_val
    duration = state.duration
    eff_open_midi = state.eff_open_midi
    export_duration = state.export_duration
    meter_map = state.meter_map
    mix_wav = state.mix_wav
    refined_notes = state.refined_notes
    sep_stems_map = state.sep_stems_map
    sr = state.sr
    target_audio = state.target_audio
    title = state.request.title
    tuning_offsets = state.tuning_offsets
    work_dir = state.request.work_dir
    progress = state.progress

    from src.ml.structure_segmenter import segment_song_structure

    progress("packaging_start")
    anchors = generate_fret_hand_anchors(refined_notes)
    sections, structure_meta = segment_song_structure(
        refined_notes,
        beats=beats,
        duration=duration,
        open_midi=eff_open_midi,
        mix_path=mix_wav,
        stems_map=sep_stems_map,
        work_dir=work_dir,
    )
    tones = detect_section_guitar_tones(
        refined_notes,
        sections,
        target_audio,
        sr,
        open_midi=eff_open_midi,
    )
    chord_templates, shapes = detect_chord_shapes(
        refined_notes, open_midi=eff_open_midi
    )
    dd_levels = generate_dynamic_difficulty_levels(
        refined_notes, beats=beats, open_midi=eff_open_midi, duration=export_duration
    )

    from src.formatting.feedpak_enrichments import build_feedback_tone_block

    serialized_notes = _serialize_notes_for_arr(
        refined_notes, eff_open_midi, export_duration
    )
    lead_tone_block = build_feedback_tone_block(tones)

    lead_json: dict[str, Any] = {
        "name": "Lead / Solo Guitar (TART)",
        "tuning": tuning_offsets,
        "capo": capo_val,
        "notes": serialized_notes,
        "beats": beats,
        "anchors": anchors,
        "sections": sections,
        "levels": dd_levels,
        "chord_templates": chord_templates,
        "shapes": shapes,
    }
    if lead_tone_block is not None:
        lead_json["tones"] = lead_tone_block

    state.playable_arrangements = [
        {
            "role": "lead",
            "name": lead_json["name"],
            "notes": refined_notes,
            "open_midi": eff_open_midi,
        }
    ]
    musicxml_path = None
    if "musicxml" in state.config.exporters:
        exporter = state.registry.resolve("exporter", "musicxml")
        artifact = exporter.export(
            RefinedArrangementBundle(
                title,
                artist,
                duration,
                beats,
                state.playable_arrangements,
                meter=meter_map,
                stem_name="lead_tab",
            ),
            work_dir,
            state.config,
        )
        musicxml_path = artifact.path
        if artifact.diagnostics:
            state.export_diagnostics["musicxml"] = artifact.diagnostics

    state.anchors = anchors
    state.dd_levels = dd_levels
    state.lead_json = lead_json
    state.lead_tone_block = lead_tone_block
    state.musicxml_path = musicxml_path
    state.sections = sections
    state.structure_meta = structure_meta
    state.tones = tones
