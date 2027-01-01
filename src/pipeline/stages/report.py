"""Specialist report stage helpers."""

from __future__ import annotations

from src.pipeline.stem_cache import file_digest
from typing import Any

from src.pipeline.stages.qa_policy import build_qa_diagnostics
from src.pipeline.stages.state import SongState
from src.utils.atomic_io import write_json_atomic


def write_chart_report(state: SongState) -> dict[str, Any]:
    """Write the stable specialist report and artifact paths."""
    anchors = state.anchors
    arrangements_manifest = state.arrangements_manifest
    bass_meta = state.bass_meta
    beats = state.beats
    capo_val = state.capo_val
    compact_grips = state.request.compact_grips
    corroborator_meta = state.corroborator_meta
    dd_levels = state.dd_levels
    eff_open_midi = state.eff_open_midi
    feedpak_path = state.feedpak_path
    frontier_packet_path = state.frontier_packet_path
    grip_review = state.grip_review
    intro_and_sustain_review = state.intro_and_sustain_review
    keyboard_review = state.keyboard_review
    lead_rhythm_report = state.lead_rhythm_report
    lead_tone_block = state.lead_tone_block
    loop_report = state.loop_report
    manifest = state.manifest
    melody_mode = state.request.melody_mode
    melody_report = state.melody_report
    meter_map = state.meter_map
    musicxml_path = state.musicxml_path
    natural_chords = state.request.natural_chords
    open_midi = state.open_midi
    qa_completion = state.qa_completion
    refined_notes = state.refined_notes
    resolved_qa_mode = state.request.resolved_qa_mode
    rhythm_listening = state.rhythm_listening
    secondary_corroborator_meta = state.secondary_corroborator_meta
    sections = state.sections
    separator_used = state.separator_used
    simplify_impossible_clusters = state.request.simplify_impossible_clusters
    stage1_backend = state.config.pitch_transcriber or state.request.stage1_backend
    structure_meta = state.structure_meta
    tart_receipt = state.tart_receipt
    tones = state.tones
    tuning_info = state.tuning_info
    tuning_offsets = state.tuning_offsets
    vlm_audit = state.vlm_audit
    vocal_octave_review = state.vocal_octave_review
    work_dir = state.request.work_dir

    summary = {
        "workflow": "specialist",
        "source_sha256": file_digest(state.request.audio_path),
        "qa_completion": qa_completion,
        "feedpak": str(feedpak_path) if feedpak_path is not None else None,
        "cover": manifest.get("cover"),
        "studio_html": str(work_dir / "listen.html"),
        "musicxml": str(musicxml_path) if musicxml_path is not None else None,
        "notes": len(refined_notes),
        "anchors": len(anchors),
        "beats": len(beats),
        "meter_map": meter_map,
        "sections": len(sections),
        "structure_segmentation": structure_meta,
        "bass_transcription": (
            {k: v for k, v in bass_meta.items() if k != "alt_bass_notes"}
            if bass_meta is not None
            else None
        ),
        "tones": (
            1 + len(lead_tone_block.get("changes") or [])
            if isinstance(lead_tone_block, dict)
            else len(tones)
        ),
        "section_tones_detected": len(tones),
        "dd_levels": len(dd_levels),
        "arrangements": [a["id"] for a in arrangements_manifest],
        "tuning": tuning_info["tuning_name"],
        "capo": capo_val,
        "tuning_offsets": tuning_offsets,
        "open_midi": open_midi,
        "effective_open_midi": eff_open_midi,
        "separator": separator_used,
        "lead_rhythm_separation": lead_rhythm_report,
        "corroborator": corroborator_meta,
        "secondary_corroborator": secondary_corroborator_meta,
        "stage1_backend": stage1_backend,
        "tart_run": tart_receipt,
        "yourmt3": corroborator_meta,
        "loop_report": loop_report,
        "melody_mode": melody_mode,
        "compact_grips": compact_grips,
        "natural_chords": natural_chords,
        "simplify_impossible_clusters": simplify_impossible_clusters,
        "grip_review": grip_review,
        "intro_and_sustain_review": intro_and_sustain_review,
        "melody_arrangement": melody_report,
        "vocal_octave_review": vocal_octave_review,
        "qa_mode": resolved_qa_mode,
        "rhythm_listening": rhythm_listening,
        "timing_sync": state.timing_sync,
        "keyboard_chord_preview": keyboard_review,
        "frontier_qa_packet": str(frontier_packet_path)
        if frontier_packet_path
        else None,
        "technique_head": (state.ref_report or {}).get("technique_head"),
        "vlm_audit": vlm_audit,
    }
    summary["qa_diagnostics"] = build_qa_diagnostics(refined_notes, beats)
    if state.export_diagnostics:
        summary["export_diagnostics"] = state.export_diagnostics
    if state.additional_artifacts:
        summary["exports"] = {
            name: str(path) for name, path in state.additional_artifacts.items()
        }
    report_path = work_dir / "chart_report.json"
    write_json_atomic(report_path, summary)
    return summary
